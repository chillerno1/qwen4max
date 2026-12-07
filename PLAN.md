# `qwen4max` — Engineering Plan & Milestones

Goal: Replicate and surpass Ultima Forge's `Qwen4-35B-A3B` performance and accuracy on Apple Silicon (M5 Ultra) in a zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** continuous-batching engine supporting **`oQ4e`**, **`FITQ`**, and **lossless `BF16`**, with **Host-PLE streaming**, **MTP + DFlash2 speculation**, and **`--bit-locked` deterministic mode**.

---

## Milestone 0 — Scaffold & Hardware Foundation (Current)
- [x] Initialize `qwen4max` (`build.zig` Metal 4.0 + stripped release builds, `THEORY.md`, `PLAN.md`, `README.md`).
- [x] Core runtime modules: `metal_bridge.{h,m}`, `kernel_abi.h`, `specs.zig` (exact `Qwen4-35B-A3B` + `DFlash2` constants), `safetensors.zig`.
- [x] **Host-PLE hash engine** (`src/ple.zig`): exact SplitMix64 prime-mod 2/3-gram hashing + 128-shard mapper verified by unit tests.
- [x] **Continuous-batching scheduler** (`src/scheduler.zig`): `C = 1..256` active slot table, paged QSA KV block allocator, GDN state slot allocator.
- [x] Starter Metal 4.0 NAX shader library (`shaders/qwen4max.metal`) + `bench-hw` & `inspect` CLI commands.
- [ ] Complete download of Milestone 1 checkpoints (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` + `RadixArk/Qwen4-35B-A3B-Dflash2`).

## Milestone 1 — `oQ4e` Core Engine + Host-PLE + Continuous Batching (`C = 1..256`)
1. **Weight Loader & Zero-Copy Cache (`src/weights.zig`):**
   - Load `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (auto-stripping `vision_tower.*` / `model.visual.*`).
   - Pack GPU text trunk (`~20.06 GiB`) into page-aligned zero-copy `qwen4max.weights` (`MTLResourceStorageModeShared`).
   - Keep all `128` PLE n-gram shards (`~10.73 GiB`) strictly in **host `mmap()`** — zero Metal buffer allocation, zero wired GPU VRAM.
   - Support mixed affine formats: `Q4 gs=64` (experts), `Q4 gs=32` (host-PLE rows), `Q6 gs=64` (`lm_head`), `Q8 gs=64/128` (GDN/QSA/HC/shared/MTP/embed), `BF16` (router/norms/conv/A_log/dt_bias).
   - Fold `1 + w` RMSNorm weights accurately per `qwen4_exp/checkpoint.py`.
2. **Core Forward Kernels (Batched `M = 1..N` from Day 1):**
   - **Host-PLE CPU gather + GPU `PLELayer`:** Overlap CPU `16×128` row gather & Q4 dequant (`4 KiB/tok`) with Layer 0; GPU dilated `conv1d (k=4, d=3)`, grouped RMSNorm, sigmoid-sqrt gate, and `key_proj`/`value_proj`.
   - **Fused 4-Stream `GatedResidual` (HC):** Group-RMSNorm (`group_size=2048`), fused `input_mix_weight_down` (`[260, 8192]` combining `lowrank=256` + `inject=4`), SiLU/sigmoid mix, and stream injection.
   - **Gated DeltaNet (`30` layers):** `conv1d (k=4)` per-slot ring state, `in_proj_{qkv,z,a,b}`, L2-normalized Q/K, **strict FP32 recurrent state update** (`32 × 128 × 128`), `RMSNormGated(SiLU)`, and `out_proj`.
   - **Qwen Sparse Attention (`10` layers):** Paged KV append (`BF16`/`Q8`/`Q4`), `4:1` compressed indexer key cache, `4Q/1KV` MQA block scorer + top-512 block selector (`≤2,048` tokens), partial RoPE (`0.25`), sigmoid output gate, and GQA `8:1` (`16Q/2KV`) Split-K decode attention.
   - **Batched MoE (`256` experts, `top-8` + shared):** Router softmax/top-8, token-to-expert sorting across active batch slots, and decode/batched `W13`/`W2` kernels.
3. **Verification Gate 1 (Math Parity):**
   - Export `oMLX` / `mlx-lm` golden reference (`tests/golden_qwen4.json`: exact BPE tokens, Layer 0/1/3/39 hidden norms, and top-5 logits).
   - Verify exact Top-1 match and tight logit `max |diff|` on both `C=1` and `C=4` batched decode.

## Milestone 2 — Metal 4.0 NAX Prefill & `C = 16..256` Throughput
1. **Chunkwise WY-Representation NAX GDN Prefill:**
   - Replace sequential recurrence during prefill with chunked (`BT = 64`) intra-chunk triangular NAX GEMMs + inter-chunk FP32 state propagation across all 30 GDN layers.
2. **Metal 4.0 NAX Prefill GEMMs & MoE:**
   - Factored Q8/Q6/Q4 NAX GEMM (`q4_qmm_nax`) for HC, GDN, QSA, and `lm_head`.
   - Double-buffered `Ws[2]` dynamic `BM = 32/64` token-sorted NAX MoE (`q4_moe_w13_nax`, `q4_moe_w2_nax`) serving both `2,048`-token prefill chunks and `C = 16..256` continuous decode batches.
3. **Fused NAX QSA Prefill (`4K → 131K` Flat):**
   - Blocked top-512 indexer scoring + gathered sparse NAX FlashAttention over `≤2,048` selected keys per query block.
4. **Verification Gate 2 (Prefill & Batch Benchmarks):**
   - Target `≥11,500 tok/s` prefill @ 4K–131K (`oQ4e` on 64c M5 Ultra), `≥195 tok/s` plain `C=1` decode, `≥1,000 tok/s` @ `C=16` distinct prompts with zero swap.

## Milestone 3 — Single-CB Speculative Decoding (`MTP` + `DFlash2`) & `--bit-locked` Mode
1. **Built-in MTP Speculation:** Single-command-buffer `L = 2..4` draft + verify with GDN/conv/PLE state rollback on rejection.
2. **DFlash2 Block-Diffusion Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`):**
   - Tap target hidden states at layers `[19, 23, 27, 31, 35]`.
   - Port `inkmax`'s DSpark block-diffusion kernels (`dynamic_conv k=2 g=16`, `selector rank=256 top_k=16`, 5-layer sliding-window `W=2048` attention) for `block_size = 8` parallel drafting.
   - Support batched speculative verification (`C = 1..8`, targeting `~550–610 tok/s` @ `C=4`).
3. **`--bit-locked` Deterministic Mode:**
   - Deterministic reduction ordering across attention Split-K, MoE combine, and NAX accumulation; validate `0` bit diffs against CPU FP32 oracle.
4. **Verification Gate 3:** `200/200` bit-exact greedy equivalence (`plain == MTP == DFlash2`) across code & prose prompts.

## Milestone 4 — Native `FITQ` Backend (`Morrowmake/fitq` `t2..t6` + `i8×i8` NAX)
1. **FITQ Container & Header Parser (`src/fitq.zig`):**
   - Implement `Morrowmake/fitq` v1.0 container reader (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`) and verify against official conformance vectors (`Morrowmake/fitq/vectors`).
2. **Metal 4.0 Branchless Trellis + FWHT + `i8×i8` NAX Kernels:**
   - Port `SyAv` (`t2`, `t2p5`, `t3`) and split-trellis (`t3p5`, `t4`, `t5`, `t6`) direct-to-INT8 tile unpackers.
   - Fast Walsh-Hadamard Transform (`rot_in / rot_out ≤ 4,096`) fused into activation quantization (`x -> R_in(x) -> INT8`) and output epilogue (`R_out^-1`).
   - Run `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw` (`17.05 GiB` GPU trunk) + `aktor-lab/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw`.
3. **Verification Gate 4:** Pass 100% of `Morrowmake/fitq` conformance vectors; benchmark `C=256 @ 8K` (`≥2,400 tok/s`) and `16` distinct coding tasks (`≥1,050 tok/s`, 0 swap).

## Milestone 5 — Lossless `BF16` Backend + Production Multi-Agent HTTP Server
1. **Native `BF16` NAX Backend (`Qwen/Qwen4-35B-A3B`):**
   - `66.9 GiB` GPU trunk + `38.15 GiB` Host-PLE `mmap` (`~73.6 GiB` wired GPU VRAM vs `105.5 GiB`, zero quality loss).
2. **Continuous-Batching OpenAI HTTP/SSE Server (`src/server.zig`):**
   - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, prefix/prompt radix cache (caching both QSA KV blocks AND GDN/conv/PLE checkpoint states at prompt boundaries for ultra-fast TTFT `<50 ms`!).
3. **Verification Gate 5:** Live HTTP benchmark (`C=1`, `C=8`, `C=16` coding agents), TTFT measurement, and accuracy check against `oMLX`.
