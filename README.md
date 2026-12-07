# `qwen4max`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`), custom-built for **Apple M5 Ultra** (`64 GPU cores`, `256 GiB` unified RAM).

![qwen4max Metal 4.0 NAX Apple M5 Ultra Benchmark](./assets/benchmark.svg)

---

## Measured Performance (`Apple M5 Ultra`, 64-Core GPU)

All benchmarks were executed serialized on an idle **Apple M5 Ultra** (`861–1,058 GB/s` measured Metal copy bandwidth, `97.46 TFLOP/s` BF16 NAX, `164.53 TOP/s` INT8 NAX), recording hardware GPU timestamps (`GPUEndTime - GPUStartTime`) across optimization waves `v0 → v5` in [`ledger.jsonl`](./ledger.jsonl).

### Optimization Hill-Climb (`Qwen4-35B-A3B-oQ4e-mtp`, `ctx = 512`)

| Workload | `v0` | `v1` | `v2` | `v3b1` | `v3b2` | **`v4 / v5 (Latest)`** | Speedup vs `v0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Plain Decode `C = 1`** (`1-CB / e2e`) | `56.9 tok/s` | `130.8 tok/s` | `126.5 tok/s` | `156.9 tok/s` | `165.3 tok/s` | **`175.2 tok/s`** *(159.7 1-CB)* | **3.08×** |
| **Built-in MTP (`--spec mtp`, `d=2`)** | — | — | — | — | — | **`249.3 tok/s`** *(AL 2.55)* | **4.38×** |
| **DFlash2 (`--spec dflash2`, `d=7`)** | — | — | — | — | — | **`394.6 tok/s`** *(AL 6.22)* | **6.93×** |
| **Continuous Batch `C = 4`** (`ctx=512`) | `157.1 tok/s` | `261.9 tok/s` | `239.3 tok/s` | `326.3 tok/s` | `341.7 tok/s` | **`379.8 tok/s`** *(10.53 ms/step)* | **2.42×** |
| **Continuous Batch `C = 8`** (`ctx=512`) | — | — | — | — | — | **`536.2 tok/s`** *(14.92 ms/step)* | — |
| **Continuous Batch `C = 16`** (`e2e`) | `188.3 tok/s` | `198.7 tok/s` | `302.0 tok/s` | `565.7 tok/s` | `735.0 tok/s` | **`774.9 tok/s`** *(20.65 ms/step)* | **4.12×** |
| **Continuous Batch `C = 64`** (`Q4` KV) | — | — | — | — | — | **`884.9 tok/s`** *(72.33 ms/step)* | — |
| **Prefill @ `512` Tokens** | `767.2 tok/s` | `2,251 tok/s` | `3,732 tok/s` | `4,096 tok/s` | `4,493 tok/s` | **`4,494 tok/s`** *(113.9 ms)* | **5.86×** |
| **Prefill @ `2,048` Tokens** | — | — | `4,987 tok/s` | `6,233 tok/s` | `7,352 tok/s` | **`7,365 tok/s`** *(278.1 ms)* | — |
| **Prefix Cache Hit (`1,800` tok)** | — | — | — | — | — | **`2.26 ms` TTFT** *(vs 557.4 ms cold)* | **246× TTFT** |

### Speculative Decoding Across Workloads (`200` Tokens, `oQ4e`)

| Workload | Plain (`C=1`) | Built-in MTP (`d=2`, `486 MiB`) | DFlash2 (`754 MiB`) | Best Speedup |
|---|---:|---:|---:|---:|
| **Python Code** *(Fast Doubling)* | `175.2 tok/s` | `249.3 tok/s` *(AL 2.55, 77.6%)* | **`394.6 tok/s`** *(d=7, AL 6.22, 77.0%)* | **2.25×** |
| **Rigorous Math Proof** *(Primes ≡ 3 mod 4)* | `175.4 tok/s` | `235.0 tok/s` *(AL 2.40, 70.7%)* | **`262.4 tok/s`** *(adaptive, AL 3.69)* | **1.50×** |
| **Open-Ended Systems Prose** | `175.0 tok/s` | **`207.4 tok/s`** *(AL 2.14, 57.3%)* | `188.8 tok/s` *(adaptive; avoids d=7 drag)* | **1.19×** |
| **6,265-Tok Sparse-QSA Needle** *(past 2K indexer)* | `135.4 tok/s` | **`236.4 tok/s`** *(AL 3.00, 100% accept)* | `200.9 tok/s` *(d=7, AL 4.67)* | **1.75×** |
| **Live OpenAI HTTP (`q8` KV + DFlash2)** | — | — | **`324.8 tok/s`** *(over TCP/JSON)* | — |

---

## Hardware GPU Stage Breakdown (`qwen4max profile --ctx 512`)

Measured directly from Metal command-buffer GPU hardware timestamps (`GPUEndTime - GPUStartTime`) across all **40 decoder layers** (`30` GDN + `10` QSA + `81` Hyper-Connections + `1` Host-PLE + `256`-expert MoE):

| Mode | Single-CB (`ms`) | Throughput | `PLE cpu` | `HC` | `GDN qmm` | `GDN rec` | `QSA qmm` | `QSA attn` | `Route` | `MoE W13` | `MoE W2` | `Shared` | `LM head` | `Argmax` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C=1` dec** | **`6.26`** | **`159.7 tok/s`** | `0.20` | `1.31` | `1.59` | `0.41` | `0.48` | `0.43` | `0.40` | `0.56` | `0.42` | `0.55` | `0.37` | `0.01` |
| **`C=4` dec** | **`10.53`** | **`379.8 tok/s`** | `0.31` | `2.00` | `2.66` | `0.70` | `0.81` | `0.47` | `0.56` | `1.72` | `1.08` | `0.93` | `0.49` | `0.01` |
| **`C=8` dec** | **`14.92`** | **`536.2 tok/s`** | `0.36` | `2.64` | `3.45` | `0.84` | `1.09` | `0.64` | `0.75` | `2.76` | `1.65` | `1.28` | `0.49` | `0.01` |
| **`C=16` dec** | **`21.09`** | **`758.7 tok/s`** | `0.58` | `2.98` | `4.16` | `1.46` | `1.40` | `0.99` | `1.13` | `4.41` | `2.67` | `2.01` | `0.52` | `0.02` |
| **`512` pf** | **`113.92`** | **`4,494 tok/s`** | `8.29` | `29.91` | `24.39` | `5.83` | `7.24` | `0.98` | `1.96` | `21.94` | `9.40` | `10.45` | `0.42` | `0.01` |
| **`2048` pf** | **`278.06`** | **`7,365 tok/s`** | `24.56` | `45.48` | `73.21` | `20.51` | `19.92` | `8.53` | `3.58` | `59.15` | `27.09` | `13.83` | `0.44` | `0.01` |

---

## Paged QSA KV Compression & Host-PLE Unified Memory Accounting

In Qwen4-35B-A3B's `3+1` hybrid schedule, **30 layers** use fixed-size FP32 Gated DeltaNet recurrent states (`60 MiB/seq`, constant regardless of context length), **only 10 layers** allocate paged QSA KV (`2 KV heads × 256 head_dim`), and the `20.48 B`-parameter **PLE n-gram table stays strictly in host `mmap()` (`0 GiB` wired GPU VRAM)**:

| KV Cache Mode | Bytes / Token (`10` QSA Layers) | `C=1 @ 131K` KV | `C=8 @ 64K` KV | `C=256 @ 8K` KV | Total GPU VRAM @ `131K` (`C=1`) |
|---|---:|---:|---:|---:|---:|
| **`Q4`** (`gs=32` affine) | **`6,400 B`** (`6.25 KiB`) | **`0.78 GiB`** | **`3.13 GiB`** | **`12.50 GiB`** | **`20.41 GiB`** |
| **`Q8`** (`gs=32` sym INT8) | **`10,880 B`** (`10.63 KiB`) | **`1.33 GiB`** | **`5.31 GiB`** | **`21.25 GiB`** | **`20.96 GiB`** |
| **`BF16`** | `20,480 B` (`20.00 KiB`) | `2.50 GiB` | `10.00 GiB` | `40.00 GiB` | `22.13 GiB` |

*(GPU Text Trunk = `19.57 GiB` zero-copy `mmap`, 30L GDN FP32 state = `0.06 GiB/seq`, Host-PLE = `11.92 GiB` CPU `mmap` / `0 GiB` GPU VRAM.)*

---

## Numerical & Speculative Verification

Every release clears **`29/29` unit + GPU kernel parity tests** (`zig build test -Doptimize=ReleaseFast`, `481 ms`) plus five end-to-end gates:

1. **Bit-Exact `200/200` Speculative Equivalence (`--bit-locked --verify-parity`):**
   - **`200/200 EXACT MATCH`** across `plain == MTP == DFlash2` (`298.4 tok/s` bit-locked DFlash2, `208.6 tok/s` bit-locked MTP), with deterministic row-invariant QMM/MoE/HC/Split-K reductions, ping-pong 3-dispatch deferred rollback across all 30 GDN + PLE recurrent states, and exact zero-bias stochastic speculative rejection sampling (`Sampler.verifyDraftToken`) when `temperature > 0`.
2. **Long-Context Sparse-QSA Needle Retrieval (`6,265` Tokens, Past `2,048` Indexer Budget):**
   - Exact retrieval of `AURORA-7919-QUARTZ` and **`12/12 EXACT MATCH`** bit-locked parity across **Plain, MTP, DFlash2**, and **`BF16` / `Q8` / `Q4` KV modes** (validating the 4:1 compressed QSA indexer top-512 block selector, DFlash2 2,048-token sliding ring wrap, and MTP sparse KV overwrite).
3. **Real-Shard Host-PLE & Official Tiktoken Parity:**
   - Bit-for-bit match against MLX `Q4 gs=32` dequantization on the `11.92 GiB` PLE shards (`src/ple.zig`) and official `encoding_qwen4.py` anti-injection chat + tool protocol (`src/tokenizer.zig`).
4. **Live OpenAI HTTP/SSE Server Integration & Stress Test:**
   - Verified `/health`, `/v1/models`, streaming & non-streaming `/v1/chat/completions`, `/v1/completions`, UTF-8 safe `reasoning_content` / `content` SSE splitting with `reasoning_tokens` usage accounting, **schema-aware Qwen4 OpenAI `tools` / `tool_calls`** (preserving declared string parameters such as JSON file writes), staggered `C=6` early-finish continuous batching, `C=1 ↔ C≥2` DFlash2 transitions, prefix-chain in-place superseding cache (`557.4 ms → 2.26 ms` TTFT), and a **53-minute, 344-turn, 305K-output-token multi-agent stress test (`0` protocol/splicing/stutter errors)**.
5. **High-Scale Capacity:**
   - Verified `131,072` (`131K`) generation, `262,144` (`256K`) live multi-slot serving (`8 × 256K` `Q8` KV), and `C = 64` continuous batching (`884.9 tok/s` aggregate) in `Q4` KV mode.

---

## Architecture Highlights

- **`shaders/qwen4max.metal` (Metal 4.0 NAX, ~6,600 LOC):**
  - **Factored Affine NAX GEMM & MoE:** Hoisted row-major `xsum` sidecar, double-buffered `Ws[2]` `BM=32/64` token-sorted NAX MoE (`q4_moe_w13_nax`, `q4_moe_w2_nax`), `BN=16` 3×-occupancy `q4_qmm_nax_m16` for small batches / verify (`M = 5..16`), and pre-built distinct-expert decode map (`q4_moe_decode_map` + `q4_moe_w13_decode_shared` + `q4_moe_w2_slot_shared`).
  - **2-Barrier Head-Major WY GDN Prefill & Split-4 FP32 Decode:** Chunkwise (`BT=32`) WY-representation NAX prefill + strict FP32 recurrent state updates across all 30 Gated DeltaNet layers.
  - **Zero-`s_KV` NAX FlashAttention + `Q8`/`Q4` Paged QSA:** Direct paged tensor NAX prefill (`14.4 KiB` SRAM, 2× occupancy), `4:1` compressed MQA sparse indexer (`budget = 2,048`), and `8:1` GQA Split-K decode with inline SIMD `Q8`/`Q4` quantization & dequantization.
  - **Fused 4-Stream Hyper-Connections:** `q4_hc_inject_rms` across 79 HC boundaries + 4-SG K-Split `q4_hc_down_decode` + zero-DRAM-round-trip `q4_hc_up_combine_decode`.
  - **Single-CB Speculative Decoding:** Ping-pong recurrent banks (`bank 0 / 1`) with 3-dispatch deferred rollback (`q4_ple_conv_rollback`, `q4_gdn_conv_rollback_all`, `q4_gdn_replay_commit`), 5-layer DFlash2 causal grouped conv + Top-16 `CandidateSelector` (`src/dflash2.zig`), and 1-layer built-in MTP single-CB autoregressive drafting (`src/mtp.zig`).
- **`src/server.zig` & `src/prefix_cache.zig`:** Zero-dependency POSIX HTTP/1.1 + SSE OpenAI server with dynamic C=1 speculative ↔ C≥2 continuous-batching transitions, full Qwen4 `tools` / `tool_calls` XML↔JSON bridge, UTF-8 safe `reasoning_content` / `content` stream splitting, and an LRU recurrent + paged-KV prefix state cache.

See [`THEORY.md`](./THEORY.md) and [`PLAN.md`](./PLAN.md) for roofline derivations and engineering milestones.

---

## Quickstart

Requires macOS 27+ (Metal 4.0 / Apple M5 NAX), Xcode Metal Toolchain (`xcrun metal`), `zig 0.17.1`, and local `Qwen4-35B-A3B-oQ4e-mtp` weights (plus optional `Qwen4-35B-A3B-Dflash2` drafter). Pass `--model <dir>` or set `QWEN4MAX_MODEL_DIR`.

```sh
# Build stripped ReleaseFast binary + Metal 4.0 metallib
zig build -Doptimize=ReleaseFast

# Run all 29 unit + GPU kernel parity tests
QWEN4MAX_MODEL_DIR=/path/to/Qwen4-35B-A3B-oQ4e-mtp \
  zig build test -Doptimize=ReleaseFast --summary all

# Start OpenAI-compatible HTTP/SSE server (256K ctx, Q8 KV, DFlash2 greedy+stochastic spec, Prefix Cache, Tool Calling)
./zig-out/bin/qwen4max serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 0.0.0.0 --port 8081 \
  --max-batch 8 --ctx 262144 --kv-mode q8 \
  --spec dflash2 --prefix-cache 16 \
  --temperature 0.6 --top-p 0.95 --top-k 20

# Single-prompt generation (plain, built-in MTP, or DFlash2)
./zig-out/bin/qwen4max generate \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --prompt "Write a clean Python Fibonacci fast-doubling implementation." \
  --max-tokens 200 --spec dflash2 --spec-depth 7

# Verify 200/200 bit-locked speculative parity (DFlash2 or MTP)
./zig-out/bin/qwen4max generate \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --prompt "Write a clean Python Fibonacci fast-doubling implementation." \
  --max-tokens 200 --spec dflash2 --bit-locked --verify-parity

# Hardware roofline probe, GPU stage profiler, & continuous-batching benchmark
./zig-out/bin/qwen4max bench-hw
./zig-out/bin/qwen4max profile --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --ctx 512
./zig-out/bin/qwen4max bench-batch --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --batch 16 --kv-mode q4
```

### Example OpenAI Streaming SSE Request (with Reasoning & Tools)

```sh
curl -N http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "What is 17 * 23? Show brief steps then give the final answer."}],
    "reasoning_effort": "low",
    "max_tokens": 256,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```
