# `qwen4max`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine and OpenAI-compatible HTTP/SSE server for **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`) on Apple Silicon (M5 Ultra).

## Highlights

- **Single-CB Speculative Decoding:** Both **DFlash2** (5-layer BF16 causal grouped-conv drafter + Top-16 `CandidateSelector`, `1.76 ms/cycle`) and built-in 1-layer **MTP** (`0.63 ms/step`, zero external draft model), with ping-pong recurrent banks, 3-dispatch deferred rollback, and GPU-timed adaptive `DepthController`.
- **Host-PLE Streaming (`0` GPU VRAM):** Keeps the `20.48 B`-parameter Per-Layer Embedding (PLE) n-gram table strictly in host `mmap()` (`11.92 GiB` in `oQ4e`), gathering `4 KiB/token` on CPU.
- **Continuous Batching (`C = 1..256`) + Compressed Paged KV (`BF16` / `Q8` / `Q4`):** Slot-based scheduler with paged QSA KV blocks (`20 / 10.6 / 6.25 KiB/tok` across 10 QSA layers), fixed per-slot FP32 Gated DeltaNet states (`60 MiB/seq`), and token-sorted double-buffered NAX MoE tiling up to `131K+` context.
- **OpenAI HTTP/SSE Server (`qwen4max serve`):** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, UTF-8 safe `reasoning_content` / `content` SSE splitting, dynamic single-stream speculative -> multi-stream continuous-batching transitions, and an exact **Prefix State Cache** (`2.3 ms` exact hit / `63.6 ms` multi-turn TTFT vs `557 ms` cold at 1.8K tokens).
- **Dual Precision Modes:** High-throughput `FLASH` NAX kernels plus deterministic `--bit-locked` mode verified at **`200/200` exact greedy parity** (`plain == MTP == DFlash2`) and `6,265`-token sparse-QSA needle recall.

## Measured Performance (64-Core Apple M5 Ultra, `Qwen4-35B-A3B-oQ4e-mtp`)

| Workload / Mode | Throughput | Notes |
|---|---:|---|
| **Plain Decode (`C = 1`)** | **175.2 tok/s** | `6.26 ms` single-CB @ `ctx=512` (`159.7 tok/s` profiled) |
| **Built-in MTP (`--spec mtp`, `d=2`)** | **249.3 tok/s** | `AL 2.55`, `77.6%` accept, `0` extra draft model (`486 MiB`) |
| **DFlash2 (`--spec dflash2`, `d=7`)** | **394.6 tok/s** | `AL 6.22`, `77.0%` accept, `1.76 ms` draft (`754 MiB`) |
| **Continuous Batch (`C = 16`, `ctx=512`)** | **774.9 tok/s** | `20.65 ms/step`, `48.4 tok/s/stream` |
| **Continuous Batch (`C = 64`, `Q4` KV)** | **884.9 tok/s** | `72.33 ms/step`, `13.8 tok/s/stream` |
| **Prefill (`2048` tok chunk)** | **7,365 tok/s** | `278.1 ms`, Metal 4.0 NAX FlashAttention + WY GDN |
| **Prefix Cache Hit (`1,800` tok)** | **2.26 ms TTFT** | `246×` faster than `557.4 ms` cold prefill |

## Architecture Overview (`Qwen4-35B-A3B`)

- `40` decoder layers (`3+1` hybrid): `30×` **Gated DeltaNet** linear attention (`16` QK / `32` V heads × `128`, FP32 state) + `10×` **Qwen Sparse Attention (QSA)** (`16` Q / `2` KV × `256`, `4:1` compressed MQA indexer, `indexer_budget = 2,048` up to `1M` context).
- `4`-stream **GatedResidual Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`, `8,192`-wide persistent residual stream).
- `256` routed MoE experts (`top-8` + `1` shared expert, `I = 512`, `H = 2,048`) — `3.32 B` active params/token.
- `1` **PLE / Engram** n-gram module at Layer 1 (`ple_layer_ids = [2]`, `16` SplitMix64 prime-mod hash heads, `128` shards, dilated `conv1d k=4 d=3`).

## Quick Start

```bash
# Build & run all 28 unit + GPU kernel parity tests
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast --summary all

# Start OpenAI-compatible HTTP/SSE server (DFlash2 + Q8 KV + Prefix Cache)
./zig-out/bin/qwen4max serve \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --host 127.0.0.1 --port 8081 \
  --max-batch 16 --ctx 8192 --kv-mode q8 --spec dflash2

# Single-prompt generation (plain, built-in MTP, or DFlash2)
./zig-out/bin/qwen4max generate \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --prompt "Write a clean Python Fibonacci fast-doubling implementation." \
  --max-tokens 200 --spec dflash2 --spec-depth 7

# Verify 200/200 bit-locked parity
./zig-out/bin/qwen4max generate \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --prompt "Write a clean Python Fibonacci fast-doubling implementation." \
  --max-tokens 200 --spec dflash2 --bit-locked --verify-parity

# Hardware roofline probe & stage profiler
./zig-out/bin/qwen4max bench-hw
./zig-out/bin/qwen4max profile --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --ctx 512
./zig-out/bin/qwen4max bench-batch --model /path/to/Qwen4-35B-A3B-oQ4e-mtp --batch 16 --kv-mode q4
```

## Design Docs

- [`THEORY.md`](THEORY.md) — Hardware baseline, exact parameter/byte/FLOP accounting, and `C = 1..256` rooflines.
- [`PLAN.md`](PLAN.md) — Milestone roadmap (M0–M5), kernel plan, and verification gates.
