# `qwen4max`

Zero-dependency **Zig `0.17.1` + Metal 4.0 (NAX)** inference engine for **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`) on Apple Silicon (M5 Ultra).

Built from first principles for:
- **Multi-format native execution:** `oQ4e` (affine Q4/Q6/Q8 + MTP), **FITQ** (`Morrowmake/fitq` `t2..t6` branchless trellis + Hadamard + `i8×i8` NAX), and **100% lossless BF16**.
- **Host-PLE Streaming:** Keeps the `20.48 B`-parameter Per-Layer Embedding (PLE) n-gram table strictly in host `mmap` (zero Metal wired VRAM — saving up to `38 GiB` in BF16 and `10.7 GiB` in `oQ4e`), gathering `4 KiB/token` on CPU overlapped with Layer 0.
- **Continuous Batching (`C = 1..256`):** Slot-based scheduler with paged QSA KV blocks, fixed-size per-slot FP32 Gated DeltaNet states (`60 MiB/seq`), and token-sorted double-buffered NAX MoE tiling for parallel coding agents with zero swap.
- **Zero-Sync Speculative Decoding:** Built-in 1-layer **MTP** and external 5-layer **DFlash2** (`block_size = 8`) block-diffusion drafter inside a single `MTLCommandBuffer`.
- **Dual Precision Modes:** High-throughput `FLASH` NAX kernels plus deterministic `--bit-locked` mode (`0` bit diffs vs CPU FP32 reference).

## Architecture Overview (`Qwen4-35B-A3B`)

- `40` decoder layers (`3+1` hybrid): `30×` **Gated DeltaNet** linear attention (`16` QK / `32` V heads × `128`, FP32 state) + `10×` **Qwen Sparse Attention (QSA)** (`16` Q / `2` KV × `256`, `4:1` compressed MQA indexer, `indexer_budget = 2,048` up to `1M` context).
- `4`-stream **GatedResidual Hyper-Connections** (`hc_count = 4`, `hc_lowrank = 256`, `8,192`-wide persistent residual stream).
- `256` routed MoE experts (`top-8` + `1` shared expert, `I = 512`, `H = 2,048`) — `3.32 B` active params/token (`5.63 GFLOP/tok` prefill).
- `1` **PLE / Engram** n-gram module at Layer 1 (`ple_layer_ids = [2]`, `16` SplitMix64 prime-mod hash heads, `128` shards, dilated `conv1d k=4 d=3`).

## Quick Start

```bash
zig build -Doptimize=ReleaseFast
zig build test -Doptimize=ReleaseFast --summary all

# Inspect a local checkpoint (or set QWEN4MAX_MODEL_DIR)
./zig-out/bin/qwen4max inspect --model /path/to/Qwen4-35B-A3B-oQ4e-mtp

# Run Apple M5 Ultra Metal 4.0 NAX hardware roofline probe
./zig-out/bin/qwen4max bench-hw
```

## Design Docs

- [`THEORY.md`](THEORY.md) — Hardware baseline, exact parameter/byte/FLOP accounting, and `C = 1..256` rooflines.
- [`PLAN.md`](PLAN.md) — Milestone roadmap (M0–M5), kernel plan, and verification gates.
