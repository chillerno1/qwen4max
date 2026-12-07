# Hardware & Roofline Analysis — `qwen4max` on Apple M5 Ultra

All ceilings are derived from measured Apple M5 Ultra Metal 4.0 NAX baselines and exact tensor shapes verified from `Qwen/Qwen4-35B-A3B`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, `aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw`, and `RadixArk/Qwen4-35B-A3B-Dflash2`.

---

## 1. Measured Hardware Baseline (Apple M5 Ultra)

Measured live via `./zig-out/bin/qwen4max bench-hw` (`Metal 4.0 NAX`):

| Property | 64-Core Target (256 GiB) | 80-Core Reference (512 GiB) |
|---|---:|---:|
| GPU Cores / Metal | 64 cores, Metal 4.0 NAX (`240.0 GiB` working set) | 80 cores (`1.25×` compute), Metal 4.0 NAX |
| Unified Memory | 256 GiB | 512 GiB |
| Streaming R+W Bandwidth | **861.5–1,058.1 GB/s** (`2 GiB` / `8 GiB` copy) | ~1,058 GB/s (same bus) |
| Dense BF16 NAX Compute (`4096³` GEMM) | **97.46 TFLOP/s** (`1.41 ms`) | ~122 TFLOP/s |
| **Dense INT8 NAX Compute (`4096³`, FITQ)** | **164.53 TOP/s** (`0.84 ms`, **1.69× BF16!**) | ~206 TOP/s |

**Key takeaways:**
1. Single-stream and low-batch decode (`C = 1..8`) are memory-bandwidth bound, so a 64-core M5 Ultra reaches **95–100%** of 80-core decode speed.
2. Native Metal 4.0 **`int8_t × int8_t → int32_t` NAX (`164.53 TOP/s`)** is **1.69× faster** than BF16 NAX (`97.46 TFLOP/s`), explaining why direct-to-INT8 FITQ outpaces BF16/oQ4e prefill and gives 64 cores enough headroom to approach `15,000 tok/s` FITQ prefill!

---

## 2. Exact `Qwen4-35B-A3B` Parameter & Memory Accounting

Architecture: `Qwen4MoeForConditionalGeneration` (`H = 2,048`, `V = 248,320`, `40` layers = `30` GDN + `10` QSA, `hc_count = 4`, `hc_lowrank = 256`, `256` routed experts `top-8` + `1` shared `I = 512`, `PLE` at layer index `1` (`ple_layer_ids = [2]`), `1` MTP layer; vision tower stripped for text-only serving).

| Component | Total Params | Active / Tok (`C=1`) | BF16 Size | `oQ4e` Size | Notes |
|---|---:|---:|---:|---:|---|
| Routed Experts (`40L × 256`) | `32.212 B` | `1.007 B` | `60.00 GiB` | `16.88 GiB` | `Q4 gs=64` in `oQ4e`; `t3.5/t4` in FITQ |
| Gated DeltaNet (`30L`) | `1.011 B` | `1.011 B` | `1.88 GiB` | `1.00 GiB` | `Q8 gs=64` in `oQ4e`; FP32 recurrent state |
| Qwen Sparse Attention (`10L`) | `0.286 B` | `0.286 B` | `0.53 GiB` | `0.28 GiB` | `Q8 gs=64` in `oQ4e`; `indexer_budget = 2,048` |
| GatedResidual HC (`81` blocks) | `0.342 B` | `0.342 B` | `0.64 GiB` | `0.34 GiB` | `10.3%` of all active decode weights |
| Router + Shared Expert (`40L`) | `0.147 B` | `0.147 B` | `0.27 GiB` | `0.17 GiB` | Router `BF16`, shared `Q8 gs=128` in `oQ4e` |
| PLE Key/Val Proj (`1L`) | `0.021 B` | `0.021 B` | `0.04 GiB` | `0.02 GiB` | `Q8 gs=64` in `oQ4e` |
| Embed + LM Head | `1.017 B` | `0.509 B` | `1.89 GiB` | `0.89 GiB` | Embed `Q8 gs=64`, LM head `Q6 gs=64` in `oQ4e` |
| MTP Layer (`1` QSA+MoE) | `0.859 B` | — | `1.60 GiB` | `0.48 GiB` | Built-in speculative head |
| **Text Trunk Subtotal (GPU)** | **`35.894 B`** | **`3.322 B`** | **`66.86 GiB`** | **`20.06 GiB`** | **FITQ 4.00 bpw GPU trunk = `17.05 GiB`** |
| **PLE N-gram Table (Host `mmap`)** | **`20.480 B`** | **`16` rows** | **`38.15 GiB`** | **`10.73 GiB`** | **`128` shards × `[1,250,028, 128]`; zero GPU VRAM!** |
| **Total Text Model** | **`56.375 B`** | **`3.322 B`** | **`105.01 GiB`** | **`30.79 GiB`** | (+ ~2 GiB metadata/vision on disk in `oQ4e`) |
| **DFlash2 Drafter (`5L`)** | `0.257 B` | `0.257 B` | `0.48 GiB` | `0.25 GiB` (Q8) | Shares `embed_tokens` + `lm_head`; `block_size = 8` |

---

## 3. State & Cache Accounting (`C = 1..256`, Context up to `1M`)

- **GDN Recurrent State (30 layers, fixed per sequence, independent of context length):**
  - `30 × 32 × 128 × 128` elements = **`60.0 MiB / seq` (FP32, lossless)** or `30.0 MiB / seq` (BF16).
  - At `C = 16`: **`0.94 GiB`** (FP32). At `C = 256`: **`15.00 GiB`** (FP32).
  - Conv1d ring state (`30 × 3 × 8,192` BF16): `1.4 MiB / seq` (negligible).
- **QSA KV Cache (only 10 layers × 2 KV heads × 256 head\_dim × K/V):**
  - `BF16`: **`20.0 KiB / tok`** → `160 MiB` @ 8K, `2.50 GiB` @ 131K, `20.0 GiB` @ 1M.
  - `Q8`: **`10.5 KiB / tok`** → `84 MiB` @ 8K, `21.0 GiB` @ `C=256 × 8K`.
  - `Q4 (gs=32)`: **`5.6 KiB / tok`** → `45 MiB` @ 8K, **`11.2 GiB` @ `C=256 × 8K`**.
- **QSA Indexer Compressed Key Cache (`4:1` compression, `1` KV head × `128`):**
  - `10 × 128 × 2 / 4` = **`640 B / tok`** (`5 MiB` @ 8K, `80 MiB` @ 131K).
- **Total Memory Footprint @ `C = 256 × 8K` (FITQ 4.0 bpw + Q8 KV + FP32 GDN):**
  - `17.05 GiB` (trunk) + `15.00 GiB` (GDN FP32) + `21.0 GiB` (QSA Q8 KV) + `~4 GiB` scratch = **`~57 GiB` GPU wired VRAM** (zero swap on 256 GiB M5 Ultra, with PLE staying in host `mmap`!).

---

## 4. Roofline Targets

### Decode `C = 1` (Bandwidth-Bound)
- **`oQ4e` active weight traffic:** **`2.91 GB / tok`** (+ `~0.14 GB` GDN/QSA state = `3.05 GB / tok`).
  - Ceiling @ `800 GB/s`: `3.81 ms` (**`262 tok/s`**). Target @ 75–80% eff: **`195–210 tok/s`**.
- **`oQ4e` + MTP (`L=2..4`):** Target **`300–320 tok/s`**.
- **`oQ4e` + DFlash2 (`C=1` / `C=4`, `block_size=8`):** Target **`320–400 tok/s` (`C=1`)**, **`550–610 tok/s` (`C=4`)**.
- **`FITQ 4.00 bpw` active weight traffic:** **`~2.18 GB / tok`** → Target **`230–260 tok/s` plain `C=1`**.
- **`BF16` lossless active weight traffic:** **`6.64 GB / tok`** → Ceiling `8.30 ms` (`120 tok/s`), Target **`90–105 tok/s`**.

### Prefill (Compute-Bound, `5.626 GFLOP / tok` GEMM excluding `lm_head`)
- **64-core M5 Ultra (`88.04 TFLOP/s` BF16):**
  - `oQ4e` @ 75% util: **`~11,700 tok/s`** (flat from 4K to 131K thanks to `30×` linear GDN + `2,048`-token QSA cap).
  - `FITQ` (`i8×i8` NAX): **`~12,000–13,500 tok/s`**.
  - `BF16` @ 65% util: **`~10,200 tok/s`**.

### Continuous Batching (`C = 16` Coding Agents / `C = 256 @ 8K`)
- At `C = 256`, every expert processes `~8` tokens per step, turning MoE from bandwidth-bound into NAX GEMM compute over a single `17.05–20.06 GiB` weight pass:
  - Target `C = 16` distinct coding tasks: **`1,000–1,150 tok/s`** aggregate (0 swap).
  - Target `C = 256 @ 8K` (`FITQ`): **`2,400–2,800 tok/s`** aggregate on 64-core M5 Ultra (`3,000+` on 80-core).
