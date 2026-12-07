// ============================================================================
// qwen4max.metal — Metal 4.0 (NAX) Kernels for Qwen4-35B-A3B & DFlash2
// Target: Apple Silicon M5 Ultra (Metal 4.0 NAX, unified memory)
// ============================================================================

#include "../src/kernel_abi.h"
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Helpers
// ============================================================================

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float q4_silu(float x) {
    return x / (1.0f + metal::exp(-x));
}

inline float q4_softplus(float x) {
    // Numerically stable softplus(x) = log(1 + exp(x))
    return (x > 20.0f) ? x : metal::log(1.0f + metal::exp(x));
}

// ============================================================================
// 1. Hardware Roofline Probes (Streaming BW + BF16 NAX + INT8 NAX)
// ============================================================================

kernel void q4_bench_bw_copy(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant Q4BwProbeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]]
) {
    for (uint idx = gid; idx < p.n_vec4; idx += gsize) {
        dst[idx] = src[idx];
    }
}

kernel void q4_bench_nax_bf16(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant Q4GemmProbeParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint m0 = tg_pos.y * 64u + sg_m * 32u;
    const uint n0 = tg_pos.x * 64u + sg_n * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A, dextents<int, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        B, dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto as0 = tA.slice<64, 32>(0, int(m0));
    auto bs0 = tB.slice<64, 32>(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(as0), decltype(bs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sA = tA.slice<64, 32>(int(k0), int(m0));
        auto sB = tB.slice<64, 32>(int(k0), int(n0));
        op.run(sA, sB, cT);
    }

    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        C, dextents<int, 2>(int(p.N), int(p.M)));
    auto sC = tC.slice<32, 32>(int(n0), int(m0));
    cT.store(sC);
}

kernel void q4_bench_nax_i8(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device int* C [[buffer(2)]],
    constant Q4GemmProbeParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint m0 = tg_pos.y * 64u + sg_m * 32u;
    const uint n0 = tg_pos.x * 64u + sg_n * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        A, dextents<int, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        B, dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto as0 = tA.slice<64, 32>(0, int(m0));
    auto bs0 = tB.slice<64, 32>(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(as0), decltype(bs0), int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sA = tA.slice<64, 32>(int(k0), int(m0));
        auto sB = tB.slice<64, 32>(int(k0), int(n0));
        op.run(sA, sB, cT);
    }

    auto tC = tensor<device int, dextents<int, 2>, tensor_inline>(
        C, dextents<int, 2>(int(p.N), int(p.M)));
    auto sC = tC.slice<32, 32>(int(n0), int(m0));
    cT.store(sC);
}

// ============================================================================
// 2. Embedding Lookup + Tile into 4-Stream Hyper-Connection (`[M, 8192]`)
// ============================================================================

kernel void q4_embed_tile_q8(
    const device uint32_t* token_ids [[buffer(0)]],
    const device void* embed_w [[buffer(1)]],
    const device bfloat* embed_scales [[buffer(2)]],
    const device bfloat* embed_biases [[buffer(3)]],
    device bfloat* hyper_out [[buffer(4)]],
    constant Q4EmbedParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
    if (tg_id >= p.n_tokens) return;
    const uint tok = token_ids[tg_id];
    const uint H = p.hidden_size;
    const uint hc = p.hc_count;
    device bfloat* dst_base = hyper_out + size_t(tg_id) * size_t(H * hc);

    if (p.mode == 0u) {
        const device bfloat* src = (const device bfloat*)embed_w + size_t(tok) * size_t(H);
        for (uint d = tid; d < H; d += 256u) {
            const bfloat v = src[d];
            for (uint s = 0; s < hc; ++s) {
                dst_base[s * H + d] = v;
            }
        }
    } else {
        // Affine Q8 gs=64 (`embed_w`: U32 [V, H/4], `scales`/`biases`: BF16 [V, H/64])
        const device uint32_t* w_row = (const device uint32_t*)embed_w + size_t(tok) * size_t(H >> 2);
        const device bfloat* sc_row = embed_scales + size_t(tok) * size_t(H >> 6);
        const device bfloat* bi_row = embed_biases + size_t(tok) * size_t(H >> 6);
        for (uint w_idx = tid; w_idx < (H >> 2); w_idx += 256u) {
            const uint d = w_idx << 2;
            const uint g = d >> 6;
            const float sc = float(sc_row[g]);
            const float bi = float(bi_row[g]);
            const uint32_t word = w_row[w_idx];
            const bfloat v0 = bfloat(fma(float(word & 0xFFu), sc, bi));
            const bfloat v1 = bfloat(fma(float((word >> 8) & 0xFFu), sc, bi));
            const bfloat v2 = bfloat(fma(float((word >> 16) & 0xFFu), sc, bi));
            const bfloat v3 = bfloat(fma(float(word >> 24), sc, bi));
            for (uint s = 0; s < hc; ++s) {
                device bfloat* out = dst_base + s * H + d;
                out[0] = v0; out[1] = v1; out[2] = v2; out[3] = v3;
            }
        }
    }
}

// ============================================================================
// 3. Core RMSNorm & Grouped RMSNorm (HC / PLE / QK Norms)
// ============================================================================

kernel void q4_group_rms_norm_bf16(
    const device bfloat* x_in [[buffer(0)]],
    const device bfloat* w_in [[buffer(1)]],
    device bfloat* y_out [[buffer(2)]],
    constant Q4RmsNormParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Grid: (n_groups, rows, 1), TG: (256, 1, 1)
    const uint g = tg_pos.x;
    const uint row = tg_pos.y;
    const uint gs = (p.group_size == 0u) ? p.dim : p.group_size;
    const uint col_base = g * gs;
    if (row >= p.rows || col_base >= p.dim) return;

    const device bfloat* x_row = x_in + size_t(row) * size_t(p.dim) + col_base;
    const device bfloat* w_seg = w_in + col_base;
    device bfloat* y_row = y_out + size_t(row) * size_t(p.dim) + col_base;

    float sum_sq = 0.0f;
    if ((gs & 7u) == 0u) {
        const uint n8 = gs >> 3;
        const device uint4* x4 = (const device uint4*)x_row;
        for (uint i = tid; i < n8; i += 256u) {
            const uint4 u = x4[i];
            const float4 a = float4(as_type<bfloat4>(u.xy));
            const float4 b = float4(as_type<bfloat4>(u.zw));
            sum_sq += dot(a, a) + dot(b, b);
        }
    } else {
        for (uint i = tid; i < gs; i += 256u) {
            const float v = float(x_row[i]);
            sum_sq = fma(v, v, sum_sq);
        }
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float total = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(gs) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if ((gs & 7u) == 0u) {
        const uint n8 = gs >> 3;
        const device uint4* x4 = (const device uint4*)x_row;
        const device uint4* w4 = (const device uint4*)w_seg;
        device uint4* y4 = (device uint4*)y_row;
        for (uint i = tid; i < n8; i += 256u) {
            const uint4 xu = x4[i];
            const uint4 wu = w4[i];
            const float4 a = float4(as_type<bfloat4>(xu.xy)) * inv_rms * float4(as_type<bfloat4>(wu.xy));
            const float4 b = float4(as_type<bfloat4>(xu.zw)) * inv_rms * float4(as_type<bfloat4>(wu.zw));
            y4[i] = uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
        }
    } else {
        for (uint i = tid; i < gs; i += 256u) {
            y_row[i] = bfloat(float(x_row[i]) * inv_rms * float(w_seg[i]));
        }
    }
}

// ============================================================================
// 4. Unified Quantized Linear (`q4_qmm`) — BF16, Q8 gs=64/128, Q6 gs=64, Q4 gs=64
//    Decode/Small-Batch (`M <= 8`): 4 simdgroups x 1 row each, coalesced uint4 loads
//    Prefill/Large-Batch (`M > 8`): Metal 4.0 NAX matmul2d (BM=32, BN=32, BK=64)
// ============================================================================

inline void dequant_q6_4vals(uchar b0, uchar b1, uchar b2, float sc, float bi, thread float4& out) {
    const uint q0 = uint(b0) & 0x3Fu;
    const uint q1 = ((uint(b0) >> 6) | (uint(b1) << 2)) & 0x3Fu;
    const uint q2 = ((uint(b1) >> 4) | (uint(b2) << 4)) & 0x3Fu;
    const uint q3 = (uint(b2) >> 2) & 0x3Fu;
    out = float4(
        fma(float(q0), sc, bi),
        fma(float(q1), sc, bi),
        fma(float(q2), sc, bi),
        fma(float(q3), sc, bi)
    );
}

// Fast decode / small-batch GEMV (`M <= 8`): Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1)
// Vectorized decode / small-batch QMM (`M <= 8`), specialized zero-array `M == 1` fast path
// + 16-weight vectorized loads (`uint4` Q8, `uint2` Q4, `2x uint4` BF16) + factored `(sc, bi)`!
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1) (4 simdgroups = 4 output rows/TG)
kernel void q4_qmm_decode(
    const device bfloat* x [[buffer(0)]],
    const device void* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Q4QmmParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = tg_id * 4u + sg_id;
    if (n >= p.N) return;
    const uint M = p.M;
    const uint K = p.K;

    if (M == 1u && (p.flags & 1u) == 0u) {
        float acc = 0.0f;
        if (p.mode == 0u) {
            const device bfloat* wr = (const device bfloat*)w + size_t(n) * size_t(K);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const device uint4* xp = (const device uint4*)(x + k0);
                const device uint4* wp = (const device uint4*)(wr + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const uint4 w0 = wp[0], w1 = wp[1];
                acc += dot(float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(w0.xy)));
                acc += dot(float4(as_type<bfloat4>(x0.zw)), float4(as_type<bfloat4>(w0.zw)));
                acc += dot(float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(w1.xy)));
                acc += dot(float4(as_type<bfloat4>(x1.zw)), float4(as_type<bfloat4>(w1.zw)));
            }
        } else if (p.mode == 2u || p.mode == 3u) {
            // Affine Q8 gs=64 or gs=128: 16 weights = 1 uint4, all in the SAME quant group!
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_stride = K >> gs_shift;
            const device uint32_t* wr = (const device uint32_t*)w + size_t(n) * size_t(K >> 2);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> gs_shift;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint4 qw = *(const device uint4*)(wr + (k0 >> 2));
                const device uint4* xp = (const device uint4*)(x + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy));
                const float4 xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy));
                const float4 xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float qdot = dot(xf0, float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)));
                qdot += dot(xf1, float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)));
                qdot += dot(xf2, float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)));
                qdot += dot(xf3, float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)));
                acc = fma(qdot, sc, fma(xsum, bi, acc));
            }
        } else if (p.mode == 4u) {
            // Affine Q6 gs=64: 16 weights = 12 bytes = 3 uint32 words!
            const uint sb_stride = K >> 6;
            const device uint32_t* w32 = (const device uint32_t*)w + size_t(n) * size_t((K * 3u) >> 4);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> 6;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint woff = (k0 * 3u) >> 4; // 16 vals -> 3 u32
                const uint32_t u0 = w32[woff + 0u];
                const uint32_t u1 = w32[woff + 1u];
                const uint32_t u2 = w32[woff + 2u];
                const device uint4* xp = (const device uint4*)(x + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy));
                const float4 xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy));
                const float4 xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                // 96 bits packed little-endian into u0(0..31), u1(32..63), u2(64..95) -> 16 x 6-bit ints!
                float qdot = dot(xf0, float4(
                    float(u0 & 0x3Fu), float((u0 >> 6) & 0x3Fu),
                    float((u0 >> 12) & 0x3Fu), float((u0 >> 18) & 0x3Fu)));
                qdot += dot(xf1, float4(
                    float((u0 >> 24) & 0x3Fu), float(((u0 >> 30) | (u1 << 2)) & 0x3Fu),
                    float((u1 >> 4) & 0x3Fu), float((u1 >> 10) & 0x3Fu)));
                qdot += dot(xf2, float4(
                    float((u1 >> 16) & 0x3Fu), float((u1 >> 22) & 0x3Fu),
                    float(((u1 >> 28) | (u2 << 4)) & 0x3Fu), float((u2 >> 2) & 0x3Fu)));
                qdot += dot(xf3, float4(
                    float((u2 >> 8) & 0x3Fu), float((u2 >> 14) & 0x3Fu),
                    float((u2 >> 20) & 0x3Fu), float((u2 >> 26) & 0x3Fu)));
                acc = fma(qdot, sc, fma(xsum, bi, acc));
            }
        } else if (p.mode == 5u) {
            // Affine Q4 gs=64: 16 nibbles = 1 uint2!
            const uint sb_stride = K >> 6;
            const device uint32_t* wr = (const device uint32_t*)w + size_t(n) * size_t(K >> 3);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> 6;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint2 qw = *(const device uint2*)(wr + (k0 >> 3));
                const device uint4* xp = (const device uint4*)(x + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy));
                const float4 xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy));
                const float4 xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float qdot = dot(xf0, float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)));
                qdot += dot(xf1, float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)));
                qdot += dot(xf2, float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)));
                qdot += dot(xf3, float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)));
                acc = fma(qdot, sc, fma(xsum, bi, acc));
            }
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) y[n] = bfloat(sum);
        return;
    }

    // Zero-spill small-batch path (`M = 2..16`): processes 4 rows per chunk with scalar registers!
    // (ZERO dynamic array indexing -> ZERO local-memory spilling on Apple Silicon!)
    for (uint m0 = 0u; m0 < M; m0 += 4u) {
        const uint rem = min(4u, M - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const device bfloat* x0p = x + size_t(m0 + 0u) * size_t(K);
        const device bfloat* x1p = (rem > 1u) ? (x + size_t(m0 + 1u) * size_t(K)) : x0p;
        const device bfloat* x2p = (rem > 2u) ? (x + size_t(m0 + 2u) * size_t(K)) : x0p;
        const device bfloat* x3p = (rem > 3u) ? (x + size_t(m0 + 3u) * size_t(K)) : x0p;

        auto dot16 = [&](const device bfloat* xp_row, uint k0, float4 wf0, float4 wf1, float4 wf2, float4 wf3) -> float {
            const device uint4* xp = (const device uint4*)(xp_row + k0);
            const uint4 u0 = xp[0], u1 = xp[1];
            return dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                 + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
        };

        if (p.mode == 0u) {
            const device bfloat* wr = (const device bfloat*)w + size_t(n) * size_t(K);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const device uint4* wp = (const device uint4*)(wr + k0);
                const uint4 w0 = wp[0], w1 = wp[1];
                const float4 wf0 = float4(as_type<bfloat4>(w0.xy)), wf1 = float4(as_type<bfloat4>(w0.zw));
                const float4 wf2 = float4(as_type<bfloat4>(w1.xy)), wf3 = float4(as_type<bfloat4>(w1.zw));
                a0 += dot16(x0p, k0, wf0, wf1, wf2, wf3);
                if (rem > 1u) a1 += dot16(x1p, k0, wf0, wf1, wf2, wf3);
                if (rem > 2u) a2 += dot16(x2p, k0, wf0, wf1, wf2, wf3);
                if (rem > 3u) a3 += dot16(x3p, k0, wf0, wf1, wf2, wf3);
            }
        } else if (p.mode == 2u || p.mode == 3u) {
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_stride = K >> gs_shift;
            const device uint32_t* wr = (const device uint32_t*)w + size_t(n) * size_t(K >> 2);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> gs_shift;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint4 qw = *(const device uint4*)(wr + (k0 >> 2));
                const float4 wf0 = fma(float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)), sc, bi);
                const float4 wf1 = fma(float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)), sc, bi);
                const float4 wf2 = fma(float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)), sc, bi);
                const float4 wf3 = fma(float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)), sc, bi);
                a0 += dot16(x0p, k0, wf0, wf1, wf2, wf3);
                if (rem > 1u) a1 += dot16(x1p, k0, wf0, wf1, wf2, wf3);
                if (rem > 2u) a2 += dot16(x2p, k0, wf0, wf1, wf2, wf3);
                if (rem > 3u) a3 += dot16(x3p, k0, wf0, wf1, wf2, wf3);
            }
        } else if (p.mode == 4u) {
            const uint sb_stride = K >> 6;
            const device uint32_t* w32 = (const device uint32_t*)w + size_t(n) * size_t((K * 3u) >> 4);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> 6;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint woff = (k0 * 3u) >> 4;
                const uint32_t u0 = w32[woff + 0u], u1 = w32[woff + 1u], u2 = w32[woff + 2u];
                const float4 wf0 = fma(float4(float(u0 & 0x3Fu), float((u0 >> 6) & 0x3Fu), float((u0 >> 12) & 0x3Fu), float((u0 >> 18) & 0x3Fu)), sc, bi);
                const float4 wf1 = fma(float4(float((u0 >> 24) & 0x3Fu), float(((u0 >> 30) | (u1 << 2)) & 0x3Fu), float((u1 >> 4) & 0x3Fu), float((u1 >> 10) & 0x3Fu)), sc, bi);
                const float4 wf2 = fma(float4(float((u1 >> 16) & 0x3Fu), float((u1 >> 22) & 0x3Fu), float(((u1 >> 28) | (u2 << 4)) & 0x3Fu), float((u2 >> 2) & 0x3Fu)), sc, bi);
                const float4 wf3 = fma(float4(float((u2 >> 8) & 0x3Fu), float((u2 >> 14) & 0x3Fu), float((u2 >> 20) & 0x3Fu), float((u2 >> 26) & 0x3Fu)), sc, bi);
                a0 += dot16(x0p, k0, wf0, wf1, wf2, wf3);
                if (rem > 1u) a1 += dot16(x1p, k0, wf0, wf1, wf2, wf3);
                if (rem > 2u) a2 += dot16(x2p, k0, wf0, wf1, wf2, wf3);
                if (rem > 3u) a3 += dot16(x3p, k0, wf0, wf1, wf2, wf3);
            }
        } else if (p.mode == 5u) {
            const uint sb_stride = K >> 6;
            const device uint32_t* wr = (const device uint32_t*)w + size_t(n) * size_t(K >> 3);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                const uint g = k0 >> 6;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint2 qw = *(const device uint2*)(wr + (k0 >> 3));
                const float4 wf0 = fma(float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)), sc, bi);
                const float4 wf1 = fma(float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)), sc, bi);
                const float4 wf2 = fma(float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)), sc, bi);
                const float4 wf3 = fma(float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)), sc, bi);
                a0 += dot16(x0p, k0, wf0, wf1, wf2, wf3);
                if (rem > 1u) a1 += dot16(x1p, k0, wf0, wf1, wf2, wf3);
                if (rem > 2u) a2 += dot16(x2p, k0, wf0, wf1, wf2, wf3);
                if (rem > 3u) a3 += dot16(x3p, k0, wf0, wf1, wf2, wf3);
            }
        }

        const float s0 = simd_sum(a0);
        const float s1 = (rem > 1u) ? simd_sum(a1) : 0.0f;
        const float s2 = (rem > 2u) ? simd_sum(a2) : 0.0f;
        const float s3 = (rem > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            y[size_t(m0 + 0u) * size_t(p.N) + n] = bfloat(s0);
            if (rem > 1u) y[size_t(m0 + 1u) * size_t(p.N) + n] = bfloat(s1);
            if (rem > 2u) y[size_t(m0 + 2u) * size_t(p.N) + n] = bfloat(s2);
            if (rem > 3u) y[size_t(m0 + 3u) * size_t(p.N) + n] = bfloat(s3);
        }
    }
}

// High-occupancy BF16 GEMM for small `N <= 32` (`in_proj_a`, `in_proj_b`, `shared_expert_gate`) across ALL `M`!
// Eliminates `q4_qmm_nax` wasting 50%–98.4% of every TG on tiny N!
// - `N == 1`: Grid = (M, 1, 1), TG = (128, 1, 1) (16 BF16/thread -> 2 uint4 loads!)
// - `N > 1`:  Grid = ((M + rm - 1) / rm, (N + 3) / 4, 1), TG = (128, 1, 1), `rm = p.flags` (4 rows/chunk zero-spill!)
kernel void q4_qmm_bf16_small_n(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant Q4QmmParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    if (N == 1u) {
        const uint row = tg_pos.x;
        if (row >= M) return;
        const device uint4* xp = (const device uint4*)(x + size_t(row) * size_t(K));
        const device uint4* wp = (const device uint4*)w;
        const uint n8 = K >> 3;
        float acc = 0.0f;
        for (uint i = tid; i < n8; i += 128u) {
            const uint4 xu = xp[i], wu = wp[i];
            acc += dot(float4(as_type<bfloat4>(xu.xy)), float4(as_type<bfloat4>(wu.xy)))
                 + dot(float4(as_type<bfloat4>(xu.zw)), float4(as_type<bfloat4>(wu.zw)));
        }
        acc = simd_sum(acc);
        threadgroup float sg_s[4];
        if (lane == 0u) sg_s[sg_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) y[row] = bfloat(sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]);
        return;
    }

    const uint rm = max(1u, p.flags);
    const uint m_start = tg_pos.x * rm;
    const uint n = tg_pos.y * 4u + sg_id;
    if (m_start >= M || n >= N) return;
    const uint m_end = min(M, m_start + rm);
    const device bfloat* wr = w + size_t(n) * size_t(K);

    for (uint m0 = m_start; m0 < m_end; m0 += 4u) {
        const uint rem = min(4u, m_end - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const device bfloat* x0p = x + size_t(m0 + 0u) * size_t(K);
        const device bfloat* x1p = (rem > 1u) ? (x + size_t(m0 + 1u) * size_t(K)) : x0p;
        const device bfloat* x2p = (rem > 2u) ? (x + size_t(m0 + 2u) * size_t(K)) : x0p;
        const device bfloat* x3p = (rem > 3u) ? (x + size_t(m0 + 3u) * size_t(K)) : x0p;

        for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
            const device uint4* wp = (const device uint4*)(wr + k0);
            const uint4 w0 = wp[0], w1 = wp[1];
            const float4 wf0 = float4(as_type<bfloat4>(w0.xy)), wf1 = float4(as_type<bfloat4>(w0.zw));
            const float4 wf2 = float4(as_type<bfloat4>(w1.xy)), wf3 = float4(as_type<bfloat4>(w1.zw));
            {
                const device uint4* xp = (const device uint4*)(x0p + k0);
                const uint4 u0 = xp[0], u1 = xp[1];
                a0 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 1u) {
                const device uint4* xp = (const device uint4*)(x1p + k0);
                const uint4 u0 = xp[0], u1 = xp[1];
                a1 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 2u) {
                const device uint4* xp = (const device uint4*)(x2p + k0);
                const uint4 u0 = xp[0], u1 = xp[1];
                a2 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 3u) {
                const device uint4* xp = (const device uint4*)(x3p + k0);
                const uint4 u0 = xp[0], u1 = xp[1];
                a3 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
        }
        const float s0 = simd_sum(a0);
        const float s1 = (rem > 1u) ? simd_sum(a1) : 0.0f;
        const float s2 = (rem > 2u) ? simd_sum(a2) : 0.0f;
        const float s3 = (rem > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            y[size_t(m0 + 0u) * size_t(N) + n] = bfloat(s0);
            if (rem > 1u) y[size_t(m0 + 1u) * size_t(N) + n] = bfloat(s1);
            if (rem > 2u) y[size_t(m0 + 2u) * size_t(N) + n] = bfloat(s2);
            if (rem > 3u) y[size_t(m0 + 3u) * size_t(N) + n] = bfloat(s3);
        }
    }
}

// Hoisted row-major `[rows, K/64]` FP32 group activation sum sidecar (`inkmax-v6` recipe)!
// Computed ONCE per input activation and shared across ALL output N-tiles and sibling projections!
// Grid: ((K / 64 + 15) / 16, rows, 1), TG: (32, 1, 1) (2 threads per 64-elem group via simd_shuffle_xor!)
kernel void q4_xsum_gs64(
    const device bfloat* x [[buffer(0)]],
    device float* xsum_out [[buffer(1)]],
    constant Q4XsumParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint groups = p.K >> 6;
    const uint g = gid.x >> 1;
    const uint row = gid.y;
    if (g >= groups || row >= p.rows) return;
    const device uint4* xp = (const device uint4*)(x + size_t(row) * size_t(p.K) + g * 64u + (gid.x & 1u) * 32u);
    float4 s4 = float4(0.0f);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint4 u = xp[j];
        s4 += float4(as_type<bfloat4>(u.xy)) + float4(as_type<bfloat4>(u.zw));
    }
    const float half_sum = (s4.x + s4.y) + (s4.z + s4.w);
    const float sum = half_sum + simd_shuffle_xor(half_sum, 1u);
    if ((gid.x & 1u) == 0u) {
        xsum_out[size_t(row) * size_t(groups) + g] = sum;
    }
}

// High-throughput Zero-Spill Double-Buffered Metal 4.0 NAX GEMM (`inkmax-v6` recipe!):
// - `BM = (M > 32) ? 64 : 32`, `BN = 64`, `BK = 64`
// - Direct `device bfloat` tensor `tA` (ZERO `As` SRAM!), double-buffered `Ws[2][64*64]` (17.5 KiB total SRAM!)
// - 100% register-resident FP32 cooperative tensors `cT0`/`cT1` (ZERO `Cs`/`Cs_acc` spill, 1 barrier/K-step!)
// - Exact Factored Affine NAX (`Q8 gs=64/128`, `Q6 gs=64`, `Q4 gs=64`) using hoisted `xsum [M, K/64]` + pure `BF16`!
// Grid: ((N + 63) / 64, (M + BM - 1) / BM, 1), TG: (128, 1, 1)
kernel void q4_qmm_nax(
    device bfloat* x [[buffer(0)]],
    const device void* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Q4QmmParams& p [[buffer(5)]],
    const device float* xsum [[buffer(6)]], // [M, K/64] FP32 (ignored for mode == 0 BF16)
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const bool use_bm64 = (M > 32u);
    const uint BM = use_bm64 ? 64u : 32u;
    const uint m0 = tg_pos.y * BM;
    const uint n0 = tg_pos.x * BN;
    if (m0 >= M || n0 >= N) return;

    // 17.5 KiB total SRAM -> 2x threadgroup occupancy on Apple M5 Ultra!
    threadgroup bfloat Ws[2][BN * BK]; // 16 KiB double-buffered weights/codes
    threadgroup float s_sc[2][BN];     // 512 B
    threadgroup float s_bi[2][BN];     // 512 B
    threadgroup float s_xs[2][64];     // 512 B

    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint rn = tid >> 1;          // 0..63 (weight row within BN=64 tile)
    const uint rk = (tid & 1u) * 32u;  // 0 or 32 (32 weights per thread!)
    const uint gn = n0 + rn;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M)));
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[0], dextents<int, 2>(64, 64));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[1], dextents<int, 2>(64, 64));

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    const uint r_base0 = use_bm64 ? (m0 + sg_m * 32u) : (m0 + sg_m * 16u);
    const uint r_base1 = r_base0 + 16u;
    const bool full0 = (r_base0 + 16u <= M);
    const bool act0 = (r_base0 < M);
    const bool full1 = use_bm64 && (r_base1 + 16u <= M);
    const bool act1 = use_bm64 && (r_base1 < M);

    auto store_ct_tile = [&](thread auto& cT, uint row_base, uint col_base) {
        const auto c0 = cT.get_multidimensional_index(uint16_t(0));
        const uint fn = uint(c0[0]);
        const uint fm = uint(c0[1]);
        const uint r0 = row_base + fm;
        const uint r1 = row_base + fm + 8u;
        const uint cn0 = col_base + fn;
        const uint cn1 = col_base + fn + 16u;
        if (r0 < M) {
            if (cn0 + 3u < N) {
                *(device uint2*)(y + size_t(r0) * size_t(N) + cn0) = as_type<uint2>(bfloat4(bfloat(cT[0]), bfloat(cT[1]), bfloat(cT[2]), bfloat(cT[3])));
            } else {
                for (uint i = 0u; i < 4u; ++i) if (cn0 + i < N) y[size_t(r0) * size_t(N) + cn0 + i] = bfloat(cT[i]);
            }
            if (cn1 + 3u < N) {
                *(device uint2*)(y + size_t(r0) * size_t(N) + cn1) = as_type<uint2>(bfloat4(bfloat(cT[8]), bfloat(cT[9]), bfloat(cT[10]), bfloat(cT[11])));
            } else {
                for (uint i = 0u; i < 4u; ++i) if (cn1 + i < N) y[size_t(r0) * size_t(N) + cn1 + i] = bfloat(cT[8u + i]);
            }
        }
        if (r1 < M) {
            if (cn0 + 3u < N) {
                *(device uint2*)(y + size_t(r1) * size_t(N) + cn0) = as_type<uint2>(bfloat4(bfloat(cT[4]), bfloat(cT[5]), bfloat(cT[6]), bfloat(cT[7])));
            } else {
                for (uint i = 0u; i < 4u; ++i) if (cn0 + i < N) y[size_t(r1) * size_t(N) + cn0 + i] = bfloat(cT[4u + i]);
            }
            if (cn1 + 3u < N) {
                *(device uint2*)(y + size_t(r1) * size_t(N) + cn1) = as_type<uint2>(bfloat4(bfloat(cT[12]), bfloat(cT[13]), bfloat(cT[14]), bfloat(cT[15])));
            } else {
                for (uint i = 0u; i < 4u; ++i) if (cn1 + i < N) y[size_t(r1) * size_t(N) + cn1 + i] = bfloat(cT[12u + i]);
            }
        }
    };

    auto bs0_ref = tB0.slice<64, 32>(0, int(sg_n * 32u));
    auto as_ref = tA.slice<64, 16>(0, 0);

    if (p.mode == 0u) {
        // Pure BF16 double-buffered NAX
        auto load_bf16 = [&](uint k_step, uint buf_idx) {
            threadgroup uint4* b_dst4 = (threadgroup uint4*)(Ws[buf_idx] + rn * BK + rk);
            if (gn < N) {
                const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(gn) * size_t(K) + k_step + rk);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) b_dst4[j] = wp[j];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) b_dst4[j] = uint4(0u);
            }
        };
        load_bf16(0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT0 = op_acc.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
        auto cT1 = op_acc.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

        for (uint k0 = 0u; k0 < K; k0 += BK) {
            const uint cur = (k0 >> 6) & 1u;
            const uint nxt = cur ^ 1u;
            if (k0 + BK < K) load_bf16(k0 + BK, nxt);

            auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
            if (full0) {
                auto as0 = tA.slice<64, 16>(int(k0), int(r_base0));
                op_acc.run(as0, bs, cT0);
            } else if (act0) {
                auto as0 = tA.slice(int(k0), int(r_base0));
                op_acc.run(as0, bs, cT0);
            }
            if (full1) {
                auto as1 = tA.slice<64, 16>(int(k0), int(r_base1));
                op_acc.run(as1, bs, cT1);
            } else if (act1) {
                auto as1 = tA.slice(int(k0), int(r_base1));
                op_acc.run(as1, bs, cT1);
            }
            if (k0 + BK < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (act0) store_ct_tile(cT0, r_base0, n0 + sg_n * 32u);
        if (act1) store_ct_tile(cT1, r_base1, n0 + sg_n * 32u);
        return;
    }

    // Exact Factored Affine NAX (`Q8 gs=64`, `Q8 gs=128`, `Q6 gs=64`, `Q4 gs=64`):
    // Register-resident `cT0`/`cT1`, double-buffered `Ws[2]` prefetch, hoisted `xsum`!
    const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
    const uint sb_st = K >> gs_shift;
    const uint xs_st = K >> 6;

    uint4 pf_q0 = uint4(0u), pf_q1 = uint4(0u);
    uint32_t pf_q6[6];
    float pf_sc = 0.0f, pf_bi = 0.0f, pf_xs = 0.0f;

    auto fetch_q = [&](uint k_step) {
        if (gn < N) {
            const uint grp = k_step >> gs_shift;
            pf_sc = float(scales[size_t(gn) * size_t(sb_st) + grp]);
            pf_bi = float(biases[size_t(gn) * size_t(sb_st) + grp]);
            if (p.mode == 2u || p.mode == 3u) {
                const device uint4* qwp = (const device uint4*)((const device uint32_t*)w + size_t(gn) * size_t(K >> 2) + ((k_step + rk) >> 2));
                pf_q0 = qwp[0];
                pf_q1 = qwp[1];
            } else if (p.mode == 4u) {
                const device uint32_t* p32 = (const device uint32_t*)w + size_t(gn) * size_t((K * 3u) >> 4) + (((k_step + rk) * 3u) >> 4);
                #pragma unroll
                for (uint i = 0u; i < 6u; ++i) pf_q6[i] = p32[i];
            } else if (p.mode == 5u) {
                pf_q0 = *(const device uint4*)((const device uint32_t*)w + size_t(gn) * size_t(K >> 3) + ((k_step + rk) >> 3));
            }
        } else {
            pf_sc = 0.0f;
            pf_bi = 0.0f;
        }
        pf_xs = (rn < BM && (m0 + rn) < M) ? xsum[size_t(m0 + rn) * size_t(xs_st) + (k_step >> 6)] : 0.0f;
    };

    auto store_q = [&](uint buf_idx) {
        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk);
        if (gn < N) {
            if (p.mode == 2u || p.mode == 3u) {
                const uint32_t words[8] = { pf_q0.x, pf_q0.y, pf_q0.z, pf_q0.w, pf_q1.x, pf_q1.y, pf_q1.z, pf_q1.w };
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint32_t u = words[j];
                    b_dst2[j * 2u + 0u] = bfloat2(bfloat(ushort(u & 0xFFu)), bfloat(ushort((u >> 8) & 0xFFu)));
                    b_dst2[j * 2u + 1u] = bfloat2(bfloat(ushort((u >> 16) & 0xFFu)), bfloat(ushort(u >> 24)));
                }
            } else if (p.mode == 4u) {
                #pragma unroll
                for (uint blk = 0u; blk < 2u; ++blk) {
                    const uint32_t u0 = pf_q6[blk * 3u + 0u];
                    const uint32_t u1 = pf_q6[blk * 3u + 1u];
                    const uint32_t u2 = pf_q6[blk * 3u + 2u];
                    const uint o = blk * 8u;
                    b_dst2[o + 0u] = bfloat2(bfloat(ushort(u0 & 0x3Fu)), bfloat(ushort((u0 >> 6) & 0x3Fu)));
                    b_dst2[o + 1u] = bfloat2(bfloat(ushort((u0 >> 12) & 0x3Fu)), bfloat(ushort((u0 >> 18) & 0x3Fu)));
                    b_dst2[o + 2u] = bfloat2(bfloat(ushort((u0 >> 24) & 0x3Fu)), bfloat(ushort(((u0 >> 30) | (u1 << 2)) & 0x3Fu)));
                    b_dst2[o + 3u] = bfloat2(bfloat(ushort((u1 >> 4) & 0x3Fu)), bfloat(ushort((u1 >> 10) & 0x3Fu)));
                    b_dst2[o + 4u] = bfloat2(bfloat(ushort((u1 >> 16) & 0x3Fu)), bfloat(ushort((u1 >> 22) & 0x3Fu)));
                    b_dst2[o + 5u] = bfloat2(bfloat(ushort(((u1 >> 28) | (u2 << 4)) & 0x3Fu)), bfloat(ushort((u2 >> 2) & 0x3Fu)));
                    b_dst2[o + 6u] = bfloat2(bfloat(ushort((u2 >> 8) & 0x3Fu)), bfloat(ushort((u2 >> 14) & 0x3Fu)));
                    b_dst2[o + 7u] = bfloat2(bfloat(ushort((u2 >> 20) & 0x3Fu)), bfloat(ushort((u2 >> 26) & 0x3Fu)));
                }
            } else if (p.mode == 5u) {
                const uint32_t words[4] = { pf_q0.x, pf_q0.y, pf_q0.z, pf_q0.w };
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint32_t u = words[j];
                    b_dst2[j * 4u + 0u] = bfloat2(bfloat(ushort(u & 0xFu)), bfloat(ushort((u >> 4) & 0xFu)));
                    b_dst2[j * 4u + 1u] = bfloat2(bfloat(ushort((u >> 8) & 0xFu)), bfloat(ushort((u >> 12) & 0xFu)));
                    b_dst2[j * 4u + 2u] = bfloat2(bfloat(ushort((u >> 16) & 0xFu)), bfloat(ushort((u >> 20) & 0xFu)));
                    b_dst2[j * 4u + 3u] = bfloat2(bfloat(ushort((u >> 24) & 0xFu)), bfloat(ushort(u >> 28)));
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }
        if ((tid & 1u) == 0u) {
            s_sc[buf_idx][rn] = pf_sc;
            s_bi[buf_idx][rn] = pf_bi;
            s_xs[buf_idx][rn] = pf_xs;
        }
    };

    fetch_q(0u);
    store_q(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto cT0 = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    auto cT1 = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    auto cTmp = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

    const auto c0_idx = cT0.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);
    const uint sc_off0 = sg_n * 32u + c_fn;
    const uint sc_off1 = sc_off0 + 16u;
    const uint xs_loc0a = (use_bm64 ? sg_m * 32u : sg_m * 16u) + c_fm;
    const uint xs_loc0b = xs_loc0a + 8u;
    const uint xs_loc1a = xs_loc0a + 16u;
    const uint xs_loc1b = xs_loc1a + 8u;

    auto acc_tile = [&](thread auto& cDst, uint buf_idx, uint loc_a, uint loc_b) {
        const float4 sc0 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off0);
        const float4 bi0 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off0);
        const float4 sc1 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off1);
        const float4 bi1 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off1);
        const float xsa = s_xs[buf_idx][loc_a];
        const float xsb = s_xs[buf_idx][loc_b];
        cDst[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cDst[0]));
        cDst[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cDst[1]));
        cDst[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cDst[2]));
        cDst[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cDst[3]));
        cDst[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cDst[4]));
        cDst[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cDst[5]));
        cDst[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cDst[6]));
        cDst[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cDst[7]));
        cDst[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cDst[8]));
        cDst[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cDst[9]));
        cDst[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cDst[10]));
        cDst[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cDst[11]));
        cDst[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cDst[12]));
        cDst[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cDst[13]));
        cDst[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cDst[14]));
        cDst[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cDst[15]));
    };

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        if (k0 + BK < K) fetch_q(k0 + BK);

        auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
        if (full0) {
            auto as0 = tA.slice<64, 16>(int(k0), int(r_base0));
            op_mul.run(as0, bs, cTmp);
            acc_tile(cT0, cur, xs_loc0a, xs_loc0b);
        } else if (act0) {
            auto as0 = tA.slice(int(k0), int(r_base0));
            op_mul.run(as0, bs, cTmp);
            acc_tile(cT0, cur, xs_loc0a, xs_loc0b);
        }
        if (full1) {
            auto as1 = tA.slice<64, 16>(int(k0), int(r_base1));
            op_mul.run(as1, bs, cTmp);
            acc_tile(cT1, cur, xs_loc1a, xs_loc1b);
        } else if (act1) {
            auto as1 = tA.slice(int(k0), int(r_base1));
            op_mul.run(as1, bs, cTmp);
            acc_tile(cT1, cur, xs_loc1a, xs_loc1b);
        }

        if (k0 + BK < K) {
            store_q(nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (act0) store_ct_tile(cT0, r_base0, n0 + sg_n * 32u);
    if (act1) store_ct_tile(cT1, r_base1, n0 + sg_n * 32u);
}

// Zero-Barrier 4-SG K-Split Metal 4.0 NAX GEMM (`M = 9..16`, `BM = 16`, `BN = 32`, `BK_TOTAL = 256`!):
// - Each of 4 simdgroups owns its own private `Ws[sg_id][32*64]` (`4 KiB`) and splits K by 4!
// - ZERO `threadgroup_barrier` inside the entire K-loop (only per-SG `simdgroup_barrier`)!
// - 100% of simdgroups active at `M = 16` + 2x more TGs (`BN = 32`: 64 TGs for N=2048, 128 for 4096, 256 for 8192)!
// Grid: ((N + 31) / 32, 1, 1), TG: (128, 1, 1)
kernel void q4_qmm_nax_m16(
    device bfloat* x [[buffer(0)]],
    const device void* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Q4QmmParams& p [[buffer(5)]],
    const device float* xsum [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 8.75 KiB total SRAM (< 10 KiB -> 3x occupancy on Apple Silicon!) + 2 lanes/row parallel dequant!
    // Grid: ((N + 15) / 16, 1, 1), TG: (128, 1, 1) (4 SGs split K with ZERO loop barriers!)
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint n0 = tg_id * BN;
    if (n0 >= N) return;

    // `Ws_raw` (8 KiB) is reused as `float s_Red[4][256]` (4 KiB) at epilogue!
    threadgroup uint Ws_raw[4 * 512]; // 8 KiB = 4 SGs x (16 * 64 bf16)
    threadgroup float s_sc[4][BN];    // 256 B
    threadgroup float s_bi[4][BN];    // 256 B
    threadgroup float s_xs[4][16];    // 256 B

    threadgroup bfloat* my_ws = ((threadgroup bfloat*)Ws_raw) + sg_id * (BN * BK);
    const uint r_loc = lane >> 1;      // 0..15
    const uint h_loc = lane & 1u;      // 0: k 0..31, 1: k 32..63
    const uint gn = n0 + r_loc;
    const bool valid_n = (gn < N);
    const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
    const uint sb_st = K >> gs_shift;
    const uint xs_st = K >> 6;
    const bool full_m = (M == 16u);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M)));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(my_ws, dextents<int, 2>(64, 16));
    auto bs_ref = tB.slice<64, 16>(0, 0);
    auto as_ref = tA.slice<64, 16>(0, 0);

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    auto cAcc = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    auto cTmp = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) cAcc[i] = 0.0f;

    const auto c0_idx = cAcc.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);

    for (uint k_step = sg_id * BK; k_step < K; k_step += 4u * BK) {
        const uint k_off = k_step + h_loc * 32u;
        if (p.mode == 0u) {
            threadgroup uint4* b_dst4 = (threadgroup uint4*)(my_ws + r_loc * BK + h_loc * 32u);
            if (valid_n) {
                const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(gn) * size_t(K) + k_off);
                b_dst4[0] = wp[0]; b_dst4[1] = wp[1]; b_dst4[2] = wp[2]; b_dst4[3] = wp[3];
            } else {
                b_dst4[0] = uint4(0u); b_dst4[1] = uint4(0u); b_dst4[2] = uint4(0u); b_dst4[3] = uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (full_m) {
                auto as0 = tA.slice<64, 16>(int(k_step), 0);
                op_acc.run(as0, bs_ref, cAcc);
            } else {
                auto as0 = tA.slice(int(k_step), 0);
                op_acc.run(as0, bs_ref, cAcc);
            }
        } else {
            threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(my_ws + r_loc * BK + h_loc * 32u);
            if (valid_n) {
                if (h_loc == 0u) {
                    const uint grp = k_step >> gs_shift;
                    s_sc[sg_id][r_loc] = float(scales[size_t(gn) * size_t(sb_st) + grp]);
                    s_bi[sg_id][r_loc] = float(biases[size_t(gn) * size_t(sb_st) + grp]);
                }
                if (p.mode == 2u || p.mode == 3u) {
                    const device uint4* qwp = (const device uint4*)((const device uint32_t*)w + size_t(gn) * size_t(K >> 2) + (k_off >> 2));
                    #pragma unroll
                    for (uint b = 0u; b < 2u; ++b) {
                        const uint4 q = qwp[b];
                        const uint32_t words[4] = { q.x, q.y, q.z, q.w };
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const uint32_t u = words[j];
                            b_dst2[(b * 4u + j) * 2u + 0u] = bfloat2(bfloat(ushort(u & 0xFFu)), bfloat(ushort((u >> 8) & 0xFFu)));
                            b_dst2[(b * 4u + j) * 2u + 1u] = bfloat2(bfloat(ushort((u >> 16) & 0xFFu)), bfloat(ushort(u >> 24)));
                        }
                    }
                } else if (p.mode == 4u) {
                    const device uint32_t* p32 = (const device uint32_t*)w + size_t(gn) * size_t((K * 3u) >> 4) + ((k_off * 3u) >> 4);
                    #pragma unroll
                    for (uint blk = 0u; blk < 2u; ++blk) {
                        const uint32_t u0 = p32[blk * 3u + 0u], u1 = p32[blk * 3u + 1u], u2 = p32[blk * 3u + 2u];
                        const uint o = blk * 8u;
                        b_dst2[o + 0u] = bfloat2(bfloat(ushort(u0 & 0x3Fu)), bfloat(ushort((u0 >> 6) & 0x3Fu)));
                        b_dst2[o + 1u] = bfloat2(bfloat(ushort((u0 >> 12) & 0x3Fu)), bfloat(ushort((u0 >> 18) & 0x3Fu)));
                        b_dst2[o + 2u] = bfloat2(bfloat(ushort((u0 >> 24) & 0x3Fu)), bfloat(ushort(((u0 >> 30) | (u1 << 2)) & 0x3Fu)));
                        b_dst2[o + 3u] = bfloat2(bfloat(ushort((u1 >> 4) & 0x3Fu)), bfloat(ushort((u1 >> 10) & 0x3Fu)));
                        b_dst2[o + 4u] = bfloat2(bfloat(ushort((u1 >> 16) & 0x3Fu)), bfloat(ushort((u1 >> 22) & 0x3Fu)));
                        b_dst2[o + 5u] = bfloat2(bfloat(ushort(((u1 >> 28) | (u2 << 4)) & 0x3Fu)), bfloat(ushort((u2 >> 2) & 0x3Fu)));
                        b_dst2[o + 6u] = bfloat2(bfloat(ushort((u2 >> 8) & 0x3Fu)), bfloat(ushort((u2 >> 14) & 0x3Fu)));
                        b_dst2[o + 7u] = bfloat2(bfloat(ushort((u2 >> 20) & 0x3Fu)), bfloat(ushort((u2 >> 26) & 0x3Fu)));
                    }
                } else if (p.mode == 5u) {
                    const uint4 q = *(const device uint4*)((const device uint32_t*)w + size_t(gn) * size_t(K >> 3) + (k_off >> 3));
                    const uint32_t words[4] = { q.x, q.y, q.z, q.w };
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint32_t u = words[j];
                        const uint o = j * 4u;
                        b_dst2[o + 0u] = bfloat2(bfloat(ushort(u & 0xFu)), bfloat(ushort((u >> 4) & 0xFu)));
                        b_dst2[o + 1u] = bfloat2(bfloat(ushort((u >> 8) & 0xFu)), bfloat(ushort((u >> 12) & 0xFu)));
                        b_dst2[o + 2u] = bfloat2(bfloat(ushort((u >> 16) & 0xFu)), bfloat(ushort((u >> 20) & 0xFu)));
                        b_dst2[o + 3u] = bfloat2(bfloat(ushort((u >> 24) & 0xFu)), bfloat(ushort(u >> 28)));
                    }
                }
            } else {
                if (h_loc == 0u) {
                    s_sc[sg_id][r_loc] = 0.0f;
                    s_bi[sg_id][r_loc] = 0.0f;
                }
                threadgroup uint4* b_dst4 = (threadgroup uint4*)b_dst2;
                b_dst4[0] = uint4(0u); b_dst4[1] = uint4(0u); b_dst4[2] = uint4(0u); b_dst4[3] = uint4(0u);
            }
            if (lane < 16u) {
                s_xs[sg_id][lane] = (lane < M) ? xsum[size_t(lane) * size_t(xs_st) + (k_step >> 6)] : 0.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (full_m) {
                auto as0 = tA.slice<64, 16>(int(k_step), 0);
                op_mul.run(as0, bs_ref, cTmp);
            } else {
                auto as0 = tA.slice(int(k_step), 0);
                op_mul.run(as0, bs_ref, cTmp);
            }
            const float4 sc0 = *(const threadgroup float4*)(s_sc[sg_id] + c_fn);
            const float4 bi0 = *(const threadgroup float4*)(s_bi[sg_id] + c_fn);
            const float xsa = s_xs[sg_id][c_fm];
            const float xsb = s_xs[sg_id][c_fm + 8u];
            cAcc[0] = fma(cTmp[0], sc0.x, fma(xsa, bi0.x, cAcc[0]));
            cAcc[1] = fma(cTmp[1], sc0.y, fma(xsa, bi0.y, cAcc[1]));
            cAcc[2] = fma(cTmp[2], sc0.z, fma(xsa, bi0.z, cAcc[2]));
            cAcc[3] = fma(cTmp[3], sc0.w, fma(xsa, bi0.w, cAcc[3]));
            cAcc[4] = fma(cTmp[4], sc0.x, fma(xsb, bi0.x, cAcc[4]));
            cAcc[5] = fma(cTmp[5], sc0.y, fma(xsb, bi0.y, cAcc[5]));
            cAcc[6] = fma(cTmp[6], sc0.z, fma(xsb, bi0.z, cAcc[6]));
            cAcc[7] = fma(cTmp[7], sc0.w, fma(xsb, bi0.w, cAcc[7]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Wait for all 4 SGs to finish reading Ws_raw, then reuse Ws_raw as float s_Red[4][256] (4 KiB)!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s_Red = ((threadgroup float*)Ws_raw) + sg_id * 256u;
    *(threadgroup float4*)(s_Red + c_fm * 16u + c_fn)        = float4(cAcc[0], cAcc[1], cAcc[2], cAcc[3]);
    *(threadgroup float4*)(s_Red + (c_fm + 8u) * 16u + c_fn) = float4(cAcc[4], cAcc[5], cAcc[6], cAcc[7]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads reduce 256 outputs (2 outputs per thread!)
    threadgroup float* red_base = (threadgroup float*)Ws_raw;
    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint mr = idx >> 4;
        const uint nc = idx & 15u;
        if (mr < M && (n0 + nc) < N) {
            const float tot = (red_base[0u * 256u + idx] + red_base[1u * 256u + idx])
                            + (red_base[2u * 256u + idx] + red_base[3u * 256u + idx]);
            y[size_t(mr) * size_t(N) + n0 + nc] = bfloat(tot);
        }
    }
}

// ============================================================================
// 5. 4-Stream GatedResidual Hyper-Connections (`q4_hc_*`)
// ============================================================================

// Given `down_raw [rows, 260]` (or `[rows, 256]` for final mixer):
//   w_low[m, r]   = silu(down_raw[m, r] / 4.0)
//   inject[m, s]  = 2.0 * sigmoid(down_raw[m, 256 + s] / 4.0)   (if use_combine == 1)
kernel void q4_hc_down_act(
    const device bfloat* down_raw [[buffer(0)]],
    device bfloat* w_low_out [[buffer(1)]],
    device float* inject_out [[buffer(2)]],
    constant Q4HcDownActParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Grid: (rows, 1, 1), TG: (256, 1, 1)
    if (row >= p.rows) return;
    const uint in_stride = p.lowrank + (p.use_combine != 0u ? p.hc_count : 0u);
    const device bfloat* src = down_raw + size_t(row) * size_t(in_stride);
    device bfloat* dst = w_low_out + size_t(row) * size_t(p.lowrank);
    const float inv_hc = 1.0f / float(p.hc_count);

    for (uint r = tid; r < p.lowrank; r += 256u) {
        dst[r] = bfloat(q4_silu(float(src[r]) * inv_hc));
    }
    if (p.use_combine != 0u && tid < p.hc_count) {
        inject_out[size_t(row) * size_t(p.hc_count) + tid] = 2.0f * q4_sigmoid(float(src[p.lowrank + tid]) * inv_hc);
    }
}

// mixed[m, d] = mean_{s=0..hc-1}( sigmoid(up_raw[m, s*H + d]) * normed[m, s*H + d] )
// Vectorized uint4 (8 bf16/thread -> 256 threads cover H=2048 in 1 coalesced load per stream!)
kernel void q4_hc_combine(
    const device bfloat* normed [[buffer(0)]],
    const device bfloat* up_raw [[buffer(1)]],
    device bfloat* mixed_out [[buffer(2)]],
    constant Q4HcCombineParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Grid: (rows, 1, 1), TG: (256, 1, 1)
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    const uint hc = p.hc_count;
    const float inv_hc = 1.0f / float(hc);
    const device bfloat* nr = normed + size_t(row) * size_t(H * hc);
    const device bfloat* ur = up_raw + size_t(row) * size_t(H * hc);
    device bfloat* dst = mixed_out + size_t(row) * size_t(H);

    if ((H & 7u) == 0u) {
        const uint n8 = H >> 3;
        device uint4* dst4 = (device uint4*)dst;
        for (uint i = tid; i < n8; i += 256u) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            for (uint s = 0u; s < hc; ++s) {
                const uint4 nu = ((const device uint4*)(nr + s * H))[i];
                const uint4 uu = ((const device uint4*)(ur + s * H))[i];
                const float4 n0 = float4(as_type<bfloat4>(nu.xy));
                const float4 n1 = float4(as_type<bfloat4>(nu.zw));
                const float4 u0 = float4(as_type<bfloat4>(uu.xy));
                const float4 u1 = float4(as_type<bfloat4>(uu.zw));
                a0 = fma(1.0f / (1.0f + metal::exp(-u0)), n0, a0);
                a1 = fma(1.0f / (1.0f + metal::exp(-u1)), n1, a1);
            }
            a0 *= inv_hc;
            a1 *= inv_hc;
            dst4[i] = uint4(as_type<uint2>(bfloat4(a0)), as_type<uint2>(bfloat4(a1)));
        }
    } else {
        for (uint d = tid; d < H; d += 256u) {
            float acc = 0.0f;
            for (uint s = 0; s < hc; ++s) {
                const uint idx = s * H + d;
                acc = fma(q4_sigmoid(float(ur[idx])), float(nr[idx]), acc);
            }
            dst[d] = bfloat(acc * inv_hc);
        }
    }
}

// hyper[m, s*H + d] += x[m, d] * inject[m, s]
// Vectorized uint4 (8 bf16/thread!) Grid: (rows, chunks, 1), TG: (256, 1, 1)
kernel void q4_hc_inject(
    device bfloat* hyper [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    const device float* inject [[buffer(2)]],
    constant Q4HcInjectParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 grid_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    const uint hc = p.hc_count;
    device bfloat* hr = hyper + size_t(row) * size_t(H * hc);
    const device bfloat* xr = x + size_t(row) * size_t(H);
    const device float* inj = inject + size_t(row) * size_t(hc);

    const float sc0 = inj[0];
    const float sc1 = (hc > 1u) ? inj[1] : 0.0f;
    const float sc2 = (hc > 2u) ? inj[2] : 0.0f;
    const float sc3 = (hc > 3u) ? inj[3] : 0.0f;

    if ((H & 7u) == 0u && hc == 4u) {
        const uint n8 = H >> 3;
        const uint i_start = tg_pos.y * 256u + tid;
        const uint i_step = grid_tgs.y * 256u;
        const device uint4* x4 = (const device uint4*)xr;
        for (uint i = i_start; i < n8; i += i_step) {
            const uint4 xu = x4[i];
            const float4 x0 = float4(as_type<bfloat4>(xu.xy));
            const float4 x1 = float4(as_type<bfloat4>(xu.zw));
            device uint4* h0 = (device uint4*)(hr + 0u * H);
            device uint4* h1 = (device uint4*)(hr + 1u * H);
            device uint4* h2 = (device uint4*)(hr + 2u * H);
            device uint4* h3 = (device uint4*)(hr + 3u * H);
            {
                const uint4 u = h0[i];
                h0[i] = uint4(as_type<uint2>(bfloat4(fma(x0, sc0, float4(as_type<bfloat4>(u.xy))))),
                              as_type<uint2>(bfloat4(fma(x1, sc0, float4(as_type<bfloat4>(u.zw))))));
            }
            {
                const uint4 u = h1[i];
                h1[i] = uint4(as_type<uint2>(bfloat4(fma(x0, sc1, float4(as_type<bfloat4>(u.xy))))),
                              as_type<uint2>(bfloat4(fma(x1, sc1, float4(as_type<bfloat4>(u.zw))))));
            }
            {
                const uint4 u = h2[i];
                h2[i] = uint4(as_type<uint2>(bfloat4(fma(x0, sc2, float4(as_type<bfloat4>(u.xy))))),
                              as_type<uint2>(bfloat4(fma(x1, sc2, float4(as_type<bfloat4>(u.zw))))));
            }
            {
                const uint4 u = h3[i];
                h3[i] = uint4(as_type<uint2>(bfloat4(fma(x0, sc3, float4(as_type<bfloat4>(u.xy))))),
                              as_type<uint2>(bfloat4(fma(x1, sc3, float4(as_type<bfloat4>(u.zw))))));
            }
        }
    } else {
        float scales[4] = { sc0, sc1, sc2, sc3 };
        const uint d_start = tg_pos.y * 256u + tid;
        const uint d_step = grid_tgs.y * 256u;
        for (uint d = d_start; d < H; d += d_step) {
            const float xv = float(xr[d]);
            for (uint s = 0; s < hc; ++s) {
                const uint idx = s * H + d;
                hr[idx] = bfloat(fma(xv, scales[s], float(hr[idx])));
            }
        }
    }
}

// Fused HC Inject + Next HC GroupRMSNorm (`79` fewer dispatches + `79` fewer `hyper_buf` round-trips per step!):
//   hyper[row, s, d]  += sub_out[row, d] * inject[row, s]
//   normed[row, s, d]  = rms_norm(hyper[row, s, :], next_hc_norm[s, :])
// Grid: (hc_count = 4, rows = M, 1), TG: (256, 1, 1) (256 threads x uint4 = 2048 dims in 1 coalesced pass!)
kernel void q4_hc_inject_rms(
    device bfloat* hyper [[buffer(0)]],             // [M, 8192]
    const device bfloat* sub_out [[buffer(1)]],     // [M, 2048]
    const device float* inject [[buffer(2)]],       // [M, 4]
    const device bfloat* next_norm_w [[buffer(3)]], // [8192] (already 1+w folded)
    device bfloat* normed_out [[buffer(4)]],        // [M, 8192]
    constant Q4RmsNormParams& p [[buffer(5)]],      // rows=M, dim=8192, group_size=2048, eps=1e-6
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = tg_pos.x;
    const uint row = tg_pos.y;
    const uint H = p.group_size; // 2048
    if (row >= p.rows || s * H >= p.dim) return;

    const float sc = inject[size_t(row) * 4u + s];
    const uint col_base = s * H;
    device bfloat* hr = hyper + size_t(row) * size_t(p.dim) + col_base;
    const device bfloat* xr = sub_out + size_t(row) * size_t(H);
    const device bfloat* wr = next_norm_w + col_base;
    device bfloat* nr = normed_out + size_t(row) * size_t(p.dim) + col_base;

    // For H = 2048, n8 = 256 -> each of the 256 threads holds its OWN 8 updated values in registers!
    const uint n8 = H >> 3;
    float4 a = float4(0.0f);
    float4 b = float4(0.0f);
    if (tid < n8) {
        const uint4 hu = ((const device uint4*)hr)[tid];
        const uint4 xu = ((const device uint4*)xr)[tid];
        const bfloat4 hb0 = bfloat4(fma(float4(as_type<bfloat4>(xu.xy)), sc, float4(as_type<bfloat4>(hu.xy))));
        const bfloat4 hb1 = bfloat4(fma(float4(as_type<bfloat4>(xu.zw)), sc, float4(as_type<bfloat4>(hu.zw))));
        ((device uint4*)hr)[tid] = uint4(as_type<uint2>(hb0), as_type<uint2>(hb1));
        a = float4(hb0);
        b = float4(hb1);
    }
    float sum_sq = simd_sum(dot(a, a) + dot(b, b));

    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane < 8u) ? sg_sums[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sg_sums[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    if (tid < n8) {
        const uint4 wu = ((const device uint4*)wr)[tid];
        const float4 y0 = a * inv_rms * float4(as_type<bfloat4>(wu.xy));
        const float4 y1 = b * inv_rms * float4(as_type<bfloat4>(wu.zw));
        ((device uint4*)nr)[tid] = uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));
    }
}

// Fused HC Down QMM + silu(x/4) + 2*sigmoid(x/4) inject for decode (`M <= 16`, `K = 8192`, `N = 260` or `256`).
// `TG = 32` (1 simdgroup = 1 output row -> 260 TGs = 4.06 waves on 64 cores, eliminates 65-TG wave-2 cliff!)
// 4-SG K-Split Fused HC Down (`Grid = (N, (M + 7) / 8, 1)`, `TG = (128, 1, 1)`):
// 1,040 SGs (4x more ALU/BW parallelism!), 1 weight read for ALL M <= 8, 128 B SRAM, zero spill!
kernel void q4_hc_down_decode(
    const device bfloat* x [[buffer(0)]],        // normed [M, 8192]
    const device void* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* w_low_out [[buffer(4)]],      // [M, 256]
    device float* inject_out [[buffer(5)]],      // [M, 4] (optional if N == 256)
    constant Q4QmmParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = tg_pos.x;
    if (n >= p.N) return;
    const uint M = p.M;
    const uint m0 = tg_pos.y * 8u;
    if (m0 >= M) return;
    const uint rem = min(8u, M - m0);
    const uint K = p.K; // 8192
    const uint lowrank = 256u;
    const uint tid = sg_id * 32u + lane;

    threadgroup float s_red[4][8]; // 128 B

    if (rem == 1u && (p.flags & 1u) == 0u) {
        const device bfloat* xr = x + size_t(m0) * size_t(K);
        float acc = 0.0f;
        if (p.mode == 0u) {
            const device bfloat* wr = (const device bfloat*)w + size_t(n) * size_t(K);
            for (uint k0 = tid * 16u; k0 < K; k0 += 2048u) {
                const device uint4* xp = (const device uint4*)(xr + k0);
                const device uint4* wp = (const device uint4*)(wr + k0);
                const uint4 x0 = xp[0], x1 = xp[1], w0 = wp[0], w1 = wp[1];
                acc += dot(float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(w0.xy)))
                     + dot(float4(as_type<bfloat4>(x0.zw)), float4(as_type<bfloat4>(w0.zw)))
                     + dot(float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(w1.xy)))
                     + dot(float4(as_type<bfloat4>(x1.zw)), float4(as_type<bfloat4>(w1.zw)));
            }
        } else {
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_stride = K >> gs_shift;
            const device uint32_t* wr = (const device uint32_t*)w + size_t(n) * size_t(K >> 2);
            const device bfloat* scr = scales + size_t(n) * size_t(sb_stride);
            const device bfloat* bir = biases + size_t(n) * size_t(sb_stride);
            for (uint k0 = tid * 16u; k0 < K; k0 += 2048u) {
                const uint g = k0 >> gs_shift;
                const float sc = float(scr[g]);
                const float bi = float(bir[g]);
                const uint4 qw = *(const device uint4*)(wr + (k0 >> 2));
                const device uint4* xp = (const device uint4*)(xr + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                float qdot = dot(xf0, float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)));
                qdot += dot(xf1, float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)));
                qdot += dot(xf2, float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)));
                qdot += dot(xf3, float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)));
                acc = fma(qdot, sc, fma(xsum, bi, acc));
            }
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) s_red[sg_id][0] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float tot = (s_red[0][0] + s_red[1][0]) + (s_red[2][0] + s_red[3][0]);
            const float v = float(bfloat(tot)) * 0.25f;
            if (n < lowrank) {
                w_low_out[size_t(m0) * size_t(lowrank) + n] = bfloat(q4_silu(v));
            } else {
                inject_out[size_t(m0) * 4u + (n - lowrank)] = 2.0f * q4_sigmoid(v);
            }
        }
        return;
    }

    auto dot16 = [&](uint m, uint k0, float4 wf0, float4 wf1, float4 wf2, float4 wf3) -> float {
        const device uint4* xp = (const device uint4*)(x + size_t(m) * size_t(K) + k0);
        const uint4 u0 = xp[0], u1 = xp[1];
        return dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
             + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
    };

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
    const uint sb_stride = K >> gs_shift;
    for (uint k0 = tid * 16u; k0 < K; k0 += 2048u) {
        float4 wf0, wf1, wf2, wf3;
        if (p.mode == 0u) {
            const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(n) * size_t(K) + k0);
            const uint4 w0 = wp[0], w1 = wp[1];
            wf0 = float4(as_type<bfloat4>(w0.xy)); wf1 = float4(as_type<bfloat4>(w0.zw));
            wf2 = float4(as_type<bfloat4>(w1.xy)); wf3 = float4(as_type<bfloat4>(w1.zw));
        } else {
            const uint g = k0 >> gs_shift;
            const float sc = float(scales[size_t(n) * size_t(sb_stride) + g]);
            const float bi = float(biases[size_t(n) * size_t(sb_stride) + g]);
            const uint4 qw = *(const device uint4*)((const device uint32_t*)w + size_t(n) * size_t(K >> 2) + (k0 >> 2));
            wf0 = fma(float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)), sc, bi);
            wf1 = fma(float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)), sc, bi);
            wf2 = fma(float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)), sc, bi);
            wf3 = fma(float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)), sc, bi);
        }
        a0 += dot16(m0 + 0u, k0, wf0, wf1, wf2, wf3);
        if (rem > 1u) a1 += dot16(m0 + 1u, k0, wf0, wf1, wf2, wf3);
        if (rem > 2u) a2 += dot16(m0 + 2u, k0, wf0, wf1, wf2, wf3);
        if (rem > 3u) a3 += dot16(m0 + 3u, k0, wf0, wf1, wf2, wf3);
        if (rem > 4u) a4 += dot16(m0 + 4u, k0, wf0, wf1, wf2, wf3);
        if (rem > 5u) a5 += dot16(m0 + 5u, k0, wf0, wf1, wf2, wf3);
        if (rem > 6u) a6 += dot16(m0 + 6u, k0, wf0, wf1, wf2, wf3);
        if (rem > 7u) a7 += dot16(m0 + 7u, k0, wf0, wf1, wf2, wf3);
    }
    const float r0 = simd_sum(a0);
    const float r1 = (rem > 1u) ? simd_sum(a1) : 0.0f;
    const float r2 = (rem > 2u) ? simd_sum(a2) : 0.0f;
    const float r3 = (rem > 3u) ? simd_sum(a3) : 0.0f;
    const float r4 = (rem > 4u) ? simd_sum(a4) : 0.0f;
    const float r5 = (rem > 5u) ? simd_sum(a5) : 0.0f;
    const float r6 = (rem > 6u) ? simd_sum(a6) : 0.0f;
    const float r7 = (rem > 7u) ? simd_sum(a7) : 0.0f;
    if (lane == 0u) {
        s_red[sg_id][0] = r0; s_red[sg_id][1] = r1; s_red[sg_id][2] = r2; s_red[sg_id][3] = r3;
        s_red[sg_id][4] = r4; s_red[sg_id][5] = r5; s_red[sg_id][6] = r6; s_red[sg_id][7] = r7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < rem) {
        const float tot = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        const float v = float(bfloat(tot)) * 0.25f;
        const uint m = m0 + tid;
        if (n < lowrank) w_low_out[size_t(m) * size_t(lowrank) + n] = bfloat(q4_silu(v));
        else inject_out[size_t(m) * 4u + (n - lowrank)] = 2.0f * q4_sigmoid(v);
    }
}

// Fused HC Up QMM (`K = 256`, `N = 8192`) + sigmoid + 4-stream mean*normed for decode (`M <= 16`)!
// ZERO-SPILL scalar 4-row chunks (replaces `float4 xf0[8]` array spill!) -> ZERO `hc_up_buf` traffic!
// Grid: (H / 4 = 512, 1, 1), TG: (128, 1, 1) (4 simdgroups = 4 dims `d` per TG)
kernel void q4_hc_up_combine_decode(
    const device bfloat* w_low [[buffer(0)]],    // [M, 256]
    const device bfloat* normed [[buffer(1)]],   // [M, 8192]
    const device void* w [[buffer(2)]],          // [8192, 256] Q8 gs=64/128 or BF16
    const device bfloat* scales [[buffer(3)]],
    const device bfloat* biases [[buffer(4)]],
    device bfloat* mixed_out [[buffer(5)]],      // [M, 2048]
    constant Q4QmmParams& p [[buffer(6)]],       // N = 8192, K = 256
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint H = p.N >> 2; // 2048
    const uint d = tg_id * 4u + sg_id;
    if (d >= H) return;
    const uint M = p.M;
    const uint K = p.K; // 256 -> lane * 8 covers 0..255 in 1 step!
    const uint k0 = lane * 8u;

    if (M == 1u && (p.flags & 1u) == 0u) {
        const uint4 xraw = *(const device uint4*)(w_low + k0);
        const float4 xf0 = float4(as_type<bfloat4>(xraw.xy));
        const float4 xf1 = float4(as_type<bfloat4>(xraw.zw));
        const float4 xs = xf0 + xf1;
        const float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        float comb = 0.0f;
        if (p.mode == 0u) {
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint row_w = s * H + d;
                const uint4 wraw = *(const device uint4*)((const device bfloat*)w + size_t(row_w) * size_t(K) + k0);
                const float dp = dot(xf0, float4(as_type<bfloat4>(wraw.xy))) + dot(xf1, float4(as_type<bfloat4>(wraw.zw)));
                const float up_v = simd_sum(dp);
                if (lane == 0u) comb = fma(q4_sigmoid(float(bfloat(up_v))), float(normed[row_w]), comb);
            }
        } else {
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_stride = K >> gs_shift;
            const uint g = k0 >> gs_shift;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint row_w = s * H + d;
                const float sc = float(scales[size_t(row_w) * size_t(sb_stride) + g]);
                const float bi = float(biases[size_t(row_w) * size_t(sb_stride) + g]);
                const uint2 qw = *(const device uint2*)((const device uint32_t*)w + size_t(row_w) * size_t(K >> 2) + (k0 >> 2));
                float qdot = dot(xf0, float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)));
                qdot += dot(xf1, float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)));
                const float up_v = simd_sum(fma(qdot, sc, xsum * bi));
                if (lane == 0u) comb = fma(q4_sigmoid(float(bfloat(up_v))), float(normed[row_w]), comb);
            }
        }
        if (lane == 0u) mixed_out[d] = bfloat(comb * 0.25f);
        return;
    }

    // Zero-spill `M = 2..16`: load the 4 stream weights ONCE into registers, reuse across ALL M rows in 4-row chunks!
    const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
    const uint sb_stride = K >> gs_shift;
    const uint g = k0 >> gs_shift;

    auto load_sw = [&](uint s, thread float4& wf0, thread float4& wf1) {
        const uint row_w = s * H + d;
        if (p.mode == 0u) {
            const uint4 wraw = *(const device uint4*)((const device bfloat*)w + size_t(row_w) * size_t(K) + k0);
            wf0 = float4(as_type<bfloat4>(wraw.xy));
            wf1 = float4(as_type<bfloat4>(wraw.zw));
        } else {
            const float sc = float(scales[size_t(row_w) * size_t(sb_stride) + g]);
            const float bi = float(biases[size_t(row_w) * size_t(sb_stride) + g]);
            const uint2 qw = *(const device uint2*)((const device uint32_t*)w + size_t(row_w) * size_t(K >> 2) + (k0 >> 2));
            wf0 = fma(float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)), sc, bi);
            wf1 = fma(float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)), sc, bi);
        }
    };
    float4 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
    load_sw(0u, w0a, w0b);
    load_sw(1u, w1a, w1b);
    load_sw(2u, w2a, w2b);
    load_sw(3u, w3a, w3b);

    for (uint m = 0u; m < M; ++m) {
        const uint4 xraw = *(const device uint4*)(w_low + size_t(m) * size_t(K) + k0);
        const float4 xf0 = float4(as_type<bfloat4>(xraw.xy));
        const float4 xf1 = float4(as_type<bfloat4>(xraw.zw));
        const float up0 = simd_sum(dot(xf0, w0a) + dot(xf1, w0b));
        const float up1 = simd_sum(dot(xf0, w1a) + dot(xf1, w1b));
        const float up2 = simd_sum(dot(xf0, w2a) + dot(xf1, w2b));
        const float up3 = simd_sum(dot(xf0, w3a) + dot(xf1, w3b));
        if (lane == 0u) {
            const device bfloat* nm = normed + size_t(m) * size_t(p.N);
            float comb = q4_sigmoid(float(bfloat(up0))) * float(nm[0u * H + d]);
            comb = fma(q4_sigmoid(float(bfloat(up1))), float(nm[1u * H + d]), comb);
            comb = fma(q4_sigmoid(float(bfloat(up2))), float(nm[2u * H + d]), comb);
            comb = fma(q4_sigmoid(float(bfloat(up3))), float(nm[3u * H + d]), comb);
            mixed_out[size_t(m) * size_t(H) + d] = bfloat(comb * 0.25f);
        }
    }
}

// ============================================================================
// 6. PLELayer GPU Ops (`q4_ple_gate` + `q4_ple_dilated_conv_add`)
// ============================================================================

// key_normed [rows, 4, 2048], query_normed [rows, 4, 2048], value [rows, 2048]
// -> gated [rows, 4, 2048]
kernel void q4_ple_gate(
    const device bfloat* key_normed [[buffer(0)]],
    const device bfloat* query_normed [[buffer(1)]],
    const device bfloat* value [[buffer(2)]],
    device bfloat* gated_out [[buffer(3)]],
    constant Q4PleGateParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Grid: (hc_count, rows, 1), TG: (256, 1, 1)
    const uint s = tg_pos.x;
    const uint row = tg_pos.y;
    if (s >= p.hc_count || row >= p.rows) return;
    const uint H = p.hidden_size;
    const size_t stream_off = (size_t(row) * size_t(p.hc_count) + s) * size_t(H);

    const device bfloat* kr = key_normed + stream_off;
    const device bfloat* qr = query_normed + stream_off;
    const device bfloat* vr = value + size_t(row) * size_t(H);
    device bfloat* dst = gated_out + stream_off;

    float dp = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        dp = fma(float(kr[d]), float(qr[d]), dp);
    }
    dp = simd_sum(dp);

    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float total = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) {
            const float g = total * p.inv_sqrt_d;
            const float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            const float signed_sqrt = metal::sqrt(max(metal::abs(g), 1e-6f)) * sgn;
            sg_sums[0] = q4_sigmoid(signed_sqrt);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate_val = sg_sums[0];

    for (uint d = tid; d < H; d += 256u) {
        dst[d] = bfloat(gate_val * float(vr[d]));
    }
}

// Causal dilated depthwise conv1d (k=4, dilation=3, state_len=9) + SiLU + add to `hyper`!
// `conv_w` layout: [channels, 4] BF16 (w[0] oldest = t-9, w[1] = t-6, w[2] = t-3, w[3] newest = t)
// `conv_state` layout: [max_slots, 9, channels] BF16 (oldest at 0, newest at 8)
kernel void q4_ple_dilated_conv_add(
    device bfloat* hyper [[buffer(0)]],
    const device bfloat* gated [[buffer(1)]],
    const device bfloat* norm_gated [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    device bfloat* conv_state [[buffer(4)]],
    const device uint32_t* slot_ids [[buffer(5)]],
    constant Q4PleConvParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Batched decode (is_batched_slots==1): Grid = (ceil(C/256), n_tokens, 1), TG = (256, 1, 1)
    // Contiguous prefill (is_batched_slots==0): Grid = (ceil(C/256), 1, 1), TG = (256, 1, 1)
    const uint ch = gid.x;
    if (ch >= p.channels) return;
    const uint C = p.channels;
    const uint SL = p.state_len; // 9
    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    if (p.is_batched_slots != 0u) {
        const uint row = gid.y;
        if (row >= p.n_tokens) return;
        const uint slot = slot_ids[row];
        device bfloat* st = conv_state + size_t(slot) * size_t(SL * C);

        // Read rolling history s[0..8] + current x
        float s0 = float(st[0u * C + ch]);
        float s3 = float(st[3u * C + ch]);
        float s6 = float(st[6u * C + ch]);
        const float x_cur = float(norm_gated[size_t(row) * size_t(C) + ch]);

        const float y_conv = q4_silu(w0 * s0 + w1 * s3 + w2 * s6 + w3 * x_cur);
        const size_t idx = size_t(row) * size_t(C) + ch;
        hyper[idx] = bfloat(float(hyper[idx]) + float(gated[idx]) + y_conv);

        // Shift rolling state left by 1
        for (uint i = 0; i + 1u < SL; ++i) {
            st[i * C + ch] = st[(i + 1u) * C + ch];
        }
        st[(SL - 1u) * C + ch] = bfloat(x_cur);
    } else {
        // Sequential prefill for `p.single_slot_id` over `t = 0..n_tokens-1`
        const uint slot = p.single_slot_id;
        device bfloat* st = conv_state + size_t(slot) * size_t(SL * C);
        float hist[9];
        #pragma unroll
        for (uint i = 0; i < 9u; ++i) hist[i] = float(st[i * C + ch]);

        for (uint t = 0; t < p.n_tokens; ++t) {
            const size_t idx = size_t(t) * size_t(C) + ch;
            const float x_cur = float(norm_gated[idx]);
            const float y_conv = q4_silu(w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * x_cur);
            hyper[idx] = bfloat(float(hyper[idx]) + float(gated[idx]) + y_conv);
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) hist[i] = hist[i + 1u];
            hist[8] = x_cur;
        }
        #pragma unroll
        for (uint i = 0; i < 9u; ++i) st[i * C + ch] = bfloat(hist[i]);
    }
}

// ============================================================================
// 7. Gated DeltaNet (`30` linear_attention layers, STRICT FP32 recurrent state)
// ============================================================================

// Depthwise conv1d (k=4, state_len=3) + SiLU on `mixed_qkv [M, 8192]`
// `conv_w`: [8192, 4] BF16, `conv_state`: [max_slots, 3, 8192] BF16
kernel void q4_gdn_conv_silu(
    const device bfloat* mixed_qkv [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* conv_out [[buffer(3)]],
    const device uint32_t* slot_ids [[buffer(4)]],
    constant Q4GdnConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint ch = gid.x;
    if (ch >= p.channels) return;
    const uint C = p.channels;
    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    if (p.is_batched_slots != 0u) {
        const uint row = gid.y;
        if (row >= p.n_tokens) return;
        const uint slot = slot_ids[row];
        device bfloat* st = conv_state + size_t(slot) * size_t(3u * C);
        const float s0 = float(st[0u * C + ch]);
        const float s1 = float(st[1u * C + ch]);
        const float s2 = float(st[2u * C + ch]);
        const float x_cur = float(mixed_qkv[size_t(row) * size_t(C) + ch]);
        conv_out[size_t(row) * size_t(C) + ch] = bfloat(q4_silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_cur));
        st[0u * C + ch] = bfloat(s1);
        st[1u * C + ch] = bfloat(s2);
        st[2u * C + ch] = bfloat(x_cur);
    } else if (p.n_tokens > 16u) {
        // Parallel tiled prefill (`Grid = (C/64, (M+15)/16, 1)`): 16 tokens per thread, READ-ONLY on conv_state!
        // Follow with `q4_gdn_conv_state_save` to update `conv_state` with ZERO data race!
        const uint slot = p.single_slot_id;
        const device bfloat* st = conv_state + size_t(slot) * size_t(3u * C);
        const uint t0 = gid.y * 16u;
        if (t0 >= p.n_tokens) return;
        const uint t_end = min(p.n_tokens, t0 + 16u);
        float s0 = (t0 >= 3u) ? float(mixed_qkv[size_t(t0 - 3u) * size_t(C) + ch]) : float(st[(t0 + 0u) * C + ch]);
        float s1 = (t0 >= 2u) ? float(mixed_qkv[size_t(t0 - 2u) * size_t(C) + ch]) : float(st[(t0 + 1u) * C + ch]);
        float s2 = (t0 >= 1u) ? float(mixed_qkv[size_t(t0 - 1u) * size_t(C) + ch]) : float(st[(t0 + 2u) * C + ch]);
        for (uint t = t0; t < t_end; ++t) {
            const size_t idx = size_t(t) * size_t(C) + ch;
            const float x_cur = float(mixed_qkv[idx]);
            conv_out[idx] = bfloat(q4_silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_cur));
            s0 = s1; s1 = s2; s2 = x_cur;
        }
    } else {
        const uint slot = p.single_slot_id;
        device bfloat* st = conv_state + size_t(slot) * size_t(3u * C);
        float s0 = float(st[0u * C + ch]);
        float s1 = float(st[1u * C + ch]);
        float s2 = float(st[2u * C + ch]);
        for (uint t = 0; t < p.n_tokens; ++t) {
            const size_t idx = size_t(t) * size_t(C) + ch;
            const float x_cur = float(mixed_qkv[idx]);
            conv_out[idx] = bfloat(q4_silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_cur));
            s0 = s1; s1 = s2; s2 = x_cur;
        }
        st[0u * C + ch] = bfloat(s0);
        st[1u * C + ch] = bfloat(s1);
        st[2u * C + ch] = bfloat(s2);
    }
}

// Race-free tail state save for parallel tiled `q4_gdn_conv_silu` (`n_tokens > 16`):
// Copies `mixed_qkv[n_tokens - 3 .. n_tokens - 1, ch]` -> `conv_state[slot, 0..2, ch]`.
// Grid: (C / 256, 1, 1), TG: (256, 1, 1)
kernel void q4_gdn_conv_state_save(
    const device bfloat* mixed_qkv [[buffer(0)]],
    device bfloat* conv_state [[buffer(1)]],
    constant Q4GdnConvParams& p [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;
    const uint C = p.channels;
    device bfloat* st = conv_state + size_t(p.single_slot_id) * size_t(3u * C);
    st[0u * C + ch] = mixed_qkv[size_t(p.n_tokens - 3u) * size_t(C) + ch];
    st[1u * C + ch] = mixed_qkv[size_t(p.n_tokens - 2u) * size_t(C) + ch];
    st[2u * C + ch] = mixed_qkv[size_t(p.n_tokens - 1u) * size_t(C) + ch];
}

// Strict FP32 Gated DeltaNet recurrent step (batched decode OR sequential prefill):
// Grid:
//   is_batched_slots == 1: (n_v=32, n_tokens=C, 1), TG: (128, 1, 1)
//   is_batched_slots == 0: (n_v=32, 1, 1),          TG: (128, 1, 1)
kernel void q4_gdn_step(
    const device bfloat* conv_out [[buffer(0)]], // [M, 8192]: q[2048], k[2048], v[4096]
    const device bfloat* a_in [[buffer(1)]],     // [M, 32]
    const device bfloat* b_in [[buffer(2)]],     // [M, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    device float* ssm_state [[buffer(5)]],       // [max_slots, 32, 128, 128] FP32
    device bfloat* y_out [[buffer(6)]],          // [M, 32, 128]
    const device uint32_t* slot_ids [[buffer(7)]],
    constant Q4GdnStepParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    if (hv >= p.n_v) return;
    const uint hk = hv / (p.n_v / p.n_k); // 32 / 16 = 2 -> hk = hv >> 1

    const uint batch_idx = (p.is_batched_slots != 0u) ? tg_pos.y : 0u;
    if (p.is_batched_slots != 0u && batch_idx >= p.n_tokens) return;
    const uint slot = (p.is_batched_slots != 0u) ? slot_ids[batch_idx] : p.single_slot_id;
    const uint t_start = (p.is_batched_slots != 0u) ? batch_idx : 0u;
    const uint t_end = (p.is_batched_slots != 0u) ? (batch_idx + 1u) : p.n_tokens;

    const uint key_dim = p.n_k * p.dk;     // 2048
    const uint val_dim = p.n_v * p.dv;     // 4096
    const uint conv_dim = 2u * key_dim + val_dim; // 8192
    const float a_exp = metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    device float4* st4 = (device float4*)(ssm_state + (size_t(slot) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk));

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_v[128];
    threadgroup float s_gb[2];

    for (uint t = t_start; t < t_end; ++t) {
        const device bfloat* row_ptr = conv_out + size_t(t) * size_t(conv_dim);
        const device bfloat* q_src = row_ptr + hk * p.dk;
        const device bfloat* k_src = row_ptr + key_dim + hk * p.dk;
        const device bfloat* v_src = row_ptr + 2u * key_dim + hv * p.dv;

        // Simdgroup 0 normalizes Q; Simdgroup 1 normalizes K; Simdgroup 2 loads V + g/beta
        if (sg_id == 0u) {
            float4 q4 = float4(
                float(q_src[lane * 4u + 0u]), float(q_src[lane * 4u + 1u]),
                float(q_src[lane * 4u + 2u]), float(q_src[lane * 4u + 3u]));
            float sq = simd_sum(dot(q4, q4));
            float scale = rsqrt(sq + 1e-6f) * p.q_inv_scale;
            q4 *= scale;
            s_q[lane * 4u + 0u] = q4.x; s_q[lane * 4u + 1u] = q4.y;
            s_q[lane * 4u + 2u] = q4.z; s_q[lane * 4u + 3u] = q4.w;
        } else if (sg_id == 1u) {
            float4 k4 = float4(
                float(k_src[lane * 4u + 0u]), float(k_src[lane * 4u + 1u]),
                float(k_src[lane * 4u + 2u]), float(k_src[lane * 4u + 3u]));
            float sq = simd_sum(dot(k4, k4));
            float scale = rsqrt(sq + 1e-6f);
            k4 *= scale;
            s_k[lane * 4u + 0u] = k4.x; s_k[lane * 4u + 1u] = k4.y;
            s_k[lane * 4u + 2u] = k4.z; s_k[lane * 4u + 3u] = k4.w;
        } else if (sg_id == 2u) {
            s_v[lane * 4u + 0u] = float(v_src[lane * 4u + 0u]);
            s_v[lane * 4u + 1u] = float(v_src[lane * 4u + 1u]);
            s_v[lane * 4u + 2u] = float(v_src[lane * 4u + 2u]);
            s_v[lane * 4u + 3u] = float(v_src[lane * 4u + 3u]);
            if (lane == 0u) {
                const float av = float(a_in[size_t(t) * size_t(p.n_v) + hv]);
                const float bv = float(b_in[size_t(t) * size_t(p.n_v) + hv]);
                s_gb[0] = metal::exp(-a_exp * q4_softplus(av + dt_b)); // g
                s_gb[1] = q4_sigmoid(bv);                              // beta
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g = s_gb[0];
        const float beta = s_gb[1];
        const float4 q4 = *(const threadgroup float4*)(s_q + lane * 4u);
        const float4 k4 = *(const threadgroup float4*)(s_k + lane * 4u);
        device bfloat* y_dst = y_out + (size_t(t) * size_t(p.n_v) + hv) * size_t(p.dv);

        // 4 simdgroups split 128 dv rows (32 rows per simdgroup)
        for (uint dv_idx = sg_id; dv_idx < p.dv; dv_idx += 4u) {
            device float4* row_st4 = st4 + dv_idx * 32u;
            float4 s4 = row_st4[lane] * g;
            const float kv_mem = simd_sum(dot(s4, k4));
            const float delta = (s_v[dv_idx] - kv_mem) * beta;
            s4 = fma(k4, float4(delta), s4);
            row_st4[lane] = s4;
            const float yv = simd_sum(dot(s4, q4));
            if (lane == 0u) {
                y_dst[dv_idx] = bfloat(yv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Per-head RMSNormGated(out, z, activation=sigmoid); `norm_w` [128] is NOT 1+w!
// Grid: (n_v=32, rows, 1), TG: (32, 1, 1)
kernel void q4_gdn_rmsnorm_gated(
    const device bfloat* x_in [[buffer(0)]],   // [rows, 32, 128]
    const device bfloat* z_gate [[buffer(1)]], // [rows, 32, 128]
    const device bfloat* norm_w [[buffer(2)]], // [128]
    device bfloat* y_out [[buffer(3)]],        // [rows, 32, 128]
    constant Q4GdnNormGateParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint row = tg_pos.y;
    if (hv >= p.n_v || row >= p.rows) return;
    const size_t off = (size_t(row) * size_t(p.n_v) + hv) * size_t(p.dv);
    const device bfloat* xr = x_in + off;
    const device bfloat* zr = z_gate + off;
    device bfloat* yr = y_out + off;

    const uint d0 = lane * 4u;
    const float4 xv = float4(as_type<bfloat4>(*(const device uint2*)(xr + d0)));
    const float4 zv = float4(as_type<bfloat4>(*(const device uint2*)(zr + d0)));
    const float4 wv = float4(as_type<bfloat4>(*(const device uint2*)(norm_w + d0)));
    const float inv_rms = rsqrt(simd_sum(dot(xv, xv)) / float(p.dv) + p.eps);
    const float4 nv = xv * inv_rms * wv;
    const float4 out4 = float4(
        nv.x * q4_sigmoid(zv.x), nv.y * q4_sigmoid(zv.y),
        nv.z * q4_sigmoid(zv.z), nv.w * q4_sigmoid(zv.w));
    *(device uint2*)(yr + d0) = as_type<uint2>(bfloat4(out4));
}

// 4-Way DV-Split GDN Decode Step for `C = 1` (`128` TGs = 2 full waves on 64 cores!):
// Eliminates the 50% idle GPU of 32-TG `q4_gdn_step` at `C = 1`!
// Grid: (n_v = 32, 4, 1), TG: (128, 1, 1) (each TG owns 32 dv rows = 8 rows/simdgroup!)
kernel void q4_gdn_step_split4(
    const device bfloat* conv_out [[buffer(0)]], // [1, 8192]
    const device bfloat* a_in [[buffer(1)]],     // [1, 32]
    const device bfloat* b_in [[buffer(2)]],     // [1, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    device float* ssm_state [[buffer(5)]],       // [max_slots, 32, 128, 128] FP32
    device bfloat* y_out [[buffer(6)]],          // [1, 32, 128]
    const device uint32_t* slot_ids [[buffer(7)]],
    constant Q4GdnStepParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint qtr = tg_pos.y; // 0..3
    if (hv >= p.n_v || qtr >= 4u) return;
    const uint hk = hv >> 1;
    const uint slot = (p.is_batched_slots != 0u) ? slot_ids[0] : p.single_slot_id;
    const uint key_dim = p.n_k * p.dk;
    const uint dv_base = qtr * 32u;

    const device bfloat* q_src = conv_out + hk * p.dk;
    const device bfloat* k_src = conv_out + key_dim + hk * p.dk;
    const device bfloat* v_src = conv_out + 2u * key_dim + hv * p.dv + dv_base;

    // Each simdgroup normalizes Q & K directly in registers — ZERO SRAM, ZERO threadgroup_barrier!
    const uint k0 = lane * 4u;
    const uint2 qr = *(const device uint2*)(q_src + k0);
    const uint2 kr = *(const device uint2*)(k_src + k0);
    float4 q4 = float4(as_type<bfloat4>(qr));
    float4 k4 = float4(as_type<bfloat4>(kr));
    q4 *= rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * p.q_inv_scale;
    k4 *= rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);

    const float g = metal::exp(-metal::exp(float(A_log[hv])) * q4_softplus(float(a_in[hv]) + float(dt_bias[hv])));
    const float beta = q4_sigmoid(float(b_in[hv]));

    device float4* st4 = (device float4*)(ssm_state + (size_t(slot) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk));
    device bfloat* y_dst = y_out + size_t(hv) * size_t(p.dv);

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint dv_idx = dv_base + sg_id * 8u + r;
        device float4* row_st4 = st4 + dv_idx * 32u;
        float4 s4 = row_st4[lane] * g;
        const float kv_mem = simd_sum(dot(s4, k4));
        const float delta = (float(v_src[sg_id * 8u + r]) - kv_mem) * beta;
        s4 = fma(k4, float4(delta), s4);
        row_st4[lane] = s4;
        const float yv = simd_sum(dot(s4, q4));
        if (lane == 0u) y_dst[dv_idx] = bfloat(yv);
    }
}

// Fused Batched GDN Step + RMSNormGated for `C >= 2` (eliminates `q4_gdn_rmsnorm_gated` & `gdn_y_buf` traffic!):
// Grid: (n_v = 32, C, 1), TG: (128, 1, 1) (at C=4 -> 128 TGs, C=16 -> 512 TGs = 100% GPU!)
kernel void q4_gdn_step_fused_ng(
    const device bfloat* conv_out [[buffer(0)]], // [C, 8192]
    const device bfloat* a_in [[buffer(1)]],     // [C, 32]
    const device bfloat* b_in [[buffer(2)]],     // [C, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    device float* ssm_state [[buffer(5)]],       // [max_slots, 32, 128, 128] FP32
    const device bfloat* z_gate [[buffer(6)]],   // [C, 32, 128]
    const device bfloat* norm_w [[buffer(7)]],   // [128]
    device bfloat* y_norm_out [[buffer(8)]],     // [C, 32, 128]
    const device uint32_t* slot_ids [[buffer(9)]],
    constant Q4GdnStepParams& p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint batch_idx = tg_pos.y;
    if (hv >= p.n_v || batch_idx >= p.n_tokens) return;
    const uint hk = hv >> 1;
    const uint slot = slot_ids[batch_idx];
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint conv_dim = 2u * key_dim + val_dim;

    const device bfloat* row_ptr = conv_out + size_t(batch_idx) * size_t(conv_dim);
    const device bfloat* q_src = row_ptr + hk * p.dk;
    const device bfloat* k_src = row_ptr + key_dim + hk * p.dk;
    const device bfloat* v_src = row_ptr + 2u * key_dim + hv * p.dv;

    const uint k0 = lane * 4u;
    float4 q4 = float4(as_type<bfloat4>(*(const device uint2*)(q_src + k0)));
    float4 k4 = float4(as_type<bfloat4>(*(const device uint2*)(k_src + k0)));
    q4 *= rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * p.q_inv_scale;
    k4 *= rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);

    const float g = metal::exp(-metal::exp(float(A_log[hv])) * q4_softplus(float(a_in[size_t(batch_idx) * size_t(p.n_v) + hv]) + float(dt_bias[hv])));
    const float beta = q4_sigmoid(float(b_in[size_t(batch_idx) * size_t(p.n_v) + hv]));

    device float4* st4 = (device float4*)(ssm_state + (size_t(slot) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk));
    threadgroup float s_y[128];

    for (uint dv_idx = sg_id; dv_idx < 128u; dv_idx += 4u) {
        device float4* row_st4 = st4 + dv_idx * 32u;
        float4 s4 = row_st4[lane] * g;
        const float kv_mem = simd_sum(dot(s4, k4));
        const float delta = (float(v_src[dv_idx]) - kv_mem) * beta;
        s4 = fma(k4, float4(delta), s4);
        row_st4[lane] = s4;
        const float yv = simd_sum(dot(s4, q4));
        if (lane == 0u) s_y[dv_idx] = float(bfloat(yv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused RMSNormGated directly in threadgroup SRAM (128 threads = 1 elem/thread!)
    const float y_val = s_y[tid];
    float sq = simd_sum(y_val * y_val);
    threadgroup float sg_sq[4];
    if (lane == 0u) sg_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = rsqrt(((sg_sq[0] + sg_sq[1]) + (sg_sq[2] + sg_sq[3])) * (1.0f / 128.0f) + 1e-6f);

    const size_t out_off = (size_t(batch_idx) * size_t(p.n_v) + hv) * 128u;
    const float normed = y_val * inv_rms * float(norm_w[tid]);
    y_norm_out[out_off + tid] = bfloat(normed * q4_sigmoid(float(z_gate[out_off + tid])));
}

// ============================================================================
// 8. Qwen Sparse Attention (`10` full_attention layers + Paged KV + 4:1 Indexer)
// ============================================================================

inline void apply_neox_partial_rope_pair(
    thread float& x0, thread float& x1,
    uint pair_idx, uint rotary_dim, uint pos, float theta
) {
    const float freq = metal::pow(theta, -float(2u * pair_idx) / float(rotary_dim));
    const float ang = float(pos) * freq;
    const float cs = metal::cos(ang);
    const float sn = metal::sin(ang);
    const float o0 = x0 * cs - x1 * sn;
    const float o1 = x1 * cs + x0 * sn;
    x0 = o0;
    x1 = o1;
}

// Zero-SRAM, Zero-Barrier `TG = 32` QSA Prep: splits `(Q, gate)`, applies `q_norm`/`k_norm` + NeoX partial RoPE (64/256),
// writes `q_out`, `gate_out`, and appends K/V into paged BF16 KV pool!
// Stride-32 register layout puts `(lane, lane + 32)` directly in `(v[0], v[1])` for barrier-free RoPE!
// Grid: (n_heads + n_kv_heads = 18, n_tokens, 1), TG: (32, 1, 1)
inline void q4_store_kv_slot_32(
    device uint8_t* pool_bytes,
    size_t slot_idx,
    uint kv_mode,
    thread const float (&vals)[8],
    uint lane
) {
    if (kv_mode == 0u) {
        device bfloat* dst = (device bfloat*)(pool_bytes + slot_idx * 512ul);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            dst[lane + j * 32u] = bfloat(vals[j]);
        }
    } else if (kv_mode == 1u) {
        device uint8_t* base = pool_bytes + slot_idx * 272ul;
        device int8_t* q_dst = (device int8_t*)base;
        device half* sc_dst = (device half*)(base + 256u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float x = vals[j];
            const float amax = simd_max(metal::fabs(x));
            const float sc = amax * (1.0f / 127.0f);
            const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            q_dst[j * 32u + lane] = int8_t(metal::clamp(metal::rint(x * inv), -127.0f, 127.0f));
            if (lane == 0u) sc_dst[j] = half(sc);
        }
    } else {
        device uint8_t* base = pool_bytes + slot_idx * 160ul;
        device uint8_t* q_dst = base;
        device half2* sb_dst = (device half2*)(base + 128u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const float x = vals[j];
            const float mn = simd_min(x);
            const float mx = simd_max(x);
            const float rng = mx - mn;
            const float sc = rng * (1.0f / 15.0f);
            const float inv = (rng > 1e-8f) ? (15.0f / rng) : 0.0f;
            const uint q_self = uint(metal::clamp(metal::rint((x - mn) * inv), 0.0f, 15.0f));
            const uint q_peer = simd_shuffle_xor(q_self, 1u);
            if ((lane & 1u) == 0u) {
                q_dst[j * 16u + (lane >> 1)] = uint8_t(q_self | (q_peer << 4));
            }
            if (lane == 0u) sb_dst[j] = half2(half(sc), half(mn));
        }
    }
}

inline void q4_load_kv_slot8(
    const device uint8_t* pool_bytes,
    size_t slot_idx,
    uint kv_mode,
    uint lane,
    thread float4& out_a,
    thread float4& out_b
) {
    if (kv_mode == 0u) {
        const uint4 u = *(const device uint4*)(pool_bytes + slot_idx * 512ul + size_t(lane) * 16ul);
        out_a = float4(as_type<bfloat4>(u.xy));
        out_b = float4(as_type<bfloat4>(u.zw));
    } else if (kv_mode == 1u) {
        const device uint8_t* base = pool_bytes + slot_idx * 272ul;
        const float sc = float(((const device half*)(base + 256u))[lane >> 2]);
        const uint2 u = *(const device uint2*)(base + size_t(lane) * 8ul);
        out_a = float4(as_type<char4>(u.x)) * sc;
        out_b = float4(as_type<char4>(u.y)) * sc;
    } else {
        const device uint8_t* base = pool_bytes + slot_idx * 160ul;
        const float2 sb = float2(((const device half2*)(base + 128u))[lane >> 2]);
        const uint32_t w = *(const device uint32_t*)(base + size_t(lane) * 4ul);
        out_a = fma(float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u)), sb.x, sb.y);
        out_b = fma(float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float((w >> 28) & 15u)), sb.x, sb.y);
    }
}

kernel void q4_qsa_qk_rope_append(
    const device bfloat* q_proj_out [[buffer(0)]],   // [M, 8192] (per head: 256 Q then 256 gate)
    const device bfloat* k_proj_out [[buffer(1)]],   // [M, 512]
    const device bfloat* v_proj_out [[buffer(2)]],   // [M, 512]
    const device bfloat* q_norm_w [[buffer(3)]],     // [256] (already 1+w folded)
    const device bfloat* k_norm_w [[buffer(4)]],     // [256] (already 1+w folded)
    device bfloat* q_out [[buffer(5)]],              // [M, 16, 256]
    device bfloat* gate_out [[buffer(6)]],           // [M, 16, 256]
    device bfloat* k_pool [[buffer(7)]],             // [total_blocks, 2, 16, slot_bytes]
    device bfloat* v_pool [[buffer(8)]],             // [total_blocks, 2, 16, slot_bytes]
    const device uint32_t* slot_ids [[buffer(9)]],   // [M]
    const device uint32_t* token_pos [[buffer(10)]], // [M]
    const device uint32_t* block_tables [[buffer(11)]], // [max_slots, max_blocks_per_seq]
    constant Q4QsaPrepParams& p [[buffer(12)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tid >= 32u) return;
    const uint unit = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim; // 256
    const uint pos = token_pos[row];

    if (unit < p.n_heads) {
        const uint h = unit;
        const device bfloat* q_src = q_proj_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(2u * D);
        const device bfloat* g_src = q_src + D;
        device bfloat* q_dst = q_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);
        device bfloat* g_dst = gate_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);

        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            const float x = float(q_src[d]);
            v[j] = x;
            sq = fma(x, x, sq);
            g_dst[d] = g_src[d];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            v[j] = v[j] * inv_rms * float(q_norm_w[lane + j * 32u]);
        }
        // NeoX partial RoPE on rotary_dim = 64 -> pair (lane, lane + 32) is (v[0], v[1])!
        apply_neox_partial_rope_pair(v[0], v[1], lane, p.rotary_dim, pos, p.rope_theta);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            q_dst[lane + j * 32u] = bfloat(v[j]);
        }
    } else {
        const uint kvh = unit - p.n_heads;
        if (kvh >= p.n_kv_heads) return;
        const uint slot = slot_ids[row];
        const uint blk_logical = pos / p.kv_block_tokens;
        const uint blk_off = pos % p.kv_block_tokens;
        const uint phys_blk = block_tables[size_t(slot) * size_t(p.max_blocks_per_seq) + blk_logical];

        const device bfloat* k_src = k_proj_out + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
        const device bfloat* v_src = v_proj_out + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
        const size_t slot_idx = (size_t(phys_blk) * size_t(p.n_kv_heads) + kvh) * size_t(p.kv_block_tokens) + blk_off;

        float kv[8];
        float vv[8];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            const float x = float(k_src[d]);
            kv[j] = x;
            sq = fma(x, x, sq);
            vv[j] = float(v_src[d]);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            kv[j] = kv[j] * inv_rms * float(k_norm_w[lane + j * 32u]);
        }
        apply_neox_partial_rope_pair(kv[0], kv[1], lane, p.rotary_dim, pos, p.rope_theta);
        q4_store_kv_slot_32((device uint8_t*)k_pool, slot_idx, p.kv_mode, kv, lane);
        q4_store_kv_slot_32((device uint8_t*)v_pool, slot_idx, p.kv_mode, vv, lane);
    }
}

// QSA Indexer Pass 1: write raw_k, normalize+RoPE q_idx [4, 128]
// Grid: (n_tokens, 1, 1), TG: (128, 1, 1)
kernel void q4_qsa_idx_write_q_rawk(
    const device bfloat* idx_qk [[buffer(0)]],      // [M, 640]: 4*128 Q then 1*128 raw K
    const device bfloat* q_ln_w [[buffer(1)]],      // [128] (1+w folded)
    device bfloat* q_idx_out [[buffer(2)]],         // [M, 4, 128]
    device bfloat* raw_k_cache [[buffer(3)]],       // [max_slots, max_seq_len, 128]
    const device uint32_t* slot_ids [[buffer(4)]],
    const device uint32_t* token_pos [[buffer(5)]],
    constant Q4QsaIdxParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128
    const uint half_rot = p.rotary_dim >> 1; // 32
    const uint slot = slot_ids[row];
    const uint pos = token_pos[row];
    const device bfloat* src = idx_qk + size_t(row) * size_t((p.n_heads + 1u) * D);

    // Copy raw_k into raw_k_cache[slot, pos, :]
    const device bfloat* rk_src = src + p.n_heads * D;
    device bfloat* rk_dst = raw_k_cache + (size_t(slot) * size_t(p.max_seq_len) + pos) * size_t(D);
    rk_dst[tid] = rk_src[tid];

    // 4 simdgroups handle the 4 Q heads (1 simdgroup = 32 lanes x 4 floats = 128 dims!)
    const uint h = sg_id;
    if (h < p.n_heads) {
        const device bfloat* qh_src = src + h * D;
        device bfloat* qh_dst = q_idx_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);
        float v[4];
        float sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            v[j] = float(qh_src[lane + j * 32u]);
            sq = fma(v[j], v[j], sq);
        }
        sq = simd_sum(sq);
        const float inv_rms = rsqrt(sq / float(D) + p.eps);
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            v[j] = v[j] * inv_rms * float(q_ln_w[lane + j * 32u]);
        }
        // NeoX partial RoPE on lanes 0..31 (pair (lane, lane + 32) -> v[0], v[1])!
        if (lane < half_rot) {
            apply_neox_partial_rope_pair(v[0], v[1], lane, p.rotary_dim, pos, p.rope_theta);
        }
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            qh_dst[lane + j * 32u] = bfloat(v[j]);
        }
    }
}

// QSA Indexer Pass 2: for every token at `(pos % 4) == 3`, pool its 4 raw_k rows, k_layernorm, RoPE at `pos - 3`,
// and store into `block_k_cache[slot, pos / 4, :]`!
// Grid: (n_tokens, 1, 1), TG: (32, 1, 1)
kernel void q4_qsa_idx_pool_blocks(
    const device bfloat* raw_k_cache [[buffer(0)]],   // [max_slots, max_seq_len, 128]
    const device bfloat* k_ln_w [[buffer(1)]],        // [128] (1+w folded)
    device bfloat* block_k_cache [[buffer(2)]],       // [max_slots, max_seq_len / 4, 128]
    const device uint32_t* slot_ids [[buffer(3)]],
    const device uint32_t* token_pos [[buffer(4)]],
    constant Q4QsaIdxParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    const uint pos = token_pos[row];
    const uint r = p.compress_ratio; // 4
    if ((pos % r) != (r - 1u)) return;

    const uint D = p.head_dim; // 128
    const uint half_rot = p.rotary_dim >> 1; // 32
    const uint slot = slot_ids[row];
    const uint blk = pos / r;
    const uint start_pos = blk * r;
    const uint max_blocks = p.max_seq_len / r;

    const device bfloat* base = raw_k_cache + (size_t(slot) * size_t(p.max_seq_len) + start_pos) * size_t(D);
    device bfloat* dst = block_k_cache + (size_t(slot) * size_t(max_blocks) + blk) * size_t(D);

    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint d = lane + j * 32u;
        const float avg = 0.25f * (float(base[0u * D + d]) + float(base[1u * D + d]) + float(base[2u * D + d]) + float(base[3u * D + d]));
        // Match mlx-lm: cast pooled mean to bf16 before k_layernorm
        const float bf = float(bfloat(avg));
        v[j] = bf;
        sq = fma(bf, bf, sq);
    }
    sq = simd_sum(sq);
    const float inv_rms = rsqrt(sq / float(D) + p.eps);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        v[j] = v[j] * inv_rms * float(k_ln_w[lane + j * 32u]);
    }
    if (lane < half_rot) {
        apply_neox_partial_rope_pair(v[0], v[1], lane, p.rotary_dim, start_pos, p.rope_theta);
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        dst[lane + j * 32u] = bfloat(v[j]);
    }
}

// QSA Indexer Pass 3: score complete blocks `0..n_complete-1` when `pos + 1 > token_budget (2048)`
// and pick exact top-`block_topk (512)` block IDs + append partial tail block `n_complete`!
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
kernel void q4_qsa_idx_select_topk(
    const device bfloat* q_idx [[buffer(0)]],         // [M, 4, 128]
    const device bfloat* block_k_cache [[buffer(1)]], // [max_slots, max_seq_len/4, 128]
    device uint32_t* sel_blocks_out [[buffer(2)]],    // [M, 513]
    device uint32_t* sel_count_out [[buffer(3)]],     // [M] (0 = dense causal <= 2048)
    const device uint32_t* slot_ids [[buffer(4)]],
    const device uint32_t* token_pos [[buffer(5)]],
    constant Q4QsaIdxParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_tokens) return;
    const uint pos = token_pos[row];
    const uint kv_len = pos + 1u;
    const uint token_budget = p.block_topk * p.compress_ratio; // 2048
    if (kv_len <= token_budget) {
        if (tid == 0u) sel_count_out[row] = 0u;
        return;
    }

    const uint slot = slot_ids[row];
    const uint r = p.compress_ratio;
    const uint n_complete = kv_len / r;
    const uint max_blocks = p.max_seq_len / r;
    const uint D = p.head_dim; // 128
    const float inv_sqrt_d = rsqrt(float(D));

    // Cache q_idx[4, 128] in threadgroup memory (2 KiB)
    threadgroup float s_q[512];
    for (uint i = tid; i < 512u; i += 256u) {
        s_q[i] = float(q_idx[size_t(row) * 512u + i]);
    }

    // Streaming top-512 via 256-lane bitonic merge buffer of 1024 entries (512 kept + 512 incoming = 8 KiB)
    threadgroup float buf_val[1024];
    threadgroup uint32_t buf_id[1024];

    for (uint i = tid; i < 1024u; i += 256u) {
        buf_val[i] = -INFINITY;
        buf_id[i] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device bfloat* bk_slot = block_k_cache + size_t(slot) * size_t(max_blocks * D);

    for (uint base = 0u; base < n_complete; base += 512u) {
        // Fill second half [512..1023] with next chunk of up to 512 blocks
        for (uint j = tid; j < 512u; j += 256u) {
            const uint b = base + j;
            if (b < n_complete) {
                const device bfloat* kb = bk_slot + size_t(b) * size_t(D);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint d = 0u; d < D; d += 4u) {
                    const float4 kv = float4(float(kb[d]), float(kb[d + 1u]), float(kb[d + 2u]), float(kb[d + 3u]));
                    d0 += dot(*(const threadgroup float4*)(s_q + 0u * 128u + d), kv);
                    d1 += dot(*(const threadgroup float4*)(s_q + 1u * 128u + d), kv);
                    d2 += dot(*(const threadgroup float4*)(s_q + 2u * 128u + d), kv);
                    d3 += dot(*(const threadgroup float4*)(s_q + 3u * 128u + d), kv);
                }
                const float sc = (max(d0, 0.0f) + max(d1, 0.0f) + max(d2, 0.0f) + max(d3, 0.0f)) * inv_sqrt_d;
                buf_val[512u + j] = sc;
                buf_id[512u + j] = b;
            } else {
                buf_val[512u + j] = -INFINITY;
                buf_id[512u + j] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Full 1024-element descending bitonic sort (deterministic tie-break: smaller block id wins!)
        for (uint k = 2u; k <= 1024u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                for (uint pair = tid; pair < 512u; pair += 256u) {
                    const uint lo_mask = j - 1u;
                    const uint i0 = ((pair & ~lo_mask) << 1u) | (pair & lo_mask);
                    const uint i1 = i0 | j;
                    const bool desc = ((i0 & k) == 0u); // top 512 descending at final stage
                    const float v0 = buf_val[i0];
                    const float v1 = buf_val[i1];
                    const uint32_t id0 = buf_id[i0];
                    const uint32_t id1 = buf_id[i1];
                    const bool v0_better = (v0 > v1) || (v0 == v1 && id0 < id1);
                    const bool swap = desc ? (!v0_better) : v0_better;
                    if (swap) {
                        buf_val[i0] = v1; buf_val[i1] = v0;
                        buf_id[i0] = id1; buf_id[i1] = id0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Write top-512 block IDs + partial tail block `n_complete`
    const uint max_sel = p.block_topk + 1u; // 513
    device uint32_t* dst = sel_blocks_out + size_t(row) * size_t(max_sel);
    for (uint i = tid; i < p.block_topk; i += 256u) {
        dst[i] = buf_id[i];
    }
    if (tid == 0u) {
        dst[p.block_topk] = n_complete;
        sel_count_out[row] = max_sel;
    }
}

// QSA Paged Attention (dense causal for kv_len <= 2048; sparse top-512 blocks + tail for kv_len > 2048)
// Fuses `sigmoid(gate)` output multiplication directly in the epilogue!
// Grid: (n_heads=16, n_tokens, 1), TG: (128, 1, 1) (4 simdgroups; deterministic reduction order!)
kernel void q4_qsa_attn_paged(
    const device bfloat* q_in [[buffer(0)]],          // [M, 16, 256]
    const device bfloat* gate_in [[buffer(1)]],       // [M, 16, 256]
    const device bfloat* k_pool [[buffer(2)]],        // [total_blocks, 2, 16, 256]
    const device bfloat* v_pool [[buffer(3)]],        // [total_blocks, 2, 16, 256]
    const device uint32_t* slot_ids [[buffer(4)]],    // [M]
    const device uint32_t* token_pos [[buffer(5)]],   // [M]
    const device uint32_t* block_tables [[buffer(6)]],// [max_slots, max_blocks_per_seq]
    const device uint32_t* sel_blocks [[buffer(7)]],  // [M, 513]
    const device uint32_t* sel_count [[buffer(8)]],   // [M]
    device bfloat* attn_out [[buffer(9)]],            // [M, 16, 256]
    constant Q4QsaAttnParams& p [[buffer(10)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= p.n_heads || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 256
    const uint kvh = h / (p.n_heads / p.n_kv_heads); // 16 / 2 = 8 -> h >> 3
    const uint slot = slot_ids[row];
    const uint pos = token_pos[row];
    const uint kv_len = pos + 1u;
    const uint scnt = ((p.flags & 2u) != 0u) ? 0u : sel_count[row];
    const bool is_sparse = (scnt > 0u);
    const uint total_steps = is_sparse ? (scnt * p.compress_ratio) : kv_len;

    const device uint32_t* btbl = block_tables + size_t(slot) * size_t(p.max_blocks_per_seq);
    const device uint32_t* sblk = sel_blocks + size_t(row) * size_t(p.max_sel_blocks);
    const device bfloat* q_ptr = q_in + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);
    const device bfloat* g_ptr = gate_in + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);
    device bfloat* o_ptr = attn_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D);

    // Load Q[256] into threadgroup memory (1 KiB)
    threadgroup float s_q[256];
    for (uint d = tid; d < D; d += 128u) {
        s_q[d] = float(q_ptr[d]) * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of 4 simdgroups maintains its own online softmax `(m_sg, l_sg, acc[8])` over strided keys!
    // Each lane in a simdgroup owns 8 dims: `lane * 8 + 0..7` (32 * 8 = 256)
    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        q_reg[j] = s_q[lane * 8u + j];
        acc[j] = 0.0f;
    }
    float m_sg = -INFINITY;
    float l_sg = 0.0f;

    for (uint step = sg_id; step < total_steps; step += 4u) {
        uint kv_pos;
        if (is_sparse) {
            const uint blk_id = sblk[step / p.compress_ratio];
            if (blk_id == 0xFFFFFFFFu) continue;
            kv_pos = blk_id * p.compress_ratio + (step % p.compress_ratio);
            if (kv_pos > pos) continue;
        } else {
            kv_pos = step;
        }

        const uint phys_blk = btbl[kv_pos / p.kv_block_tokens];
        const uint blk_off = kv_pos % p.kv_block_tokens;
        const size_t slot_idx = (size_t(phys_blk) * size_t(p.n_kv_heads) + kvh) * size_t(p.kv_block_tokens) + blk_off;

        float4 ka, kb, va, vb;
        q4_load_kv_slot8((const device uint8_t*)k_pool, slot_idx, p.kv_mode, lane, ka, kb);
        const float4 qa = float4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
        const float4 qb = float4(q_reg[4], q_reg[5], q_reg[6], q_reg[7]);
        const float score = simd_sum(dot(qa, ka) + dot(qb, kb));
        const float m_new = max(m_sg, score);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float p_w = metal::exp(score - m_new);
        l_sg = l_sg * alpha + p_w;
        m_sg = m_new;
        q4_load_kv_slot8((const device uint8_t*)v_pool, slot_idx, p.kv_mode, lane, va, vb);
        acc[0] = fma(p_w, va.x, acc[0] * alpha);
        acc[1] = fma(p_w, va.y, acc[1] * alpha);
        acc[2] = fma(p_w, va.z, acc[2] * alpha);
        acc[3] = fma(p_w, va.w, acc[3] * alpha);
        acc[4] = fma(p_w, vb.x, acc[4] * alpha);
        acc[5] = fma(p_w, vb.y, acc[5] * alpha);
        acc[6] = fma(p_w, vb.z, acc[6] * alpha);
        acc[7] = fma(p_w, vb.w, acc[7] * alpha);
    }

    // Deterministic cross-simdgroup merge (4 simdgroups -> 1)
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_o[4 * 256];
    if (lane == 0u) {
        tg_m[sg_id] = m_sg;
        tg_l[sg_id] = l_sg;
    }
    #pragma unroll
    for (uint j = 0; j < 8u; ++j) {
        tg_o[sg_id * 256u + lane * 8u + j] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_tot = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w0 = (tg_m[0] == -INFINITY) ? 0.0f : metal::exp(tg_m[0] - m_tot);
    float w1 = (tg_m[1] == -INFINITY) ? 0.0f : metal::exp(tg_m[1] - m_tot);
    float w2 = (tg_m[2] == -INFINITY) ? 0.0f : metal::exp(tg_m[2] - m_tot);
    float w3 = (tg_m[3] == -INFINITY) ? 0.0f : metal::exp(tg_m[3] - m_tot);
    float l_tot = w0 * tg_l[0] + w1 * tg_l[1] + w2 * tg_l[2] + w3 * tg_l[3];
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    for (uint d = tid; d < D; d += 128u) {
        const float out_v = (w0 * tg_o[0u * 256u + d] + w1 * tg_o[1u * 256u + d] +
                             w2 * tg_o[2u * 256u + d] + w3 * tg_o[3u * 256u + d]) * inv_l;
        o_ptr[d] = bfloat(out_v * q4_sigmoid(float(g_ptr[d])));
    }
}

// Metal 4.0 NAX FlashAttention QSA Prefill (`dense causal`, `pos < 2048` single-slot prefill!):
// - ZERO `s_KV` SRAM! Reads paged `k_pool`/`v_pool` (`[16, 256]` contiguous pages) directly as `device bfloat` tensors!
// - `14.375 KiB` total SRAM (< 16 KiB -> 2x threadgroup occupancy on Apple M5 Ultra!)
// - ONLY 2 barriers per 32 KV tokens (double-buffered `s_P[2]` + register-resident `cO0`/`cO1` + fused `sigmoid(gate)`)!
// Grid: (n_heads = 16, (n_tokens + 15) / 16, 1), TG: (128, 1, 1)
kernel void q4_qsa_attn_nax_prefill(
    const device bfloat* q_in [[buffer(0)]],          // [M, 16, 256]
    const device bfloat* gate_in [[buffer(1)]],       // [M, 16, 256]
    device bfloat* k_pool [[buffer(2)]],              // [total_blocks, 2, 16, 256]
    device bfloat* v_pool [[buffer(3)]],              // [total_blocks, 2, 16, 256]
    const device uint32_t* slot_ids [[buffer(4)]],    // [M] (all same single slot)
    const device uint32_t* token_pos [[buffer(5)]],   // [M] (contiguous ascending positions)
    const device uint32_t* block_tables [[buffer(6)]],// [max_slots, max_blocks_per_seq]
    device bfloat* attn_out [[buffer(7)]],            // [M, 16, 256]
    constant Q4QsaAttnParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BQ = 16u;
    constexpr uint BKV = 32u;
    constexpr uint D = 256u;
    const uint h = tg_pos.x;
    const uint q0 = tg_pos.y * BQ;
    if (h >= p.n_heads || q0 >= p.n_tokens) return;
    const uint q_cnt = min(BQ, p.n_tokens - q0);

    const uint kvh = h / (p.n_heads / p.n_kv_heads); // 8:1 GQA
    const uint slot = slot_ids[q0];
    const uint pos0 = token_pos[q0];
    const uint max_q_pos = token_pos[q0 + q_cnt - 1u];
    const device uint32_t* btbl = block_tables + size_t(slot) * size_t(p.max_blocks_per_seq);

    // 14.375 KiB total SRAM (< 16 KiB -> 2x occupancy! ZERO s_KV copy!)
    threadgroup bfloat s_Q[BQ * D];        // 8 KiB (pre-scaled by 1/sqrt(256))
    threadgroup float s_S[2][BQ * BKV];    // 4 KiB (2 D-halves of Q @ K^T)
    threadgroup bfloat s_P[2][BQ * BKV];   // 2 KiB (double-buffered softmax weights P -> 2 barriers/step!)
    threadgroup float s_m[BQ];             // 64 B
    threadgroup float s_l[BQ];             // 64 B
    threadgroup float s_alpha[2][BQ];      // 128 B

    // Load & pre-scale Q[q0..q0+q_cnt-1, h, 0..255] into s_Q (128 threads x 4 uint4 = 32 bf16/thread!)
    for (uint idx = tid; idx < (BQ * D) / 8u; idx += 128u) {
        const uint qr = idx >> 5;          // 0..15 (256 / 8 = 32 vec8 per row)
        const uint c8 = (idx & 31u) << 3;  // 0..248
        threadgroup uint4* dst4 = (threadgroup uint4*)(s_Q + qr * D + c8);
        if (qr < q_cnt) {
            const device uint4* qp = (const device uint4*)(q_in + (size_t(q0 + qr) * size_t(p.n_heads) + h) * size_t(D) + c8);
            const uint4 u = qp[0];
            const float4 a = float4(as_type<bfloat4>(u.xy)) * p.scale;
            const float4 b = float4(as_type<bfloat4>(u.zw)) * p.scale;
            dst4[0] = uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
        } else {
            dst4[0] = uint4(0u);
        }
    }
    if (tid < BQ) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
        s_alpha[0][tid] = 1.0f;
        s_alpha[1][tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_Q, dextents<int, 2>(256, 16));
    auto tS0 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_S[0], dextents<int, 2>(32, 16));
    auto tS1 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_S[1], dextents<int, 2>(32, 16));
    auto tP0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_P[0], dextents<int, 2>(32, 16));
    auto tP1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_P[1], dextents<int, 2>(32, 16));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv16 = matmul2d_descriptor(
        16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv16, execution_simdgroup> op_pv;

    // Each simdgroup owns 64 head dims of O (`cO0: 16x32`, `cO1: 16x32`) in registers!
    auto sP_ref = tP0.slice<16, 16>(0, 0);
    auto tV_ref = tensor<device bfloat, dextents<int, 2>, tensor_inline>(v_pool, dextents<int, 2>(256, 16));
    auto sV_ref = tV_ref.slice<32, 16>(0, 0);
    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(sP_ref), decltype(sV_ref), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(sP_ref), decltype(sV_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    const auto c0_idx = cO0.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);
    const uint r0 = c_fm;
    const uint r1 = c_fm + 8u;

    const uint sg_n = sg_id & 1u; // 0: page blk0 (keys 0..15), 1: page blk1 (keys 16..31)
    const uint sg_k = sg_id >> 1; // 0: D 0..127, 1: D 128..255
    auto sQa = tQ.slice<64, 16>(int(sg_k * 128u), 0);
    auto sQb = tQ.slice<64, 16>(int(sg_k * 128u + 64u), 0);
    auto sS_dst = (sg_k == 0u) ? tS0.slice<16, 16>(int(sg_n * 16u), 0) : tS1.slice<16, 16>(int(sg_n * 16u), 0);

    const uint kv_end = max_q_pos + 1u;
    const uint d_sg0 = sg_id * 64u;
    const uint d_sg1 = d_sg0 + 32u;

    for (uint kv0 = 0u; kv0 < kv_end; kv0 += BKV) {
        const uint buf = (kv0 >> 5) & 1u;
        const uint blk0 = btbl[kv0 / p.kv_block_tokens];
        const bool has_blk1 = ((kv0 + 16u) < kv_end);
        const uint blk1 = has_blk1 ? btbl[(kv0 + 16u) / p.kv_block_tokens] : blk0;
        const uint my_blk = (sg_n == 0u) ? blk0 : blk1;
        const uint my_rows = (sg_n == 0u) ? min(16u, kv_end - kv0) : (has_blk1 ? min(16u, kv_end - (kv0 + 16u)) : 0u);

        // 1. Direct `device bfloat` NAX Q @ K^T (ZERO s_KV copy!) -> s_S[0] + s_S[1]
        if (my_rows > 0u) {
            device bfloat* kb = k_pool + (size_t(my_blk) * size_t(p.n_kv_heads) + kvh) * size_t(16u * D);
            auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(kb, dextents<int, 2>(256, int(my_rows)));
            auto cS = op_qk.get_destination_cooperative_tensor<decltype(sQa), decltype(tK.slice<64, 16>(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;
            if (my_rows == 16u) {
                auto sKa = tK.slice<64, 16>(int(sg_k * 128u), 0);
                auto sKb = tK.slice<64, 16>(int(sg_k * 128u + 64u), 0);
                op_qk.run(sQa, sKa, cS);
                op_qk.run(sQb, sKb, cS);
            } else {
                auto sKa = tK.slice(int(sg_k * 128u), 0);
                auto sKb = tK.slice(int(sg_k * 128u + 64u), 0);
                op_qk.run(sQa, sKa, cS);
                op_qk.run(sQb, sKb, cS);
            }
            cS.store(sS_dst);
        }
        // Barrier 1: s_S ready AND all SGs finished reading s_P[buf] from previous-2 iteration!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online Softmax across 16 Q rows into double-buffered s_P[buf]
        const uint kv_pos = kv0 + lane;
        for (uint qr = sg_id; qr < BQ; qr += 4u) {
            if (qr < q_cnt) {
                const uint q_pos = pos0 + qr;
                const bool valid = (kv_pos <= q_pos);
                const float sc = valid ? (s_S[0][qr * BKV + lane] + s_S[1][qr * BKV + lane]) : -INFINITY;
                const float m_tile = simd_max(sc);
                const float m_old = s_m[qr];
                const float m_new = max(m_old, m_tile);
                const float alpha = (m_old == -INFINITY) ? 0.0f : metal::exp(m_old - m_new);
                const float pw = valid ? metal::exp(sc - m_new) : 0.0f;
                const float l_new = s_l[qr] * alpha + simd_sum(pw);
                s_P[buf][qr * BKV + lane] = bfloat(pw);
                if (lane == 0u) {
                    s_m[qr] = m_new;
                    s_l[qr] = l_new;
                    s_alpha[buf][qr] = alpha;
                }
            } else {
                s_P[buf][qr * BKV + lane] = bfloat(0.0f);
            }
        }
        // Barrier 2: s_P[buf] & s_alpha[buf] ready AND softmax finished reading s_S!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale register accumulators `cO0`/`cO1` + direct `device bfloat` NAX `O += P @ V` (ZERO s_KV copy!)
        const float a0 = s_alpha[buf][r0];
        const float a1 = s_alpha[buf][r1];
        cO0[0] *= a0; cO0[1] *= a0; cO0[2] *= a0; cO0[3] *= a0;
        cO0[8] *= a0; cO0[9] *= a0; cO0[10] *= a0; cO0[11] *= a0;
        cO0[4] *= a1; cO0[5] *= a1; cO0[6] *= a1; cO0[7] *= a1;
        cO0[12] *= a1; cO0[13] *= a1; cO0[14] *= a1; cO0[15] *= a1;

        cO1[0] *= a0; cO1[1] *= a0; cO1[2] *= a0; cO1[3] *= a0;
        cO1[8] *= a0; cO1[9] *= a0; cO1[10] *= a0; cO1[11] *= a0;
        cO1[4] *= a1; cO1[5] *= a1; cO1[6] *= a1; cO1[7] *= a1;
        cO1[12] *= a1; cO1[13] *= a1; cO1[14] *= a1; cO1[15] *= a1;

        auto sPa = (buf == 0u) ? tP0.slice<16, 16>(0, 0) : tP1.slice<16, 16>(0, 0);
        const uint v0_rows = min(16u, kv_end - kv0);
        device bfloat* vb0 = v_pool + (size_t(blk0) * size_t(p.n_kv_heads) + kvh) * size_t(16u * D);
        auto tV0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(vb0, dextents<int, 2>(256, int(v0_rows)));
        if (v0_rows == 16u) {
            auto sV0a = tV0.slice<32, 16>(int(d_sg0), 0);
            auto sV0b = tV0.slice<32, 16>(int(d_sg1), 0);
            op_pv.run(sPa, sV0a, cO0);
            op_pv.run(sPa, sV0b, cO1);
        } else {
            auto sV0a = tV0.slice(int(d_sg0), 0);
            auto sV0b = tV0.slice(int(d_sg1), 0);
            op_pv.run(sPa, sV0a, cO0);
            op_pv.run(sPa, sV0b, cO1);
        }

        if (has_blk1) {
            auto sPb = (buf == 0u) ? tP0.slice<16, 16>(16, 0) : tP1.slice<16, 16>(16, 0);
            const uint v1_rows = min(16u, kv_end - (kv0 + 16u));
            device bfloat* vb1 = v_pool + (size_t(blk1) * size_t(p.n_kv_heads) + kvh) * size_t(16u * D);
            auto tV1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(vb1, dextents<int, 2>(256, int(v1_rows)));
            if (v1_rows == 16u) {
                auto sV1a = tV1.slice<32, 16>(int(d_sg0), 0);
                auto sV1b = tV1.slice<32, 16>(int(d_sg1), 0);
                op_pv.run(sPb, sV1a, cO0);
                op_pv.run(sPb, sV1b, cO1);
            } else {
                auto sV1a = tV1.slice(int(d_sg0), 0);
                auto sV1b = tV1.slice(int(d_sg1), 0);
                op_pv.run(sPb, sV1a, cO0);
                op_pv.run(sPb, sV1b, cO1);
            }
        }
    }

    // Epilogue: normalize by `1 / l`, multiply by `sigmoid(gate)`, and store directly from registers!
    const float inv_l0 = (r0 < q_cnt && s_l[r0] > 0.0f) ? (1.0f / s_l[r0]) : 0.0f;
    const float inv_l1 = (r1 < q_cnt && s_l[r1] > 0.0f) ? (1.0f / s_l[r1]) : 0.0f;

    auto store_o = [&](thread auto& cO, uint d_base) {
        const uint dn0 = d_base + c_fn;
        const uint dn1 = dn0 + 16u;
        if (r0 < q_cnt) {
            const size_t base_off = (size_t(q0 + r0) * size_t(p.n_heads) + h) * size_t(D);
            const device bfloat* gp = gate_in + base_off;
            device bfloat* op = attn_out + base_off;
            *(device uint2*)(op + dn0) = as_type<uint2>(bfloat4(
                bfloat(cO[0] * inv_l0 * q4_sigmoid(float(gp[dn0 + 0u]))),
                bfloat(cO[1] * inv_l0 * q4_sigmoid(float(gp[dn0 + 1u]))),
                bfloat(cO[2] * inv_l0 * q4_sigmoid(float(gp[dn0 + 2u]))),
                bfloat(cO[3] * inv_l0 * q4_sigmoid(float(gp[dn0 + 3u])))));
            *(device uint2*)(op + dn1) = as_type<uint2>(bfloat4(
                bfloat(cO[8] * inv_l0 * q4_sigmoid(float(gp[dn1 + 0u]))),
                bfloat(cO[9] * inv_l0 * q4_sigmoid(float(gp[dn1 + 1u]))),
                bfloat(cO[10] * inv_l0 * q4_sigmoid(float(gp[dn1 + 2u]))),
                bfloat(cO[11] * inv_l0 * q4_sigmoid(float(gp[dn1 + 3u])))));
        }
        if (r1 < q_cnt) {
            const size_t base_off = (size_t(q0 + r1) * size_t(p.n_heads) + h) * size_t(D);
            const device bfloat* gp = gate_in + base_off;
            device bfloat* op = attn_out + base_off;
            *(device uint2*)(op + dn0) = as_type<uint2>(bfloat4(
                bfloat(cO[4] * inv_l1 * q4_sigmoid(float(gp[dn0 + 0u]))),
                bfloat(cO[5] * inv_l1 * q4_sigmoid(float(gp[dn0 + 1u]))),
                bfloat(cO[6] * inv_l1 * q4_sigmoid(float(gp[dn0 + 2u]))),
                bfloat(cO[7] * inv_l1 * q4_sigmoid(float(gp[dn0 + 3u])))));
            *(device uint2*)(op + dn1) = as_type<uint2>(bfloat4(
                bfloat(cO[12] * inv_l1 * q4_sigmoid(float(gp[dn1 + 0u]))),
                bfloat(cO[13] * inv_l1 * q4_sigmoid(float(gp[dn1 + 1u]))),
                bfloat(cO[14] * inv_l1 * q4_sigmoid(float(gp[dn1 + 2u]))),
                bfloat(cO[15] * inv_l1 * q4_sigmoid(float(gp[dn1 + 3u])))));
        }
    };
    store_o(cO0, sg_id * 64u);
    store_o(cO1, sg_id * 64u + 32u);
}

// Zero-SRAM, Zero-Barrier 8:1 GQA Split-K QSA Decode Attention (`M <= 16`, dense OR sparse!):
// - 1 TG serves 1 KV head x ALL 8 Q heads simultaneously (4 SGs x 2 Q heads/SG -> 8x less KV reads!)
// - `num_splits = (p.flags >> 8) & 0xFFu` splits KV across 64 cores (C=1: 2*32=64 TGs, C=4: 2*8*4=64 TGs, C=16: 2*4*16=128 TGs!)
// - Every lane owns 8 contiguous head dims (`uint4` = 512 B/simdgroup coalesced KV reads, ZERO SRAM, ZERO barriers!)
// Grid: (n_kv_heads = 2, num_splits, n_tokens = M), TG: (128, 1, 1)
kernel void q4_qsa_attn_gqa8_splitk(
    const device bfloat* q_in [[buffer(0)]],          // [M, 16, 256]
    const device bfloat* k_pool [[buffer(1)]],        // [total_blocks, 2, 16, 256]
    const device bfloat* v_pool [[buffer(2)]],        // [total_blocks, 2, 16, 256]
    const device uint32_t* slot_ids [[buffer(3)]],    // [M]
    const device uint32_t* token_pos [[buffer(4)]],   // [M]
    const device uint32_t* block_tables [[buffer(5)]],// [max_slots, max_blocks_per_seq]
    const device uint32_t* sel_blocks [[buffer(6)]],  // [M, 513]
    const device uint32_t* sel_count [[buffer(7)]],   // [M]
    device float* split_o [[buffer(8)]],              // [M, 16, num_splits, 256] FP32
    device float2* split_ml [[buffer(9)]],            // [M, 16, num_splits] (m, l) FP32
    constant Q4QsaAttnParams& p [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg_pos.x;
    const uint split_id = tg_pos.y;
    const uint row = tg_pos.z;
    const uint num_splits = max(1u, (p.flags >> 8) & 0xFFu);
    if (kvh >= p.n_kv_heads || split_id >= num_splits || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 256 -> 32 lanes x 8 dims/lane!
    const uint d0 = lane * 8u;
    const uint h0 = kvh * 8u + sg_id * 2u;
    const uint h1 = h0 + 1u;

    const device uint4* qp0 = (const device uint4*)(q_in + (size_t(row) * size_t(p.n_heads) + h0) * size_t(D) + d0);
    const device uint4* qp1 = (const device uint4*)(q_in + (size_t(row) * size_t(p.n_heads) + h1) * size_t(D) + d0);
    const uint4 qu0 = qp0[0], qu1 = qp1[0];
    const float4 q0_a = float4(as_type<bfloat4>(qu0.xy)) * p.scale;
    const float4 q0_b = float4(as_type<bfloat4>(qu0.zw)) * p.scale;
    const float4 q1_a = float4(as_type<bfloat4>(qu1.xy)) * p.scale;
    const float4 q1_b = float4(as_type<bfloat4>(qu1.zw)) * p.scale;

    const uint slot = slot_ids[row];
    const uint pos = token_pos[row];
    const uint kv_len = pos + 1u;
    const uint scnt = ((p.flags & 2u) != 0u) ? 0u : sel_count[row];
    const bool is_sparse = (scnt > 0u);
    const uint total_steps = is_sparse ? (scnt * p.compress_ratio) : kv_len;

    const uint per_split = (total_steps + num_splits - 1u) / num_splits;
    const uint s_start = split_id * per_split;
    const uint s_end = min(total_steps, s_start + per_split);

    const device uint32_t* btbl = block_tables + size_t(slot) * size_t(p.max_blocks_per_seq);
    const device uint32_t* sblks = sel_blocks + size_t(row) * size_t(p.max_sel_blocks);

    float4 o0_a = float4(0.0f), o0_b = float4(0.0f);
    float4 o1_a = float4(0.0f), o1_b = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    for (uint step = s_start; step < s_end; ++step) {
        const uint kv_pos = is_sparse ? (sblks[step / p.compress_ratio] * p.compress_ratio + (step % p.compress_ratio)) : step;
        if (kv_pos > pos) continue;

        const uint phys_blk = btbl[kv_pos / p.kv_block_tokens];
        const uint blk_off = kv_pos % p.kv_block_tokens;
        const size_t slot_idx = (size_t(phys_blk) * size_t(p.n_kv_heads) + kvh) * size_t(p.kv_block_tokens) + blk_off;

        float4 ka, kb, va, vb;
        q4_load_kv_slot8((const device uint8_t*)k_pool, slot_idx, p.kv_mode, lane, ka, kb);
        const float sc0 = simd_sum(dot(q0_a, ka) + dot(q0_b, kb));
        const float sc1 = simd_sum(dot(q1_a, ka) + dot(q1_b, kb));

        q4_load_kv_slot8((const device uint8_t*)v_pool, slot_idx, p.kv_mode, lane, va, vb);

        {
            const float mn = max(m0, sc0);
            const float al = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - mn);
            const float w = metal::exp(sc0 - mn);
            l0 = l0 * al + w;
            m0 = mn;
            o0_a = fma(va, w, o0_a * al);
            o0_b = fma(vb, w, o0_b * al);
        }
        {
            const float mn = max(m1, sc1);
            const float al = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - mn);
            const float w = metal::exp(sc1 - mn);
            l1 = l1 * al + w;
            m1 = mn;
            o1_a = fma(va, w, o1_a * al);
            o1_b = fma(vb, w, o1_b * al);
        }
    }

    const size_t base0 = (size_t(row) * size_t(p.n_heads) + h0) * size_t(num_splits) + split_id;
    const size_t base1 = (size_t(row) * size_t(p.n_heads) + h1) * size_t(num_splits) + split_id;
    device float4* dst0 = (device float4*)(split_o + base0 * size_t(D) + d0);
    device float4* dst1 = (device float4*)(split_o + base1 * size_t(D) + d0);
    dst0[0] = o0_a; dst0[1] = o0_b;
    dst1[0] = o1_a; dst1[1] = o1_b;
    if (lane == 0u) {
        split_ml[base0] = float2(m0, l0);
        split_ml[base1] = float2(m1, l1);
    }
}

// Combine Split-K partial `(O, m, l)` + fused `sigmoid(gate)` epilogue!
// Grid: (n_heads = 16, 4, n_tokens = M) -> 64 TGs at M=1! TG: (32, 1, 1) (each lane owns 2 dims of 64!)
kernel void q4_qsa_attn_combine(
    const device float* split_o [[buffer(0)]],        // [M, 16, num_splits, 256]
    const device float2* split_ml [[buffer(1)]],      // [M, 16, num_splits]
    const device bfloat* gate_in [[buffer(2)]],       // [M, 16, 256]
    device bfloat* attn_out [[buffer(3)]],            // [M, 16, 256]
    constant Q4QsaAttnParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint d_chunk = tg_pos.y; // 0..3 -> 64 dims/TG
    const uint row = tg_pos.z;
    const uint num_splits = max(1u, (p.flags >> 8) & 0xFFu);
    if (h >= p.n_heads || d_chunk >= 4u || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 256
    const size_t ml_base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits);

    // Compute exact global max `m_max` and total `l_tot` across all splits (num_splits <= 32!)
    const float2 my_ml = (lane < num_splits) ? split_ml[ml_base + lane] : float2(-INFINITY, 0.0f);
    const float m_max = simd_max(my_ml.x);
    const float my_w = (lane < num_splits && my_ml.y > 0.0f) ? metal::exp(my_ml.x - m_max) : 0.0f;
    const float l_tot = simd_sum(my_ml.y * my_w);
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;

    threadgroup float s_w[32];
    if (lane < num_splits) s_w[lane] = my_w;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint d_pair = d_chunk * 64u + lane * 2u;
    float2 acc = float2(0.0f);
    for (uint s = 0u; s < num_splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) {
            const float2 ov = *(const device float2*)(split_o + (ml_base + s) * size_t(D) + d_pair);
            acc = fma(ov, w, acc);
        }
    }
    const size_t out_off = (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d_pair;
    const float g0 = q4_sigmoid(float(gate_in[out_off + 0u]));
    const float g1 = q4_sigmoid(float(gate_in[out_off + 1u]));
    attn_out[out_off + 0u] = bfloat(acc.x * inv_l * g0);
    attn_out[out_off + 1u] = bfloat(acc.y * inv_l * g1);
}

// ============================================================================
// 9. Sparse MoE (`256` routed experts, top-8 softmax-over-top-k + shared expert)
// ============================================================================

// Parallel 64-core FP32 router logits GEMV (`M <= 16`, BF16 weights `[256, 2048]` -> FP32 `[M, 256]`).
// ZERO-SPILL scalar 4-row chunks -> 100% 64-core saturation at `C=1..16`!
// Grid: (n_experts / 4 = 64, 1, 1), TG: (128, 1, 1) (4 simdgroups = 4 experts/TG)
kernel void q4_moe_route_logits(
    const device bfloat* x [[buffer(0)]],        // [rows, 2048]
    const device bfloat* router_w [[buffer(1)]], // [256, 2048] BF16
    device float* logits_out [[buffer(2)]],      // [rows, 256] FP32
    constant Q4MoeRouteParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint e = tg_id * 4u + sg_id;
    if (e >= p.n_experts) return;
    const uint H = p.hidden_size; // 2048
    const uint M = p.rows;
    const device bfloat* wr = router_w + size_t(e) * size_t(H);

    if (M == 1u) {
        float acc = 0.0f;
        for (uint d = lane * 16u; d < H; d += 512u) {
            const device uint4* xp = (const device uint4*)(x + d);
            const device uint4* wp = (const device uint4*)(wr + d);
            const uint4 x0 = xp[0], x1 = xp[1], w0 = wp[0], w1 = wp[1];
            acc += dot(float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(w0.xy)))
                 + dot(float4(as_type<bfloat4>(x0.zw)), float4(as_type<bfloat4>(w0.zw)))
                 + dot(float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(w1.xy)))
                 + dot(float4(as_type<bfloat4>(x1.zw)), float4(as_type<bfloat4>(w1.zw)));
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) logits_out[e] = sum;
        return;
    }

    for (uint m0 = 0u; m0 < M; m0 += 4u) {
        const uint rem = min(4u, M - m0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const device bfloat* x0p = x + size_t(m0 + 0u) * size_t(H);
        const device bfloat* x1p = (rem > 1u) ? (x + size_t(m0 + 1u) * size_t(H)) : x0p;
        const device bfloat* x2p = (rem > 2u) ? (x + size_t(m0 + 2u) * size_t(H)) : x0p;
        const device bfloat* x3p = (rem > 3u) ? (x + size_t(m0 + 3u) * size_t(H)) : x0p;

        for (uint d = lane * 16u; d < H; d += 512u) {
            const device uint4* wp = (const device uint4*)(wr + d);
            const uint4 w0 = wp[0], w1 = wp[1];
            const float4 wf0 = float4(as_type<bfloat4>(w0.xy)), wf1 = float4(as_type<bfloat4>(w0.zw));
            const float4 wf2 = float4(as_type<bfloat4>(w1.xy)), wf3 = float4(as_type<bfloat4>(w1.zw));
            {
                const device uint4* xp = (const device uint4*)(x0p + d);
                const uint4 u0 = xp[0], u1 = xp[1];
                a0 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 1u) {
                const device uint4* xp = (const device uint4*)(x1p + d);
                const uint4 u0 = xp[0], u1 = xp[1];
                a1 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 2u) {
                const device uint4* xp = (const device uint4*)(x2p + d);
                const uint4 u0 = xp[0], u1 = xp[1];
                a2 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
            if (rem > 3u) {
                const device uint4* xp = (const device uint4*)(x3p + d);
                const uint4 u0 = xp[0], u1 = xp[1];
                a3 += dot(float4(as_type<bfloat4>(u0.xy)), wf0) + dot(float4(as_type<bfloat4>(u0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(u1.xy)), wf2) + dot(float4(as_type<bfloat4>(u1.zw)), wf3);
            }
        }
        const float s0 = simd_sum(a0);
        const float s1 = (rem > 1u) ? simd_sum(a1) : 0.0f;
        const float s2 = (rem > 2u) ? simd_sum(a2) : 0.0f;
        const float s3 = (rem > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            logits_out[size_t(m0 + 0u) * size_t(p.n_experts) + e] = s0;
            if (rem > 1u) logits_out[size_t(m0 + 1u) * size_t(p.n_experts) + e] = s1;
            if (rem > 2u) logits_out[size_t(m0 + 2u) * size_t(p.n_experts) + e] = s2;
            if (rem > 3u) logits_out[size_t(m0 + 3u) * size_t(p.n_experts) + e] = s3;
        }
    }
}

// Metal 4.0 NAX BF16 router logits GEMM (`M > 8`, `[M, 2048] @ [256, 2048]^T -> FP32 [M, 256]`)
// Grid: (n_experts / 32 = 8, (rows + 31) / 32, 1), TG: (128, 1, 1)
kernel void q4_moe_route_logits_nax(
    device bfloat* x [[buffer(0)]],
    device bfloat* router_w [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant Q4MoeRouteParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 64u;
    const uint m0 = tg_pos.y * BM;
    const uint n0 = tg_pos.x * BN;
    if (m0 >= p.rows || n0 >= p.n_experts) return;

    threadgroup bfloat As[BM * BK];
    threadgroup bfloat Bs[BN * BK];
    threadgroup float Cs[BM * BN];

    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;

    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(As, dextents<int, 2>(64, 32));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Bs, dextents<int, 2>(64, 32));
    auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(Cs, dextents<int, 2>(32, 32));

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto sA = tA.slice<64, 16>(0, int(sg_m * 16u));
    auto sB = tB.slice<64, 16>(0, int(sg_n * 16u));
    auto sC = tC.slice<16, 16>(int(sg_n * 16u), int(sg_m * 16u));
    auto cT = op.get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint lr = tid >> 2;
    const uint lc = (tid & 3u) * 16u;
    const uint gm = m0 + lr;
    const uint gn = n0 + lr;

    for (uint k0 = 0u; k0 < p.hidden_size; k0 += BK) {
        threadgroup uint4* ad = (threadgroup uint4*)(As + lr * BK + lc);
        if (gm < p.rows) {
            const device uint4* xp = (const device uint4*)(x + size_t(gm) * size_t(p.hidden_size) + k0 + lc);
            ad[0] = xp[0]; ad[1] = xp[1];
        } else {
            ad[0] = uint4(0u); ad[1] = uint4(0u);
        }
        threadgroup uint4* bd = (threadgroup uint4*)(Bs + lr * BK + lc);
        if (gn < p.n_experts) {
            const device uint4* wp = (const device uint4*)(router_w + size_t(gn) * size_t(p.hidden_size) + k0 + lc);
            bd[0] = wp[0]; bd[1] = wp[1];
        } else {
            bd[0] = uint4(0u); bd[1] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(sA, sB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cT.store(sC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint rm = idx >> 5;
        const uint rn = idx & 31u;
        if (m0 + rm < p.rows && n0 + rn < p.n_experts) {
            logits_out[size_t(m0 + rm) * size_t(p.n_experts) + (n0 + rn)] = Cs[idx];
        }
    }
}

// Parallel 256-thread exact top-8 selection + softmax OVER top-8 logits (deterministic lowest-ID tie-break!)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void q4_moe_route_select(
    const device float* logits_in [[buffer(0)]], // [rows, 256] FP32
    device uint32_t* topk_idx [[buffer(1)]],     // [rows, 8]
    device float* topk_w [[buffer(2)]],          // [rows, 8]
    constant Q4MoeRouteParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    float val = (tid < p.n_experts) ? logits_in[size_t(row) * size_t(p.n_experts) + tid] : -INFINITY;

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    threadgroup float picked_v[8];
    threadgroup uint32_t picked_i[8];

    for (uint k = 0u; k < p.top_k; ++k) {
        float lv = val;
        uint32_t li = tid;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(lv, off);
            const uint32_t oi = simd_shuffle_xor(li, off);
            if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
        }
        if (lane == 0u) { sg_v[sg_id] = lv; sg_i[sg_id] = li; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float bv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            uint32_t bi = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            #pragma unroll
            for (uint off = 4u; off > 0u; off >>= 1u) {
                const float ov = simd_shuffle_xor(bv, off);
                const uint32_t oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                picked_v[k] = bv;
                picked_i[k] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == picked_i[k]) val = -INFINITY;
    }

    if (tid == 0u) {
        const float max_v = picked_v[0];
        float sum_e = 0.0f;
        float ev[8];
        for (uint k = 0u; k < p.top_k; ++k) {
            ev[k] = metal::exp(picked_v[k] - max_v);
            sum_e += ev[k];
        }
        const float inv_s = 1.0f / sum_e;
        device uint32_t* out_i = topk_idx + size_t(row) * size_t(p.top_k);
        device float* out_w = topk_w + size_t(row) * size_t(p.top_k);
        for (uint k = 0u; k < p.top_k; ++k) {
            out_i[k] = picked_i[k];
            out_w[k] = ev[k] * inv_s;
        }
    }
}

// Legacy single-TG FP32 router GEMV + exact top-8 + softmax OVER top-8 logits (kept for unit tests).
// Grid: (rows, 1, 1), TG: (256, 1, 1) (1 thread per expert = 256!)
kernel void q4_moe_route(
    const device bfloat* x [[buffer(0)]],        // [rows, 2048]
    const device bfloat* router_w [[buffer(1)]], // [256, 2048] BF16
    device uint32_t* topk_idx [[buffer(2)]],     // [rows, 8]
    device float* topk_w [[buffer(3)]],          // [rows, 8]
    constant Q4MoeRouteParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size; // 2048
    const device bfloat* xr = x + size_t(row) * size_t(H);
    const device bfloat* wr = router_w + size_t(tid) * size_t(H);

    // Load x[2048] into threadgroup memory (8 KiB) for 256-way reuse
    threadgroup float s_x[2048];
    for (uint d = tid; d < H; d += 256u) {
        s_x[d] = float(xr[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float logit = -INFINITY;
    if (tid < p.n_experts) {
        float acc = 0.0f;
        for (uint d = 0u; d < H; d += 4u) {
            const float4 xv = *(const threadgroup float4*)(s_x + d);
            const float4 wv = float4(float(wr[d]), float(wr[d + 1u]), float(wr[d + 2u]), float(wr[d + 3u]));
            acc += dot(xv, wv);
        }
        logit = acc;
    }

    threadgroup float s_logits[256];
    s_logits[tid] = logit;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 picks exact top-8 (256 elements -> tiny ~2K ops, 100% deterministic tie-break!)
    if (tid == 0u) {
        float best_v[8];
        uint32_t best_i[8];
        for (uint k = 0; k < p.top_k; ++k) {
            float bv = -INFINITY;
            uint32_t bi = 0u;
            for (uint e = 0u; e < p.n_experts; ++e) {
                const float v = s_logits[e];
                if (v > bv) {
                    bv = v;
                    bi = e;
                }
            }
            best_v[k] = bv;
            best_i[k] = bi;
            s_logits[bi] = -INFINITY;
        }
        // Softmax OVER top-k logits
        const float max_v = best_v[0];
        float sum_e = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            best_v[k] = metal::exp(best_v[k] - max_v);
            sum_e += best_v[k];
        }
        const float inv_s = 1.0f / sum_e;
        device uint32_t* out_i = topk_idx + size_t(row) * size_t(p.top_k);
        device float* out_w = topk_w + size_t(row) * size_t(p.top_k);
        for (uint k = 0; k < p.top_k; ++k) {
            out_i[k] = best_i[k];
            out_w[k] = best_v[k] * inv_s;
        }
    }
}

// Fused MoE W13 (gate_proj + up_proj stacked [E, 2*I, H] where 0..I-1 = gate, I..2I-1 = up) + SwiGLU!
// `act_out`: [rows, top_k, I] BF16
// Grid: (I / 4 = 128, rows * top_k, 1), TG: (128, 1, 1) (4 simdgroups, each computes 1 `(gate, up)` pair!)
kernel void q4_moe_w13_act(
    const device bfloat* x [[buffer(0)]],         // [rows, 2048]
    const device uint32_t* topk_idx [[buffer(1)]],// [rows, 8]
    const device void* w13_w [[buffer(2)]],       // [256, 1024, H/8] u32 (Q4 gs=64) or [256, 1024, H] bf16
    const device bfloat* w13_sc [[buffer(3)]],    // [256, 1024, H/64] bf16
    const device bfloat* w13_bi [[buffer(4)]],    // [256, 1024, H/64] bf16
    device bfloat* act_out [[buffer(5)]],         // [rows, 8, 512]
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint i_col = tg_pos.x * 4u + sg_id;
    const uint rk = tg_pos.y;
    const uint row = rk / p.top_k;
    if (i_col >= p.inter_size || row >= p.rows) return;

    const uint exp_id = topk_idx[rk];
    const uint H = p.hidden_size; // 2048
    const uint I = p.inter_size;  // 512
    const device bfloat* xr = x + size_t(row) * size_t(H);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if (p.mode == 0u) {
        const size_t e_base = size_t(exp_id) * size_t(2u * I) * size_t(H);
        const device bfloat* wg = (const device bfloat*)w13_w + e_base + size_t(i_col) * size_t(H);
        const device bfloat* wu = (const device bfloat*)w13_w + e_base + size_t(I + i_col) * size_t(H);
        for (uint k0 = lane * 8u; k0 < H; k0 += 256u) {
            const uint4 xraw = *(const device uint4*)(xr + k0);
            const float4 x0 = float4(as_type<bfloat4>(xraw.xy));
            const float4 x1 = float4(as_type<bfloat4>(xraw.zw));
            const uint4 graw = *(const device uint4*)(wg + k0);
            const uint4 uraw = *(const device uint4*)(wu + k0);
            g_acc += dot(x0, float4(as_type<bfloat4>(graw.xy))) + dot(x1, float4(as_type<bfloat4>(graw.zw)));
            u_acc += dot(x0, float4(as_type<bfloat4>(uraw.xy))) + dot(x1, float4(as_type<bfloat4>(uraw.zw)));
        }
    } else {
        // Affine Q4 gs=64
        const uint w_row_stride = H >> 3;  // 256 u32
        const uint sb_row_stride = H >> 6; // 32 bf16
        const size_t ew_base = size_t(exp_id) * size_t(2u * I) * size_t(w_row_stride);
        const size_t esb_base = size_t(exp_id) * size_t(2u * I) * size_t(sb_row_stride);

        const device uint32_t* wg = (const device uint32_t*)w13_w + ew_base + size_t(i_col) * size_t(w_row_stride);
        const device uint32_t* wu = (const device uint32_t*)w13_w + ew_base + size_t(I + i_col) * size_t(w_row_stride);
        const device bfloat* scg = w13_sc + esb_base + size_t(i_col) * size_t(sb_row_stride);
        const device bfloat* big = w13_bi + esb_base + size_t(i_col) * size_t(sb_row_stride);
        const device bfloat* scu = w13_sc + esb_base + size_t(I + i_col) * size_t(sb_row_stride);
        const device bfloat* biu = w13_bi + esb_base + size_t(I + i_col) * size_t(sb_row_stride);

        for (uint k0 = lane * 8u; k0 < H; k0 += 256u) {
            const uint g = k0 >> 6;
            const uint4 xraw = *(const device uint4*)(xr + k0);
            const float4 x0 = float4(as_type<bfloat4>(xraw.xy));
            const float4 x1 = float4(as_type<bfloat4>(xraw.zw));

            const float sg = float(scg[g]), bg = float(big[g]);
            const uint32_t qg = wg[k0 >> 3];
            const float4 gf0 = float4(fma(float(qg & 0xFu), sg, bg), fma(float((qg >> 4) & 0xFu), sg, bg),
                                      fma(float((qg >> 8) & 0xFu), sg, bg), fma(float((qg >> 12) & 0xFu), sg, bg));
            const float4 gf1 = float4(fma(float((qg >> 16) & 0xFu), sg, bg), fma(float((qg >> 20) & 0xFu), sg, bg),
                                      fma(float((qg >> 24) & 0xFu), sg, bg), fma(float((qg >> 28) & 0xFu), sg, bg));
            g_acc += dot(x0, gf0) + dot(x1, gf1);

            const float su = float(scu[g]), bu = float(biu[g]);
            const uint32_t qu = wu[k0 >> 3];
            const float4 uf0 = float4(fma(float(qu & 0xFu), su, bu), fma(float((qu >> 4) & 0xFu), su, bu),
                                      fma(float((qu >> 8) & 0xFu), su, bu), fma(float((qu >> 12) & 0xFu), su, bu));
            const float4 uf1 = float4(fma(float((qu >> 16) & 0xFu), su, bu), fma(float((qu >> 20) & 0xFu), su, bu),
                                      fma(float((qu >> 24) & 0xFu), su, bu), fma(float((qu >> 28) & 0xFu), su, bu));
            u_acc += dot(x0, uf0) + dot(x1, uf1);
        }
    }

    const float g_sum = simd_sum(g_acc);
    const float u_sum = simd_sum(u_acc);
    if (lane == 0u) {
        act_out[size_t(rk) * size_t(I) + i_col] = bfloat(q4_silu(g_sum) * u_sum);
    }
}

// MoE W2 + weighted reduction across top-8 experts (deterministic k=0..7 order!)
// Grid: (H / 4 = 512, rows, 1), TG: (128, 1, 1)
kernel void q4_moe_w2_reduce(
    const device bfloat* act_in [[buffer(0)]],    // [rows, 8, 512]
    const device uint32_t* topk_idx [[buffer(1)]],// [rows, 8]
    const device float* topk_w [[buffer(2)]],     // [rows, 8]
    const device void* w2_w [[buffer(3)]],        // [256, 2048, 64] u32 (Q4 gs=64) or [256, 2048, 512] bf16
    const device bfloat* w2_sc [[buffer(4)]],     // [256, 2048, 8] bf16
    const device bfloat* w2_bi [[buffer(5)]],     // [256, 2048, 8] bf16
    device bfloat* moe_out [[buffer(6)]],         // [rows, 2048]
    constant Q4MoeParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint d_out = tg_pos.x * 4u + sg_id;
    const uint row = tg_pos.y;
    if (d_out >= p.hidden_size || row >= p.rows) return;

    const uint H = p.hidden_size; // 2048
    const uint I = p.inter_size;  // 512
    const uint w_row_stride = I >> 3;  // 64 u32
    const uint sb_row_stride = I >> 6; // 8 bf16

    float total = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint rk = row * p.top_k + k;
        const uint exp_id = topk_idx[rk];
        const float rw = topk_w[rk];
        const device bfloat* ar = act_in + size_t(rk) * size_t(I);

        float e_acc = 0.0f;
        if (p.mode == 0u) {
            const device bfloat* wr = (const device bfloat*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(I);
            for (uint j0 = lane * 8u; j0 < I; j0 += 256u) {
                const uint4 araw = *(const device uint4*)(ar + j0);
                const uint4 wraw = *(const device uint4*)(wr + j0);
                e_acc += dot(float4(as_type<bfloat4>(araw.xy)), float4(as_type<bfloat4>(wraw.xy))) +
                         dot(float4(as_type<bfloat4>(araw.zw)), float4(as_type<bfloat4>(wraw.zw)));
            }
        } else {
            const device uint32_t* wr = (const device uint32_t*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(w_row_stride);
            const device bfloat* scr = w2_sc + (size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride);
            const device bfloat* bir = w2_bi + (size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride);
            for (uint j0 = lane * 8u; j0 < I; j0 += 256u) {
                const uint g = j0 >> 6;
                const float sc = float(scr[g]), bi = float(bir[g]);
                const uint32_t qw = wr[j0 >> 3];
                const uint4 araw = *(const device uint4*)(ar + j0);
                const float4 wf0 = float4(fma(float(qw & 0xFu), sc, bi), fma(float((qw >> 4) & 0xFu), sc, bi),
                                          fma(float((qw >> 8) & 0xFu), sc, bi), fma(float((qw >> 12) & 0xFu), sc, bi));
                const float4 wf1 = float4(fma(float((qw >> 16) & 0xFu), sc, bi), fma(float((qw >> 20) & 0xFu), sc, bi),
                                          fma(float((qw >> 24) & 0xFu), sc, bi), fma(float((qw >> 28) & 0xFu), sc, bi));
                e_acc += dot(float4(as_type<bfloat4>(araw.xy)), wf0) +
                         dot(float4(as_type<bfloat4>(araw.zw)), wf1);
            }
        }
        const float e_sum = simd_sum(e_acc);
        total = fma(rw, e_sum, total);
    }

    if (lane == 0u) {
        moe_out[size_t(row) * size_t(H) + d_out] = bfloat(total);
    }
}

// Elementwise SwiGLU for shared expert (`out[i] = silu(gate[i]) * up[i]`)
kernel void q4_swiglu_bf16(
    const device bfloat* gate_in [[buffer(0)]],
    const device bfloat* up_in [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    out[gid] = bfloat(q4_silu(float(gate_in[gid])) * float(up_in[gid]));
}

// Add `sigmoid(shared_gate_raw[row]) * shared_out[row, d]` into `moe_out[row, d]`
kernel void q4_shared_gate_add(
    device bfloat* moe_out [[buffer(0)]],
    const device bfloat* shared_out [[buffer(1)]],
    const device bfloat* shared_gate_raw [[buffer(2)]], // [rows, 1]
    constant Q4SharedGateAddParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    const float g = q4_sigmoid(float(shared_gate_raw[row]));
    device bfloat* dst = moe_out + size_t(row) * size_t(p.hidden_size);
    const device bfloat* src = shared_out + size_t(row) * size_t(p.hidden_size);
    for (uint d = tid; d < p.hidden_size; d += 256u) {
        dst[d] = bfloat(fma(g, float(src[d]), float(dst[d])));
    }
}

// ============================================================================
// 10. Argmax over Vocabulary Logits (`[rows, 248320]`)
// ============================================================================

kernel void q4_argmax_rows(
    const device bfloat* logits [[buffer(0)]],
    device uint32_t* out_tokens [[buffer(1)]],
    constant Q4ArgmaxParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Grid: (rows, 1, 1), TG: (256, 1, 1)
    if (row >= p.rows) return;
    const device bfloat* lr = logits + size_t(row) * size_t(p.vocab_size);
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint v = tid; v < p.vocab_size; v += 256u) {
        const float val = float(lr[v]);
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    threadgroup float tg_v[256];
    threadgroup uint32_t tg_i[256];
    tg_v[tid] = best_v;
    tg_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float ov = tg_v[tid + stride];
            const uint32_t oi = tg_i[tid + stride];
            if (ov > tg_v[tid] || (ov == tg_v[tid] && oi < tg_i[tid])) {
                tg_v[tid] = ov;
                tg_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_tokens[row] = tg_i[0];
    }
}

// Two-Level Parallel Argmax (`inkmax-v6` style) over `V = 248,320` across ALL 64 GPU cores!
// Stage 1: Grid = (256, rows, 1), TG = (256, 1, 1) -> `partials_val [rows, 256]`, `partials_idx [rows, 256]`
kernel void q4_argmax_stage1(
    const device bfloat* logits [[buffer(0)]],
    device float* partials_val [[buffer(1)]],
    device uint32_t* partials_idx [[buffer(2)]],
    constant Q4ArgmaxParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 grid_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile = tg_pos.x;
    const uint row = tg_pos.y;
    const uint n_tiles = grid_tgs.x; // 256
    if (row >= p.rows || tile >= n_tiles) return;

    const device bfloat* lr = logits + size_t(row) * size_t(p.vocab_size);
    const uint chunk = (p.vocab_size + n_tiles - 1u) / n_tiles;
    const uint v0 = tile * chunk;
    const uint v1 = min(v0 + chunk, p.vocab_size);

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint v = v0 + tid; v < v1; v += 256u) {
        const float val = float(lr[v]);
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint32_t oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float bv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint32_t bi = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint off = 4u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint32_t oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            partials_val[size_t(row) * size_t(n_tiles) + tile] = bv;
            partials_idx[size_t(row) * size_t(n_tiles) + tile] = bi;
        }
    }
}

// Stage 2: Grid = (rows, 1, 1), TG = (256, 1, 1) -> deterministic final winner
kernel void q4_argmax_stage2(
    const device float* partials_val [[buffer(0)]],
    const device uint32_t* partials_idx [[buffer(1)]],
    device uint32_t* out_tokens [[buffer(2)]],
    constant Q4ArgmaxParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint n_tiles = 256u;
    float best_v = partials_val[size_t(row) * size_t(n_tiles) + tid];
    uint32_t best_i = partials_idx[size_t(row) * size_t(n_tiles) + tid];

    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const uint32_t oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg_id] = best_v; sg_i[sg_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float bv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        uint32_t bi = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (uint off = 4u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint32_t oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            out_tokens[row] = bi;
        }
    }
}

// ============================================================================
// 11. High-Throughput MoE (`inkmax-v6` recipe):
//     A) Decode / Small-Batch (`M <= 16`, C=1..16 & Speculative Verify):
//        - `q4_moe_decode_map`: deduplicates up to 128 (row, k) slots into compact
//          (expert, count, slots[]) entries once per layer!
//        - `q4_moe_w13_decode_shared`: 16-nibble `uint2` factored loads shared across rows!
//        - `q4_moe_w2_slot_shared`: slot-parallel W2 (`512 x unique_experts` TGs) +
//          weight sharing across rows -> deterministic parallel `q4_moe_sum_k`!
//     B) Large Batch / Prefill (`M > 16`, C=32..256 & 512..2048 Prefill):
//        - `q4_moe_build_tiles`: occupancy-aware mixed `BM = 32/64` tiles!
//        - `q4_moe_w13_nax` & `q4_moe_w2_nax`: ZERO `Cs`/`Cs_acc` SRAM spill,
//          double-buffered `Ws[2][64*64]`, register-resident cooperative tensors + hoisted `xsum`!
// ============================================================================

// Deduplicate `M * top_k <= 128` assignments into compact `(expert, count, slots[])` map (`M <= 16`).
// Grid: (1, 1, 1), TG: (128, 1, 1)
kernel void q4_moe_decode_map(
    const device uint32_t* topk_idx [[buffer(0)]],   // [rows, top_k]
    device Q4DecodeExpertMap* map_out [[buffer(1)]],
    constant Q4MoeParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint slot_count = p.rows * p.top_k; // <= 128
    threadgroup uint ids[128];
    threadgroup uint sg_counts[4];

    ids[tid] = (tid < slot_count) ? topk_idx[tid] : 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint exp_id = ids[tid];
    uint is_leader = (tid < slot_count) ? 1u : 0u;
    if (is_leader != 0u) {
        for (uint i = 0u; i < tid; ++i) {
            if (ids[i] == exp_id) { is_leader = 0u; break; }
        }
    }

    const uint prefix = simd_prefix_exclusive_sum(is_leader);
    const uint sg_sum = simd_sum(is_leader);
    if (lane == 0u) sg_counts[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        map_out->count = sg_counts[0] + sg_counts[1] + sg_counts[2] + sg_counts[3];
    }
    if (is_leader == 0u) return;

    uint base = prefix;
    for (uint s = 0u; s < sg_id; ++s) base += sg_counts[s];

    device Q4DecodeExpertEntry& ent = map_out->entries[base];
    uint n = 0u;
    for (uint i = tid; i < slot_count; ++i) {
        if (ids[i] == exp_id && n < 16u) {
            ent.slots[n++] = uint8_t(i);
        }
    }
    ent.expert = uint16_t(exp_id);
    ent.count = uint16_t(n);
}

// Weight-Sharing Decode / Small-Batch MoE W13 + SwiGLU (`M <= 16`):
// Loads each unique expert's gate & up Q4 weights ONCE (`uint2` = 16 nibbles/lane) across all matching rows!
// Grid: (I / 4 = 128, M * top_k, 1), TG: (128, 1, 1)
kernel void q4_moe_w13_decode_shared(
    const device bfloat* x [[buffer(0)]],             // [rows, 2048]
    const device Q4DecodeExpertMap* map [[buffer(1)]],
    const device void* w13_w [[buffer(2)]],           // [256, 1024, H/8] u32 or BF16
    const device bfloat* w13_sc [[buffer(3)]],        // [256, 1024, H/64] bf16
    const device bfloat* w13_bi [[buffer(4)]],        // [256, 1024, H/64] bf16
    device bfloat* act_out [[buffer(5)]],             // [rows * top_k, 512]
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint entry_idx = tg_pos.y;
    if (entry_idx >= map->count) return;
    const uint i_col = tg_pos.x * 4u + sg_id;
    const uint I = p.inter_size;
    if (i_col >= I) return;

    const device Q4DecodeExpertEntry& ent = map->entries[entry_idx];
    const uint exp_id = uint(ent.expert);
    const uint cnt = uint(ent.count);
    const uint H = p.hidden_size;

    if (cnt == 1u && (p.flags & 1u) == 0u) {
        const uint rk = uint(ent.slots[0]);
        const uint row = rk / p.top_k;
        const device bfloat* xr = x + size_t(row) * size_t(H);
        float g_acc = 0.0f, u_acc = 0.0f;

        if (p.mode == 0u) {
            const size_t e_base = size_t(exp_id) * size_t(2u * I) * size_t(H);
            const device bfloat* wg = (const device bfloat*)w13_w + e_base + size_t(i_col) * size_t(H);
            const device bfloat* wu = (const device bfloat*)w13_w + e_base + size_t(I + i_col) * size_t(H);
            for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
                const device uint4* xp = (const device uint4*)(xr + k0);
                const device uint4* gp = (const device uint4*)(wg + k0);
                const device uint4* up = (const device uint4*)(wu + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                const uint4 g0 = gp[0], g1 = gp[1], u0 = up[0], u1 = up[1];
                g_acc += dot(xf0, float4(as_type<bfloat4>(g0.xy))) + dot(xf1, float4(as_type<bfloat4>(g0.zw)))
                       + dot(xf2, float4(as_type<bfloat4>(g1.xy))) + dot(xf3, float4(as_type<bfloat4>(g1.zw)));
                u_acc += dot(xf0, float4(as_type<bfloat4>(u0.xy))) + dot(xf1, float4(as_type<bfloat4>(u0.zw)))
                       + dot(xf2, float4(as_type<bfloat4>(u1.xy))) + dot(xf3, float4(as_type<bfloat4>(u1.zw)));
            }
        } else {
            const uint w_row_stride = H >> 3;
            const uint sb_row_stride = H >> 6;
            const size_t e_w = size_t(exp_id) * size_t(2u * I) * size_t(w_row_stride);
            const size_t e_sb = size_t(exp_id) * size_t(2u * I) * size_t(sb_row_stride);
            const device uint32_t* wg = (const device uint32_t*)w13_w + e_w + size_t(i_col) * size_t(w_row_stride);
            const device uint32_t* wu = (const device uint32_t*)w13_w + e_w + size_t(I + i_col) * size_t(w_row_stride);
            const device bfloat* gsc = w13_sc + e_sb + size_t(i_col) * size_t(sb_row_stride);
            const device bfloat* gbi = w13_bi + e_sb + size_t(i_col) * size_t(sb_row_stride);
            const device bfloat* usc = w13_sc + e_sb + size_t(I + i_col) * size_t(sb_row_stride);
            const device bfloat* ubi = w13_bi + e_sb + size_t(I + i_col) * size_t(sb_row_stride);

            for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
                const uint g = k0 >> 6;
                const device uint4* xp = (const device uint4*)(xr + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);

                const uint2 qg = *(const device uint2*)(wg + (k0 >> 3));
                const uint2 qu = *(const device uint2*)(wu + (k0 >> 3));
                float gdot = dot(xf0, float4(float(qg.x & 0xFu), float((qg.x >> 4) & 0xFu), float((qg.x >> 8) & 0xFu), float((qg.x >> 12) & 0xFu)));
                gdot += dot(xf1, float4(float((qg.x >> 16) & 0xFu), float((qg.x >> 20) & 0xFu), float((qg.x >> 24) & 0xFu), float(qg.x >> 28)));
                gdot += dot(xf2, float4(float(qg.y & 0xFu), float((qg.y >> 4) & 0xFu), float((qg.y >> 8) & 0xFu), float((qg.y >> 12) & 0xFu)));
                gdot += dot(xf3, float4(float((qg.y >> 16) & 0xFu), float((qg.y >> 20) & 0xFu), float((qg.y >> 24) & 0xFu), float(qg.y >> 28)));
                g_acc = fma(gdot, float(gsc[g]), fma(xsum, float(gbi[g]), g_acc));

                float udot = dot(xf0, float4(float(qu.x & 0xFu), float((qu.x >> 4) & 0xFu), float((qu.x >> 8) & 0xFu), float((qu.x >> 12) & 0xFu)));
                udot += dot(xf1, float4(float((qu.x >> 16) & 0xFu), float((qu.x >> 20) & 0xFu), float((qu.x >> 24) & 0xFu), float(qu.x >> 28)));
                udot += dot(xf2, float4(float(qu.y & 0xFu), float((qu.y >> 4) & 0xFu), float((qu.y >> 8) & 0xFu), float((qu.y >> 12) & 0xFu)));
                udot += dot(xf3, float4(float((qu.y >> 16) & 0xFu), float((qu.y >> 20) & 0xFu), float((qu.y >> 24) & 0xFu), float(qu.y >> 28)));
                u_acc = fma(udot, float(usc[g]), fma(xsum, float(ubi[g]), u_acc));
            }
        }
        const float gs = simd_sum(g_acc);
        const float us = simd_sum(u_acc);
        if (lane == 0u) act_out[size_t(rk) * size_t(I) + i_col] = bfloat(q4_silu(gs) * us);
        return;
    }

    // Zero-spill shared-weight path (`cnt = 2..16`): processes 4 slots per chunk with scalar registers!
    // (At C=16 with 256 experts, 98%+ of active experts have cnt <= 4 -> single weight pass, ZERO spills!)
    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        const uint rem = min(4u, cnt - m0);
        const uint rk0 = uint(ent.slots[m0 + 0u]);
        const uint rk1 = (rem > 1u) ? uint(ent.slots[m0 + 1u]) : rk0;
        const uint rk2 = (rem > 2u) ? uint(ent.slots[m0 + 2u]) : rk0;
        const uint rk3 = (rem > 3u) ? uint(ent.slots[m0 + 3u]) : rk0;
        const device bfloat* x0p = x + size_t(rk0 / p.top_k) * size_t(H);
        const device bfloat* x1p = x + size_t(rk1 / p.top_k) * size_t(H);
        const device bfloat* x2p = x + size_t(rk2 / p.top_k) * size_t(H);
        const device bfloat* x3p = x + size_t(rk3 / p.top_k) * size_t(H);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        auto acc_gu = [&](const device bfloat* xr, uint k0,
                          float4 gf0, float4 gf1, float4 gf2, float4 gf3,
                          float4 uf0, float4 uf1, float4 uf2, float4 uf3,
                          thread float& ga, thread float& ua) {
            const device uint4* xp = (const device uint4*)(xr + k0);
            const uint4 x0 = xp[0], x1 = xp[1];
            const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
            const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
            ga += dot(xf0, gf0) + dot(xf1, gf1) + dot(xf2, gf2) + dot(xf3, gf3);
            ua += dot(xf0, uf0) + dot(xf1, uf1) + dot(xf2, uf2) + dot(xf3, uf3);
        };

        if (p.mode == 0u) {
            const size_t e_base = size_t(exp_id) * size_t(2u * I) * size_t(H);
            const device bfloat* wg = (const device bfloat*)w13_w + e_base + size_t(i_col) * size_t(H);
            const device bfloat* wu = (const device bfloat*)w13_w + e_base + size_t(I + i_col) * size_t(H);
            for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
                const uint4 gw0 = ((const device uint4*)(wg + k0))[0], gw1 = ((const device uint4*)(wg + k0))[1];
                const uint4 uw0 = ((const device uint4*)(wu + k0))[0], uw1 = ((const device uint4*)(wu + k0))[1];
                const float4 gf0 = float4(as_type<bfloat4>(gw0.xy)), gf1 = float4(as_type<bfloat4>(gw0.zw));
                const float4 gf2 = float4(as_type<bfloat4>(gw1.xy)), gf3 = float4(as_type<bfloat4>(gw1.zw));
                const float4 uf0 = float4(as_type<bfloat4>(uw0.xy)), uf1 = float4(as_type<bfloat4>(uw0.zw));
                const float4 uf2 = float4(as_type<bfloat4>(uw1.xy)), uf3 = float4(as_type<bfloat4>(uw1.zw));
                acc_gu(x0p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g0, u0);
                if (rem > 1u) acc_gu(x1p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g1, u1);
                if (rem > 2u) acc_gu(x2p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g2, u2);
                if (rem > 3u) acc_gu(x3p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g3, u3);
            }
        } else {
            const uint w_row_stride = H >> 3;
            const uint sb_row_stride = H >> 6;
            const size_t e_w = size_t(exp_id) * size_t(2u * I) * size_t(w_row_stride);
            const size_t e_sb = size_t(exp_id) * size_t(2u * I) * size_t(sb_row_stride);
            const device uint32_t* wg = (const device uint32_t*)w13_w + e_w + size_t(i_col) * size_t(w_row_stride);
            const device uint32_t* wu = (const device uint32_t*)w13_w + e_w + size_t(I + i_col) * size_t(w_row_stride);
            const device bfloat* gsc = w13_sc + e_sb + size_t(i_col) * size_t(sb_row_stride);
            const device bfloat* gbi = w13_bi + e_sb + size_t(i_col) * size_t(sb_row_stride);
            const device bfloat* usc = w13_sc + e_sb + size_t(I + i_col) * size_t(sb_row_stride);
            const device bfloat* ubi = w13_bi + e_sb + size_t(I + i_col) * size_t(sb_row_stride);

            for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
                const uint g = k0 >> 6;
                const float gs = float(gsc[g]), gb = float(gbi[g]);
                const float us = float(usc[g]), ub = float(ubi[g]);
                const uint2 qg = *(const device uint2*)(wg + (k0 >> 3));
                const uint2 qu = *(const device uint2*)(wu + (k0 >> 3));
                const float4 gf0 = fma(float4(float(qg.x & 0xFu), float((qg.x >> 4) & 0xFu), float((qg.x >> 8) & 0xFu), float((qg.x >> 12) & 0xFu)), gs, gb);
                const float4 gf1 = fma(float4(float((qg.x >> 16) & 0xFu), float((qg.x >> 20) & 0xFu), float((qg.x >> 24) & 0xFu), float(qg.x >> 28)), gs, gb);
                const float4 gf2 = fma(float4(float(qg.y & 0xFu), float((qg.y >> 4) & 0xFu), float((qg.y >> 8) & 0xFu), float((qg.y >> 12) & 0xFu)), gs, gb);
                const float4 gf3 = fma(float4(float((qg.y >> 16) & 0xFu), float((qg.y >> 20) & 0xFu), float((qg.y >> 24) & 0xFu), float(qg.y >> 28)), gs, gb);
                const float4 uf0 = fma(float4(float(qu.x & 0xFu), float((qu.x >> 4) & 0xFu), float((qu.x >> 8) & 0xFu), float((qu.x >> 12) & 0xFu)), us, ub);
                const float4 uf1 = fma(float4(float((qu.x >> 16) & 0xFu), float((qu.x >> 20) & 0xFu), float((qu.x >> 24) & 0xFu), float(qu.x >> 28)), us, ub);
                const float4 uf2 = fma(float4(float(qu.y & 0xFu), float((qu.y >> 4) & 0xFu), float((qu.y >> 8) & 0xFu), float((qu.y >> 12) & 0xFu)), us, ub);
                const float4 uf3 = fma(float4(float((qu.y >> 16) & 0xFu), float((qu.y >> 20) & 0xFu), float((qu.y >> 24) & 0xFu), float(qu.y >> 28)), us, ub);
                acc_gu(x0p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g0, u0);
                if (rem > 1u) acc_gu(x1p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g1, u1);
                if (rem > 2u) acc_gu(x2p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g2, u2);
                if (rem > 3u) acc_gu(x3p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g3, u3);
            }
        }
        auto emit_gu = [&](uint rk, float gs_v, float us_v) {
            if (lane == 0u) act_out[size_t(rk) * size_t(I) + i_col] = bfloat(q4_silu(gs_v) * us_v);
        };
        emit_gu(rk0, simd_sum(g0), simd_sum(u0));
        if (rem > 1u) emit_gu(rk1, simd_sum(g1), simd_sum(u1));
        if (rem > 2u) emit_gu(rk2, simd_sum(g2), simd_sum(u2));
        if (rem > 3u) emit_gu(rk3, simd_sum(g3), simd_sum(u3));
    }
}

// Slot-Parallel + Weight-Sharing Decode / Small-Batch MoE W2 (`M = 2..16`):
// 4 OUTPUT COLUMNS PER SIMDGROUP (`16` cols/TG -> 4x fewer TGs + 4x fewer `act_in` reads!)
// Grid: (H / 16 = 128, M * top_k, 1), TG: (128, 1, 1)
kernel void q4_moe_w2_slot_shared(
    const device bfloat* act_in [[buffer(0)]],        // [rows * top_k, 512]
    const device Q4DecodeExpertMap* map [[buffer(1)]],
    const device float* topk_w [[buffer(2)]],         // [rows * top_k]
    const device void* w2_w [[buffer(3)]],            // [256, 2048, I/8] u32 or BF16
    const device bfloat* w2_sc [[buffer(4)]],         // [256, 2048, I/64] bf16
    const device bfloat* w2_bi [[buffer(5)]],         // [256, 2048, I/64] bf16
    device bfloat* partial_out [[buffer(6)]],         // [rows * top_k, 2048]
    constant Q4MoeParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint entry_idx = tg_pos.y;
    if (entry_idx >= map->count) return;
    const uint d_base = tg_pos.x * 16u + sg_id * 4u;
    const uint H = p.hidden_size;
    if (d_base >= H) return;

    const device Q4DecodeExpertEntry& ent = map->entries[entry_idx];
    const uint exp_id = uint(ent.expert);
    const uint cnt = uint(ent.count);
    const uint I = p.inter_size; // 512 -> 1 iteration per lane!
    const uint k0 = lane * 16u;
    const uint w_row_stride = I >> 3;
    const uint sb_row_stride = I >> 6;
    const uint g = k0 >> 6;

    if (cnt == 1u && I <= 512u && (p.flags & 1u) == 0u) {
        // Fast 1-slot path: load `act_in[rk]` ONCE and dot against ALL 4 output columns!
        const uint rk = uint(ent.slots[0]);
        const float rw = topk_w[rk];
        float4 af0 = float4(0.0f), af1 = float4(0.0f), af2 = float4(0.0f), af3 = float4(0.0f);
        float asum = 0.0f;
        if (k0 < I) {
            const device uint4* ap = (const device uint4*)(act_in + size_t(rk) * size_t(I) + k0);
            const uint4 a0 = ap[0], a1 = ap[1];
            af0 = float4(as_type<bfloat4>(a0.xy)); af1 = float4(as_type<bfloat4>(a0.zw));
            af2 = float4(as_type<bfloat4>(a1.xy)); af3 = float4(as_type<bfloat4>(a1.zw));
            const float4 as4 = (af0 + af1) + (af2 + af3);
            asum = (as4.x + as4.y) + (as4.z + as4.w);
        }
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            const uint d_out = d_base + c;
            if (d_out >= H) break;
            float acc = 0.0f;
            if (k0 < I) {
                if (p.mode == 0u) {
                    const device uint4* wp = (const device uint4*)((const device bfloat*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(I) + k0);
                    const uint4 w0 = wp[0], w1 = wp[1];
                    acc = dot(af0, float4(as_type<bfloat4>(w0.xy))) + dot(af1, float4(as_type<bfloat4>(w0.zw)))
                        + dot(af2, float4(as_type<bfloat4>(w1.xy))) + dot(af3, float4(as_type<bfloat4>(w1.zw)));
                } else {
                    const float sc = float(w2_sc[(size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride) + g]);
                    const float bi = float(w2_bi[(size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride) + g]);
                    const uint2 qw = *(const device uint2*)((const device uint32_t*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(w_row_stride) + (k0 >> 3));
                    float qdot = dot(af0, float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)));
                    qdot += dot(af1, float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)));
                    qdot += dot(af2, float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)));
                    qdot += dot(af3, float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)));
                    acc = fma(qdot, sc, asum * bi);
                }
            }
            const float sum = simd_sum(acc);
            if (lane == 0u) partial_out[size_t(rk) * size_t(H) + d_out] = bfloat(sum * rw);
        }
        return;
    }

    // Multi-slot path (`cnt >= 2`): for each of the 4 columns, load weights ONCE & stream all `cnt` slots!
    for (uint c = 0u; c < 4u; ++c) {
        const uint d_out = d_base + c;
        if (d_out >= H) break;
        float4 wf0 = float4(0.0f), wf1 = float4(0.0f), wf2 = float4(0.0f), wf3 = float4(0.0f);
        if (k0 < I) {
            if (p.mode == 0u) {
                const device uint4* wp = (const device uint4*)((const device bfloat*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(I) + k0);
                const uint4 w0 = wp[0], w1 = wp[1];
                wf0 = float4(as_type<bfloat4>(w0.xy)); wf1 = float4(as_type<bfloat4>(w0.zw));
                wf2 = float4(as_type<bfloat4>(w1.xy)); wf3 = float4(as_type<bfloat4>(w1.zw));
            } else {
                const float sc = float(w2_sc[(size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride) + g]);
                const float bi = float(w2_bi[(size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride) + g]);
                const uint2 qw = *(const device uint2*)((const device uint32_t*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(w_row_stride) + (k0 >> 3));
                wf0 = fma(float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)), sc, bi);
                wf1 = fma(float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)), sc, bi);
                wf2 = fma(float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)), sc, bi);
                wf3 = fma(float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)), sc, bi);
            }
        }
        for (uint m = 0u; m < cnt; ++m) {
            const uint rk = uint(ent.slots[m]);
            float acc = 0.0f;
            if (k0 < I) {
                const device uint4* ap = (const device uint4*)(act_in + size_t(rk) * size_t(I) + k0);
                const uint4 a0 = ap[0], a1 = ap[1];
                acc = dot(float4(as_type<bfloat4>(a0.xy)), wf0) + dot(float4(as_type<bfloat4>(a0.zw)), wf1)
                    + dot(float4(as_type<bfloat4>(a1.xy)), wf2) + dot(float4(as_type<bfloat4>(a1.zw)), wf3);
            }
            const float sum = simd_sum(acc);
            if (lane == 0u) partial_out[size_t(rk) * size_t(H) + d_out] = bfloat(sum * topk_w[rk]);
        }
    }
}

// Fast `M == 1` Direct MoE W13 + SwiGLU (ZERO `q4_moe_decode_map` overhead!)
// Grid: (I / 4 = 128, top_k = 8, 1), TG: (128, 1, 1)
kernel void q4_moe_w13_m1(
    const device bfloat* x [[buffer(0)]],             // [1, 2048]
    const device uint32_t* topk_idx [[buffer(1)]],    // [8]
    const device void* w13_w [[buffer(2)]],           // [256, 1024, H/8] u32 or BF16
    const device bfloat* w13_sc [[buffer(3)]],        // [256, 1024, H/64] bf16
    const device bfloat* w13_bi [[buffer(4)]],        // [256, 1024, H/64] bf16
    device bfloat* act_out [[buffer(5)]],             // [8, 512]
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint k = tg_pos.y;
    const uint i_col = tg_pos.x * 4u + sg_id;
    const uint I = p.inter_size;
    if (k >= p.top_k || i_col >= I) return;
    const uint exp_id = topk_idx[k];
    const uint H = p.hidden_size;
    float g_acc = 0.0f, u_acc = 0.0f;

    if (p.mode == 0u) {
        const size_t e_base = size_t(exp_id) * size_t(2u * I) * size_t(H);
        const device bfloat* wg = (const device bfloat*)w13_w + e_base + size_t(i_col) * size_t(H);
        const device bfloat* wu = (const device bfloat*)w13_w + e_base + size_t(I + i_col) * size_t(H);
        for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
            const device uint4* xp = (const device uint4*)(x + k0);
            const device uint4* gp = (const device uint4*)(wg + k0);
            const device uint4* up = (const device uint4*)(wu + k0);
            const uint4 x0 = xp[0], x1 = xp[1];
            const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
            const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
            const uint4 g0 = gp[0], g1 = gp[1], u0 = up[0], u1 = up[1];
            g_acc += dot(xf0, float4(as_type<bfloat4>(g0.xy))) + dot(xf1, float4(as_type<bfloat4>(g0.zw)))
                   + dot(xf2, float4(as_type<bfloat4>(g1.xy))) + dot(xf3, float4(as_type<bfloat4>(g1.zw)));
            u_acc += dot(xf0, float4(as_type<bfloat4>(u0.xy))) + dot(xf1, float4(as_type<bfloat4>(u0.zw)))
                   + dot(xf2, float4(as_type<bfloat4>(u1.xy))) + dot(xf3, float4(as_type<bfloat4>(u1.zw)));
        }
    } else {
        const uint w_row_stride = H >> 3;
        const uint sb_row_stride = H >> 6;
        const size_t e_w = size_t(exp_id) * size_t(2u * I) * size_t(w_row_stride);
        const size_t e_sb = size_t(exp_id) * size_t(2u * I) * size_t(sb_row_stride);
        const device uint32_t* wg = (const device uint32_t*)w13_w + e_w + size_t(i_col) * size_t(w_row_stride);
        const device uint32_t* wu = (const device uint32_t*)w13_w + e_w + size_t(I + i_col) * size_t(w_row_stride);
        const device bfloat* gsc = w13_sc + e_sb + size_t(i_col) * size_t(sb_row_stride);
        const device bfloat* gbi = w13_bi + e_sb + size_t(i_col) * size_t(sb_row_stride);
        const device bfloat* usc = w13_sc + e_sb + size_t(I + i_col) * size_t(sb_row_stride);
        const device bfloat* ubi = w13_bi + e_sb + size_t(I + i_col) * size_t(sb_row_stride);

        for (uint k0 = lane * 16u; k0 < H; k0 += 512u) {
            const uint g = k0 >> 6;
            const device uint4* xp = (const device uint4*)(x + k0);
            const uint4 x0 = xp[0], x1 = xp[1];
            const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
            const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
            const float4 xs = (xf0 + xf1) + (xf2 + xf3);
            const float xsum = (xs.x + xs.y) + (xs.z + xs.w);

            const uint2 qg = *(const device uint2*)(wg + (k0 >> 3));
            const uint2 qu = *(const device uint2*)(wu + (k0 >> 3));
            float gdot = dot(xf0, float4(float(qg.x & 0xFu), float((qg.x >> 4) & 0xFu), float((qg.x >> 8) & 0xFu), float((qg.x >> 12) & 0xFu)));
            gdot += dot(xf1, float4(float((qg.x >> 16) & 0xFu), float((qg.x >> 20) & 0xFu), float((qg.x >> 24) & 0xFu), float(qg.x >> 28)));
            gdot += dot(xf2, float4(float(qg.y & 0xFu), float((qg.y >> 4) & 0xFu), float((qg.y >> 8) & 0xFu), float((qg.y >> 12) & 0xFu)));
            gdot += dot(xf3, float4(float((qg.y >> 16) & 0xFu), float((qg.y >> 20) & 0xFu), float((qg.y >> 24) & 0xFu), float(qg.y >> 28)));
            g_acc = fma(gdot, float(gsc[g]), fma(xsum, float(gbi[g]), g_acc));

            float udot = dot(xf0, float4(float(qu.x & 0xFu), float((qu.x >> 4) & 0xFu), float((qu.x >> 8) & 0xFu), float((qu.x >> 12) & 0xFu)));
            udot += dot(xf1, float4(float((qu.x >> 16) & 0xFu), float((qu.x >> 20) & 0xFu), float((qu.x >> 24) & 0xFu), float(qu.x >> 28)));
            udot += dot(xf2, float4(float(qu.y & 0xFu), float((qu.y >> 4) & 0xFu), float((qu.y >> 8) & 0xFu), float((qu.y >> 12) & 0xFu)));
            udot += dot(xf3, float4(float((qu.y >> 16) & 0xFu), float((qu.y >> 20) & 0xFu), float((qu.y >> 24) & 0xFu), float(qu.y >> 28)));
            u_acc = fma(udot, float(usc[g]), fma(xsum, float(ubi[g]), u_acc));
        }
    }
    const float gs = simd_sum(g_acc);
    const float us = simd_sum(u_acc);
    if (lane == 0u) act_out[size_t(k) * size_t(I) + i_col] = bfloat(q4_silu(gs) * us);
}

// Fast `M == 1` Fused MoE W2 + Weighted Sum across all `top_k = 8` experts in 1 kernel!
// Eliminates 4,096 tiny 1-iter TGs + `moe_partial_out_buf` traffic + `q4_moe_sum_k` (-40 dispatches)!
// Grid: (H / 4 = 512, 1, 1), TG: (128, 1, 1) (512 TGs = 8 full waves on 64 cores!)
kernel void q4_moe_w2_m1_fused(
    const device bfloat* act_in [[buffer(0)]],        // [8, 512]
    const device uint32_t* topk_idx [[buffer(1)]],    // [8]
    const device float* topk_w [[buffer(2)]],         // [8]
    const device void* w2_w [[buffer(3)]],            // [256, 2048, I/8] u32 or BF16
    const device bfloat* w2_sc [[buffer(4)]],         // [256, 2048, I/64] bf16
    const device bfloat* w2_bi [[buffer(5)]],         // [256, 2048, I/64] bf16
    device bfloat* out [[buffer(6)]],                 // [1, 2048]
    constant Q4MoeParams& p [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint d_out = tg_id * 4u + sg_id;
    const uint H = p.hidden_size;
    if (d_out >= H) return;
    const uint I = p.inter_size; // 512
    const uint w_row_stride = I >> 3;
    const uint sb_row_stride = I >> 6;
    float total = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint exp_id = topk_idx[k];
        const float rw = topk_w[k];
        const device bfloat* ar = act_in + size_t(k) * size_t(I);
        float acc = 0.0f;
        if (p.mode == 0u) {
            const device bfloat* wr = (const device bfloat*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(I);
            for (uint k0 = lane * 16u; k0 < I; k0 += 512u) {
                const device uint4* ap = (const device uint4*)(ar + k0);
                const device uint4* wp = (const device uint4*)(wr + k0);
                const uint4 a0 = ap[0], a1 = ap[1], w0 = wp[0], w1 = wp[1];
                acc += dot(float4(as_type<bfloat4>(a0.xy)), float4(as_type<bfloat4>(w0.xy)))
                     + dot(float4(as_type<bfloat4>(a0.zw)), float4(as_type<bfloat4>(w0.zw)))
                     + dot(float4(as_type<bfloat4>(a1.xy)), float4(as_type<bfloat4>(w1.xy)))
                     + dot(float4(as_type<bfloat4>(a1.zw)), float4(as_type<bfloat4>(w1.zw)));
            }
        } else {
            const device uint32_t* wr = (const device uint32_t*)w2_w + (size_t(exp_id) * size_t(H) + d_out) * size_t(w_row_stride);
            const device bfloat* scr = w2_sc + (size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride);
            const device bfloat* bir = w2_bi + (size_t(exp_id) * size_t(H) + d_out) * size_t(sb_row_stride);
            for (uint k0 = lane * 16u; k0 < I; k0 += 512u) {
                const uint g = k0 >> 6;
                const device uint4* ap = (const device uint4*)(ar + k0);
                const uint4 a0 = ap[0], a1 = ap[1];
                const float4 af0 = float4(as_type<bfloat4>(a0.xy)), af1 = float4(as_type<bfloat4>(a0.zw));
                const float4 af2 = float4(as_type<bfloat4>(a1.xy)), af3 = float4(as_type<bfloat4>(a1.zw));
                const float4 as4 = (af0 + af1) + (af2 + af3);
                const float asum = (as4.x + as4.y) + (as4.z + as4.w);
                const uint2 qw = *(const device uint2*)(wr + (k0 >> 3));
                float qdot = dot(af0, float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)));
                qdot += dot(af1, float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)));
                qdot += dot(af2, float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)));
                qdot += dot(af3, float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)));
                acc = fma(qdot, float(scr[g]), fma(asum, float(bir[g]), acc));
            }
        }
        total = fma(rw, simd_sum(acc), total);
    }
    if (lane == 0u) out[d_out] = bfloat(total);
}

// Fused Shared Expert Pass 1 (`M <= 16`): `gate` + `up` + `SwiGLU` + `shared_expert_gate` in ONE dispatch!
// Replaces 4 separate dispatches (`shared_gate`, `shared_up`, `shared_expert_gate`, `swiglu`) with 1!
// Grid: (N / 4 = 128, 1, 1) -> EXACT 2 waves on 64 cores! TG: (128, 1, 1)
kernel void q4_shared_gu_swiglu(
    const device bfloat* x [[buffer(0)]],             // [M, 2048]
    const device void* g_w [[buffer(1)]],             // [512, 2048] Q8 gs=64/128 or BF16
    const device bfloat* g_sc [[buffer(2)]],
    const device bfloat* g_bi [[buffer(3)]],
    const device void* u_w [[buffer(4)]],             // [512, 2048] Q8 gs=64/128 or BF16
    const device bfloat* u_sc [[buffer(5)]],
    const device bfloat* u_bi [[buffer(6)]],
    const device bfloat* sh_gate_w [[buffer(7)]],     // [1, 2048] Q4/Q8/BF16 (mode in p._pad0)
    device bfloat* act_out [[buffer(8)]],             // [M, 512]
    device bfloat* sh_gate_out [[buffer(9)]],         // [M] raw gate logit
    constant Q4QmmParams& p [[buffer(10)]],           // M <= 16, N = 512, K = 2048, mode = shared_gate.mode, _pad0 = sh_gate.mode
    const device bfloat* sh_gate_sc [[buffer(11)]],
    const device bfloat* sh_gate_bi [[buffer(12)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint M = p.M;
    const uint N = p.N; // 512
    const uint K = p.K; // 2048
    const uint n = tg_id * 4u + sg_id;

    if (n < N) {
        if (M == 1u && (p.flags & 1u) == 0u) {
            float g_acc = 0.0f, u_acc = 0.0f;
            if (p.mode == 0u) {
                const device bfloat* wg = (const device bfloat*)g_w + size_t(n) * size_t(K);
                const device bfloat* wu = (const device bfloat*)u_w + size_t(n) * size_t(K);
                for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                    const device uint4* xp = (const device uint4*)(x + k0);
                    const uint4 x0 = xp[0], x1 = xp[1];
                    const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                    const uint4 gw0 = ((const device uint4*)(wg + k0))[0], gw1 = ((const device uint4*)(wg + k0))[1];
                    const uint4 uw0 = ((const device uint4*)(wu + k0))[0], uw1 = ((const device uint4*)(wu + k0))[1];
                    g_acc += dot(xf0, float4(as_type<bfloat4>(gw0.xy))) + dot(xf1, float4(as_type<bfloat4>(gw0.zw)))
                           + dot(xf2, float4(as_type<bfloat4>(gw1.xy))) + dot(xf3, float4(as_type<bfloat4>(gw1.zw)));
                    u_acc += dot(xf0, float4(as_type<bfloat4>(uw0.xy))) + dot(xf1, float4(as_type<bfloat4>(uw0.zw)))
                           + dot(xf2, float4(as_type<bfloat4>(uw1.xy))) + dot(xf3, float4(as_type<bfloat4>(uw1.zw)));
                }
            } else if (p.mode == 5u) {
                const uint sb_st = K >> 6;
                const device uint32_t* wg = (const device uint32_t*)g_w + size_t(n) * size_t(K >> 3);
                const device uint32_t* wu = (const device uint32_t*)u_w + size_t(n) * size_t(K >> 3);
                const device bfloat* gscr = g_sc + size_t(n) * size_t(sb_st);
                const device bfloat* gbir = g_bi + size_t(n) * size_t(sb_st);
                const device bfloat* uscr = u_sc + size_t(n) * size_t(sb_st);
                const device bfloat* ubir = u_bi + size_t(n) * size_t(sb_st);
                for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                    const uint g = k0 >> 6;
                    const device uint4* xp = (const device uint4*)(x + k0);
                    const uint4 x0 = xp[0], x1 = xp[1];
                    const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                    const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    const uint2 qg = *(const device uint2*)(wg + (k0 >> 3));
                    const uint2 qu = *(const device uint2*)(wu + (k0 >> 3));
                    float gdot = dot(xf0, float4(float(qg.x & 0xFu), float((qg.x >> 4) & 0xFu), float((qg.x >> 8) & 0xFu), float((qg.x >> 12) & 0xFu)));
                    gdot += dot(xf1, float4(float((qg.x >> 16) & 0xFu), float((qg.x >> 20) & 0xFu), float((qg.x >> 24) & 0xFu), float(qg.x >> 28)));
                    gdot += dot(xf2, float4(float(qg.y & 0xFu), float((qg.y >> 4) & 0xFu), float((qg.y >> 8) & 0xFu), float((qg.y >> 12) & 0xFu)));
                    gdot += dot(xf3, float4(float((qg.y >> 16) & 0xFu), float((qg.y >> 20) & 0xFu), float((qg.y >> 24) & 0xFu), float(qg.y >> 28)));
                    g_acc = fma(gdot, float(gscr[g]), fma(xsum, float(gbir[g]), g_acc));
                    float udot = dot(xf0, float4(float(qu.x & 0xFu), float((qu.x >> 4) & 0xFu), float((qu.x >> 8) & 0xFu), float((qu.x >> 12) & 0xFu)));
                    udot += dot(xf1, float4(float((qu.x >> 16) & 0xFu), float((qu.x >> 20) & 0xFu), float((qu.x >> 24) & 0xFu), float(qu.x >> 28)));
                    udot += dot(xf2, float4(float(qu.y & 0xFu), float((qu.y >> 4) & 0xFu), float((qu.y >> 8) & 0xFu), float((qu.y >> 12) & 0xFu)));
                    udot += dot(xf3, float4(float((qu.y >> 16) & 0xFu), float((qu.y >> 20) & 0xFu), float((qu.y >> 24) & 0xFu), float(qu.y >> 28)));
                    u_acc = fma(udot, float(uscr[g]), fma(xsum, float(ubir[g]), u_acc));
                }
            } else {
                const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
                const uint sb_st = K >> gs_shift;
                const device uint32_t* wg = (const device uint32_t*)g_w + size_t(n) * size_t(K >> 2);
                const device uint32_t* wu = (const device uint32_t*)u_w + size_t(n) * size_t(K >> 2);
                const device bfloat* gscr = g_sc + size_t(n) * size_t(sb_st);
                const device bfloat* gbir = g_bi + size_t(n) * size_t(sb_st);
                const device bfloat* uscr = u_sc + size_t(n) * size_t(sb_st);
                const device bfloat* ubir = u_bi + size_t(n) * size_t(sb_st);
                for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                    const uint g = k0 >> gs_shift;
                    const device uint4* xp = (const device uint4*)(x + k0);
                    const uint4 x0 = xp[0], x1 = xp[1];
                    const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                    const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                    const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                    const uint4 qg = *(const device uint4*)(wg + (k0 >> 2));
                    const uint4 qu = *(const device uint4*)(wu + (k0 >> 2));
                    float gdot = dot(xf0, float4(float(qg.x & 0xFFu), float((qg.x >> 8) & 0xFFu), float((qg.x >> 16) & 0xFFu), float(qg.x >> 24)));
                    gdot += dot(xf1, float4(float(qg.y & 0xFFu), float((qg.y >> 8) & 0xFFu), float((qg.y >> 16) & 0xFFu), float(qg.y >> 24)));
                    gdot += dot(xf2, float4(float(qg.z & 0xFFu), float((qg.z >> 8) & 0xFFu), float((qg.z >> 16) & 0xFFu), float(qg.z >> 24)));
                    gdot += dot(xf3, float4(float(qg.w & 0xFFu), float((qg.w >> 8) & 0xFFu), float((qg.w >> 16) & 0xFFu), float(qg.w >> 24)));
                    g_acc = fma(gdot, float(gscr[g]), fma(xsum, float(gbir[g]), g_acc));
                    float udot = dot(xf0, float4(float(qu.x & 0xFFu), float((qu.x >> 8) & 0xFFu), float((qu.x >> 16) & 0xFFu), float(qu.x >> 24)));
                    udot += dot(xf1, float4(float(qu.y & 0xFFu), float((qu.y >> 8) & 0xFFu), float((qu.y >> 16) & 0xFFu), float(qu.y >> 24)));
                    udot += dot(xf2, float4(float(qu.z & 0xFFu), float((qu.z >> 8) & 0xFFu), float((qu.z >> 16) & 0xFFu), float(qu.z >> 24)));
                    udot += dot(xf3, float4(float(qu.w & 0xFFu), float((qu.w >> 8) & 0xFFu), float((qu.w >> 16) & 0xFFu), float(qu.w >> 24)));
                    u_acc = fma(udot, float(uscr[g]), fma(xsum, float(ubir[g]), u_acc));
                }
            }
            const float gs = simd_sum(g_acc);
            const float us = simd_sum(u_acc);
            if (lane == 0u) act_out[n] = bfloat(q4_silu(float(bfloat(gs))) * float(bfloat(us)));
        } else {
            // Zero-spill 4-row scalar chunks for `M = 2..16`!
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_st = K >> gs_shift;
            for (uint m0 = 0u; m0 < M; m0 += 4u) {
                const uint rem = min(4u, M - m0);
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                const device bfloat* x0p = x + size_t(m0 + 0u) * size_t(K);
                const device bfloat* x1p = (rem > 1u) ? (x + size_t(m0 + 1u) * size_t(K)) : x0p;
                const device bfloat* x2p = (rem > 2u) ? (x + size_t(m0 + 2u) * size_t(K)) : x0p;
                const device bfloat* x3p = (rem > 3u) ? (x + size_t(m0 + 3u) * size_t(K)) : x0p;

                auto acc_gu = [&](const device bfloat* xr, uint k0,
                                  float4 gf0, float4 gf1, float4 gf2, float4 gf3,
                                  float4 uf0, float4 uf1, float4 uf2, float4 uf3,
                                  thread float& ga, thread float& ua) {
                    const device uint4* xp = (const device uint4*)(xr + k0);
                    const uint4 xv0 = xp[0], xv1 = xp[1];
                    const float4 xf0 = float4(as_type<bfloat4>(xv0.xy)), xf1 = float4(as_type<bfloat4>(xv0.zw));
                    const float4 xf2 = float4(as_type<bfloat4>(xv1.xy)), xf3 = float4(as_type<bfloat4>(xv1.zw));
                    ga += dot(xf0, gf0) + dot(xf1, gf1) + dot(xf2, gf2) + dot(xf3, gf3);
                    ua += dot(xf0, uf0) + dot(xf1, uf1) + dot(xf2, uf2) + dot(xf3, uf3);
                };

                for (uint k0 = lane * 16u; k0 < K; k0 += 512u) {
                    float4 gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3;
                    if (p.mode == 0u) {
                        const device uint4* gp = (const device uint4*)((const device bfloat*)g_w + size_t(n) * size_t(K) + k0);
                        const device uint4* up = (const device uint4*)((const device bfloat*)u_w + size_t(n) * size_t(K) + k0);
                        const uint4 gw0 = gp[0], gw1 = gp[1], uw0 = up[0], uw1 = up[1];
                        gf0 = float4(as_type<bfloat4>(gw0.xy)); gf1 = float4(as_type<bfloat4>(gw0.zw));
                        gf2 = float4(as_type<bfloat4>(gw1.xy)); gf3 = float4(as_type<bfloat4>(gw1.zw));
                        uf0 = float4(as_type<bfloat4>(uw0.xy)); uf1 = float4(as_type<bfloat4>(uw0.zw));
                        uf2 = float4(as_type<bfloat4>(uw1.xy)); uf3 = float4(as_type<bfloat4>(uw1.zw));
                    } else if (p.mode == 5u) {
                        const uint g = k0 >> 6;
                        const float gs = float(g_sc[size_t(n) * size_t(sb_st) + g]), gb = float(g_bi[size_t(n) * size_t(sb_st) + g]);
                        const float us = float(u_sc[size_t(n) * size_t(sb_st) + g]), ub = float(u_bi[size_t(n) * size_t(sb_st) + g]);
                        const uint2 qg = *(const device uint2*)((const device uint32_t*)g_w + size_t(n) * size_t(K >> 3) + (k0 >> 3));
                        const uint2 qu = *(const device uint2*)((const device uint32_t*)u_w + size_t(n) * size_t(K >> 3) + (k0 >> 3));
                        gf0 = fma(float4(float(qg.x & 0xFu), float((qg.x >> 4) & 0xFu), float((qg.x >> 8) & 0xFu), float((qg.x >> 12) & 0xFu)), gs, gb);
                        gf1 = fma(float4(float((qg.x >> 16) & 0xFu), float((qg.x >> 20) & 0xFu), float((qg.x >> 24) & 0xFu), float(qg.x >> 28)), gs, gb);
                        gf2 = fma(float4(float(qg.y & 0xFu), float((qg.y >> 4) & 0xFu), float((qg.y >> 8) & 0xFu), float((qg.y >> 12) & 0xFu)), gs, gb);
                        gf3 = fma(float4(float((qg.y >> 16) & 0xFu), float((qg.y >> 20) & 0xFu), float((qg.y >> 24) & 0xFu), float(qg.y >> 28)), gs, gb);
                        uf0 = fma(float4(float(qu.x & 0xFu), float((qu.x >> 4) & 0xFu), float((qu.x >> 8) & 0xFu), float((qu.x >> 12) & 0xFu)), us, ub);
                        uf1 = fma(float4(float((qu.x >> 16) & 0xFu), float((qu.x >> 20) & 0xFu), float((qu.x >> 24) & 0xFu), float(qu.x >> 28)), us, ub);
                        uf2 = fma(float4(float(qu.y & 0xFu), float((qu.y >> 4) & 0xFu), float((qu.y >> 8) & 0xFu), float((qu.y >> 12) & 0xFu)), us, ub);
                        uf3 = fma(float4(float((qu.y >> 16) & 0xFu), float((qu.y >> 20) & 0xFu), float((qu.y >> 24) & 0xFu), float(qu.y >> 28)), us, ub);
                    } else {
                        const uint g = k0 >> gs_shift;
                        const float gs = float(g_sc[size_t(n) * size_t(sb_st) + g]), gb = float(g_bi[size_t(n) * size_t(sb_st) + g]);
                        const float us = float(u_sc[size_t(n) * size_t(sb_st) + g]), ub = float(u_bi[size_t(n) * size_t(sb_st) + g]);
                        const uint4 qg = *(const device uint4*)((const device uint32_t*)g_w + size_t(n) * size_t(K >> 2) + (k0 >> 2));
                        const uint4 qu = *(const device uint4*)((const device uint32_t*)u_w + size_t(n) * size_t(K >> 2) + (k0 >> 2));
                        gf0 = fma(float4(float(qg.x & 0xFFu), float((qg.x >> 8) & 0xFFu), float((qg.x >> 16) & 0xFFu), float(qg.x >> 24)), gs, gb);
                        gf1 = fma(float4(float(qg.y & 0xFFu), float((qg.y >> 8) & 0xFFu), float((qg.y >> 16) & 0xFFu), float(qg.y >> 24)), gs, gb);
                        gf2 = fma(float4(float(qg.z & 0xFFu), float((qg.z >> 8) & 0xFFu), float((qg.z >> 16) & 0xFFu), float(qg.z >> 24)), gs, gb);
                        gf3 = fma(float4(float(qg.w & 0xFFu), float((qg.w >> 8) & 0xFFu), float((qg.w >> 16) & 0xFFu), float(qg.w >> 24)), gs, gb);
                        uf0 = fma(float4(float(qu.x & 0xFFu), float((qu.x >> 8) & 0xFFu), float((qu.x >> 16) & 0xFFu), float(qu.x >> 24)), us, ub);
                        uf1 = fma(float4(float(qu.y & 0xFFu), float((qu.y >> 8) & 0xFFu), float((qu.y >> 16) & 0xFFu), float(qu.y >> 24)), us, ub);
                        uf2 = fma(float4(float(qu.z & 0xFFu), float((qu.z >> 8) & 0xFFu), float((qu.z >> 16) & 0xFFu), float(qu.z >> 24)), us, ub);
                        uf3 = fma(float4(float(qu.w & 0xFFu), float((qu.w >> 8) & 0xFFu), float((qu.w >> 16) & 0xFFu), float(qu.w >> 24)), us, ub);
                    }
                    acc_gu(x0p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g0, u0);
                    if (rem > 1u) acc_gu(x1p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g1, u1);
                    if (rem > 2u) acc_gu(x2p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g2, u2);
                    if (rem > 3u) acc_gu(x3p, k0, gf0, gf1, gf2, gf3, uf0, uf1, uf2, uf3, g3, u3);
                }
                auto emit = [&](uint m, float gv, float uv) {
                    if (lane == 0u) act_out[size_t(m) * size_t(N) + n] = bfloat(q4_silu(float(bfloat(gv))) * float(bfloat(uv)));
                };
                emit(m0 + 0u, simd_sum(g0), simd_sum(u0));
                if (rem > 1u) emit(m0 + 1u, simd_sum(g1), simd_sum(u1));
                if (rem > 2u) emit(m0 + 2u, simd_sum(g2), simd_sum(u2));
                if (rem > 3u) emit(m0 + 3u, simd_sum(g3), simd_sum(u3));
            }
        }
    }

    // Piggyback `shared_expert_gate` (`1 x 2048` Q4/Q8/BF16, mode in `p._pad0`) on `tg_id < M` -> ZERO extra dispatches!
    if (tg_id < M) {
        const device bfloat* xr = x + size_t(tg_id) * size_t(K);
        const uint gmode = p._pad0;
        float acc = 0.0f;
        if (gmode == 0u) {
            const device uint4* xp = (const device uint4*)xr;
            const device uint4* wp = (const device uint4*)sh_gate_w;
            const uint n8 = K >> 3;
            for (uint i = tid; i < n8; i += 128u) {
                const uint4 xu = xp[i], wu = wp[i];
                acc += dot(float4(as_type<bfloat4>(xu.xy)), float4(as_type<bfloat4>(wu.xy)))
                     + dot(float4(as_type<bfloat4>(xu.zw)), float4(as_type<bfloat4>(wu.zw)));
            }
        } else if (gmode == 5u) {
            // Q4 gs=64: 128 threads x 16 weights = 2048 in 1 step!
            const device uint32_t* w32 = (const device uint32_t*)sh_gate_w;
            for (uint k0 = tid * 16u; k0 < K; k0 += 2048u) {
                const uint g = k0 >> 6;
                const device uint4* xp = (const device uint4*)(xr + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                const uint2 qw = *(const device uint2*)(w32 + (k0 >> 3));
                float qdot = dot(xf0, float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)));
                qdot += dot(xf1, float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)));
                qdot += dot(xf2, float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)));
                qdot += dot(xf3, float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)));
                acc = fma(qdot, float(sh_gate_sc[g]), fma(xsum, float(sh_gate_bi[g]), acc));
            }
        } else {
            // Q8 gs=64/128
            const uint gs_shift = (gmode == 3u) ? 7u : 6u;
            const device uint32_t* w32 = (const device uint32_t*)sh_gate_w;
            for (uint k0 = tid * 16u; k0 < K; k0 += 2048u) {
                const uint g = k0 >> gs_shift;
                const device uint4* xp = (const device uint4*)(xr + k0);
                const uint4 x0 = xp[0], x1 = xp[1];
                const float4 xf0 = float4(as_type<bfloat4>(x0.xy)), xf1 = float4(as_type<bfloat4>(x0.zw));
                const float4 xf2 = float4(as_type<bfloat4>(x1.xy)), xf3 = float4(as_type<bfloat4>(x1.zw));
                const float4 xs = (xf0 + xf1) + (xf2 + xf3);
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                const uint4 qw = *(const device uint4*)(w32 + (k0 >> 2));
                float qdot = dot(xf0, float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)));
                qdot += dot(xf1, float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)));
                qdot += dot(xf2, float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)));
                qdot += dot(xf3, float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)));
                acc = fma(qdot, float(sh_gate_sc[g]), fma(xsum, float(sh_gate_bi[g]), acc));
            }
        }
        acc = simd_sum(acc);
        threadgroup float sg_s[4];
        if (lane == 0u) sg_s[sg_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) sh_gate_out[tg_id] = bfloat(sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3]);
    }
}

// Fused Shared Expert Pass 2 (`M <= 16`): `shared_down(act)` * `sigmoid(sh_gate)` + in-place add to `sub_out`!
// Replaces `shared_down` + `shared_gate_add` with 1 single kernel & ZERO `moe_sh_out_buf` round-trip!
// For `K = 512`, loads the 16 weight floats ONCE into registers and streams ALL `M` rows through them!
// Grid: (H / 4 = 512, 1, 1) -> 8 full waves on 64 cores! TG: (128, 1, 1)
kernel void q4_shared_down_gate_add(
    const device bfloat* act [[buffer(0)]],           // [M, 512]
    const device void* w [[buffer(1)]],               // [2048, 512] Q4/Q8/BF16
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    const device bfloat* sh_gate [[buffer(4)]],       // [M]
    device bfloat* io_out [[buffer(5)]],              // [M, 2048] (updated in-place!)
    constant Q4QmmParams& p [[buffer(6)]],            // M <= 16, N = 2048, K = 512
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = tg_id * 4u + sg_id;
    const uint N = p.N; // 2048
    if (n >= N) return;
    const uint M = p.M;
    const uint K = p.K; // 512 -> 1 iteration per lane!
    const uint k0 = lane * 16u;

    float4 wf0 = float4(0.0f), wf1 = float4(0.0f), wf2 = float4(0.0f), wf3 = float4(0.0f);
    if (k0 < K) {
        if (p.mode == 0u) {
            const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(n) * size_t(K) + k0);
            const uint4 w0 = wp[0], w1 = wp[1];
            wf0 = float4(as_type<bfloat4>(w0.xy)); wf1 = float4(as_type<bfloat4>(w0.zw));
            wf2 = float4(as_type<bfloat4>(w1.xy)); wf3 = float4(as_type<bfloat4>(w1.zw));
        } else if (p.mode == 5u) {
            const uint sb_st = K >> 6;
            const uint g = k0 >> 6;
            const float sc = float(scales[size_t(n) * size_t(sb_st) + g]);
            const float bi = float(biases[size_t(n) * size_t(sb_st) + g]);
            const uint2 qw = *(const device uint2*)((const device uint32_t*)w + size_t(n) * size_t(K >> 3) + (k0 >> 3));
            wf0 = fma(float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu)), sc, bi);
            wf1 = fma(float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float(qw.x >> 28)), sc, bi);
            wf2 = fma(float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu)), sc, bi);
            wf3 = fma(float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float(qw.y >> 28)), sc, bi);
        } else {
            const uint gs_shift = (p.mode == 3u) ? 7u : 6u;
            const uint sb_st = K >> gs_shift;
            const uint g = k0 >> gs_shift;
            const float sc = float(scales[size_t(n) * size_t(sb_st) + g]);
            const float bi = float(biases[size_t(n) * size_t(sb_st) + g]);
            const uint4 qw = *(const device uint4*)((const device uint32_t*)w + size_t(n) * size_t(K >> 2) + (k0 >> 2));
            wf0 = fma(float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24)), sc, bi);
            wf1 = fma(float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24)), sc, bi);
            wf2 = fma(float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24)), sc, bi);
            wf3 = fma(float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24)), sc, bi);
        }
    }

    for (uint m = 0u; m < M; ++m) {
        float acc = 0.0f;
        if (k0 < K) {
            const device uint4* ap = (const device uint4*)(act + size_t(m) * size_t(K) + k0);
            const uint4 a0 = ap[0], a1 = ap[1];
            acc = dot(float4(as_type<bfloat4>(a0.xy)), wf0) + dot(float4(as_type<bfloat4>(a0.zw)), wf1)
                + dot(float4(as_type<bfloat4>(a1.xy)), wf2) + dot(float4(as_type<bfloat4>(a1.zw)), wf3);
        }
        const float sum = simd_sum(acc);
        if (lane == 0u) {
            const float sg = q4_sigmoid(float(sh_gate[m]));
            const size_t idx = size_t(m) * size_t(N) + n;
            io_out[idx] = bfloat(float(io_out[idx]) + sg * float(bfloat(sum)));
        }
    }
}

// Occupancy-Aware Mixed `BM = 32/64` Tile Descriptor Builder (256 threads = 1 per expert).
// Packs heavy expert buckets into `BM = 64` tiles and leaves light buckets as `BM = 32` tails!
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void q4_moe_build_tiles(
    const device uint32_t* topk_idx [[buffer(0)]],   // [rows, top_k]
    device uint32_t* sorted_rk [[buffer(1)]],        // [rows * top_k] -> rk = row * top_k + k
    device Q4MoeTileDesc* tiles [[buffer(2)]],       // [max_tiles]
    device uint32_t* tile_count_out [[buffer(3)]],   // [1]
    constant Q4MoeSortParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint total_assign = p.rows * p.top_k;
    threadgroup atomic_uint counts[256];
    threadgroup uint offsets[256];
    threadgroup atomic_uint write_pos[256];
    threadgroup uint tile_starts[256];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rk = tid; rk < total_assign; rk += 256u) {
        const uint e = topk_idx[rk];
        if (e < 256u) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur = 0u;
        uint cur_tile = 0u;
        for (uint e = 0u; e < p.n_experts; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = cur;
            atomic_store_explicit(&write_pos[e], cur, memory_order_relaxed);
            tile_starts[e] = cur_tile;
            cur += c;
            cur_tile += (c + 63u) >> 6; // up to 64 tokens per tile!
        }
        tile_count_out[0] = min(cur_tile, p.max_tiles);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rk = tid; rk < total_assign; rk += 256u) {
        const uint e = topk_idx[rk];
        if (e < p.n_experts) {
            const uint dst = atomic_fetch_add_explicit(&write_pos[e], 1u, memory_order_relaxed);
            sorted_rk[dst] = rk;
        }
    }

    if (tid < p.n_experts) {
        const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        const uint base = offsets[tid];
        const uint t0 = tile_starts[tid];
        const uint nt = (c + 63u) >> 6;
        for (uint t = 0u; t < nt; ++t) {
            if (t0 + t < p.max_tiles) {
                const uint off = t * 64u;
                tiles[t0 + t] = Q4MoeTileDesc{
                    tid,
                    base + off,
                    min(64u, c - off),
                    0u
                };
            }
        }
    }
}

// Pre-gather `x[sorted_rk[s] / top_k, :]` and `xsum[row, :]` into contiguous `x_sorted` & `xsum_sorted`
// so `q4_moe_w13_nax` reads `x_sorted` directly as a `device bfloat` tensor (ZERO `As` SRAM + 1 barrier/K-step!).
// Grid: (rows * top_k, 1, 1), TG: (256, 1, 1) (each thread copies 1 uint4 = 8 bf16 -> 256*8 = 2048 in 1 step!)
kernel void q4_moe_gather_x(
    const device bfloat* x [[buffer(0)]],             // [rows, H]
    const device float* xsum [[buffer(1)]],           // [rows, H/64]
    const device uint32_t* sorted_rk [[buffer(2)]],   // [rows * top_k]
    device bfloat* x_sorted [[buffer(3)]],            // [rows * top_k, H]
    device float* xsum_sorted [[buffer(4)]],          // [rows * top_k, H/64]
    constant Q4MoeParams& p [[buffer(5)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint total_assign = p.rows * p.top_k;
    if (s >= total_assign) return;
    const uint H = p.hidden_size;
    const uint row = sorted_rk[s] / p.top_k;

    const device uint4* src4 = (const device uint4*)(x + size_t(row) * size_t(H));
    device uint4* dst4 = (device uint4*)(x_sorted + size_t(s) * size_t(H));
    const uint n8 = H >> 3; // 256 for H=2048 -> 1 single coalesced uint4 copy per thread!
    for (uint i = tid; i < n8; i += 256u) {
        dst4[i] = src4[i];
    }
    const uint groups = H >> 6; // 32
    if (tid < groups) {
        xsum_sorted[size_t(s) * size_t(groups) + tid] = xsum[size_t(row) * size_t(groups) + tid];
    }
}

// Zero-`As` Double-Buffered Metal 4.0 NAX MoE W13 + SwiGLU (`BM = 32/64`, `BN_pair = 32` -> 64 W13 rows!):
// - Direct `device bfloat` tensor `tA` on contiguous `x_sorted` (ZERO `As` SRAM -> 1 barrier per K=64 step!)
// - When `count <= 32`: ALL 4 simdgroups split `(2 M-halves x 2 gate/up parts)` = 2x faster on light tiles!
// - When `count > 32`:  ALL 4 simdgroups split `4 x 16 = 64` rows keeping `cGate`/`cUp` 100% in registers!
// Grid: (I / 32 = 16, max_tiles, 1), TG: (128, 1, 1)
kernel void q4_moe_w13_nax(
    device bfloat* x_sorted [[buffer(0)]],            // [rows * top_k, H] (contiguous per expert!)
    const device uint32_t* sorted_rk [[buffer(1)]],   // unused (kept for ABI compatibility)
    const device Q4MoeTileDesc* tiles [[buffer(2)]],  // [max_tiles]
    const device uint32_t* tile_count [[buffer(3)]],  // [1]
    const device void* w13_w [[buffer(4)]],           // [E, 2*I, H/8] u32 (Q4 gs=64) or BF16
    const device bfloat* w13_sc [[buffer(5)]],        // [E, 2*I, H/64] bf16
    const device bfloat* w13_bi [[buffer(6)]],        // [E, 2*I, H/64] bf16
    device bfloat* act_sorted [[buffer(7)]],          // [rows * top_k, I] bf16
    constant Q4MoeParams& p [[buffer(8)]],
    const device float* xsum_sorted [[buffer(9)]],    // [rows * top_k, H/64] FP32
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    (void)sorted_rk;
    const uint tile_idx = tg_pos.y;
    if (tile_idx >= tile_count[0]) return;

    constexpr uint BN_PAIR = 32u;
    constexpr uint BN_W = 64u; // 32 gate + 32 up
    constexpr uint BK = 64u;

    const Q4MoeTileDesc td = tiles[tile_idx];
    const uint n0 = tg_pos.x * BN_PAIR;
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (n0 >= I) return;

    const uint exp_id = td.expert_id;
    const uint count = td.count; // 1..64
    const uint start = td.start;
    const bool use_bm64 = (count > 32u);
    const uint total_assign = p.rows * p.top_k;

    // 21.5 KiB total SRAM (< 32 KiB, 2x occupancy), ZERO `As` staging, 1 barrier/K-step!
    threadgroup bfloat Ws[2][BN_W * BK]; // 16 KiB double-buffered (0..31 gate, 32..63 up)
    threadgroup float s_sc[2][BN_W];     // 512 B
    threadgroup float s_bi[2][BN_W];     // 512 B
    threadgroup float s_xs[2][64];       // 512 B
    threadgroup float s_gate[32 * 32];   // 4 KiB (used ONLY once at epilogue for count <= 32!)

    const uint rn = tid >> 1;          // 0..63 (0..31 gate, 32..63 up)
    const uint rk = (tid & 1u) * 32u;  // 0 or 32
    const uint w_row_in_exp = (rn < 32u) ? (n0 + rn) : (I + n0 + (rn - 32u));
    const uint w_row_stride = H >> 3;
    const uint sb_row_stride = H >> 6;
    const size_t ew_base = size_t(exp_id) * size_t(2u * I) * size_t(p.mode == 0u ? H : w_row_stride);
    const size_t esb_base = size_t(exp_id) * size_t(2u * I) * size_t(sb_row_stride);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x_sorted, dextents<int, 2>(int(H), int(total_assign)));
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[0], dextents<int, 2>(64, 64));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[1], dextents<int, 2>(64, 64));

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    uint4 pf_q4 = uint4(0u);
    float pf_sc = 0.0f, pf_bi = 0.0f, pf_xs = 0.0f;

    auto fetch_w = [&](uint k_step) {
        if (p.mode != 0u) {
            const uint g = k_step >> 6;
            pf_sc = float(w13_sc[esb_base + size_t(w_row_in_exp) * size_t(sb_row_stride) + g]);
            pf_bi = float(w13_bi[esb_base + size_t(w_row_in_exp) * size_t(sb_row_stride) + g]);
            pf_q4 = *(const device uint4*)((const device uint32_t*)w13_w + ew_base + size_t(w_row_in_exp) * size_t(w_row_stride) + ((k_step + rk) >> 3));
            pf_xs = (rn < count) ? xsum_sorted[size_t(start + rn) * size_t(sb_row_stride) + g] : 0.0f;
        }
    };

    auto store_w = [&](uint buf_idx, uint k_step) {
        if (p.mode == 0u) {
            threadgroup uint4* b_dst4 = (threadgroup uint4*)(Ws[buf_idx] + rn * BK + rk);
            const device uint4* wp = (const device uint4*)((const device bfloat*)w13_w + ew_base + size_t(w_row_in_exp) * size_t(H) + k_step + rk);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) b_dst4[j] = wp[j];
        } else {
            threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk);
            const uint32_t words[4] = { pf_q4.x, pf_q4.y, pf_q4.z, pf_q4.w };
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint32_t u = words[j];
                b_dst2[j * 4u + 0u] = bfloat2(bfloat(ushort(u & 0xFu)), bfloat(ushort((u >> 4) & 0xFu)));
                b_dst2[j * 4u + 1u] = bfloat2(bfloat(ushort((u >> 8) & 0xFu)), bfloat(ushort((u >> 12) & 0xFu)));
                b_dst2[j * 4u + 2u] = bfloat2(bfloat(ushort((u >> 16) & 0xFu)), bfloat(ushort((u >> 20) & 0xFu)));
                b_dst2[j * 4u + 3u] = bfloat2(bfloat(ushort((u >> 24) & 0xFu)), bfloat(ushort(u >> 28)));
            }
            if ((tid & 1u) == 0u) {
                s_sc[buf_idx][rn] = pf_sc;
                s_bi[buf_idx][rn] = pf_bi;
                s_xs[buf_idx][rn] = pf_xs;
            }
        }
    };

    fetch_w(0u);
    store_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto as_ref = tA.slice<64, 16>(0, 0);
    auto bs_ref = tB0.slice<64, 32>(0, 0);
    auto cTmp = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    const auto c0_idx = cTmp.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);

    if (!use_bm64) {
        // Fast parallel 4-simdgroup path for `count <= 32`:
        // sg_m = sg_id & 1 (rows 0..15 or 16..31), sg_part = sg_id >> 1 (0 = gate, 1 = up)!
        // ONLY 1 NAX op + 1 barrier per K=64 step!
        const uint sg_m = sg_id & 1u;
        const uint sg_part = sg_id >> 1;
        const uint loc_row = sg_m * 16u;
        const uint r_base = start + loc_row;
        const bool full_m = (loc_row + 16u <= count);
        const bool act_m = (loc_row < count);
        const uint loc_a = loc_row + c_fm;
        const uint loc_b = loc_a + 8u;
        const uint sc_base = sg_part * 32u;

        auto cAcc = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) cAcc[i] = 0.0f;

        for (uint k0 = 0u; k0 < H; k0 += BK) {
            const uint cur = (k0 >> 6) & 1u;
            const uint nxt = cur ^ 1u;
            if (k0 + BK < H) fetch_w(k0 + BK);

            if (act_m) {
                auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sc_base)) : tB1.slice<64, 32>(0, int(sc_base));
                if (p.mode == 0u) {
                    if (full_m) { auto as0 = tA.slice<64, 16>(int(k0), int(r_base)); op_acc.run(as0, bs, cAcc); }
                    else { auto as0 = tA.slice(int(k0), int(r_base)); op_acc.run(as0, bs, cAcc); }
                } else {
                    if (full_m) { auto as0 = tA.slice<64, 16>(int(k0), int(r_base)); op_mul.run(as0, bs, cTmp); }
                    else { auto as0 = tA.slice(int(k0), int(r_base)); op_mul.run(as0, bs, cTmp); }
                    const float4 sc0 = *(const threadgroup float4*)(s_sc[cur] + sc_base + c_fn);
                    const float4 bi0 = *(const threadgroup float4*)(s_bi[cur] + sc_base + c_fn);
                    const float4 sc1 = *(const threadgroup float4*)(s_sc[cur] + sc_base + c_fn + 16u);
                    const float4 bi1 = *(const threadgroup float4*)(s_bi[cur] + sc_base + c_fn + 16u);
                    const float xsa = s_xs[cur][loc_a];
                    const float xsb = s_xs[cur][loc_b];
                    cAcc[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cAcc[0]));
                    cAcc[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cAcc[1]));
                    cAcc[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cAcc[2]));
                    cAcc[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cAcc[3]));
                    cAcc[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cAcc[4]));
                    cAcc[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cAcc[5]));
                    cAcc[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cAcc[6]));
                    cAcc[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cAcc[7]));
                    cAcc[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cAcc[8]));
                    cAcc[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cAcc[9]));
                    cAcc[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cAcc[10]));
                    cAcc[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cAcc[11]));
                    cAcc[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cAcc[12]));
                    cAcc[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cAcc[13]));
                    cAcc[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cAcc[14]));
                    cAcc[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cAcc[15]));
                }
            }
            if (k0 + BK < H) {
                store_w(nxt, k0 + BK);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Epilogue: sg_part==0 stores gate to s_gate [32, 32], sg_part==1 applies silu(gate)*up!
        if (sg_part == 0u && act_m) {
            const uint r0 = loc_a;
            const uint r1 = loc_b;
            *(threadgroup float4*)(s_gate + r0 * 32u + c_fn)       = float4(cAcc[0], cAcc[1], cAcc[2], cAcc[3]);
            *(threadgroup float4*)(s_gate + r0 * 32u + c_fn + 16u) = float4(cAcc[8], cAcc[9], cAcc[10], cAcc[11]);
            *(threadgroup float4*)(s_gate + r1 * 32u + c_fn)       = float4(cAcc[4], cAcc[5], cAcc[6], cAcc[7]);
            *(threadgroup float4*)(s_gate + r1 * 32u + c_fn + 16u) = float4(cAcc[12], cAcc[13], cAcc[14], cAcc[15]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_part == 1u && act_m) {
            const uint r0 = loc_a;
            const uint r1 = loc_b;
            const uint cn0 = n0 + c_fn;
            const uint cn1 = cn0 + 16u;
            if (r0 < count) {
                const float4 g0 = *(const threadgroup float4*)(s_gate + r0 * 32u + c_fn);
                const float4 g1 = *(const threadgroup float4*)(s_gate + r0 * 32u + c_fn + 16u);
                device bfloat* dst = act_sorted + size_t(start + r0) * size_t(I);
                *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(
                    bfloat(q4_silu(g0.x) * cAcc[0]), bfloat(q4_silu(g0.y) * cAcc[1]),
                    bfloat(q4_silu(g0.z) * cAcc[2]), bfloat(q4_silu(g0.w) * cAcc[3])));
                *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(
                    bfloat(q4_silu(g1.x) * cAcc[8]), bfloat(q4_silu(g1.y) * cAcc[9]),
                    bfloat(q4_silu(g1.z) * cAcc[10]), bfloat(q4_silu(g1.w) * cAcc[11])));
            }
            if (r1 < count) {
                const float4 g0 = *(const threadgroup float4*)(s_gate + r1 * 32u + c_fn);
                const float4 g1 = *(const threadgroup float4*)(s_gate + r1 * 32u + c_fn + 16u);
                device bfloat* dst = act_sorted + size_t(start + r1) * size_t(I);
                *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(
                    bfloat(q4_silu(g0.x) * cAcc[4]), bfloat(q4_silu(g0.y) * cAcc[5]),
                    bfloat(q4_silu(g0.z) * cAcc[6]), bfloat(q4_silu(g0.w) * cAcc[7])));
                *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(
                    bfloat(q4_silu(g1.x) * cAcc[12]), bfloat(q4_silu(g1.y) * cAcc[13]),
                    bfloat(q4_silu(g1.z) * cAcc[14]), bfloat(q4_silu(g1.w) * cAcc[15])));
            }
        }
        return;
    }

    // Heavy bucket `33 <= count <= 64`: 4 simdgroups split 64 rows, 1 barrier/K-step, 0 SRAM spill!
    const uint loc_row = sg_id * 16u;
    const uint r_base = start + loc_row;
    const bool full_m = (loc_row + 16u <= count);
    const bool act_m = (loc_row < count);
    const uint loc_a = loc_row + c_fm;
    const uint loc_b = loc_a + 8u;

    auto cGate = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    auto cUp = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cGate.get_capacity(); ++i) { cGate[i] = 0.0f; cUp[i] = 0.0f; }

    auto acc_part = [&](thread auto& cDst, uint buf_idx, uint sc_base) {
        const float4 sc0 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_base + c_fn);
        const float4 bi0 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_base + c_fn);
        const float4 sc1 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_base + c_fn + 16u);
        const float4 bi1 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_base + c_fn + 16u);
        const float xsa = s_xs[buf_idx][loc_a];
        const float xsb = s_xs[buf_idx][loc_b];
        cDst[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cDst[0]));
        cDst[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cDst[1]));
        cDst[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cDst[2]));
        cDst[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cDst[3]));
        cDst[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cDst[4]));
        cDst[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cDst[5]));
        cDst[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cDst[6]));
        cDst[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cDst[7]));
        cDst[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cDst[8]));
        cDst[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cDst[9]));
        cDst[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cDst[10]));
        cDst[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cDst[11]));
        cDst[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cDst[12]));
        cDst[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cDst[13]));
        cDst[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cDst[14]));
        cDst[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cDst[15]));
    };

    for (uint k0 = 0u; k0 < H; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        if (k0 + BK < H) fetch_w(k0 + BK);

        if (act_m) {
            auto bs_g = (cur == 0u) ? tB0.slice<64, 32>(0, 0) : tB1.slice<64, 32>(0, 0);
            auto bs_u = (cur == 0u) ? tB0.slice<64, 32>(0, 32) : tB1.slice<64, 32>(0, 32);
            if (p.mode == 0u) {
                if (full_m) { auto as0 = tA.slice<64, 16>(int(k0), int(r_base)); op_acc.run(as0, bs_g, cGate); op_acc.run(as0, bs_u, cUp); }
                else { auto as0 = tA.slice(int(k0), int(r_base)); op_acc.run(as0, bs_g, cGate); op_acc.run(as0, bs_u, cUp); }
            } else {
                if (full_m) {
                    auto as0 = tA.slice<64, 16>(int(k0), int(r_base));
                    op_mul.run(as0, bs_g, cTmp); acc_part(cGate, cur, 0u);
                    op_mul.run(as0, bs_u, cTmp); acc_part(cUp, cur, 32u);
                } else {
                    auto as0 = tA.slice(int(k0), int(r_base));
                    op_mul.run(as0, bs_g, cTmp); acc_part(cGate, cur, 0u);
                    op_mul.run(as0, bs_u, cTmp); acc_part(cUp, cur, 32u);
                }
            }
        }
        if (k0 + BK < H) {
            store_w(nxt, k0 + BK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (act_m) {
        const uint r0 = loc_a;
        const uint r1 = loc_b;
        const uint cn0 = n0 + c_fn;
        const uint cn1 = cn0 + 16u;
        if (r0 < count) {
            device bfloat* dst = act_sorted + size_t(start + r0) * size_t(I);
            *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(
                bfloat(q4_silu(cGate[0]) * cUp[0]), bfloat(q4_silu(cGate[1]) * cUp[1]),
                bfloat(q4_silu(cGate[2]) * cUp[2]), bfloat(q4_silu(cGate[3]) * cUp[3])));
            *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(
                bfloat(q4_silu(cGate[8]) * cUp[8]), bfloat(q4_silu(cGate[9]) * cUp[9]),
                bfloat(q4_silu(cGate[10]) * cUp[10]), bfloat(q4_silu(cGate[11]) * cUp[11])));
        }
        if (r1 < count) {
            device bfloat* dst = act_sorted + size_t(start + r1) * size_t(I);
            *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(
                bfloat(q4_silu(cGate[4]) * cUp[4]), bfloat(q4_silu(cGate[5]) * cUp[5]),
                bfloat(q4_silu(cGate[6]) * cUp[6]), bfloat(q4_silu(cGate[7]) * cUp[7])));
            *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(
                bfloat(q4_silu(cGate[12]) * cUp[12]), bfloat(q4_silu(cGate[13]) * cUp[13]),
                bfloat(q4_silu(cGate[14]) * cUp[14]), bfloat(q4_silu(cGate[15]) * cUp[15])));
        }
    }
}

// Zero-Spill Double-Buffered Metal 4.0 NAX MoE W2 (`BM = 32/64`, `BN = 64`!):
// - Direct `device bfloat` tensor `tAct` on contiguous `act_sorted` (ZERO `As` SRAM -> 18 KiB total SRAM, 2x occupancy!)
// - Double-buffered `Ws[2][64 * 64]` + hoisted `act_xsum [rows*top_k, I/64]` + register-resident `cT0`/`cT1`!
// - Fused `* topk_w[rk]` scatter epilogue directly from registers into `partial_out[rk, d]`!
// Grid: (H / 64 = 32, max_tiles, 1), TG: (128, 1, 1)
kernel void q4_moe_w2_nax(
    device bfloat* act_sorted [[buffer(0)]],          // [rows * top_k, I]
    const device uint32_t* sorted_rk [[buffer(1)]],   // [rows * top_k]
    const device float* topk_w [[buffer(2)]],         // [rows * top_k]
    const device Q4MoeTileDesc* tiles [[buffer(3)]],  // [max_tiles]
    const device uint32_t* tile_count [[buffer(4)]],  // [1]
    const device void* w2_w [[buffer(5)]],            // [E, H, I/8] u32 (Q4 gs=64) or BF16
    const device bfloat* w2_sc [[buffer(6)]],         // [E, H, I/64] bf16
    const device bfloat* w2_bi [[buffer(7)]],         // [E, H, I/64] bf16
    device bfloat* partial_out [[buffer(8)]],         // [rows * top_k, H] bf16
    constant Q4MoeParams& p [[buffer(9)]],
    const device float* act_xsum [[buffer(10)]],      // [rows * top_k, I/64] FP32
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = tg_pos.y;
    if (tile_idx >= tile_count[0]) return;

    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    const Q4MoeTileDesc td = tiles[tile_idx];
    const uint n0 = tg_pos.x * BN;
    const uint H = p.hidden_size;
    const uint I = p.inter_size;
    if (n0 >= H) return;

    const uint exp_id = td.expert_id;
    const uint count = td.count; // 1..64
    const uint start = td.start;
    const bool use_bm64 = (count > 32u);

    // 18.0 KiB total SRAM -> 2x occupancy!
    threadgroup bfloat Ws[2][BN * BK]; // 16 KiB
    threadgroup float s_sc[2][BN];     // 512 B
    threadgroup float s_bi[2][BN];     // 512 B
    threadgroup float s_xs[2][64];     // 512 B
    threadgroup uint32_t s_rk[64];     // 256 B
    threadgroup float s_rw[64];        // 256 B

    if (tid < 64u) {
        if (tid < count) {
            const uint rk = sorted_rk[start + tid];
            s_rk[tid] = rk;
            s_rw[tid] = topk_w[rk];
        } else {
            s_rk[tid] = 0xFFFFFFFFu;
            s_rw[tid] = 0.0f;
        }
    }

    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint rn = tid >> 1;          // 0..63
    const uint rk_off = (tid & 1u) * 32u;
    const uint gn = n0 + rn;

    const uint total_assign = p.rows * p.top_k;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(act_sorted, dextents<int, 2>(int(I), int(total_assign)));
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[0], dextents<int, 2>(64, 64));
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(Ws[1], dextents<int, 2>(64, 64));

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    matmul2d<desc_mul, execution_simdgroup> op_mul;

    const uint w_row_stride = I >> 3;
    const uint sb_row_stride = I >> 6;
    const size_t ew_base = size_t(exp_id) * size_t(H) * size_t(p.mode == 0u ? I : w_row_stride);
    const size_t esb_base = size_t(exp_id) * size_t(H) * size_t(sb_row_stride);

    const uint local0 = use_bm64 ? (sg_m * 32u) : (sg_m * 16u);
    const uint local1 = local0 + 16u;
    const uint r_base0 = start + local0;
    const uint r_base1 = start + local1;
    const bool full0 = (local0 + 16u <= count);
    const bool act0 = (local0 < count);
    const bool full1 = use_bm64 && (local1 + 16u <= count);
    const bool act1 = use_bm64 && (local1 < count);

    uint4 pf_q4 = uint4(0u);
    float pf_sc = 0.0f, pf_bi = 0.0f, pf_xs = 0.0f;

    auto fetch_w = [&](uint k_step) {
        if (p.mode != 0u) {
            const uint g = k_step >> 6;
            pf_sc = float(w2_sc[esb_base + size_t(gn) * size_t(sb_row_stride) + g]);
            pf_bi = float(w2_bi[esb_base + size_t(gn) * size_t(sb_row_stride) + g]);
            pf_q4 = *(const device uint4*)((const device uint32_t*)w2_w + ew_base + size_t(gn) * size_t(w_row_stride) + ((k_step + rk_off) >> 3));
            pf_xs = (rn < count) ? act_xsum[size_t(start + rn) * size_t(sb_row_stride) + g] : 0.0f;
        }
    };

    auto store_w = [&](uint buf_idx, uint k_step) {
        if (p.mode == 0u) {
            threadgroup uint4* b_dst4 = (threadgroup uint4*)(Ws[buf_idx] + rn * BK + rk_off);
            const device uint4* wp = (const device uint4*)((const device bfloat*)w2_w + ew_base + size_t(gn) * size_t(I) + k_step + rk_off);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) b_dst4[j] = wp[j];
        } else {
            threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk_off);
            const uint32_t words[4] = { pf_q4.x, pf_q4.y, pf_q4.z, pf_q4.w };
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint32_t u = words[j];
                b_dst2[j * 4u + 0u] = bfloat2(bfloat(ushort(u & 0xFu)), bfloat(ushort((u >> 4) & 0xFu)));
                b_dst2[j * 4u + 1u] = bfloat2(bfloat(ushort((u >> 8) & 0xFu)), bfloat(ushort((u >> 12) & 0xFu)));
                b_dst2[j * 4u + 2u] = bfloat2(bfloat(ushort((u >> 16) & 0xFu)), bfloat(ushort((u >> 20) & 0xFu)));
                b_dst2[j * 4u + 3u] = bfloat2(bfloat(ushort((u >> 24) & 0xFu)), bfloat(ushort(u >> 28)));
            }
            if ((tid & 1u) == 0u) {
                s_sc[buf_idx][rn] = pf_sc;
                s_bi[buf_idx][rn] = pf_bi;
                s_xs[buf_idx][rn] = pf_xs;
            }
        }
    };

    fetch_w(0u);
    store_w(0u, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto as_ref = tA.slice<64, 16>(0, 0);
    auto bs_ref = tB0.slice<64, 32>(0, int(sg_n * 32u));
    auto cT0 = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    auto cT1 = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    auto cTmp = op_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

    const auto c0_idx = cT0.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);
    const uint sc_off0 = sg_n * 32u + c_fn;
    const uint sc_off1 = sc_off0 + 16u;
    const uint xs_loc0a = local0 + c_fm;
    const uint xs_loc0b = xs_loc0a + 8u;
    const uint xs_loc1a = local1 + c_fm;
    const uint xs_loc1b = xs_loc1a + 8u;

    auto acc_tile = [&](thread auto& cDst, uint buf_idx, uint loc_a, uint loc_b) {
        const float4 sc0 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off0);
        const float4 bi0 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off0);
        const float4 sc1 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off1);
        const float4 bi1 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off1);
        const float xsa = s_xs[buf_idx][loc_a];
        const float xsb = s_xs[buf_idx][loc_b];
        cDst[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cDst[0]));
        cDst[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cDst[1]));
        cDst[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cDst[2]));
        cDst[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cDst[3]));
        cDst[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cDst[4]));
        cDst[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cDst[5]));
        cDst[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cDst[6]));
        cDst[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cDst[7]));
        cDst[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cDst[8]));
        cDst[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cDst[9]));
        cDst[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cDst[10]));
        cDst[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cDst[11]));
        cDst[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cDst[12]));
        cDst[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cDst[13]));
        cDst[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cDst[14]));
        cDst[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cDst[15]));
    };

    for (uint k0 = 0u; k0 < I; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        const uint nxt = cur ^ 1u;
        if (k0 + BK < I) fetch_w(k0 + BK);

        auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
        if (p.mode == 0u) {
            if (full0) { auto as0 = tA.slice<64, 16>(int(k0), int(r_base0)); op_acc.run(as0, bs, cT0); }
            else if (act0) { auto as0 = tA.slice(int(k0), int(r_base0)); op_acc.run(as0, bs, cT0); }
            if (full1) { auto as1 = tA.slice<64, 16>(int(k0), int(r_base1)); op_acc.run(as1, bs, cT1); }
            else if (act1) { auto as1 = tA.slice(int(k0), int(r_base1)); op_acc.run(as1, bs, cT1); }
        } else {
            if (full0) { auto as0 = tA.slice<64, 16>(int(k0), int(r_base0)); op_mul.run(as0, bs, cTmp); acc_tile(cT0, cur, xs_loc0a, xs_loc0b); }
            else if (act0) { auto as0 = tA.slice(int(k0), int(r_base0)); op_mul.run(as0, bs, cTmp); acc_tile(cT0, cur, xs_loc0a, xs_loc0b); }
            if (full1) { auto as1 = tA.slice<64, 16>(int(k0), int(r_base1)); op_mul.run(as1, bs, cTmp); acc_tile(cT1, cur, xs_loc1a, xs_loc1b); }
            else if (act1) { auto as1 = tA.slice(int(k0), int(r_base1)); op_mul.run(as1, bs, cTmp); acc_tile(cT1, cur, xs_loc1a, xs_loc1b); }
        }

        if (k0 + BK < I) {
            store_w(nxt, k0 + BK);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto store_weighted = [&](thread auto& cT, uint loc_base) {
        const uint r0 = loc_base + c_fm;
        const uint r1 = r0 + 8u;
        const uint cn0 = n0 + sg_n * 32u + c_fn;
        const uint cn1 = cn0 + 16u;
        if (r0 < count) {
            const uint rk0 = s_rk[r0];
            const float rw0 = s_rw[r0];
            device bfloat* dst = partial_out + size_t(rk0) * size_t(H);
            *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(bfloat(cT[0] * rw0), bfloat(cT[1] * rw0), bfloat(cT[2] * rw0), bfloat(cT[3] * rw0)));
            *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(bfloat(cT[8] * rw0), bfloat(cT[9] * rw0), bfloat(cT[10] * rw0), bfloat(cT[11] * rw0)));
        }
        if (r1 < count) {
            const uint rk1 = s_rk[r1];
            const float rw1 = s_rw[r1];
            device bfloat* dst = partial_out + size_t(rk1) * size_t(H);
            *(device uint2*)(dst + cn0) = as_type<uint2>(bfloat4(bfloat(cT[4] * rw1), bfloat(cT[5] * rw1), bfloat(cT[6] * rw1), bfloat(cT[7] * rw1)));
            *(device uint2*)(dst + cn1) = as_type<uint2>(bfloat4(bfloat(cT[12] * rw1), bfloat(cT[13] * rw1), bfloat(cT[14] * rw1), bfloat(cT[15] * rw1)));
        }
    };

    if (act0) store_weighted(cT0, local0);
    if (act1) store_weighted(cT1, local1);
}

// Deterministic parallel k=0..top_k-1 reduction of `partial_out [rows, top_k, H]` -> `moe_out [rows, H]`
// Grid: (rows, chunks, 1) (e.g. chunks=8 for H=2048), TG: (256, 1, 1)
kernel void q4_moe_sum_k(
    const device bfloat* partial_out [[buffer(0)]],
    device bfloat* moe_out [[buffer(1)]],
    constant Q4MoeParams& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 grid_tgs [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    const uint K_TOP = p.top_k;
    device bfloat* dst = moe_out + size_t(row) * size_t(H);
    const uint d_start = tg_pos.y * 256u + tid;
    const uint d_step = grid_tgs.y * 256u;
    for (uint d = d_start; d < H; d += d_step) {
        float acc = 0.0f;
        for (uint k = 0u; k < K_TOP; ++k) {
            acc += float(partial_out[size_t(row * K_TOP + k) * size_t(H) + d]);
        }
        dst[d] = bfloat(acc);
    }
}

// ============================================================================
// 12. Milestone 2 Accelerator B: Chunkwise WY-Representation GDN Prefill (BT=32)
//     Cuts GDN FP32 state memory traffic by ~21x during prefill while keeping 100%
//     FP32 state exactness (algebraically identical to sequential `q4_gdn_step`!).
//     Grid: (n_v=32, 1, 1), TG: (128, 1, 1)
// ============================================================================

kernel void q4_gdn_chunk_wy(
    const device bfloat* conv_out [[buffer(0)]], // [T, 8192]: q[2048], k[2048], v[4096]
    const device bfloat* a_in [[buffer(1)]],     // [T, 32]
    const device bfloat* b_in [[buffer(2)]],     // [T, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    device float* ssm_state [[buffer(5)]],       // [max_slots, 32, 128, 128] FP32
    device bfloat* y_out [[buffer(6)]],          // [T, 32, 128]
    constant Q4GdnStepParams& p [[buffer(7)]],
    uint hv [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (hv >= p.n_v) return;
    constexpr uint BT = 32u;
    const uint hk = hv / (p.n_v / p.n_k); // 16 QK heads -> 32 V heads (hk = hv >> 1)
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint conv_dim = 2u * key_dim + val_dim;
    const float a_exp = metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    device float4* st4 = (device float4*)(ssm_state + (size_t(p.single_slot_id) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk));

    // Total threadgroup SRAM = 28.25 KiB (< 32 KiB Apple Silicon limit)
    threadgroup float s_G[BT];            // cumulative log-decay G[t] <= 0
    threadgroup float s_beta[BT];         // sigmoid(b[t])
    threadgroup float s_A[BT * BT];       // 4 KiB: A_mat -> T=(I+A)^-1 -> P=causal Q@K^T
    threadgroup bfloat s_K[BT * 128];     // 8 KiB: L2-normalized K[0..L-1, 128]
    threadgroup bfloat s_WU[BT * 128];    // 8 KiB: W[0..L-1, 128], then reused for Q_norm[0..L-1, 128]
    threadgroup bfloat s_U[BT * 128];     // 8 KiB: U -> U_corr[0..L-1, 128]

    for (uint c0 = 0u; c0 < p.n_tokens; c0 += BT) {
        const uint L = min(BT, p.n_tokens - c0);

        // 1. Load & L2-normalize K[0..L-1, 128] into s_K, and compute s_G & s_beta
        if (tid < L) {
            const float av = float(a_in[size_t(c0 + tid) * size_t(p.n_v) + hv]);
            const float bv = float(b_in[size_t(c0 + tid) * size_t(p.n_v) + hv]);
            s_G[tid] = -a_exp * q4_softplus(av + dt_b);
            s_beta[tid] = q4_sigmoid(bv);
        }
        for (uint t = sg_id; t < L; t += 4u) {
            const device bfloat* k_src = conv_out + size_t(c0 + t) * size_t(conv_dim) + key_dim + hk * p.dk;
            float4 k4 = float4(float(k_src[lane * 4u]), float(k_src[lane * 4u + 1u]),
                               float(k_src[lane * 4u + 2u]), float(k_src[lane * 4u + 3u]));
            const float ksq = simd_sum(dot(k4, k4));
            k4 *= rsqrt(ksq + 1e-6f);
            s_K[t * 128u + lane * 4u + 0u] = bfloat(k4.x);
            s_K[t * 128u + lane * 4u + 1u] = bfloat(k4.y);
            s_K[t * 128u + lane * 4u + 2u] = bfloat(k4.z);
            s_K[t * 128u + lane * 4u + 3u] = bfloat(k4.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Inclusive prefix sum of s_G[0..L-1] on thread 0 (L <= 32)
        if (tid == 0u) {
            float acc = 0.0f;
            for (uint t = 0u; t < L; ++t) {
                acc += s_G[t];
                s_G[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Build strictly lower-triangular A_mat[t, j] = beta[t] * exp(G[t] - G[j]) * dot(K[t], K[j]) for j < t
        for (uint idx = tid; idx < BT * BT; idx += 128u) {
            const uint t = idx >> 5;
            const uint j = idx & 31u;
            if (t < L && j < t) {
                float dp = 0.0f;
                const threadgroup bfloat* kt = s_K + t * 128u;
                const threadgroup bfloat* kj = s_K + j * 128u;
                for (uint d = 0u; d < 128u; d += 4u) {
                    dp += float(kt[d]) * float(kj[d]) + float(kt[d + 1u]) * float(kj[d + 1u]) +
                          float(kt[d + 2u]) * float(kj[d + 2u]) + float(kt[d + 3u]) * float(kj[d + 3u]);
                }
                s_A[idx] = s_beta[t] * metal::exp(s_G[t] - s_G[j]) * dp;
            } else {
                s_A[idx] = (t == j && t < L) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Invert (I + A) in-place into unit lower-triangular T = (I + A)^-1 using simdgroup 0 (32 lanes = cols j=0..31)
        if (sg_id == 0u) {
            for (uint t = 1u; t < L; ++t) {
                float val = 0.0f;
                if (lane < t) {
                    // T[t, lane] = -sum_{m=lane..t-1} A[t, m] * T[m, lane]
                    float acc = 0.0f;
                    for (uint m = lane; m < t; ++m) {
                        acc = fma(s_A[t * BT + m], s_A[m * BT + lane], acc);
                    }
                    val = -acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < t) s_A[t * BT + lane] = val;
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Build W[t, d] in s_WU and U[t, d] in s_U (128 threads = d = 0..127!)
        {
            const uint d = tid;
            float bk_scaled[BT];
            float bv_scaled[BT];
            for (uint j = 0u; j < L; ++j) {
                bk_scaled[j] = s_beta[j] * metal::exp(s_G[j]) * float(s_K[j * 128u + d]);
                const float v_jd = float(conv_out[size_t(c0 + j) * size_t(conv_dim) + 2u * key_dim + hv * p.dv + d]);
                bv_scaled[j] = s_beta[j] * v_jd;
            }
            for (uint t = 0u; t < L; ++t) {
                float w_td = 0.0f;
                float u_td = 0.0f;
                const threadgroup float* t_row = s_A + t * BT;
                for (uint j = 0u; j <= t; ++j) {
                    const float tij = t_row[j];
                    w_td = fma(tij, bk_scaled[j], w_td);
                    u_td = fma(tij, bv_scaled[j], u_td);
                }
                s_WU[t * 128u + d] = bfloat(w_td);
                s_U[t * 128u + d] = bfloat(u_td);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Compute U_corr = U - W @ S^T in-place in s_U (4 simdgroups split 128 dv rows; read S once coalesced!)
        for (uint dv_idx = sg_id; dv_idx < p.dv; dv_idx += 4u) {
            const float4 s4 = st4[dv_idx * 32u + lane];
            for (uint t = 0u; t < L; ++t) {
                const threadgroup bfloat* wt = s_WU + t * 128u + lane * 4u;
                const float4 w4 = float4(float(wt[0]), float(wt[1]), float(wt[2]), float(wt[3]));
                const float ws = simd_sum(dot(s4, w4));
                if (lane == 0u) {
                    s_U[t * 128u + dv_idx] = bfloat(float(s_U[t * 128u + dv_idx]) - ws);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Load & L2-normalize Q[0..L-1, 128] (with q_inv_scale) into s_WU (reusing W buffer!)
        for (uint t = sg_id; t < L; t += 4u) {
            const device bfloat* q_src = conv_out + size_t(c0 + t) * size_t(conv_dim) + hk * p.dk;
            float4 q4 = float4(float(q_src[lane * 4u]), float(q_src[lane * 4u + 1u]),
                               float(q_src[lane * 4u + 2u]), float(q_src[lane * 4u + 3u]));
            const float qsq = simd_sum(dot(q4, q4));
            q4 *= rsqrt(qsq + 1e-6f) * p.q_inv_scale;
            s_WU[t * 128u + lane * 4u + 0u] = bfloat(q4.x);
            s_WU[t * 128u + lane * 4u + 1u] = bfloat(q4.y);
            s_WU[t * 128u + lane * 4u + 2u] = bfloat(q4.z);
            s_WU[t * 128u + lane * 4u + 3u] = bfloat(q4.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Compute causal intra-chunk P[t, j] = exp(G[t] - G[j]) * dot(Q[t], K[j]) for j <= t in s_A
        for (uint idx = tid; idx < BT * BT; idx += 128u) {
            const uint t = idx >> 5;
            const uint j = idx & 31u;
            if (t < L && j <= t) {
                float dp = 0.0f;
                const threadgroup bfloat* qt = s_WU + t * 128u;
                const threadgroup bfloat* kj = s_K + j * 128u;
                for (uint d = 0u; d < 128u; d += 4u) {
                    dp += float(qt[d]) * float(kj[d]) + float(qt[d + 1u]) * float(kj[d + 1u]) +
                          float(qt[d + 2u]) * float(kj[d + 2u]) + float(qt[d + 3u]) * float(kj[d + 3u]);
                }
                s_A[idx] = metal::exp(s_G[t] - s_G[j]) * dp;
            } else {
                s_A[idx] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7. Single pass over S[dv, dk]: emit Y = exp(G[t])*(Q @ S^T) + P @ U_corr AND update S_new!
        const float g_end = s_G[L - 1u];
        const float exp_g_end = metal::exp(g_end);
        float exp_g_diff[BT];
        float exp_g_cur[BT];
        for (uint t = 0u; t < L; ++t) {
            exp_g_cur[t] = metal::exp(s_G[t]);
            exp_g_diff[t] = metal::exp(g_end - s_G[t]);
        }

        for (uint dv_idx = sg_id; dv_idx < p.dv; dv_idx += 4u) {
            device float4* row_st4 = st4 + dv_idx * 32u;
            const float4 s_old = row_st4[lane];
            float4 s_new = s_old * exp_g_end;

            for (uint t = 0u; t < L; ++t) {
                const threadgroup bfloat* qt = s_WU + t * 128u + lane * 4u;
                const float4 q4 = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float y_inter = exp_g_cur[t] * simd_sum(dot(s_old, q4));

                const threadgroup bfloat* kt = s_K + t * 128u + lane * 4u;
                const float4 k4 = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float uc_t = float(s_U[t * 128u + dv_idx]);
                s_new = fma(k4, float4(exp_g_diff[t] * uc_t), s_new);

                if (lane == 0u) {
                    float y_intra = 0.0f;
                    const threadgroup float* p_row = s_A + t * BT;
                    for (uint j = 0u; j <= t; ++j) {
                        y_intra = fma(p_row[j], float(s_U[j * 128u + dv_idx]), y_intra);
                    }
                    y_out[(size_t(c0 + t) * size_t(p.n_v) + hv) * size_t(p.dv) + dv_idx] = bfloat(y_inter + y_intra);
                }
            }
            row_st4[lane] = s_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 12b. Full-GPU 2-Pass Metal 4.0 NAX Chunkwise WY GDN Prefill (BT=32) — v3b2
//      Head-Major `[head, T_pad, 128]` intermediates + BF16 `wy_P` + precomputed `wy_G` (expG, expGdiff)!
//      Pass 1 (`q4_gdn_chunk_prep`): ONLY 3 barriers total! `simd_prefix_inclusive_sum` + direct register stores!
//      Pass 2 (`q4_gdn_chunk_state_out`): ONLY 2 barriers/chunk, `14.0 KiB` SRAM (2x occupancy!),
//      ZERO `s_A`/`s_P`/`s_C` copies, direct `device bfloat` NAX (`tW, tQ, tK, tP`), ZERO `metal::exp`!
// ============================================================================

kernel void q4_gdn_chunk_prep(
    const device bfloat* conv_out [[buffer(0)]], // [T, 8192]: q[2048], k[2048], v[4096]
    const device bfloat* a_in [[buffer(1)]],     // [T, 32]
    const device bfloat* b_in [[buffer(2)]],     // [T, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    device bfloat* wy_Q [[buffer(5)]],           // [16, T_pad, 128] head-major
    device bfloat* wy_K [[buffer(6)]],           // [16, T_pad, 128] head-major
    device bfloat* wy_W [[buffer(7)]],           // [32, T_pad, 128] head-major
    device bfloat* wy_U [[buffer(8)]],           // [32, T_pad, 128] head-major
    device bfloat* wy_P [[buffer(9)]],           // [32, T_pad, 32] head-major BF16
    device float2* wy_G [[buffer(10)]],          // [32, T_pad] (exp(G[t]), exp(g_end - G[t]))
    constant Q4GdnStepParams& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Grid: (n_v=32, num_chunks, 1), TG: (128, 1, 1)
    constexpr uint BT = 32u;
    const uint hv = tg_pos.x;
    const uint chunk = tg_pos.y;
    const uint c0 = chunk * BT;
    if (hv >= p.n_v || c0 >= p.n_tokens) return;
    const uint L = min(BT, p.n_tokens - c0);
    const uint num_chunks = (p.n_tokens + BT - 1u) / BT;
    const size_t T_pad = size_t(num_chunks) * size_t(BT);

    const uint hk = hv / (p.n_v / p.n_k); // 16 QK heads -> 32 V heads
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint conv_dim = 2u * key_dim + val_dim;
    const float a_exp = metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    threadgroup bfloat s_K[BT * 128];   // 8 KiB (K, later reused for BV_scaled)
    threadgroup bfloat s_Q[BT * 128];   // 8 KiB (Q, later reused for BK_scaled)
    threadgroup float s_M[BT * BT];     // 4 KiB (I + A -> T = (I + A)^-1)
    threadgroup bfloat s_Tb[BT * BT];   // 2 KiB (BF16 T)
    threadgroup float s_G[BT];
    threadgroup float s_beta[BT];
    threadgroup float s_expG[BT];

    // Phase 0: Prefix-sum G on sg 0 via 1-instruction simd_prefix_inclusive_sum + normalize Q & K across all 4 SGs
    if (sg_id == 0u) {
        float g_step = 0.0f;
        float beta_v = 0.0f;
        if (lane < L) {
            const float av = float(a_in[size_t(c0 + lane) * size_t(p.n_v) + hv]);
            const float bv = float(b_in[size_t(c0 + lane) * size_t(p.n_v) + hv]);
            g_step = -a_exp * q4_softplus(av + dt_b);
            beta_v = q4_sigmoid(bv);
        }
        const float g_cum = simd_prefix_inclusive_sum(g_step);
        const float g_end = simd_broadcast(g_cum, ushort(L - 1u));
        const float eg = (lane < L) ? metal::exp(g_cum) : 0.0f;
        const float egd = (lane < L) ? metal::exp(g_end - g_cum) : 0.0f;
        s_G[lane] = g_cum;
        s_beta[lane] = beta_v;
        s_expG[lane] = eg;
        wy_G[size_t(hv) * T_pad + size_t(c0 + lane)] = float2(eg, egd);
    }

    const bool write_qk = ((hv % (p.n_v / p.n_k)) == 0u);
    const size_t qk_head_base = size_t(hk) * T_pad * 128u;
    for (uint t = sg_id; t < BT; t += 4u) {
        bfloat4 kb = bfloat4(bfloat(0.0f));
        bfloat4 qb = bfloat4(bfloat(0.0f));
        if (t < L) {
            const device bfloat* row_p = conv_out + size_t(c0 + t) * size_t(conv_dim);
            const device bfloat* q_src = row_p + hk * p.dk;
            const device bfloat* k_src = row_p + key_dim + hk * p.dk;
            float4 k4 = float4(as_type<bfloat4>(*(const device uint2*)(k_src + lane * 4u)));
            k4 *= rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
            float4 q4 = float4(as_type<bfloat4>(*(const device uint2*)(q_src + lane * 4u)));
            q4 *= rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * p.q_inv_scale;
            kb = bfloat4(k4);
            qb = bfloat4(q4);
        }
        *(threadgroup bfloat4*)(s_K + t * 128u + lane * 4u) = kb;
        *(threadgroup bfloat4*)(s_Q + t * 128u + lane * 4u) = qb;
        if (write_qk) {
            const size_t qk_off = qk_head_base + size_t(c0 + t) * 128u + lane * 4u;
            *(device bfloat4*)(wy_K + qk_off) = kb;
            *(device bfloat4*)(wy_Q + qk_off) = qb;
        }
    }
    // --- BARRIER 1 ---
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    auto tK = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_K, dextents<int, 2>(128, 32));
    auto tQ = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_Q, dextents<int, 2>(128, 32));
    auto tTb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_Tb, dextents<int, 2>(32, 32));

    constexpr auto desc_qk = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;

    // Phase 1: NAX P = causal(exp(G[t]-G[j]) * Q @ K^T) -> direct register store to head-major BF16 wy_P!
    // AND NAX A = K @ K^T -> direct register store of (I + A) into s_M (ZERO intermediate barrier!)
    {
        auto sQ0 = tQ.slice<64, 16>(0, int(sg_m * 16u));
        auto sK0 = tK.slice<64, 16>(0, int(sg_n * 16u));
        auto sQ1 = tQ.slice<64, 16>(64, int(sg_m * 16u));
        auto sK1 = tK.slice<64, 16>(64, int(sg_n * 16u));
        auto cP = op_qk.get_destination_cooperative_tensor<decltype(sQ0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cP.get_capacity(); ++i) cP[i] = 0.0f;
        op_qk.run(sQ0, sK0, cP);
        op_qk.run(sQ1, sK1, cP);

        device bfloat* p_dst = wy_P + (size_t(hv) * T_pad + size_t(c0)) * 32u;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cP.get_capacity(); ++i) {
            const auto ci = cP.get_multidimensional_index(i);
            const uint j = sg_n * 16u + uint(ci[0]);
            const uint t = sg_m * 16u + uint(ci[1]);
            p_dst[t * 32u + j] = (t < L && j <= t) ? bfloat(metal::exp(s_G[t] - s_G[j]) * cP[i]) : bfloat(0.0f);
        }

        auto sKa0 = tK.slice<64, 16>(0, int(sg_m * 16u));
        auto sKa1 = tK.slice<64, 16>(64, int(sg_m * 16u));
        auto cA = op_qk.get_destination_cooperative_tensor<decltype(sKa0), decltype(sK0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cA.get_capacity(); ++i) cA[i] = 0.0f;
        op_qk.run(sKa0, sK0, cA);
        op_qk.run(sKa1, sK1, cA);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cA.get_capacity(); ++i) {
            const auto ci = cA.get_multidimensional_index(i);
            const uint j = sg_n * 16u + uint(ci[0]);
            const uint t = sg_m * 16u + uint(ci[1]);
            float v = 0.0f;
            if (t < L && j < t) v = s_beta[t] * metal::exp(s_G[t] - s_G[j]) * cA[i];
            else if (t == j && t < L) v = 1.0f;
            s_M[t * BT + j] = v;
        }
    }
    // --- BARRIER 2 ---
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: OVERLAPPED!
    //   - sg 0 inverts (I + A) in s_M -> T and converts s_M -> s_Tb!
    //   - sg 1..3 (96 threads) simultaneously build s_Q = BK_scaled AND s_K = BV_scaled in 1 pass!
    if (sg_id == 0u) {
        s_Tb[lane] = bfloat(s_M[lane]); // row 0
        for (uint t = 1u; t < L; ++t) {
            float val = s_M[t * BT + lane];
            if (lane < t) {
                float acc = 0.0f;
                for (uint m = lane; m < t; ++m) {
                    acc = fma(s_M[t * BT + m], s_M[m * BT + lane], acc);
                }
                val = -acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < t) s_M[t * BT + lane] = val;
            s_Tb[t * BT + lane] = bfloat(val);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t = L; t < BT; ++t) {
            s_Tb[t * BT + lane] = bfloat(0.0f);
        }
    } else {
        const uint sub_tid = tid - 32u; // 0..95
        for (uint idx = sub_tid; idx < BT * 128u; idx += 96u) {
            const uint t = idx >> 7;
            const uint d = idx & 127u;
            if (t < L) {
                const float bt = s_beta[t];
                const float k_val = float(s_K[idx]);
                s_Q[idx] = bfloat(bt * s_expG[t] * k_val);
                const float v_td = float(conv_out[size_t(c0 + t) * size_t(conv_dim) + 2u * key_dim + hv * p.dv + d]);
                s_K[idx] = bfloat(bt * v_td);
            } else {
                s_Q[idx] = bfloat(0.0f);
                s_K[idx] = bfloat(0.0f);
            }
        }
    }
    // --- BARRIER 3 ---
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: NAX W = T @ BK_scaled & U = T @ BV_scaled -> DIRECT register stores to head-major wy_W & wy_U! (0 barriers!)
    constexpr auto desc_wu = matmul2d_descriptor(
        16, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_wu, execution_simdgroup> op_wu;
    auto sTb_m = tTb.slice<32, 16>(0, int(sg_m * 16u));

    device bfloat* w_dst = wy_W + (size_t(hv) * T_pad + size_t(c0)) * 128u;
    device bfloat* u_dst = wy_U + (size_t(hv) * T_pad + size_t(c0)) * 128u;

    #pragma unroll
    for (uint d0 = 0u; d0 < 128u; d0 += 32u) {
        const uint d_base = d0 + sg_n * 16u;
        auto sBK_n = tQ.slice<16, 32>(int(d_base), 0);
        auto cW = op_wu.get_destination_cooperative_tensor<decltype(sTb_m), decltype(sBK_n), float>();
        op_wu.run(sTb_m, sBK_n, cW);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cW.get_capacity(); ++i) {
            const auto ci = cW.get_multidimensional_index(i);
            const uint d = d_base + uint(ci[0]);
            const uint t = sg_m * 16u + uint(ci[1]);
            w_dst[t * 128u + d] = bfloat(cW[i]);
        }

        auto sBV_n = tK.slice<16, 32>(int(d_base), 0);
        auto cU = op_wu.get_destination_cooperative_tensor<decltype(sTb_m), decltype(sBV_n), float>();
        op_wu.run(sTb_m, sBV_n, cU);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cU.get_capacity(); ++i) {
            const auto ci = cU.get_multidimensional_index(i);
            const uint d = d_base + uint(ci[0]);
            const uint t = sg_m * 16u + uint(ci[1]);
            u_dst[t * 128u + d] = bfloat(cU[i]);
        }
    }
}

kernel void q4_gdn_chunk_state_out(
    device bfloat* wy_Q [[buffer(0)]],         // [16, T_pad, 128] head-major
    device bfloat* wy_K [[buffer(1)]],         // [16, T_pad, 128] head-major
    device bfloat* wy_W [[buffer(2)]],         // [32, T_pad, 128] head-major
    const device bfloat* wy_U [[buffer(3)]],   // [32, T_pad, 128] head-major
    device bfloat* wy_P [[buffer(4)]],         // [32, T_pad, 32] head-major BF16
    const device float2* wy_G [[buffer(5)]],   // [32, T_pad] (exp(G[t]), exp(g_end - G[t]))
    device float* ssm_state [[buffer(6)]],     // [max_slots, 32, 128, 128] FP32
    device bfloat* y_out [[buffer(7)]],        // [T, 32, 128]
    constant Q4GdnStepParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // Grid: (n_v=32, dv_tiles=8, 1) -> 256 TGs across 64 cores! TG: (128, 1, 1)
    constexpr uint BT = 32u;
    const uint hv = tg_pos.x;
    const uint dv0 = tg_pos.y * 16u;
    if (hv >= p.n_v || dv0 >= p.dv) return;
    const uint hk = hv / (p.n_v / p.n_k);
    const uint num_chunks = (p.n_tokens + BT - 1u) / BT;
    const uint T_pad = num_chunks * BT;

    device float* st_base = ssm_state + ((size_t(p.single_slot_id) * size_t(p.n_v) + hv) * size_t(p.dv) + dv0) * 128u;
    const device bfloat* u_head = wy_U + size_t(hv) * size_t(T_pad) * 128u + dv0;
    const device float2* g_head = wy_G + size_t(hv) * size_t(T_pad);

    // 14.0 KiB total SRAM (< 16 KiB -> FULL 2x OCCUPANCY!), ZERO s_A / s_P / s_C copies!
    threadgroup float s_S[16 * 128];   // 8 KiB exact FP32 recurrent state (loaded once, stored once!)
    threadgroup bfloat s_B[16 * 128];  // 4 KiB BF16 snapshot of s_S (updated inline with s_S!)
    threadgroup bfloat s_Ub[BT * 16];  // 1 KiB U_corr [32, 16]
    threadgroup bfloat s_Ut[16 * BT];  // 1 KiB (exp(g_end - G) * U_corr)^T [16, 32]

    // Load exact FP32 state slice + initial BF16 snapshot ONCE
    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
        const float sv = st_base[idx];
        s_S[idx] = sv;
        s_B[idx] = bfloat(sv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Direct `device bfloat` head-major tensors (0 SRAM staging copies!)
    auto tW = tensor<device bfloat, dextents<int, 2>, tensor_inline>(wy_W + size_t(hv) * size_t(T_pad) * 128u, dextents<int, 2>(128, int(T_pad)));
    auto tQ = tensor<device bfloat, dextents<int, 2>, tensor_inline>(wy_Q + size_t(hk) * size_t(T_pad) * 128u, dextents<int, 2>(128, int(T_pad)));
    auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(wy_K + size_t(hk) * size_t(T_pad) * 128u, dextents<int, 2>(128, int(T_pad)));
    auto tP = tensor<device bfloat, dextents<int, 2>, tensor_inline>(wy_P + size_t(hv) * size_t(T_pad) * 32u, dextents<int, 2>(32, int(T_pad)));

    auto tB  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_B, dextents<int, 2>(128, 16));
    auto tUb = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_Ub, dextents<int, 2>(16, 32));
    auto tUt = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_Ut, dextents<int, 2>(32, 16));

    auto sB0 = tB.slice<64, 16>(0, 0);
    auto sB1 = tB.slice<64, 16>(64, 0);
    auto sUb_0 = tUb.slice<16, 32>(0, 0);
    auto sUt_0 = tUt.slice<32, 16>(0, 0);

    constexpr auto desc_sread = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_intra = matmul2d_descriptor(
        16, 16, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_upd = matmul2d_descriptor(
        16, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_sread, execution_simdgroup> op_sread;
    matmul2d<desc_intra, execution_simdgroup> op_intra;
    matmul2d<desc_upd, execution_simdgroup> op_upd;

    const bool is_ws_sg = (sg_id < 2u);
    const uint m_half = sg_id & 1u; // 0: rows 0..15, 1: rows 16..31

    for (uint chunk = 0u; chunk < num_chunks; ++chunk) {
        const uint c0 = chunk * BT;
        const uint L = min(BT, p.n_tokens - c0);
        const float exp_g_end = g_head[c0 + L - 1u].x;

        if (is_ws_sg) {
            // Phase 1 (sg 0, 1): WS = W @ S^T -> direct register U_corr -> s_Ub & transposed s_Ut!
            auto sW0 = tW.slice<64, 16>(0, int(c0 + m_half * 16u));
            auto sW1 = tW.slice<64, 16>(64, int(c0 + m_half * 16u));
            auto cWS = op_sread.get_destination_cooperative_tensor<decltype(sW0), decltype(sB0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cWS.get_capacity(); ++i) cWS[i] = 0.0f;
            op_sread.run(sW0, sB0, cWS);
            op_sread.run(sW1, sB1, cWS);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cWS.get_capacity(); ++i) {
                const auto ci = cWS.get_multidimensional_index(i);
                const uint d = uint(ci[0]);
                const uint t = m_half * 16u + uint(ci[1]);
                const float uc = (t < L) ? (float(u_head[size_t(c0 + t) * 128u + d]) - cWS[i]) : 0.0f;
                const float egd = (t < L) ? g_head[c0 + t].y : 0.0f;
                s_Ub[t * 16u + d] = bfloat(uc);
                s_Ut[d * BT + t] = bfloat(egd * uc);
            }

            // --- BARRIER 1 ---
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 2 (sg 0, 1): S_new = exp(g_end)*S + s_Ut [16, 32] @ tK [32, 128] (sg 0: k=0..63, sg 1: k=64..127)
            // Updates BOTH s_S (exact FP32) AND s_B (BF16 snapshot for next chunk!) inline from registers!
            const uint k_sg_base = sg_id * 64u;
            #pragma unroll
            for (uint kt = 0u; kt < 2u; ++kt) {
                const uint k_base = k_sg_base + kt * 32u;
                auto sK_n = tK.slice<32, 32>(int(k_base), int(c0));
                auto cUpd = op_upd.get_destination_cooperative_tensor<decltype(sUt_0), decltype(sK_n), float>();
                op_upd.run(sUt_0, sK_n, cUpd);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cUpd.get_capacity(); ++i) {
                    const auto ci = cUpd.get_multidimensional_index(i);
                    const uint k = k_base + uint(ci[0]);
                    const uint d = uint(ci[1]);
                    const float s_new = fma(s_S[d * 128u + k], exp_g_end, cUpd[i]);
                    s_S[d * 128u + k] = s_new;
                    s_B[d * 128u + k] = bfloat(s_new);
                }
            }

            // --- BARRIER 2 ---
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Phase 1 (sg 2, 3): Y_inter = exp(G[t]) * (Q @ S^T) — KEPT IN REGISTERS across Barrier 1!
            auto sQ0 = tQ.slice<64, 16>(0, int(c0 + m_half * 16u));
            auto sQ1 = tQ.slice<64, 16>(64, int(c0 + m_half * 16u));
            auto cY = op_sread.get_destination_cooperative_tensor<decltype(sQ0), decltype(sB0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cY.get_capacity(); ++i) cY[i] = 0.0f;
            op_sread.run(sQ0, sB0, cY);
            op_sread.run(sQ1, sB1, cY);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cY.get_capacity(); ++i) {
                const auto ci = cY.get_multidimensional_index(i);
                const uint t = m_half * 16u + uint(ci[1]);
                cY[i] *= (t < L) ? g_head[c0 + t].x : 0.0f;
            }

            // --- BARRIER 1 ---
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Phase 2 (sg 2, 3): Accumulate Y_intra = tP @ s_Ub DIRECTLY into register-resident cY -> emit y_out!
            auto sP_m = tP.slice<32, 16>(0, int(c0 + m_half * 16u));
            op_intra.run(sP_m, sUb_0, cY);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cY.get_capacity(); ++i) {
                const auto ci = cY.get_multidimensional_index(i);
                const uint d = uint(ci[0]);
                const uint t = m_half * 16u + uint(ci[1]);
                if (t < L) {
                    y_out[(size_t(c0 + t) * size_t(p.n_v) + hv) * 128u + dv0 + d] = bfloat(cY[i]);
                }
            }

            // --- BARRIER 2 ---
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store updated exact FP32 state slice ONCE
    for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
        st_base[idx] = s_S[idx];
    }
}

// ============================================================================
// 13. Milestone 3: Single-CB Speculative Decoding (Deferred Ping-Pong Rollback,
//     DFlash2 Block-Diffusion Drafter + CandidateSelector, and MTP Head)
// ============================================================================

// Copy target hidden-state tap `sub_in [M, H]` -> `taps_out [M, num_taps * H]` at `tap_idx * H`.
// Grid: (rows, 1, 1), TG: (256, 1, 1) (uint4 coalesced: 256 * 8 = 2048 dims in 1 pass!)
kernel void q4_copy_dflash_tap(
    const device bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant Q4TapCopyParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    const uint n8 = H >> 3;
    const device uint4* s4 = (const device uint4*)(src + size_t(row) * size_t(H));
    device uint4* d4 = (device uint4*)(dst + (size_t(row) * size_t(p.num_taps) + size_t(p.tap_idx)) * size_t(H));
    for (uint i = tid; i < n8; i += 256u) {
        d4[i] = s4[i];
    }
}

// Ping-Pong Verify PLE Dilated Conv (`M <= 8` single-slot): reads `conv_state_src`, writes `conv_state_dst`
// leaving `conv_state_src` untouched for zero-overhead 1-dispatch rollback on partial rejection!
// Grid: (channels / 256, 1, 1), TG: (256, 1, 1)
kernel void q4_ple_dilated_conv_verify(
    device bfloat* hyper [[buffer(0)]],
    const device bfloat* gated [[buffer(1)]],
    const device bfloat* norm_gated [[buffer(2)]],
    const device bfloat* conv_w [[buffer(3)]],
    const device bfloat* conv_state_src [[buffer(4)]],
    device bfloat* conv_state_dst [[buffer(5)]],
    constant Q4PleConvParams& p [[buffer(6)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;
    const uint C = p.channels;
    const uint SL = p.state_len; // 9
    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    const uint slot = p.single_slot_id;
    const device bfloat* st_s = conv_state_src + size_t(slot) * size_t(SL * C);
    device bfloat* st_d = conv_state_dst + size_t(slot) * size_t(SL * C);

    float h0 = float(st_s[0u * C + ch]), h1 = float(st_s[1u * C + ch]), h2 = float(st_s[2u * C + ch]);
    float h3 = float(st_s[3u * C + ch]), h4 = float(st_s[4u * C + ch]), h5 = float(st_s[5u * C + ch]);
    float h6 = float(st_s[6u * C + ch]), h7 = float(st_s[7u * C + ch]), h8 = float(st_s[8u * C + ch]);

    for (uint t = 0u; t < p.n_tokens; ++t) {
        const size_t idx = size_t(t) * size_t(C) + ch;
        const float x_cur = float(norm_gated[idx]);
        const float y_conv = q4_silu(w0 * h0 + w1 * h3 + w2 * h6 + w3 * x_cur);
        hyper[idx] = bfloat(float(hyper[idx]) + float(gated[idx]) + y_conv);
        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x_cur;
    }
    st_d[0u * C + ch] = bfloat(h0); st_d[1u * C + ch] = bfloat(h1); st_d[2u * C + ch] = bfloat(h2);
    st_d[3u * C + ch] = bfloat(h3); st_d[4u * C + ch] = bfloat(h4); st_d[5u * C + ch] = bfloat(h5);
    st_d[6u * C + ch] = bfloat(h6); st_d[7u * C + ch] = bfloat(h7); st_d[8u * C + ch] = bfloat(h8);
}

// 1-Dispatch PLE Conv State Rollback (`1 <= commit_len <= 8`): shifts `(src[0..8], trace[0..c-1])` -> `dst[0..8]`!
// Grid: (channels / 256, 1, 1), TG: (256, 1, 1)
kernel void q4_ple_conv_rollback(
    const device bfloat* conv_state_src [[buffer(0)]],
    const device bfloat* ple_norm_trace [[buffer(1)]], // [M, 8192]
    device bfloat* conv_state_dst [[buffer(2)]],
    constant Q4PleRollbackParams& p [[buffer(3)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;
    const uint C = p.channels;
    const uint SL = p.state_len; // 9
    const uint c = p.commit_len;
    const device bfloat* st_s = conv_state_src + size_t(p.slot_id) * size_t(SL * C);
    device bfloat* st_d = conv_state_dst + size_t(p.slot_id) * size_t(SL * C);
    #pragma unroll
    for (uint i = 0u; i < 9u; ++i) {
        const uint k = i + c;
        st_d[i * C + ch] = (k < SL) ? st_s[k * C + ch] : ple_norm_trace[size_t(k - SL) * size_t(C) + ch];
    }
}

// Ping-Pong Verify GDN Conv1d (`M <= 8` single-slot): reads `conv_state_src`, writes `conv_state_dst`!
// Grid: (channels / 64, 1, 1), TG: (64, 1, 1)
kernel void q4_gdn_conv_silu_verify(
    const device bfloat* mixed_qkv [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_state_src [[buffer(2)]],
    device bfloat* conv_state_dst [[buffer(3)]],
    device bfloat* conv_out [[buffer(4)]],
    constant Q4GdnConvParams& p [[buffer(5)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= p.channels) return;
    const uint C = p.channels;
    const float w0 = float(conv_w[size_t(ch) * 4u + 0u]);
    const float w1 = float(conv_w[size_t(ch) * 4u + 1u]);
    const float w2 = float(conv_w[size_t(ch) * 4u + 2u]);
    const float w3 = float(conv_w[size_t(ch) * 4u + 3u]);

    const uint slot = p.single_slot_id;
    const device bfloat* st_s = conv_state_src + size_t(slot) * size_t(3u * C);
    device bfloat* st_d = conv_state_dst + size_t(slot) * size_t(3u * C);
    float s0 = float(st_s[0u * C + ch]);
    float s1 = float(st_s[1u * C + ch]);
    float s2 = float(st_s[2u * C + ch]);
    for (uint t = 0u; t < p.n_tokens; ++t) {
        const size_t idx = size_t(t) * size_t(C) + ch;
        const float x_cur = float(mixed_qkv[idx]);
        conv_out[idx] = bfloat(q4_silu(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x_cur));
        s0 = s1; s1 = s2; s2 = x_cur;
    }
    st_d[0u * C + ch] = bfloat(s0);
    st_d[1u * C + ch] = bfloat(s1);
    st_d[2u * C + ch] = bfloat(s2);
}

// 1-Dispatch ALL-30-Layer GDN Conv State Rollback (`1 <= commit_len <= 8`)!
// Grid: (conv_dim / 256 = 32, n_layers = 30, 1), TG: (256, 1, 1)
kernel void q4_gdn_conv_rollback_all(
    const device bfloat* conv_state_src [[buffer(0)]],  // [30, max_slots, 3, 8192]
    const device bfloat* qkv_trace [[buffer(1)]],       // [30, max_verify, 8192]
    device bfloat* conv_state_dst [[buffer(2)]],        // [30, max_slots, 3, 8192]
    constant Q4GdnReplayParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint ch = tg_pos.x * 256u + tid;
    const uint layer = tg_pos.y;
    if (ch >= p.conv_dim || layer >= p.n_layers) return;

    const uint C = p.conv_dim;
    const size_t st_off = (size_t(layer) * size_t(p.max_slots) + size_t(p.slot_id)) * size_t(3u * C);
    const device bfloat* st_s = conv_state_src + st_off;
    device bfloat* st_d = conv_state_dst + st_off;
    const device bfloat* tr = qkv_trace + size_t(layer) * size_t(p.max_verify * C);
    const uint c = p.commit_len;

    #pragma unroll
    for (uint i = 0u; i < 3u; ++i) {
        const uint k = i + c;
        st_d[i * C + ch] = (k < 3u) ? st_s[k * C + ch] : tr[size_t(k - 3u) * size_t(C) + ch];
    }
}

// 4-Way DV-Split Ping-Pong GDN Verify Step (`M <= 8` single-slot, 128 TGs = 2 full waves on 64 cores!):
// Reads `S_0` from `ssm_src`, steps `t = 0..M-1` in registers (ONLY 1 barrier, 8 KiB SRAM -> 2x occupancy!),
// writes `S_M` to `ssm_dst` leaving `ssm_src` completely untouched for zero-copy rollback!
// Grid: (n_v = 32, 4, 1), TG: (128, 1, 1)
kernel void q4_gdn_step_verify(
    const device bfloat* conv_out [[buffer(0)]], // [M, 8192]
    const device bfloat* a_in [[buffer(1)]],     // [M, 32]
    const device bfloat* b_in [[buffer(2)]],     // [M, 32]
    const device bfloat* A_log [[buffer(3)]],    // [32]
    const device bfloat* dt_bias [[buffer(4)]],  // [32]
    const device float* ssm_src [[buffer(5)]],   // [max_slots, 32, 128, 128] FP32 (READ-ONLY!)
    device float* ssm_dst [[buffer(6)]],         // [max_slots, 32, 128, 128] FP32
    device bfloat* y_out [[buffer(7)]],          // [M, 32, 128]
    constant Q4GdnStepParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint qtr = tg_pos.y; // 0..3
    if (hv >= p.n_v || qtr >= 4u) return;
    const uint hk = hv >> 1;
    const uint M = p.n_tokens; // 1..8
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint conv_dim = 2u * key_dim + val_dim;
    const float a_exp = metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    threadgroup float s_q[8 * 128]; // 4 KiB
    threadgroup float s_k[8 * 128]; // 4 KiB
    threadgroup float s_g[8];
    threadgroup float s_beta[8];

    // Phase 0: 4 SGs normalize Q & K for all M <= 8 tokens ONCE into SRAM!
    const uint k0 = lane * 4u;
    for (uint t = sg_id; t < M; t += 4u) {
        const device bfloat* row_p = conv_out + size_t(t) * size_t(conv_dim);
        float4 q4 = float4(as_type<bfloat4>(*(const device uint2*)(row_p + hk * p.dk + k0)));
        float4 k4 = float4(as_type<bfloat4>(*(const device uint2*)(row_p + key_dim + hk * p.dk + k0)));
        q4 *= rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * p.q_inv_scale;
        k4 *= rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
        *(threadgroup float4*)(s_q + t * 128u + k0) = q4;
        *(threadgroup float4*)(s_k + t * 128u + k0) = k4;
        if (lane == 0u) {
            const float av = float(a_in[size_t(t) * size_t(p.n_v) + hv]);
            const float bv = float(b_in[size_t(t) * size_t(p.n_v) + hv]);
            s_g[t] = metal::exp(-a_exp * q4_softplus(av + dt_b));
            s_beta[t] = q4_sigmoid(bv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Each SG steps its 8 DV rows through all M tokens in registers -> 1 read & 1 write of S!
    const size_t st_off = (size_t(p.single_slot_id) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk);
    const device float4* src4 = (const device float4*)(ssm_src + st_off);
    device float4* dst4 = (device float4*)(ssm_dst + st_off);
    const uint dv_base = qtr * 32u + sg_id * 8u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint dv_idx = dv_base + r;
        float4 s4 = src4[dv_idx * 32u + lane];
        for (uint t = 0u; t < M; ++t) {
            const float4 k4 = *(const threadgroup float4*)(s_k + t * 128u + k0);
            const float4 q4 = *(const threadgroup float4*)(s_q + t * 128u + k0);
            s4 *= s_g[t];
            const float kv_mem = simd_sum(dot(s4, k4));
            const float v_val = float(conv_out[size_t(t) * size_t(conv_dim) + 2u * key_dim + hv * p.dv + dv_idx]);
            const float delta = (v_val - kv_mem) * s_beta[t];
            s4 = fma(k4, float4(delta), s4);
            const float yv = simd_sum(dot(s4, q4));
            if (lane == 0u) {
                y_out[(size_t(t) * size_t(p.n_v) + hv) * size_t(p.dv) + dv_idx] = bfloat(yv);
            }
        }
        dst4[dv_idx * 32u + lane] = s4;
    }
}

// 1-Dispatch ALL-30-Layer Deferred GDN FP32 State Replay Rollback (`1 <= commit_len <= 7`)!
// Replays `t = 0 .. commit_len - 1` from `ssm_src[layer, slot]` -> `ssm_dst[layer, slot]` using
// the already-recorded `(conv_trace, a_trace, b_trace)` — ZERO QMMs, ZERO Q normalization, 4 KiB SRAM!
// Grid: (n_v = 32, 4, n_layers = 30), TG: (128, 1, 1)
kernel void q4_gdn_replay_commit(
    const device bfloat* conv_trace [[buffer(0)]],      // [30, max_verify, 8192]
    const device bfloat* a_trace [[buffer(1)]],         // [30, max_verify, 32]
    const device bfloat* b_trace [[buffer(2)]],         // [30, max_verify, 32]
    const device uint8_t* weights_buf [[buffer(3)]],    // trunk weights blob (for A_log / dt_bias)
    const device uint64_t* layer_param_offs [[buffer(4)]], // [30 * 2]: (a_log_off, dt_bias_off) in bytes
    const device float* ssm_src [[buffer(5)]],          // [30, max_slots, 32, 128, 128] FP32
    device float* ssm_dst [[buffer(6)]],                // [30, max_slots, 32, 128, 128] FP32
    constant Q4GdnReplayParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint qtr = tg_pos.y;
    const uint layer = tg_pos.z;
    if (hv >= p.n_v || qtr >= 4u || layer >= p.n_layers) return;

    const uint hk = hv >> 1;
    const uint c_len = p.commit_len;
    const uint key_dim = p.n_k * p.dk;
    const uint conv_dim = p.conv_dim;

    const device bfloat* A_log = (const device bfloat*)(weights_buf + layer_param_offs[layer * 2u + 0u]);
    const device bfloat* dt_bias = (const device bfloat*)(weights_buf + layer_param_offs[layer * 2u + 1u]);
    const float a_exp = metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    const device bfloat* c_tr = conv_trace + size_t(layer) * size_t(p.max_verify * conv_dim);
    const device bfloat* a_tr = a_trace + size_t(layer) * size_t(p.max_verify * p.n_v);
    const device bfloat* b_tr = b_trace + size_t(layer) * size_t(p.max_verify * p.n_v);

    threadgroup float s_k[8 * 128]; // 4 KiB
    threadgroup float s_g[8];
    threadgroup float s_beta[8];

    const uint k0 = lane * 4u;
    for (uint t = sg_id; t < c_len; t += 4u) {
        const device bfloat* row_p = c_tr + size_t(t) * size_t(conv_dim);
        float4 k4 = float4(as_type<bfloat4>(*(const device uint2*)(row_p + key_dim + hk * p.dk + k0)));
        k4 *= rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
        *(threadgroup float4*)(s_k + t * 128u + k0) = k4;
        if (lane == 0u) {
            const float av = float(a_tr[size_t(t) * size_t(p.n_v) + hv]);
            const float bv = float(b_tr[size_t(t) * size_t(p.n_v) + hv]);
            s_g[t] = metal::exp(-a_exp * q4_softplus(av + dt_b));
            s_beta[t] = q4_sigmoid(bv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t st_off = ((size_t(layer) * size_t(p.max_slots) + size_t(p.slot_id)) * size_t(p.n_v) + hv) * size_t(p.dv * p.dk);
    const device float4* src4 = (const device float4*)(ssm_src + st_off);
    device float4* dst4 = (device float4*)(ssm_dst + st_off);
    const uint dv_base = qtr * 32u + sg_id * 8u;

    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        const uint dv_idx = dv_base + r;
        float4 s4 = src4[dv_idx * 32u + lane];
        for (uint t = 0u; t < c_len; ++t) {
            const float4 k4 = *(const threadgroup float4*)(s_k + t * 128u + k0);
            s4 *= s_g[t];
            const float kv_mem = simd_sum(dot(s4, k4));
            const float v_val = float(c_tr[size_t(t) * size_t(conv_dim) + 2u * key_dim + hv * p.dv + dv_idx]);
            const float delta = (v_val - kv_mem) * s_beta[t];
            s4 = fma(k4, float4(delta), s4);
        }
        dst4[dv_idx * 32u + lane] = s4;
    }
}

// ---- DFlash2 Kernels ----

// Write projected context K/V into DFlash2 sliding-window ring buffer `[window_size=2048, 2, 128]`:
// applies plain RMSNorm `k_norm` (no 1+w!) + full NeoX RoPE (`rotary_dim=128, theta=1e7`).
// Grid: (n_kv_heads = 2, n_tokens = M, 1), TG: (32, 1, 1) (ZERO SRAM, ZERO barriers!)
kernel void q4_dflash_ctx_kv_write(
    const device bfloat* k_in [[buffer(0)]],       // [M, 256]
    const device bfloat* v_in [[buffer(1)]],       // [M, 256]
    const device bfloat* k_norm_w [[buffer(2)]],   // [128] (raw plain RMSNorm weight!)
    device bfloat* k_ring [[buffer(3)]],           // [window_size, 2, 128]
    device bfloat* v_ring [[buffer(4)]],           // [window_size, 2, 128]
    const device uint32_t* positions [[buffer(5)]],// [M]
    constant Q4DflashAttnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg_pos.x;
    const uint row = tg_pos.y;
    if (kvh >= p.n_kv_heads || row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128
    const uint pos = positions[row];
    const uint ring_idx = pos % p.window_size;

    const device bfloat* ks = k_in + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    const device bfloat* vs = v_in + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    const size_t dst_off = (size_t(ring_idx) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    device bfloat* kd = k_ring + dst_off;
    device bfloat* vd = v_ring + dst_off;

    // Stride-32 puts (lane, lane+64) in (v0, v2) and (lane+32, lane+96) in (v1, v3) -> barrier-free full-128 NeoX RoPE!
    float v0 = float(ks[lane + 0u]);
    float v1 = float(ks[lane + 32u]);
    float v2 = float(ks[lane + 64u]);
    float v3 = float(ks[lane + 96u]);
    const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / float(D) + p.eps);
    v0 = v0 * inv_rms * float(k_norm_w[lane + 0u]);
    v1 = v1 * inv_rms * float(k_norm_w[lane + 32u]);
    v2 = v2 * inv_rms * float(k_norm_w[lane + 64u]);
    v3 = v3 * inv_rms * float(k_norm_w[lane + 96u]);

    apply_neox_partial_rope_pair(v0, v2, lane, D, pos, p.rope_theta);
    apply_neox_partial_rope_pair(v1, v3, lane + 32u, D, pos, p.rope_theta);

    kd[lane + 0u] = bfloat(v0);  vd[lane + 0u] = vs[lane + 0u];
    kd[lane + 32u] = bfloat(v1); vd[lane + 32u] = vs[lane + 32u];
    kd[lane + 64u] = bfloat(v2); vd[lane + 64u] = vs[lane + 64u];
    kd[lane + 96u] = bfloat(v3); vd[lane + 96u] = vs[lane + 96u];
}

// DFlash2 Grouped Dynamic Causal Conv Prepare (side 0):
//   y[t, c] = sum_{j=0..1, t%B>=j} (base0[j, c] + proj[t, 0, j, g]) * x[t - j, c]
//   d1[t, j, g] = proj[t, 1, j, g]
// Grid: (rows, 1, 1), TG: (256, 1, 1) (256 * 8 = 2048 dims in 1 coalesced pass!)
kernel void q4_dflash_conv_prepare(
    const device bfloat* proj [[buffer(0)]],   // [rows, 512] = [rows, 2, 2, 128]
    const device bfloat* x_in [[buffer(1)]],   // [rows, 2048]
    const device bfloat* base0 [[buffer(2)]],  // [2, 2048] (base_kernel[0])
    device bfloat* y_out [[buffer(3)]],        // [rows, 2048]
    device bfloat* d1_out [[buffer(4)]],       // [rows, 2, 128]
    constant Q4DflashConvParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size; // 2048
    const uint G = p.num_groups;  // 128
    const uint pos = row % p.block_size;
    const device bfloat* pr = proj + size_t(row) * size_t(4u * G);

    // Save side-1 deltas [2, 128] = 256 bf16 (1 per thread!)
    if (tid < 2u * G) {
        d1_out[size_t(row) * size_t(2u * G) + tid] = pr[2u * G + tid];
    }

    // 8 contiguous channels per thread -> all 8 channels belong to ONE single group `g = tid >> 1` (group_size = 16)!
    const uint c0 = tid * 8u;
    if (c0 >= H) return;
    const uint g = c0 / p.group_size;
    const float d0_0 = float(pr[0u * G + g]);
    const float d0_1 = float(pr[1u * G + g]);

    const uint4 b0u = *(const device uint4*)(base0 + c0);
    const uint4 x0u = *(const device uint4*)(x_in + size_t(row) * size_t(H) + c0);
    float4 a0 = (float4(as_type<bfloat4>(b0u.xy)) + d0_0) * float4(as_type<bfloat4>(x0u.xy));
    float4 a1 = (float4(as_type<bfloat4>(b0u.zw)) + d0_0) * float4(as_type<bfloat4>(x0u.zw));

    if (pos >= 1u) {
        const uint4 b1u = *(const device uint4*)(base0 + H + c0);
        const uint4 x1u = *(const device uint4*)(x_in + size_t(row - 1u) * size_t(H) + c0);
        a0 = fma(float4(as_type<bfloat4>(b1u.xy)) + d0_1, float4(as_type<bfloat4>(x1u.xy)), a0);
        a1 = fma(float4(as_type<bfloat4>(b1u.zw)) + d0_1, float4(as_type<bfloat4>(x1u.zw)), a1);
    }

    *(device uint4*)(y_out + size_t(row) * size_t(H) + c0) =
        uint4(as_type<uint2>(bfloat4(a0)), as_type<uint2>(bfloat4(a1)));
}

// DFlash2 Fused Conv Finish (side 1) + Residual Add + Next Plain RMSNorm!
// Matches `dflash_grouped_conv.py::_conv_finish_add_rmsnorm_kernel` to the BF16 round!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void q4_dflash_conv_finish_add_rms(
    const device bfloat* x_in [[buffer(0)]],       // [rows, 2048] sublayer output
    const device bfloat* d1_in [[buffer(1)]],      // [rows, 2, 128]
    const device bfloat* base1 [[buffer(2)]],      // [2, 2048] (base_kernel[1])
    device bfloat* residual [[buffer(3)]],         // [rows, 2048] (in/out)
    const device bfloat* next_norm_w [[buffer(4)]],// [2048] plain RMSNorm weight
    device bfloat* normed_out [[buffer(5)]],       // [rows, 2048]
    constant Q4DflashConvParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size; // 2048
    const uint G = p.num_groups;  // 128
    const uint pos = row % p.block_size;
    const uint c0 = tid * 8u;
    const uint g = c0 / p.group_size;

    const device bfloat* d1r = d1_in + size_t(row) * size_t(2u * G);
    const float d1_0 = float(d1r[0u * G + g]);
    const float d1_1 = float(d1r[1u * G + g]);

    const uint4 b0u = *(const device uint4*)(base1 + c0);
    const uint4 x0u = *(const device uint4*)(x_in + size_t(row) * size_t(H) + c0);
    float4 a0 = (float4(as_type<bfloat4>(b0u.xy)) + d1_0) * float4(as_type<bfloat4>(x0u.xy));
    float4 a1 = (float4(as_type<bfloat4>(b0u.zw)) + d1_0) * float4(as_type<bfloat4>(x0u.zw));

    if (pos >= 1u) {
        const uint4 b1u = *(const device uint4*)(base1 + H + c0);
        const uint4 x1u = *(const device uint4*)(x_in + size_t(row - 1u) * size_t(H) + c0);
        a0 = fma(float4(as_type<bfloat4>(b1u.xy)) + d1_1, float4(as_type<bfloat4>(x1u.xy)), a0);
        a1 = fma(float4(as_type<bfloat4>(b1u.zw)) + d1_1, float4(as_type<bfloat4>(x1u.zw)), a1);
    }

    // Round conv output to BF16 before residual add (exact match to Triton reference!)
    const float4 c0_bf = float4(bfloat4(a0));
    const float4 c1_bf = float4(bfloat4(a1));
    device uint4* res4 = (device uint4*)(residual + size_t(row) * size_t(H) + c0);
    const uint4 ru = res4[0];
    const float4 s0 = c0_bf + float4(as_type<bfloat4>(ru.xy));
    const float4 s1 = c1_bf + float4(as_type<bfloat4>(ru.zw));
    res4[0] = uint4(as_type<uint2>(bfloat4(s0)), as_type<uint2>(bfloat4(s1)));

    float sum_sq = simd_sum(dot(s0, s0) + dot(s1, s1));
    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane < 8u) ? sg_sums[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) sg_sums[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    const uint4 wu = *(const device uint4*)(next_norm_w + c0);
    const float4 y0 = s0 * inv_rms * float4(as_type<bfloat4>(wu.xy));
    const float4 y1 = s1 * inv_rms * float4(as_type<bfloat4>(wu.zw));
    *(device uint4*)(normed_out + size_t(row) * size_t(H) + c0) =
        uint4(as_type<uint2>(bfloat4(y0)), as_type<uint2>(bfloat4(y1)));
}

// In-place DFlash2 Q/K Plain RMSNorm + Full NeoX RoPE (d = 128, theta = 1e7, ZERO SRAM, ZERO barriers!)
// Grid: (n_heads + n_kv_heads = 18, n_tokens, 1), TG: (32, 1, 1)
kernel void q4_dflash_qk_rope(
    device bfloat* q_buf [[buffer(0)]],            // [M, 16, 128]
    device bfloat* k_buf [[buffer(1)]],            // [M, 2, 128]
    const device bfloat* q_norm_w [[buffer(2)]],   // [128]
    const device bfloat* k_norm_w [[buffer(3)]],   // [128]
    const device uint32_t* positions [[buffer(4)]],// [M]
    constant Q4DflashAttnParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128
    const uint pos = positions[row];

    device bfloat* ptr;
    const device bfloat* nw;
    if (unit < p.n_heads) {
        ptr = q_buf + (size_t(row) * size_t(p.n_heads) + unit) * size_t(D);
        nw = q_norm_w;
    } else {
        const uint kvh = unit - p.n_heads;
        if (kvh >= p.n_kv_heads) return;
        ptr = k_buf + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
        nw = k_norm_w;
    }

    float v0 = float(ptr[lane + 0u]);
    float v1 = float(ptr[lane + 32u]);
    float v2 = float(ptr[lane + 64u]);
    float v3 = float(ptr[lane + 96u]);
    const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / float(D) + p.eps);
    v0 = v0 * inv_rms * float(nw[lane + 0u]);
    v1 = v1 * inv_rms * float(nw[lane + 32u]);
    v2 = v2 * inv_rms * float(nw[lane + 64u]);
    v3 = v3 * inv_rms * float(nw[lane + 96u]);

    apply_neox_partial_rope_pair(v0, v2, lane, D, pos, p.rope_theta);
    apply_neox_partial_rope_pair(v1, v3, lane + 32u, D, pos, p.rope_theta);

    ptr[lane + 0u] = bfloat(v0);
    ptr[lane + 32u] = bfloat(v1);
    ptr[lane + 64u] = bfloat(v2);
    ptr[lane + 96u] = bfloat(v3);
}

// Zero-SRAM, Zero-Barrier 8:1 GQA Split-K Causal Sliding-Window DFlash2 Attention (`d = 128`, `window = 2048`):
// Attends over context ring `[max(0, q_pos+1-window) .. ctx_len-1]` + self-block `[0 .. t]` (`save_kv_cache = false`)!
// Grid: (n_kv_heads = 2, num_splits, n_tokens = M), TG: (128, 1, 1)
kernel void q4_dflash_attn_splitk(
    const device bfloat* q_in [[buffer(0)]],       // [M, 16, 128]
    const device bfloat* k_blk [[buffer(1)]],      // [M, 2, 128]
    const device bfloat* v_blk [[buffer(2)]],      // [M, 2, 128]
    const device bfloat* k_ring [[buffer(3)]],     // [window_size, 2, 128]
    const device bfloat* v_ring [[buffer(4)]],     // [window_size, 2, 128]
    device float* split_o [[buffer(5)]],           // [M, 16, num_splits, 128]
    device float2* split_ml [[buffer(6)]],         // [M, 16, num_splits]
    constant Q4DflashAttnParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg_pos.x;
    const uint split_id = tg_pos.y;
    const uint row = tg_pos.z;
    const uint num_splits = max(1u, p.num_splits);
    if (kvh >= p.n_kv_heads || split_id >= num_splits || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 128 -> 32 lanes x 4 dims/lane!
    const uint d0 = lane * 4u;
    const uint h0 = kvh * 8u + sg_id * 2u;
    const uint h1 = h0 + 1u;

    const float4 q0 = float4(as_type<bfloat4>(*(const device uint2*)(q_in + (size_t(row) * size_t(p.n_heads) + h0) * size_t(D) + d0))) * p.scale;
    const float4 q1 = float4(as_type<bfloat4>(*(const device uint2*)(q_in + (size_t(row) * size_t(p.n_heads) + h1) * size_t(D) + d0))) * p.scale;

    const uint t = row % p.block_size;
    const uint blk_start_row = row - t;
    const uint q_pos = p.ctx_len + t;
    const uint win_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    const uint ctx_begin = min(win_start, p.ctx_len);
    const uint n_ctx = p.ctx_len - ctx_begin;
    const uint total_keys = n_ctx + (t + 1u);

    const uint per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint s_start = split_id * per_split;
    const uint s_end = min(total_keys, s_start + per_split);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    for (uint step = s_start; step < s_end; ++step) {
        float4 kv, vv;
        if (step < n_ctx) {
            const uint ring_idx = (ctx_begin + step) % p.window_size;
            const size_t off = (size_t(ring_idx) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_ring + off)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_ring + off)));
        } else {
            const uint j = step - n_ctx;
            const size_t off = (size_t(blk_start_row + j) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_blk + off)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_blk + off)));
        }
        const float sc0 = simd_sum(dot(q0, kv));
        const float sc1 = simd_sum(dot(q1, kv));
        {
            const float mn = max(m0, sc0);
            const float al = (m0 == -INFINITY) ? 0.0f : metal::exp(m0 - mn);
            const float w = metal::exp(sc0 - mn);
            l0 = l0 * al + w; m0 = mn;
            o0 = fma(vv, w, o0 * al);
        }
        {
            const float mn = max(m1, sc1);
            const float al = (m1 == -INFINITY) ? 0.0f : metal::exp(m1 - mn);
            const float w = metal::exp(sc1 - mn);
            l1 = l1 * al + w; m1 = mn;
            o1 = fma(vv, w, o1 * al);
        }
    }

    const size_t base0 = (size_t(row) * size_t(p.n_heads) + h0) * size_t(num_splits) + split_id;
    const size_t base1 = (size_t(row) * size_t(p.n_heads) + h1) * size_t(num_splits) + split_id;
    *(device float4*)(split_o + base0 * size_t(D) + d0) = o0;
    *(device float4*)(split_o + base1 * size_t(D) + d0) = o1;
    if (lane == 0u) {
        split_ml[base0] = float2(m0, l0);
        split_ml[base1] = float2(m1, l1);
    }
}

// Combine Split-K partial `(O, m, l)` for DFlash2 (`d = 128`, no output gate).
// Grid: (n_heads = 16, 2, n_tokens = M), TG: (32, 1, 1) (each lane owns 2 dims of 64!)
kernel void q4_dflash_attn_combine(
    const device float* split_o [[buffer(0)]],   // [M, 16, num_splits, 128]
    const device float2* split_ml [[buffer(1)]], // [M, 16, num_splits]
    device bfloat* attn_out [[buffer(2)]],       // [M, 16, 128]
    constant Q4DflashAttnParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint half_d = tg_pos.y; // 0 or 1
    const uint row = tg_pos.z;
    const uint num_splits = max(1u, p.num_splits);
    if (h >= p.n_heads || half_d >= 2u || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 128
    const size_t head_split_base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits);
    const device float2* mlp = split_ml + head_split_base;
    const uint d0 = half_d * 64u + lane * 2u;

    float gm = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) gm = max(gm, mlp[s].x);
    float gl = 0.0f;
    float2 acc = float2(0.0f);
    for (uint s = 0u; s < num_splits; ++s) {
        const float2 ml = mlp[s];
        if (ml.y > 0.0f) {
            const float w = metal::exp(ml.x - gm);
            gl += ml.y * w;
            const device float* op = split_o + (head_split_base + s) * size_t(D) + d0;
            acc.x = fma(op[0], w, acc.x);
            acc.y = fma(op[1], w, acc.y);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* dst = attn_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0;
    dst[0] = bfloat(acc.x * inv_l);
    dst[1] = bfloat(acc.y * inv_l);
}

// Parallel Exact Top-16 Stage 1 over `logits [rows, 248320]` BF16 (deterministic lowest-id tie-break!)
// Each of 256 chunks x 256 threads holds at most 4 elements in registers -> reads logits ONCE!
// Grid: (num_chunks = 256, rows, 1), TG: (256, 1, 1)
kernel void q4_topk16_stage1(
    const device bfloat* logits [[buffer(0)]], // [rows, vocab_size]
    device float* part_val [[buffer(1)]],      // [rows, 256, 16]
    device uint32_t* part_id [[buffer(2)]],    // [rows, 256, 16]
    constant Q4Topk16Params& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tg_pos.x;
    const uint row = tg_pos.y;
    if (chunk >= p.num_chunks || row >= p.rows) return;

    const uint V = p.vocab_size;
    const uint stride = p.num_chunks * 256u; // 65536
    const uint base_id = chunk * 256u + tid;
    const device bfloat* row_l = logits + size_t(row) * size_t(V);

    // At most 4 elements per thread for V <= 262144!
    float v0 = (base_id + 0u * stride < V) ? float(row_l[base_id + 0u * stride]) : -INFINITY;
    float v1 = (base_id + 1u * stride < V) ? float(row_l[base_id + 1u * stride]) : -INFINITY;
    float v2 = (base_id + 2u * stride < V) ? float(row_l[base_id + 2u * stride]) : -INFINITY;
    float v3 = (base_id + 3u * stride < V) ? float(row_l[base_id + 3u * stride]) : -INFINITY;
    const uint i0 = base_id + 0u * stride;
    const uint i1 = base_id + 1u * stride;
    const uint i2 = base_id + 2u * stride;
    const uint i3 = base_id + 3u * stride;

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];

    const size_t out_off = (size_t(row) * size_t(p.num_chunks) + chunk) * size_t(p.top_k);
    for (uint k = 0u; k < p.top_k; ++k) {
        // Local best of 4 with lowest-ID tie-break
        float lv = v0; uint li = i0;
        if (v1 > lv || (v1 == lv && i1 < li)) { lv = v1; li = i1; }
        if (v2 > lv || (v2 == lv && i2 < li)) { lv = v2; li = i2; }
        if (v3 > lv || (v3 == lv && i3 < li)) { lv = v3; li = i3; }

        const float sm = simd_max(lv);
        const uint cand_i = (lv == sm) ? li : 0xFFFFFFFFu;
        const uint best_sg_i = simd_min(cand_i);
        if (lane == 0u) {
            sg_v[sg_id] = sm;
            sg_i[sg_id] = best_sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            const float gm = simd_max(tv);
            const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
            if (lane == 0u) {
                sg_v[0] = gm;
                sg_i[0] = gi;
                part_val[out_off + k] = gm;
                part_id[out_off + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint win = sg_i[0];
        if (win == i0) v0 = -INFINITY;
        else if (win == i1) v1 = -INFINITY;
        else if (win == i2) v2 = -INFINITY;
        else if (win == i3) v3 = -INFINITY;
    }
}

// Parallel Exact Top-16 Stage 2: merges 256 already-sorted 16-element lists into exact global Top-16!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void q4_topk16_stage2(
    const device float* part_val [[buffer(0)]],   // [rows, 256, 16]
    const device uint32_t* part_id [[buffer(1)]], // [rows, 256, 16]
    device uint32_t* topk_id [[buffer(2)]],       // [rows, 16]
    device float* topk_val [[buffer(3)]],         // [rows, 16]
    constant Q4Topk16Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint K = p.top_k;
    const size_t base = (size_t(row) * size_t(p.num_chunks) + tid) * size_t(K);
    uint ptr = 0u;
    float cur_v = (tid < p.num_chunks) ? part_val[base] : -INFINITY;
    uint cur_i = (tid < p.num_chunks) ? part_id[base] : 0xFFFFFFFFu;

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];

    const size_t out_off = size_t(row) * size_t(K);
    for (uint k = 0u; k < K; ++k) {
        const float sm = simd_max(cur_v);
        const uint best_sg_i = simd_min((cur_v == sm) ? cur_i : 0xFFFFFFFFu);
        if (lane == 0u) {
            sg_v[sg_id] = sm;
            sg_i[sg_id] = best_sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            const float gm = simd_max(tv);
            const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
            if (lane == 0u) {
                sg_v[0] = gm;
                sg_i[0] = gi;
                topk_val[out_off + k] = gm;
                topk_id[out_off + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur_i == sg_i[0] && tid < p.num_chunks) {
            ptr += 1u;
            if (ptr < K) {
                cur_v = part_val[base + ptr];
                cur_i = part_id[base + ptr];
            } else {
                cur_v = -INFINITY;
                cur_i = 0xFFFFFFFFu;
            }
        }
    }
}

// DFlash2 CandidateSelector Greedy Path Walk (100% mathematically identical to `build_lattice + sample_path(greedy=True)`!):
//   score[e, c] = unary_logits[e, c] + dot(predecessor_codebook[prev_tok] * h_proj[e], successor_codebook[cand_ids[e, c]])
// Grid: (1, 1, 1), TG: (32, 1, 1) (rank=256 = 32 lanes x 8 bf16/lane!)
kernel void q4_dflash_selector_walk(
    const device uint32_t* cand_ids [[buffer(0)]],   // [n_slots, top_k]
    const device float* unary_logits [[buffer(1)]],  // [n_slots, top_k]
    const device bfloat* h_proj [[buffer(2)]],       // [n_slots, 256]
    const device bfloat* pred_cb [[buffer(3)]],      // [vocab_size, 256]
    const device bfloat* succ_cb [[buffer(4)]],      // [vocab_size, 256]
    device uint32_t* draft_tokens_out [[buffer(5)]], // [n_slots]
    constant Q4DflashWalkParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint R = p.rank; // 256 -> 32 lanes x 8 dims/lane!
    const uint r0 = lane * 8u;
    uint prev_tok = p.anchor_token;

    for (uint e = 0u; e < p.n_slots; ++e) {
        const uint4 hu = *(const device uint4*)(h_proj + size_t(e) * size_t(R) + r0);
        const uint4 pu = *(const device uint4*)(pred_cb + size_t(prev_tok) * size_t(R) + r0);
        const float4 ph0 = float4(as_type<bfloat4>(hu.xy)) * float4(as_type<bfloat4>(pu.xy));
        const float4 ph1 = float4(as_type<bfloat4>(hu.zw)) * float4(as_type<bfloat4>(pu.zw));

        float best_sc = -INFINITY;
        uint best_tok = cand_ids[size_t(e) * size_t(p.top_k)];
        for (uint c = 0u; c < p.top_k; ++c) {
            const uint cid = cand_ids[size_t(e) * size_t(p.top_k) + c];
            const uint4 su = *(const device uint4*)(succ_cb + size_t(cid) * size_t(R) + r0);
            const float dp = simd_sum(dot(ph0, float4(as_type<bfloat4>(su.xy))) + dot(ph1, float4(as_type<bfloat4>(su.zw))));
            const float sc = unary_logits[size_t(e) * size_t(p.top_k) + c] + dp;
            if (sc > best_sc) {
                best_sc = sc;
                best_tok = cid;
            }
        }
        prev_tok = best_tok;
        if (lane == 0u) {
            draft_tokens_out[e] = best_tok;
        }
    }
}

// MTP Broadcast Add: `hyper[row, s, d] += emb_fc[row, d]`
// Grid: (hc_count = 4, rows, 1), TG: (256, 1, 1)
kernel void q4_mtp_add_emb(
    device bfloat* hyper [[buffer(0)]],        // [M, 8192]
    const device bfloat* emb_fc [[buffer(1)]], // [M, 2048]
    constant Q4HcInjectParams& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg_pos.x;
    const uint row = tg_pos.y;
    const uint H = p.hidden_size;
    if (s >= p.hc_count || row >= p.rows) return;
    const uint n8 = H >> 3;
    device uint4* h4 = (device uint4*)(hyper + (size_t(row) * size_t(p.hc_count) + s) * size_t(H));
    const device uint4* e4 = (const device uint4*)(emb_fc + size_t(row) * size_t(H));
    for (uint i = tid; i < n8; i += 256u) {
        const uint4 hu = h4[i], eu = e4[i];
        const float4 a = float4(as_type<bfloat4>(hu.xy)) + float4(as_type<bfloat4>(eu.xy));
        const float4 b = float4(as_type<bfloat4>(hu.zw)) + float4(as_type<bfloat4>(eu.zw));
        h4[i] = uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
    }
}
