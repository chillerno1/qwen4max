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

// ----------------------------------------------------------------------------
// 1. Hardware Roofline Probes (Streaming Bandwidth + BF16 / INT8 NAX GEMM)
// ----------------------------------------------------------------------------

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

// Dense BF16 NAX GEMM benchmark: C[M, N] = A[M, K] @ B[N, K]^T (Metal 4.0 NAX)
kernel void q4_bench_nax_bf16(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant Q4GemmProbeParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    // 4 simdgroups (128 threads): 2x2 grid of 32x32 tiles -> 64x64 output tile per TG
    const uint sg_m = sg_id >> 1; // 0..1
    const uint sg_n = sg_id & 1u; // 0..1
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

// Dense INT8 NAX GEMM benchmark (FITQ i8 x i8 -> i32 hardware ceiling probe!)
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

// ----------------------------------------------------------------------------
// 2. Core RMSNorm & Grouped RMSNorm (Hyper-Connection / PLE 4-stream norm)
//    Note: Qwen4 checkpoints fold (1 + w) into `norm_w` at load time.
// ----------------------------------------------------------------------------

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
    for (uint i = tid; i < gs; i += 256u) {
        const float v = float(x_row[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (sg_id == 0u) {
        total = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) sg_sums[0] = rsqrt(total / float(gs) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    for (uint i = tid; i < gs; i += 256u) {
        y_row[i] = bfloat(float(x_row[i]) * inv_rms * float(w_seg[i]));
    }
}
