#ifndef QWEN4MAX_KERNEL_ABI_H
#define QWEN4MAX_KERNEL_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

typedef struct Q4BwProbeParams {
    uint32_t n_vec4;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} Q4BwProbeParams;

typedef struct Q4GemmProbeParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit 0: bit_locked deterministic mode
} Q4GemmProbeParams;

typedef struct Q4RmsNormParams {
    uint32_t rows;
    uint32_t dim;
    uint32_t group_size; // 0 or dim = full row; 2048 = per-stream HC norm
    float eps;
} Q4RmsNormParams;

typedef struct Q4QmmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t mode; // QuantMode backing int
    uint32_t group_size;
    uint32_t flags; // bit 0: bit_locked
    uint32_t _pad0;
    uint32_t _pad1;
} Q4QmmParams;

#endif // QWEN4MAX_KERNEL_ABI_H
