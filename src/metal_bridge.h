#ifndef QWEN4MAX_METAL_BRIDGE_H
#define QWEN4MAX_METAL_BRIDGE_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4MetalCtx Q4MetalCtx;
typedef struct Q4MetalBuf Q4MetalBuf;

// Initialize Metal device, command queue, and load qwen4max.metallib from path.
Q4MetalCtx* q4_metal_init(const char* metallib_path);
void q4_metal_free(Q4MetalCtx* ctx);
const char* q4_metal_device_name(Q4MetalCtx* ctx);
uint64_t q4_metal_recommended_working_set(Q4MetalCtx* ctx);

// Lookup or compile a compute pipeline kernel by function name; returns kernel_id >= 0, or -1 on error.
int q4_metal_get_kernel(Q4MetalCtx* ctx, const char* fn_name);

// Allocate page-aligned unified memory (MTLResourceStorageModeShared).
Q4MetalBuf* q4_metal_alloc_shared(Q4MetalCtx* ctx, size_t byte_len);

// Wrap an existing page-aligned (16384-byte aligned ptr AND byte_len) mmap region zero-copy.
// Returns NULL if alignment or Metal check fails.
Q4MetalBuf* q4_metal_wrap_nocopy(Q4MetalCtx* ctx, void* page_aligned_ptr, size_t page_aligned_len);

void* q4_metal_buf_ptr(Q4MetalBuf* buf);
size_t q4_metal_buf_len(Q4MetalBuf* buf);
void q4_metal_buf_free(Q4MetalBuf* buf);

// Begin a new command buffer and single MTLComputeCommandEncoder.
// concurrent != 0 uses MTLDispatchTypeConcurrent (use q4_metal_barrier() between dependent dispatches).
void q4_metal_begin(Q4MetalCtx* ctx, int concurrent);

// Buffer-scope memory barrier inside an active concurrent compute encoder.
void q4_metal_barrier(Q4MetalCtx* ctx);

// Bind buffer + byte offset at buffer slot `index`.
void q4_metal_set_buf(Q4MetalCtx* ctx, Q4MetalBuf* buf, size_t offset, uint32_t index);

// Bind inline constant struct bytes (<= 4096 bytes) at buffer slot `index`.
void q4_metal_set_bytes(Q4MetalCtx* ctx, const void* data, size_t len, uint32_t index);

// Dispatch exact threadgroup count (grid_tgs_x/y/z) with threads_per_threadgroup (tg_x/y/z).
void q4_metal_dispatch_threadgroups(
    Q4MetalCtx* ctx,
    int kernel_id,
    uint32_t grid_tgs_x, uint32_t grid_tgs_y, uint32_t grid_tgs_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
);

// End encoding, commit, wait, and return hardware GPU execution time in milliseconds.
double q4_metal_commit_wait(Q4MetalCtx* ctx);

// Commit asynchronously so CPU can overlap Host-PLE gathering or next-step scheduling.
void q4_metal_commit_async(Q4MetalCtx* ctx);
double q4_metal_wait_async(Q4MetalCtx* ctx);

#ifdef __cplusplus
}
#endif

#endif // QWEN4MAX_METAL_BRIDGE_H
