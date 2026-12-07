#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "metal_bridge.h"

struct Q4MetalBuf {
    id<MTLBuffer> buffer;
    void* ptr;
    size_t len;
};

struct Q4MetalCtx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    NSMutableArray<id<MTLComputePipelineState>>* pipelines;
    NSMutableDictionary<NSString*, NSNumber*>* kernel_map;

    __unsafe_unretained id<MTLComputePipelineState>* pso_table;
    size_t pso_count;
    size_t pso_cap;

    id<MTLCommandBuffer> active_cmd;
    id<MTLComputeCommandEncoder> active_enc;
    bool is_concurrent;
    int last_kernel_id;

    id<MTLCommandBuffer> pending_async_cmd;

    char device_name[256];
};

static double finish_and_measure_cmd(id<MTLCommandBuffer> cmd, const char* label) {
    if (!cmd) {
        return 0.0;
    }
    [cmd waitUntilCompleted];
    if (cmd.status == MTLCommandBufferStatusError) {
        NSError* err = cmd.error;
        const char* desc = err ? [[err localizedDescription] UTF8String] : "unknown Metal error";
        fprintf(stderr, "[qwen4max metal] %s command buffer failed: %s\n", label, desc ? desc : "unknown");
    }
    const CFTimeInterval start_s = cmd.GPUStartTime;
    const CFTimeInterval end_s = cmd.GPUEndTime;
    if (end_s > start_s && start_s > 0.0) {
        return (double)(end_s - start_s) * 1000.0;
    }
    return 0.0;
}

Q4MetalCtx* q4_metal_init(const char* metallib_path) {
    if (!metallib_path) {
        fprintf(stderr, "[qwen4max metal] q4_metal_init: metallib_path is NULL\n");
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "[qwen4max metal] MTLCreateSystemDefaultDevice() returned nil\n");
            return NULL;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[qwen4max metal] newCommandQueue failed\n");
            return NULL;
        }

        NSString* path_str = [NSString stringWithUTF8String:metallib_path];
        if (!path_str) {
            fprintf(stderr, "[qwen4max metal] invalid UTF-8 metallib_path\n");
            return NULL;
        }
        NSURL* lib_url = [NSURL fileURLWithPath:path_str];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:lib_url error:&err];
        if (!lib) {
            const char* desc = err ? [[err localizedDescription] UTF8String] : "unknown";
            fprintf(stderr, "[qwen4max metal] failed to load metallib '%s': %s\n",
                    metallib_path, desc ? desc : "unknown");
            return NULL;
        }

        Q4MetalCtx* ctx = (Q4MetalCtx*)calloc(1, sizeof(Q4MetalCtx));
        if (!ctx) {
            return NULL;
        }

        ctx->device = dev;
        ctx->queue = queue;
        ctx->library = lib;
        ctx->pipelines = [[NSMutableArray alloc] initWithCapacity:64];
        ctx->kernel_map = [[NSMutableDictionary alloc] initWithCapacity:64];
        ctx->pso_cap = 64;
        ctx->pso_count = 0;
        ctx->pso_table = (__unsafe_unretained id<MTLComputePipelineState>*)calloc(
            ctx->pso_cap, sizeof(id<MTLComputePipelineState>)
        );
        if (!ctx->pso_table) {
            ctx->pipelines = nil;
            ctx->kernel_map = nil;
            ctx->library = nil;
            ctx->queue = nil;
            ctx->device = nil;
            free(ctx);
            return NULL;
        }

        ctx->last_kernel_id = -1;
        const char* name_utf8 = [[dev name] UTF8String];
        snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", name_utf8 ? name_utf8 : "Apple Metal GPU");
        return ctx;
    }
}

void q4_metal_free(Q4MetalCtx* ctx) {
    if (!ctx) {
        return;
    }
    @autoreleasepool {
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        ctx->active_cmd = nil;
        if (ctx->pending_async_cmd) {
            [ctx->pending_async_cmd waitUntilCompleted];
            ctx->pending_async_cmd = nil;
        }
        if (ctx->pso_table) {
            free((void*)ctx->pso_table);
            ctx->pso_table = NULL;
        }
        ctx->pipelines = nil;
        ctx->kernel_map = nil;
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
    }
    free(ctx);
}

const char* q4_metal_device_name(Q4MetalCtx* ctx) {
    if (!ctx) {
        return "";
    }
    return ctx->device_name;
}

uint64_t q4_metal_recommended_working_set(Q4MetalCtx* ctx) {
    if (!ctx || !ctx->device) {
        return 0;
    }
    return (uint64_t)[ctx->device recommendedMaxWorkingSetSize];
}

int q4_metal_get_kernel(Q4MetalCtx* ctx, const char* fn_name) {
    if (!ctx || !fn_name) {
        return -1;
    }

    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name];
        if (!name) {
            return -1;
        }

        NSNumber* cached = [ctx->kernel_map objectForKey:name];
        if (cached) {
            return [cached intValue];
        }

        id<MTLFunction> fn = [ctx->library newFunctionWithName:name];
        if (!fn) {
            fprintf(stderr, "[qwen4max metal] kernel function '%s' not found in metallib\n", fn_name);
            return -1;
        }

        NSError* err = nil;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            const char* desc = err ? [[err localizedDescription] UTF8String] : "unknown";
            fprintf(stderr, "[qwen4max metal] failed to compile pipeline '%s': %s\n",
                    fn_name, desc ? desc : "unknown");
            return -1;
        }

        if (ctx->pso_count >= ctx->pso_cap) {
            size_t new_cap = ctx->pso_cap * 2;
            __unsafe_unretained id<MTLComputePipelineState>* grown =
                (__unsafe_unretained id<MTLComputePipelineState>*)realloc(
                    (void*)ctx->pso_table,
                    new_cap * sizeof(id<MTLComputePipelineState>)
                );
            if (!grown) {
                return -1;
            }
            ctx->pso_table = grown;
            ctx->pso_cap = new_cap;
        }

        int kid = (int)ctx->pso_count;
        [ctx->pipelines addObject:pso];
        [ctx->kernel_map setObject:@(kid) forKey:name];
        ctx->pso_table[ctx->pso_count++] = pso;
        return kid;
    }
}

Q4MetalBuf* q4_metal_alloc_shared(Q4MetalCtx* ctx, size_t byte_len) {
    if (!ctx || !ctx->device) {
        return NULL;
    }

    @autoreleasepool {
        const size_t page_sz = (size_t)getpagesize();
        const size_t min_len = byte_len > 0 ? byte_len : page_sz;
        const size_t aligned_len = (min_len + (page_sz - 1)) & ~(page_sz - 1);

        id<MTLBuffer> mtl_buf = [ctx->device newBufferWithLength:aligned_len
                                                         options:MTLResourceStorageModeShared];
        if (!mtl_buf) {
            fprintf(stderr, "[qwen4max metal] newBufferWithLength(%zu) failed\n", aligned_len);
            return NULL;
        }

        void* contents = [mtl_buf contents];
        if (!contents) {
            return NULL;
        }

        Q4MetalBuf* buf = (Q4MetalBuf*)calloc(1, sizeof(Q4MetalBuf));
        if (!buf) {
            return NULL;
        }
        buf->buffer = mtl_buf;
        buf->ptr = contents;
        buf->len = [mtl_buf length];
        return buf;
    }
}

Q4MetalBuf* q4_metal_wrap_nocopy(Q4MetalCtx* ctx, void* page_aligned_ptr, size_t page_aligned_len) {
    if (!ctx || !ctx->device || !page_aligned_ptr || page_aligned_len == 0) {
        return NULL;
    }

    const size_t page_sz = (size_t)getpagesize();
    if ((((uintptr_t)page_aligned_ptr) & (page_sz - 1)) != 0 ||
        (page_aligned_len & (page_sz - 1)) != 0) {
        return NULL;
    }

    @autoreleasepool {
        id<MTLBuffer> mtl_buf = [ctx->device newBufferWithBytesNoCopy:page_aligned_ptr
                                                               length:page_aligned_len
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
        if (!mtl_buf) {
            return NULL;
        }

        Q4MetalBuf* buf = (Q4MetalBuf*)calloc(1, sizeof(Q4MetalBuf));
        if (!buf) {
            return NULL;
        }
        buf->buffer = mtl_buf;
        buf->ptr = page_aligned_ptr;
        buf->len = page_aligned_len;
        return buf;
    }
}

void* q4_metal_buf_ptr(Q4MetalBuf* buf) {
    return buf ? buf->ptr : NULL;
}

size_t q4_metal_buf_len(Q4MetalBuf* buf) {
    return buf ? buf->len : 0;
}

void q4_metal_buf_free(Q4MetalBuf* buf) {
    if (!buf) {
        return;
    }
    @autoreleasepool {
        buf->buffer = nil;
    }
    buf->ptr = NULL;
    buf->len = 0;
    free(buf);
}

void q4_metal_begin(Q4MetalCtx* ctx, int concurrent) {
    if (!ctx || !ctx->queue) {
        return;
    }

    @autoreleasepool {
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) {
            fprintf(stderr, "[qwen4max metal] [queue commandBuffer] returned nil\n");
            return;
        }

        id<MTLComputeCommandEncoder> enc = (concurrent != 0)
            ? [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cmd computeCommandEncoder];
        if (!enc) {
            fprintf(stderr, "[qwen4max metal] computeCommandEncoder returned nil\n");
            return;
        }

        ctx->active_cmd = cmd;
        ctx->active_enc = enc;
        ctx->is_concurrent = (concurrent != 0);
        ctx->last_kernel_id = -1;
    }
}

void q4_metal_barrier(Q4MetalCtx* ctx) {
    if (!ctx || !ctx->active_enc || !ctx->is_concurrent) {
        return;
    }
    [ctx->active_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void q4_metal_set_buf(Q4MetalCtx* ctx, Q4MetalBuf* buf, size_t offset, uint32_t index) {
    if (!ctx || !ctx->active_enc) {
        return;
    }
    [ctx->active_enc setBuffer:(buf ? buf->buffer : nil)
                        offset:(buf ? (NSUInteger)offset : 0)
                       atIndex:(NSUInteger)index];
}

void q4_metal_set_bytes(Q4MetalCtx* ctx, const void* data, size_t len, uint32_t index) {
    if (!ctx || !ctx->active_enc || !data || len == 0) {
        return;
    }
    [ctx->active_enc setBytes:data length:(NSUInteger)len atIndex:(NSUInteger)index];
}

void q4_metal_dispatch_threadgroups(
    Q4MetalCtx* ctx,
    int kernel_id,
    uint32_t grid_tgs_x, uint32_t grid_tgs_y, uint32_t grid_tgs_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z
) {
    if (!ctx || !ctx->active_enc) {
        return;
    }
    if (grid_tgs_x == 0 || grid_tgs_y == 0 || grid_tgs_z == 0 ||
        tg_x == 0 || tg_y == 0 || tg_z == 0) {
        return;
    }
    if (kernel_id < 0 || (size_t)kernel_id >= ctx->pso_count) {
        fprintf(stderr, "[qwen4max metal] invalid kernel_id=%d (count=%zu)\n", kernel_id, ctx->pso_count);
        return;
    }

    if (ctx->last_kernel_id != kernel_id) {
        [ctx->active_enc setComputePipelineState:ctx->pso_table[kernel_id]];
        ctx->last_kernel_id = kernel_id;
    }

    const MTLSize grid_size = MTLSizeMake((NSUInteger)grid_tgs_x, (NSUInteger)grid_tgs_y, (NSUInteger)grid_tgs_z);
    const MTLSize tg_size = MTLSizeMake((NSUInteger)tg_x, (NSUInteger)tg_y, (NSUInteger)tg_z);
    [ctx->active_enc dispatchThreadgroups:grid_size threadsPerThreadgroup:tg_size];
}

double q4_metal_commit_wait(Q4MetalCtx* ctx) {
    if (!ctx || !ctx->active_cmd) {
        return 0.0;
    }

    @autoreleasepool {
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        id<MTLCommandBuffer> cmd = ctx->active_cmd;
        ctx->active_cmd = nil;
        ctx->last_kernel_id = -1;

        [cmd commit];
        return finish_and_measure_cmd(cmd, "sync");
    }
}

void q4_metal_commit_async(Q4MetalCtx* ctx) {
    if (!ctx || !ctx->active_cmd) {
        return;
    }

    @autoreleasepool {
        if (ctx->pending_async_cmd) {
            (void)finish_and_measure_cmd(ctx->pending_async_cmd, "prior-async");
            ctx->pending_async_cmd = nil;
        }
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        id<MTLCommandBuffer> cmd = ctx->active_cmd;
        ctx->active_cmd = nil;
        ctx->last_kernel_id = -1;

        [cmd commit];
        ctx->pending_async_cmd = cmd;
    }
}

double q4_metal_wait_async(Q4MetalCtx* ctx) {
    if (!ctx || !ctx->pending_async_cmd) {
        return 0.0;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = ctx->pending_async_cmd;
        ctx->pending_async_cmd = nil;
        return finish_and_measure_cmd(cmd, "async");
    }
}
