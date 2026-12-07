pub const Q4MetalCtx = opaque {};
pub const Q4MetalBuf = opaque {};

pub const Q4BwProbeParams = extern struct {
    n_vec4: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const Q4GemmProbeParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    flags: u32 = 0,
};

pub const Q4RmsNormParams = extern struct {
    rows: u32,
    dim: u32,
    group_size: u32,
    eps: f32,
};

pub extern "c" fn q4_metal_init(metallib_path: [*:0]const u8) ?*Q4MetalCtx;
pub extern "c" fn q4_metal_free(ctx: *Q4MetalCtx) void;
pub extern "c" fn q4_metal_device_name(ctx: *Q4MetalCtx) [*:0]const u8;
pub extern "c" fn q4_metal_recommended_working_set(ctx: *Q4MetalCtx) u64;
pub extern "c" fn q4_metal_get_kernel(ctx: *Q4MetalCtx, fn_name: [*:0]const u8) c_int;
pub extern "c" fn q4_metal_alloc_shared(ctx: *Q4MetalCtx, byte_len: usize) ?*Q4MetalBuf;
pub extern "c" fn q4_metal_wrap_nocopy(ctx: *Q4MetalCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*Q4MetalBuf;
pub extern "c" fn q4_metal_buf_ptr(buf: *Q4MetalBuf) ?*anyopaque;
pub extern "c" fn q4_metal_buf_len(buf: *Q4MetalBuf) usize;
pub extern "c" fn q4_metal_buf_free(buf: *Q4MetalBuf) void;
pub extern "c" fn q4_metal_begin(ctx: *Q4MetalCtx, concurrent: c_int) void;
pub extern "c" fn q4_metal_barrier(ctx: *Q4MetalCtx) void;
pub extern "c" fn q4_metal_set_buf(ctx: *Q4MetalCtx, buf: ?*Q4MetalBuf, offset: usize, index: u32) void;
pub extern "c" fn q4_metal_set_bytes(ctx: *Q4MetalCtx, data: *const anyopaque, len: usize, index: u32) void;
pub extern "c" fn q4_metal_dispatch_threadgroups(
    ctx: *Q4MetalCtx,
    kernel_id: c_int,
    grid_tgs_x: u32,
    grid_tgs_y: u32,
    grid_tgs_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
) void;
pub extern "c" fn q4_metal_commit_wait(ctx: *Q4MetalCtx) f64;
pub extern "c" fn q4_metal_commit_async(ctx: *Q4MetalCtx) void;
pub extern "c" fn q4_metal_wait_async(ctx: *Q4MetalCtx) f64;
