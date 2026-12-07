const std = @import("std");
const metal = @import("metal.zig");
const safetensors = @import("safetensors.zig");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");

const Arch = specs.Arch;

pub const DFlash2Arch = struct {
    pub const num_layers: usize = 5;
    pub const hidden_size: usize = 2048;
    pub const inter_size: usize = 6144;
    pub const num_heads: usize = 16;
    pub const num_kv_heads: usize = 2;
    pub const head_dim: usize = 128;
    pub const q_dim: usize = num_heads * head_dim; // 2048
    pub const kv_dim: usize = num_kv_heads * head_dim; // 256
    pub const window_size: usize = 2048;
    pub const block_size: usize = 8;
    pub const num_proposals: usize = block_size - 1; // 7
    pub const mask_token_id: u32 = 248077;
    pub const num_taps: usize = 5;
    /// Qwen4 `next_attn_in` tap layers corresponding to `dflash_config.target_layer_ids = [19, 23, 27, 31, 35]`:
    /// captures `sub_in_buf` right after `attn_hc` at layers `[20, 24, 28, 32, 36]`.
    pub const target_tap_layers = [num_taps]usize{ 20, 24, 28, 32, 36 };
    pub const conv_taps: usize = 2;
    pub const conv_group_size: usize = 16;
    pub const conv_num_groups: usize = hidden_size / conv_group_size; // 128
    pub const conv_proj_out: usize = 2 * conv_taps * conv_num_groups; // 512
    pub const selector_rank: usize = 256;
    pub const selector_top_k: usize = 16;
    pub const rope_theta: f32 = 10_000_000.0;
    pub const rms_norm_eps: f32 = 1e-6;
};

pub const DFlash2LayerRef = struct {
    input_ln: usize,
    post_attn_ln: usize,
    attn_conv_base0: usize, // [2, 2048] BF16
    attn_conv_base1: usize, // [2, 2048] BF16
    attn_conv_proj: usize, // [512, 2048] BF16
    mlp_conv_base0: usize, // [2, 2048] BF16
    mlp_conv_base1: usize, // [2, 2048] BF16
    mlp_conv_proj: usize, // [512, 2048] BF16
    q_proj: usize, // [2048, 2048] BF16
    k_proj: usize, // [256, 2048] BF16
    v_proj: usize, // [256, 2048] BF16
    o_proj: usize, // [2048, 2048] BF16
    q_norm: usize, // [128] BF16
    k_norm: usize, // [128] BF16
    gate_proj: usize, // [6144, 2048] BF16
    up_proj: usize, // [6144, 2048] BF16
    down_proj: usize, // [2048, 6144] BF16
};

pub const DFlash2Weights = struct {
    gpu_buf: *metal.Q4MetalBuf,
    total_bytes: usize,
    fc: usize, // [2048, 10240] BF16
    hidden_norm: usize, // [2048] BF16
    final_norm: usize, // [2048] BF16
    sel_hidden_proj: usize, // [256, 2048] BF16
    sel_pred_cb: usize, // [248320, 256] BF16
    sel_succ_cb: usize, // [248320, 256] BF16
    layers: [DFlash2Arch.num_layers]DFlash2LayerRef,

    fn alignUp(v: usize, a: usize) usize {
        return (v + a - 1) & ~(a - 1);
    }

    pub fn load(allocator: std.mem.Allocator, ctx: *metal.Q4MetalCtx, draft_dir: []const u8) !DFlash2Weights {
        const st_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{draft_dir});
        defer allocator.free(st_path);

        var st = try safetensors.SafetensorSet.openFile(allocator, st_path, false);
        defer st.deinit();

        // Pass 1: compute 256-byte-aligned total buffer size across all required tensors.
        var cursor: usize = 0;
        const plan = struct {
            fn add(set: *const safetensors.SafetensorSet, cur: *usize, name: []const u8, exp_shape: []const usize) !usize {
                const info = set.get(name) orelse return error.MissingDFlash2Tensor;
                try info.check(.BF16, exp_shape);
                const off = alignUp(cur.*, 256);
                cur.* = off + info.byte_len;
                return off;
            }
        };

        var out: DFlash2Weights = undefined;
        out.fc = try plan.add(&st, &cursor, "fc.weight", &.{ DFlash2Arch.hidden_size, DFlash2Arch.num_taps * DFlash2Arch.hidden_size });
        out.hidden_norm = try plan.add(&st, &cursor, "hidden_norm.weight", &.{DFlash2Arch.hidden_size});
        out.final_norm = try plan.add(&st, &cursor, "norm.weight", &.{DFlash2Arch.hidden_size});
        out.sel_hidden_proj = try plan.add(&st, &cursor, "candidate_selector.hidden_projection.weight", &.{ DFlash2Arch.selector_rank, DFlash2Arch.hidden_size });
        out.sel_pred_cb = try plan.add(&st, &cursor, "candidate_selector.predecessor_codebook", &.{ Arch.vocab_size, DFlash2Arch.selector_rank });
        out.sel_succ_cb = try plan.add(&st, &cursor, "candidate_selector.successor_codebook", &.{ Arch.vocab_size, DFlash2Arch.selector_rank });

        var name_buf: [128]u8 = undefined;
        for (0..DFlash2Arch.num_layers) |l| {
            var lr: DFlash2LayerRef = undefined;
            lr.input_ln = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}), &.{DFlash2Arch.hidden_size});
            lr.post_attn_ln = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}), &.{DFlash2Arch.hidden_size});
            const ab = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.base_kernel", .{l}), &.{ 2, DFlash2Arch.conv_taps, DFlash2Arch.hidden_size });
            lr.attn_conv_base0 = ab;
            lr.attn_conv_base1 = ab + DFlash2Arch.conv_taps * DFlash2Arch.hidden_size * 2;
            lr.attn_conv_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), &.{ DFlash2Arch.conv_proj_out, DFlash2Arch.hidden_size });
            const mb = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{l}), &.{ 2, DFlash2Arch.conv_taps, DFlash2Arch.hidden_size });
            lr.mlp_conv_base0 = mb;
            lr.mlp_conv_base1 = mb + DFlash2Arch.conv_taps * DFlash2Arch.hidden_size * 2;
            lr.mlp_conv_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), &.{ DFlash2Arch.conv_proj_out, DFlash2Arch.hidden_size });
            lr.q_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l}), &.{ DFlash2Arch.q_dim, DFlash2Arch.hidden_size });
            lr.k_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l}), &.{ DFlash2Arch.kv_dim, DFlash2Arch.hidden_size });
            lr.v_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l}), &.{ DFlash2Arch.kv_dim, DFlash2Arch.hidden_size });
            lr.o_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}), &.{ DFlash2Arch.hidden_size, DFlash2Arch.q_dim });
            lr.q_norm = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}), &.{DFlash2Arch.head_dim});
            lr.k_norm = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}), &.{DFlash2Arch.head_dim});
            lr.gate_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l}), &.{ DFlash2Arch.inter_size, DFlash2Arch.hidden_size });
            lr.up_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l}), &.{ DFlash2Arch.inter_size, DFlash2Arch.hidden_size });
            lr.down_proj = try plan.add(&st, &cursor, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}), &.{ DFlash2Arch.hidden_size, DFlash2Arch.inter_size });
            out.layers[l] = lr;
        }

        const total_bytes = alignUp(cursor, 4096);
        const gpu_buf = metal.q4_metal_alloc_shared(ctx, total_bytes) orelse return error.MetalAllocFailed;
        errdefer metal.q4_metal_buf_free(gpu_buf);
        const dst_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(gpu_buf).?);
        @memset(dst_base[0..total_bytes], 0);

        const copy = struct {
            fn loadOne(set: *const safetensors.SafetensorSet, base: [*]u8, off: usize, name: []const u8) !void {
                const info = set.get(name) orelse return error.MissingDFlash2Tensor;
                try set.readTensor(info, base[off .. off + info.byte_len]);
            }
        };

        try copy.loadOne(&st, dst_base, out.fc, "fc.weight");
        try copy.loadOne(&st, dst_base, out.hidden_norm, "hidden_norm.weight");
        try copy.loadOne(&st, dst_base, out.final_norm, "norm.weight");
        try copy.loadOne(&st, dst_base, out.sel_hidden_proj, "candidate_selector.hidden_projection.weight");
        try copy.loadOne(&st, dst_base, out.sel_pred_cb, "candidate_selector.predecessor_codebook");
        try copy.loadOne(&st, dst_base, out.sel_succ_cb, "candidate_selector.successor_codebook");

        for (0..DFlash2Arch.num_layers) |l| {
            const lr = out.layers[l];
            try copy.loadOne(&st, dst_base, lr.input_ln, try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.post_attn_ln, try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.attn_conv_base0, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.base_kernel", .{l}));
            try copy.loadOne(&st, dst_base, lr.attn_conv_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.mlp_conv_base0, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{l}));
            try copy.loadOne(&st, dst_base, lr.mlp_conv_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.q_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.k_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.v_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.o_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.q_norm, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.k_norm, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.gate_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.up_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l}));
            try copy.loadOne(&st, dst_base, lr.down_proj, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}));
        }

        out.gpu_buf = gpu_buf;
        out.total_bytes = total_bytes;
        return out;
    }

    pub fn deinit(self: *DFlash2Weights) void {
        metal.q4_metal_buf_free(self.gpu_buf);
    }
};

const DFlashKernels = struct {
    embed_tile: c_int,
    group_rms: c_int,
    xsum_gs64: c_int,
    qmm_decode: c_int,
    qmm_nax_m16: c_int,
    qmm_nax: c_int,
    swiglu: c_int,
    ctx_kv_write: c_int,
    conv_prepare: c_int,
    conv_finish_add_rms: c_int,
    qk_rope: c_int,
    attn_splitk: c_int,
    attn_combine: c_int,
    topk16_s1: c_int,
    topk16_s2: c_int,
    selector_walk: c_int,

    fn load(ctx: *metal.Q4MetalCtx) !DFlashKernels {
        return .{
            .embed_tile = try req(ctx, "q4_embed_tile_q8"),
            .group_rms = try req(ctx, "q4_group_rms_norm_bf16"),
            .xsum_gs64 = try req(ctx, "q4_xsum_gs64"),
            .qmm_decode = try req(ctx, "q4_qmm_decode"),
            .qmm_nax_m16 = try req(ctx, "q4_qmm_nax_m16"),
            .qmm_nax = try req(ctx, "q4_qmm_nax"),
            .swiglu = try req(ctx, "q4_swiglu_bf16"),
            .ctx_kv_write = try req(ctx, "q4_dflash_ctx_kv_write"),
            .conv_prepare = try req(ctx, "q4_dflash_conv_prepare"),
            .conv_finish_add_rms = try req(ctx, "q4_dflash_conv_finish_add_rms"),
            .qk_rope = try req(ctx, "q4_dflash_qk_rope"),
            .attn_splitk = try req(ctx, "q4_dflash_attn_splitk"),
            .attn_combine = try req(ctx, "q4_dflash_attn_combine"),
            .topk16_s1 = try req(ctx, "q4_topk16_stage1"),
            .topk16_s2 = try req(ctx, "q4_topk16_stage2"),
            .selector_walk = try req(ctx, "q4_dflash_selector_walk"),
        };
    }

    fn req(ctx: *metal.Q4MetalCtx, name: [*:0]const u8) !c_int {
        const id = metal.q4_metal_get_kernel(ctx, name);
        if (id < 0) return error.KernelNotFound;
        return id;
    }
};

pub const DFlash2Engine = struct {
    ctx: *metal.Q4MetalCtx,
    k: DFlashKernels,
    weights: DFlash2Weights,
    max_slots: u16,
    max_ctx_rows: u32,

    // Sliding-window context KV ring buffer: [5, max_slots, 2048, 2, 128] BF16 (10 MiB / slot!)
    k_ring: *metal.Q4MetalBuf,
    v_ring: *metal.Q4MetalBuf,

    // Context materialization scratch (supports up to `max_ctx_rows`, e.g., prefill_chunk)
    ctx_fc_buf: *metal.Q4MetalBuf, // [max_ctx_rows, 2048] BF16
    ctx_norm_buf: *metal.Q4MetalBuf, // [max_ctx_rows, 2048] BF16
    ctx_k_buf: *metal.Q4MetalBuf, // [max_ctx_rows, 256] BF16
    ctx_v_buf: *metal.Q4MetalBuf, // [max_ctx_rows, 256] BF16

    // Draft block forward scratch (`block_size = 8` rows)
    tok_ids_buf: *metal.Q4MetalBuf, // [8] U32
    pos_buf: *metal.Q4MetalBuf, // [8] U32
    res_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    h_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    h_conv_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    conv_proj_buf: *metal.Q4MetalBuf, // [8, 512] BF16
    conv_d1_buf: *metal.Q4MetalBuf, // [8, 2, 128] BF16
    q_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    k_blk_buf: *metal.Q4MetalBuf, // [8, 256] BF16
    v_blk_buf: *metal.Q4MetalBuf, // [8, 256] BF16
    attn_out_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    o_out_buf: *metal.Q4MetalBuf, // [8, 2048] BF16
    split_o_buf: *metal.Q4MetalBuf, // [8, 16, 16, 128] F32 (1 MiB)
    split_ml_buf: *metal.Q4MetalBuf, // [8, 16, 16] float2 (16 KiB)
    mlp_g_buf: *metal.Q4MetalBuf, // [8, 6144] BF16
    mlp_u_buf: *metal.Q4MetalBuf, // [8, 6144] BF16
    mlp_act_buf: *metal.Q4MetalBuf, // [8, 6144] BF16
    mlp_out_buf: *metal.Q4MetalBuf, // [8, 2048] BF16

    // CandidateSelector scratch (7 proposal rows)
    lm_xsum_buf: *metal.Q4MetalBuf, // [7, 32] F32
    logits_buf: *metal.Q4MetalBuf, // [7, 248320] BF16 (3.3 MiB)
    topk_pv_buf: *metal.Q4MetalBuf, // [7, 256, 16] F32
    topk_pi_buf: *metal.Q4MetalBuf, // [7, 256, 16] U32
    cand_ids_buf: *metal.Q4MetalBuf, // [7, 16] U32
    cand_vals_buf: *metal.Q4MetalBuf, // [7, 16] F32
    h_proj_buf: *metal.Q4MetalBuf, // [7, 256] BF16
    draft_tokens_buf: *metal.Q4MetalBuf, // [7] U32

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *metal.Q4MetalCtx,
        draft_dir: []const u8,
        max_slots: u16,
        max_ctx_rows: u32,
    ) !DFlash2Engine {
        const k = try DFlashKernels.load(ctx);
        var w = try DFlash2Weights.load(allocator, ctx, draft_dir);
        errdefer w.deinit();

        const ms: usize = max_slots;
        const mcr: usize = max_ctx_rows;
        const B: usize = DFlash2Arch.block_size;
        const P: usize = DFlash2Arch.num_proposals;
        const ring_bytes = DFlash2Arch.num_layers * ms * DFlash2Arch.window_size * DFlash2Arch.kv_dim * 2;

        return .{
            .ctx = ctx,
            .k = k,
            .weights = w,
            .max_slots = max_slots,
            .max_ctx_rows = max_ctx_rows,

            .k_ring = try allocZero(ctx, ring_bytes),
            .v_ring = try allocZero(ctx, ring_bytes),

            .ctx_fc_buf = try allocShared(ctx, mcr * DFlash2Arch.hidden_size * 2),
            .ctx_norm_buf = try allocShared(ctx, mcr * DFlash2Arch.hidden_size * 2),
            .ctx_k_buf = try allocShared(ctx, mcr * DFlash2Arch.kv_dim * 2),
            .ctx_v_buf = try allocShared(ctx, mcr * DFlash2Arch.kv_dim * 2),

            .tok_ids_buf = try allocShared(ctx, B * 4),
            .pos_buf = try allocShared(ctx, B * 4),
            .res_buf = try allocShared(ctx, B * DFlash2Arch.hidden_size * 2),
            .h_buf = try allocShared(ctx, B * DFlash2Arch.hidden_size * 2),
            .h_conv_buf = try allocShared(ctx, B * DFlash2Arch.hidden_size * 2),
            .conv_proj_buf = try allocShared(ctx, B * DFlash2Arch.conv_proj_out * 2),
            .conv_d1_buf = try allocShared(ctx, B * DFlash2Arch.conv_taps * DFlash2Arch.conv_num_groups * 2),
            .q_buf = try allocShared(ctx, B * DFlash2Arch.q_dim * 2),
            .k_blk_buf = try allocShared(ctx, B * DFlash2Arch.kv_dim * 2),
            .v_blk_buf = try allocShared(ctx, B * DFlash2Arch.kv_dim * 2),
            .attn_out_buf = try allocShared(ctx, B * DFlash2Arch.q_dim * 2),
            .o_out_buf = try allocShared(ctx, B * DFlash2Arch.hidden_size * 2),
            .split_o_buf = try allocShared(ctx, B * DFlash2Arch.num_heads * 16 * DFlash2Arch.head_dim * 4),
            .split_ml_buf = try allocShared(ctx, B * DFlash2Arch.num_heads * 16 * 8),
            .mlp_g_buf = try allocShared(ctx, B * DFlash2Arch.inter_size * 2),
            .mlp_u_buf = try allocShared(ctx, B * DFlash2Arch.inter_size * 2),
            .mlp_act_buf = try allocShared(ctx, B * DFlash2Arch.inter_size * 2),
            .mlp_out_buf = try allocShared(ctx, B * DFlash2Arch.hidden_size * 2),

            .lm_xsum_buf = try allocShared(ctx, P * (DFlash2Arch.hidden_size / 64) * 4),
            .logits_buf = try allocShared(ctx, P * Arch.vocab_size * 2),
            .topk_pv_buf = try allocShared(ctx, P * 256 * DFlash2Arch.selector_top_k * 4),
            .topk_pi_buf = try allocShared(ctx, P * 256 * DFlash2Arch.selector_top_k * 4),
            .cand_ids_buf = try allocShared(ctx, P * DFlash2Arch.selector_top_k * 4),
            .cand_vals_buf = try allocShared(ctx, P * DFlash2Arch.selector_top_k * 4),
            .h_proj_buf = try allocShared(ctx, P * DFlash2Arch.selector_rank * 2),
            .draft_tokens_buf = try allocShared(ctx, P * 4),
        };
    }

    pub fn deinit(self: *DFlash2Engine) void {
        const bufs = [_]*metal.Q4MetalBuf{
            self.k_ring,         self.v_ring,
            self.ctx_fc_buf,     self.ctx_norm_buf,
            self.ctx_k_buf,      self.ctx_v_buf,
            self.tok_ids_buf,    self.pos_buf,
            self.res_buf,        self.h_buf,
            self.h_conv_buf,     self.conv_proj_buf,
            self.conv_d1_buf,    self.q_buf,
            self.k_blk_buf,      self.v_blk_buf,
            self.attn_out_buf,   self.o_out_buf,
            self.split_o_buf,    self.split_ml_buf,
            self.mlp_g_buf,      self.mlp_u_buf,
            self.mlp_act_buf,    self.mlp_out_buf,
            self.lm_xsum_buf,    self.logits_buf,
            self.topk_pv_buf,    self.topk_pi_buf,
            self.cand_ids_buf,   self.cand_vals_buf,
            self.h_proj_buf,     self.draft_tokens_buf,
        };
        for (bufs) |b| metal.q4_metal_buf_free(b);
        self.weights.deinit();
    }

    fn allocShared(ctx: *metal.Q4MetalCtx, len: usize) !*metal.Q4MetalBuf {
        return metal.q4_metal_alloc_shared(ctx, @max(len, 64)) orelse error.MetalAllocFailed;
    }

    fn allocZero(ctx: *metal.Q4MetalCtx, len: usize) !*metal.Q4MetalBuf {
        const b = try allocShared(ctx, len);
        const p: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(b).?);
        @memset(p[0..@max(len, 64)], 0);
        return b;
    }

    fn encodeBf16Matmul(
        self: *const DFlash2Engine,
        x_buf: *metal.Q4MetalBuf,
        x_off: usize,
        w_off: usize,
        y_buf: *metal.Q4MetalBuf,
        y_off: usize,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        const wb = self.weights.gpu_buf;
        const p = metal.Q4QmmParams{ .M = M, .N = N, .K = K, .mode = 0, .group_size = 64, .flags = 0 };
        metal.q4_metal_set_buf(self.ctx, x_buf, x_off, 0);
        metal.q4_metal_set_buf(self.ctx, wb, w_off, 1);
        metal.q4_metal_set_buf(self.ctx, wb, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, 0, 3);
        metal.q4_metal_set_buf(self.ctx, y_buf, y_off, 4);
        metal.q4_metal_set_bytes(self.ctx, &p, @sizeOf(metal.Q4QmmParams), 5);
        if (M > 16) {
            const bm: u32 = if (M > 32) 64 else 32;
            metal.q4_metal_set_buf(self.ctx, wb, 0, 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax, (N + 63) / 64, (M + bm - 1) / bm, 1, 128, 1, 1);
        } else if (M >= 4 and N >= 1024 and (K % 256 == 0)) {
            // Zero-barrier 4-SG K-split NAX (`BN=16`, 8.75 KiB, 3x occupancy!) reads every BF16 weight ONLY ONCE!
            metal.q4_metal_set_buf(self.ctx, wb, 0, 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax_m16, (N + 15) / 16, 1, 1, 128, 1, 1);
        } else {
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_decode, (N + 3) / 4, 1, 1, 128, 1, 1);
        }
    }

    /// Project captured target taps `[n_tokens, 5*2048]` via `fc -> hidden_norm`,
    /// then materialize K/V into all 5 draft layers' sliding-window ring buffers at `positions_buf[0..n_tokens]`.
    pub fn encodeContextKvAppend(
        self: *const DFlash2Engine,
        taps_buf: *metal.Q4MetalBuf,
        positions_buf: *metal.Q4MetalBuf,
        n_tokens: u32,
        slot_id: u16,
    ) void {
        if (n_tokens == 0) return;
        const wb = self.weights.gpu_buf;
        const H: u32 = DFlash2Arch.hidden_size;

        // 1. fc [2048, 10240] + hidden_norm (plain RMSNorm)
        self.encodeBf16Matmul(taps_buf, 0, self.weights.fc, self.ctx_fc_buf, 0, n_tokens, H, DFlash2Arch.num_taps * H);
        const p_rms = metal.Q4RmsNormParams{ .rows = n_tokens, .dim = H, .group_size = H, .eps = DFlash2Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.ctx_fc_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, self.weights.hidden_norm, 1);
        metal.q4_metal_set_buf(self.ctx, self.ctx_norm_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, 1, n_tokens, 1, 256, 1, 1);

        // 2. Per-layer K/V proj + k_norm + RoPE -> sliding-window ring buffer
        const slot_stride = DFlash2Arch.window_size * DFlash2Arch.kv_dim * 2;
        const layer_stride = @as(usize, self.max_slots) * slot_stride;
        const p_attn = metal.Q4DflashAttnParams{
            .n_tokens = n_tokens,
            .block_size = DFlash2Arch.block_size,
            .n_heads = DFlash2Arch.num_heads,
            .n_kv_heads = DFlash2Arch.num_kv_heads,
            .head_dim = DFlash2Arch.head_dim,
            .window_size = DFlash2Arch.window_size,
            .ctx_len = 0,
            .slot_id = slot_id,
            .num_splits = 1,
            .rope_theta = DFlash2Arch.rope_theta,
            .eps = DFlash2Arch.rms_norm_eps,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFlash2Arch.head_dim))),
        };
        for (0..DFlash2Arch.num_layers) |l| {
            const lr = self.weights.layers[l];
            self.encodeBf16Matmul(self.ctx_norm_buf, 0, lr.k_proj, self.ctx_k_buf, 0, n_tokens, DFlash2Arch.kv_dim, H);
            self.encodeBf16Matmul(self.ctx_norm_buf, 0, lr.v_proj, self.ctx_v_buf, 0, n_tokens, DFlash2Arch.kv_dim, H);

            const ring_off = l * layer_stride + @as(usize, slot_id) * slot_stride;
            metal.q4_metal_set_buf(self.ctx, self.ctx_k_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.ctx_v_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.k_norm, 2);
            metal.q4_metal_set_buf(self.ctx, self.k_ring, ring_off, 3);
            metal.q4_metal_set_buf(self.ctx, self.v_ring, ring_off, 4);
            metal.q4_metal_set_buf(self.ctx, positions_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4DflashAttnParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ctx_kv_write, DFlash2Arch.num_kv_heads, n_tokens, 1, 32, 1, 1);
        }
    }

    /// Run a complete 8-token DFlash2 parallel block draft (`[anchor, MASK*7]` at `ctx_len .. ctx_len + 7`)
    /// + target LM head Top-16 + CandidateSelector greedy walk -> writes 7 draft tokens to `draft_tokens_buf`.
    pub fn encodeDraftBlock(
        self: *const DFlash2Engine,
        target_weights: *const weights_mod.LoadedWeights,
        anchor_token: u32,
        ctx_len: u32,
        slot_id: u16,
    ) void {
        const B: u32 = DFlash2Arch.block_size; // 8
        const P: u32 = DFlash2Arch.num_proposals; // 7
        const H: u32 = DFlash2Arch.hidden_size; // 2048
        const wb = self.weights.gpu_buf;
        const twb = target_weights.gpu_buf;
        const tm = &target_weights.manifest;

        // Stage `[anchor, MASK*7]` and positions `[ctx_len .. ctx_len + 7]` in shared unified memory
        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.tok_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.pos_buf).?));
        tok_p[0] = anchor_token;
        pos_p[0] = ctx_len;
        for (1..B) |i| {
            tok_p[i] = DFlash2Arch.mask_token_id;
            pos_p[i] = ctx_len + @as(u32, @intCast(i));
        }

        // 0. Embed via target `embed_tokens` (`hc_count = 1`) -> `res_buf [8, 2048]`
        const p_emb = metal.Q4EmbedParams{
            .n_tokens = B,
            .hidden_size = H,
            .hc_count = 1,
            .mode = tm.embed_tokens.mode,
        };
        metal.q4_metal_set_buf(self.ctx, self.tok_ids_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.embed_tokens.w_off), 1);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.embed_tokens.sc_off), 2);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.embed_tokens.bi_off), 3);
        metal.q4_metal_set_buf(self.ctx, self.res_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_emb, @sizeOf(metal.Q4EmbedParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.embed_tile, B, 1, 1, 256, 1, 1);

        // Layer 0 input_layernorm -> `h_buf`
        const p_rms = metal.Q4RmsNormParams{ .rows = B, .dim = H, .group_size = H, .eps = DFlash2Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.res_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, self.weights.layers[0].input_ln, 1);
        metal.q4_metal_set_buf(self.ctx, self.h_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, 1, B, 1, 256, 1, 1);

        const p_conv = metal.Q4DflashConvParams{
            .rows = B,
            .hidden_size = H,
            .block_size = B,
            .num_groups = DFlash2Arch.conv_num_groups,
            .group_size = DFlash2Arch.conv_group_size,
            .eps = DFlash2Arch.rms_norm_eps,
            .has_residual = 1,
        };
        const num_splits: u32 = if (ctx_len <= 128) 4 else if (ctx_len <= 512) 8 else 16;
        const p_attn = metal.Q4DflashAttnParams{
            .n_tokens = B,
            .block_size = B,
            .n_heads = DFlash2Arch.num_heads,
            .n_kv_heads = DFlash2Arch.num_kv_heads,
            .head_dim = DFlash2Arch.head_dim,
            .window_size = DFlash2Arch.window_size,
            .ctx_len = ctx_len,
            .slot_id = slot_id,
            .num_splits = num_splits,
            .rope_theta = DFlash2Arch.rope_theta,
            .eps = DFlash2Arch.rms_norm_eps,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFlash2Arch.head_dim))),
        };
        const slot_stride = DFlash2Arch.window_size * DFlash2Arch.kv_dim * 2;
        const layer_stride = @as(usize, self.max_slots) * slot_stride;

        // 1..5 DFlash2 Decoder Layers
        for (0..DFlash2Arch.num_layers) |l| {
            const lr = self.weights.layers[l];

            // 1a. attention_conv.prepare
            self.encodeBf16Matmul(self.h_buf, 0, lr.attn_conv_proj, self.conv_proj_buf, 0, B, DFlash2Arch.conv_proj_out, H);
            metal.q4_metal_set_buf(self.ctx, self.conv_proj_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.h_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.attn_conv_base0, 2);
            metal.q4_metal_set_buf(self.ctx, self.h_conv_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.conv_d1_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4DflashConvParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.conv_prepare, B, 1, 1, 256, 1, 1);

            // 1b. self_attn (Q/K/V proj -> qk_norm + full NeoX RoPE -> 8:1 GQA Split-K sliding window -> o_proj)
            self.encodeBf16Matmul(self.h_conv_buf, 0, lr.q_proj, self.q_buf, 0, B, DFlash2Arch.q_dim, H);
            self.encodeBf16Matmul(self.h_conv_buf, 0, lr.k_proj, self.k_blk_buf, 0, B, DFlash2Arch.kv_dim, H);
            self.encodeBf16Matmul(self.h_conv_buf, 0, lr.v_proj, self.v_blk_buf, 0, B, DFlash2Arch.kv_dim, H);

            metal.q4_metal_set_buf(self.ctx, self.q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.k_blk_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.q_norm, 2);
            metal.q4_metal_set_buf(self.ctx, wb, lr.k_norm, 3);
            metal.q4_metal_set_buf(self.ctx, self.pos_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4DflashAttnParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qk_rope, DFlash2Arch.num_heads + DFlash2Arch.num_kv_heads, B, 1, 32, 1, 1);

            const ring_off = l * layer_stride + @as(usize, slot_id) * slot_stride;
            metal.q4_metal_set_buf(self.ctx, self.q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.k_blk_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.v_blk_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.k_ring, ring_off, 3);
            metal.q4_metal_set_buf(self.ctx, self.v_ring, ring_off, 4);
            metal.q4_metal_set_buf(self.ctx, self.split_o_buf, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.split_ml_buf, 0, 6);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4DflashAttnParams), 7);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.attn_splitk, DFlash2Arch.num_kv_heads, num_splits, B, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.split_o_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.split_ml_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.attn_out_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4DflashAttnParams), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.attn_combine, DFlash2Arch.num_heads, 2, B, 32, 1, 1);

            self.encodeBf16Matmul(self.attn_out_buf, 0, lr.o_proj, self.o_out_buf, 0, B, H, DFlash2Arch.q_dim);

            // 1c. Fused attention_conv.finish + residual add + post_attention_layernorm -> `h_buf`
            metal.q4_metal_set_buf(self.ctx, self.o_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.conv_d1_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.attn_conv_base1, 2);
            metal.q4_metal_set_buf(self.ctx, self.res_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, wb, lr.post_attn_ln, 4);
            metal.q4_metal_set_buf(self.ctx, self.h_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4DflashConvParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.conv_finish_add_rms, B, 1, 1, 256, 1, 1);

            // 2a. mlp_conv.prepare
            self.encodeBf16Matmul(self.h_buf, 0, lr.mlp_conv_proj, self.conv_proj_buf, 0, B, DFlash2Arch.conv_proj_out, H);
            metal.q4_metal_set_buf(self.ctx, self.conv_proj_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.h_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.mlp_conv_base0, 2);
            metal.q4_metal_set_buf(self.ctx, self.h_conv_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.conv_d1_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4DflashConvParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.conv_prepare, B, 1, 1, 256, 1, 1);

            // 2b. SwiGLU MLP (2048 -> 6144 -> 2048 BF16)
            self.encodeBf16Matmul(self.h_conv_buf, 0, lr.gate_proj, self.mlp_g_buf, 0, B, DFlash2Arch.inter_size, H);
            self.encodeBf16Matmul(self.h_conv_buf, 0, lr.up_proj, self.mlp_u_buf, 0, B, DFlash2Arch.inter_size, H);
            const sw_cnt: u32 = B * DFlash2Arch.inter_size;
            metal.q4_metal_set_buf(self.ctx, self.mlp_g_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.mlp_u_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.mlp_act_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &sw_cnt, @sizeOf(u32), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.swiglu, (sw_cnt + 255) / 256, 1, 1, 256, 1, 1);
            self.encodeBf16Matmul(self.mlp_act_buf, 0, lr.down_proj, self.mlp_out_buf, 0, B, H, DFlash2Arch.inter_size);

            // 2c. Fused mlp_conv.finish + residual add + next norm (next layer's input_ln OR final_norm!)
            const next_norm_off = if (l + 1 < DFlash2Arch.num_layers) self.weights.layers[l + 1].input_ln else self.weights.final_norm;
            metal.q4_metal_set_buf(self.ctx, self.mlp_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.conv_d1_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, lr.mlp_conv_base1, 2);
            metal.q4_metal_set_buf(self.ctx, self.res_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, wb, next_norm_off, 4);
            metal.q4_metal_set_buf(self.ctx, self.h_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4DflashConvParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.conv_finish_add_rms, B, 1, 1, 256, 1, 1);
        }

        // 3. Target `lm_head` on proposal rows `1..7` (`h_buf + H*2`, `7` rows) via 1-pass NAX `q4_qmm_nax_m16`!
        const prop_off: usize = H * 2;
        if (tm.lm_head.mode != 0) {
            const px = metal.Q4XsumParams{ .rows = P, .K = tm.lm_head.in_dim };
            const groups: u32 = tm.lm_head.in_dim >> 6;
            metal.q4_metal_set_buf(self.ctx, self.h_buf, prop_off, 0);
            metal.q4_metal_set_buf(self.ctx, self.lm_xsum_buf, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &px, @sizeOf(metal.Q4XsumParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.xsum_gs64, (groups + 15) / 16, P, 1, 32, 1, 1);
        }
        const p_lm = metal.Q4QmmParams{
            .M = P,
            .N = tm.lm_head.out_dim,
            .K = tm.lm_head.in_dim,
            .mode = tm.lm_head.mode,
            .group_size = tm.lm_head.group_size,
            .flags = 0,
        };
        metal.q4_metal_set_buf(self.ctx, self.h_buf, prop_off, 0);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.lm_head.w_off), 1);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.lm_head.sc_off), 2);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(tm.lm_head.bi_off), 3);
        metal.q4_metal_set_buf(self.ctx, self.logits_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_lm, @sizeOf(metal.Q4QmmParams), 5);
        metal.q4_metal_set_buf(self.ctx, self.lm_xsum_buf, 0, 6);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax_m16, (tm.lm_head.out_dim + 15) / 16, 1, 1, 128, 1, 1);

        // 4. Exact Top-16 over 248,320 vocab per proposal slot (`7` rows)
        const p_tk = metal.Q4Topk16Params{
            .rows = P,
            .vocab_size = Arch.vocab_size,
            .top_k = DFlash2Arch.selector_top_k,
            .num_chunks = 256,
        };
        metal.q4_metal_set_buf(self.ctx, self.logits_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.topk_pv_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.topk_pi_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_tk, @sizeOf(metal.Q4Topk16Params), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.topk16_s1, 256, P, 1, 256, 1, 1);

        metal.q4_metal_set_buf(self.ctx, self.topk_pv_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.topk_pi_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.cand_ids_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, self.cand_vals_buf, 0, 3);
        metal.q4_metal_set_bytes(self.ctx, &p_tk, @sizeOf(metal.Q4Topk16Params), 4);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.topk16_s2, P, 1, 1, 256, 1, 1);

        // 5. CandidateSelector: `h_proj = h[1..7] @ hidden_projection.T` + greedy path walk!
        self.encodeBf16Matmul(self.h_buf, prop_off, self.weights.sel_hidden_proj, self.h_proj_buf, 0, P, DFlash2Arch.selector_rank, H);

        const p_walk = metal.Q4DflashWalkParams{
            .n_slots = P,
            .top_k = DFlash2Arch.selector_top_k,
            .rank = DFlash2Arch.selector_rank,
            .anchor_token = anchor_token,
        };
        metal.q4_metal_set_buf(self.ctx, self.cand_ids_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.cand_vals_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.h_proj_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, self.weights.sel_pred_cb, 3);
        metal.q4_metal_set_buf(self.ctx, wb, self.weights.sel_succ_cb, 4);
        metal.q4_metal_set_buf(self.ctx, self.draft_tokens_buf, 0, 5);
        metal.q4_metal_set_bytes(self.ctx, &p_walk, @sizeOf(metal.Q4DflashWalkParams), 6);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.selector_walk, 1, 1, 1, 32, 1, 1);
    }

    pub fn readDraftTokens(self: *const DFlash2Engine, out: *[DFlash2Arch.num_proposals]u32) void {
        const p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.draft_tokens_buf).?));
        @memcpy(out, p[0..DFlash2Arch.num_proposals]);
    }
};
