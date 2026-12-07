const std = @import("std");
const metal = @import("metal.zig");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const ple_mod = @import("ple.zig");
const sched_mod = @import("scheduler.zig");

const Arch = specs.Arch;

pub const EngineConfig = struct {
    max_slots: u16 = 16,
    max_seq_len: u32 = 8192,
    total_kv_blocks: u32 = 1024, // 1024 * 16 = 16,384 paged tokens default
    prefill_chunk: u32 = 512,
    kv_mode: specs.KvCacheMode = .bf16,
    exec_mode: specs.ExecutionMode = .flash,
    force_rebuild_cache: bool = false,
};

pub const ProfileBreakdown = struct {
    single_cb_ms: f64 = 0,
    ple_cpu_ms: f64 = 0,
    embed_ms: f64 = 0,
    ple_gpu_ms: f64 = 0,
    hc_ms: f64 = 0,
    gdn_qmm_ms: f64 = 0,
    gdn_recur_ms: f64 = 0,
    qsa_qmm_ms: f64 = 0,
    qsa_attn_ms: f64 = 0,
    moe_route_ms: f64 = 0,
    moe_w13_ms: f64 = 0,
    moe_w2_ms: f64 = 0,
    moe_shared_ms: f64 = 0,
    lm_head_ms: f64 = 0,
    argmax_ms: f64 = 0,

    pub fn sumStagesMs(self: ProfileBreakdown) f64 {
        return self.embed_ms + self.ple_gpu_ms + self.hc_ms +
            self.gdn_qmm_ms + self.gdn_recur_ms +
            self.qsa_qmm_ms + self.qsa_attn_ms +
            self.moe_route_ms + self.moe_w13_ms + self.moe_w2_ms + self.moe_shared_ms +
            self.lm_head_ms + self.argmax_ms;
    }
};

const KernelIds = struct {
    embed_tile: c_int,
    group_rms: c_int,
    xsum_gs64: c_int,
    qmm_decode: c_int,
    qmm_bf16_small_n: c_int,
    qmm_nax_m16: c_int,
    qmm_nax: c_int,
    hc_down_act: c_int,
    hc_down_decode: c_int,
    hc_combine: c_int,
    hc_up_combine_decode: c_int,
    hc_inject: c_int,
    hc_inject_rms: c_int,
    ple_gate: c_int,
    ple_conv_add: c_int,
    gdn_conv: c_int,
    gdn_conv_state_save: c_int,
    gdn_step: c_int,
    gdn_step_split4: c_int,
    gdn_step_fused_ng: c_int,
    gdn_chunk_prep: c_int,
    gdn_chunk_state_out: c_int,
    gdn_norm_gate: c_int,
    qsa_prep: c_int,
    qsa_idx1: c_int,
    qsa_idx2: c_int,
    qsa_idx3: c_int,
    qsa_attn: c_int,
    qsa_attn_nax_prefill: c_int,
    qsa_attn_gqa8_splitk: c_int,
    qsa_attn_combine: c_int,
    moe_route_logits: c_int,
    moe_route_logits_nax: c_int,
    moe_route_select: c_int,
    moe_decode_map: c_int,
    moe_w13_m1: c_int,
    moe_w2_m1_fused: c_int,
    moe_w13_decode_shared: c_int,
    moe_w2_slot_shared: c_int,
    moe_build_tiles: c_int,
    moe_gather_x: c_int,
    moe_w13_nax: c_int,
    moe_w2_nax: c_int,
    moe_sum_k: c_int,
    swiglu: c_int,
    shared_gate_add: c_int,
    shared_gu_swiglu: c_int,
    shared_down_gate_add: c_int,
    argmax_stage1: c_int,
    argmax_stage2: c_int,

    fn load(ctx: *metal.Q4MetalCtx) !KernelIds {
        return .{
            .embed_tile = try req(ctx, "q4_embed_tile_q8"),
            .group_rms = try req(ctx, "q4_group_rms_norm_bf16"),
            .xsum_gs64 = try req(ctx, "q4_xsum_gs64"),
            .qmm_decode = try req(ctx, "q4_qmm_decode"),
            .qmm_bf16_small_n = try req(ctx, "q4_qmm_bf16_small_n"),
            .qmm_nax_m16 = try req(ctx, "q4_qmm_nax_m16"),
            .qmm_nax = try req(ctx, "q4_qmm_nax"),
            .hc_down_act = try req(ctx, "q4_hc_down_act"),
            .hc_down_decode = try req(ctx, "q4_hc_down_decode"),
            .hc_combine = try req(ctx, "q4_hc_combine"),
            .hc_up_combine_decode = try req(ctx, "q4_hc_up_combine_decode"),
            .hc_inject = try req(ctx, "q4_hc_inject"),
            .hc_inject_rms = try req(ctx, "q4_hc_inject_rms"),
            .ple_gate = try req(ctx, "q4_ple_gate"),
            .ple_conv_add = try req(ctx, "q4_ple_dilated_conv_add"),
            .gdn_conv = try req(ctx, "q4_gdn_conv_silu"),
            .gdn_conv_state_save = try req(ctx, "q4_gdn_conv_state_save"),
            .gdn_step = try req(ctx, "q4_gdn_step"),
            .gdn_step_split4 = try req(ctx, "q4_gdn_step_split4"),
            .gdn_step_fused_ng = try req(ctx, "q4_gdn_step_fused_ng"),
            .gdn_chunk_prep = try req(ctx, "q4_gdn_chunk_prep"),
            .gdn_chunk_state_out = try req(ctx, "q4_gdn_chunk_state_out"),
            .gdn_norm_gate = try req(ctx, "q4_gdn_rmsnorm_gated"),
            .qsa_prep = try req(ctx, "q4_qsa_qk_rope_append"),
            .qsa_idx1 = try req(ctx, "q4_qsa_idx_write_q_rawk"),
            .qsa_idx2 = try req(ctx, "q4_qsa_idx_pool_blocks"),
            .qsa_idx3 = try req(ctx, "q4_qsa_idx_select_topk"),
            .qsa_attn = try req(ctx, "q4_qsa_attn_paged"),
            .qsa_attn_nax_prefill = try req(ctx, "q4_qsa_attn_nax_prefill"),
            .qsa_attn_gqa8_splitk = try req(ctx, "q4_qsa_attn_gqa8_splitk"),
            .qsa_attn_combine = try req(ctx, "q4_qsa_attn_combine"),
            .moe_route_logits = try req(ctx, "q4_moe_route_logits"),
            .moe_route_logits_nax = try req(ctx, "q4_moe_route_logits_nax"),
            .moe_route_select = try req(ctx, "q4_moe_route_select"),
            .moe_decode_map = try req(ctx, "q4_moe_decode_map"),
            .moe_w13_m1 = try req(ctx, "q4_moe_w13_m1"),
            .moe_w2_m1_fused = try req(ctx, "q4_moe_w2_m1_fused"),
            .moe_w13_decode_shared = try req(ctx, "q4_moe_w13_decode_shared"),
            .moe_w2_slot_shared = try req(ctx, "q4_moe_w2_slot_shared"),
            .moe_build_tiles = try req(ctx, "q4_moe_build_tiles"),
            .moe_gather_x = try req(ctx, "q4_moe_gather_x"),
            .moe_w13_nax = try req(ctx, "q4_moe_w13_nax"),
            .moe_w2_nax = try req(ctx, "q4_moe_w2_nax"),
            .moe_sum_k = try req(ctx, "q4_moe_sum_k"),
            .swiglu = try req(ctx, "q4_swiglu_bf16"),
            .shared_gate_add = try req(ctx, "q4_shared_gate_add"),
            .shared_gu_swiglu = try req(ctx, "q4_shared_gu_swiglu"),
            .shared_down_gate_add = try req(ctx, "q4_shared_down_gate_add"),
            .argmax_stage1 = try req(ctx, "q4_argmax_stage1"),
            .argmax_stage2 = try req(ctx, "q4_argmax_stage2"),
        };
    }

    fn req(ctx: *metal.Q4MetalCtx, name: [*:0]const u8) !c_int {
        const id = metal.q4_metal_get_kernel(ctx, name);
        if (id < 0) return error.KernelNotFound;
        return id;
    }
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    cfg: EngineConfig,
    ctx: *metal.Q4MetalCtx,
    k: KernelIds,
    weights: weights_mod.LoadedWeights,
    scheduler: sched_mod.BatchScheduler,
    schedule: [Arch.num_layers]Arch.LayerDesc,

    max_rows: u32,
    max_blocks_per_seq: u32,

    // Persistent per-slot state buffers (unified memory)
    gdn_ssm_state: *metal.Q4MetalBuf, // [30, max_slots, 32, 128, 128] FP32
    gdn_conv_state: *metal.Q4MetalBuf, // [30, max_slots, 3, 8192] BF16
    ple_conv_state: *metal.Q4MetalBuf, // [max_slots, 9, 8192] BF16
    qsa_k_pool: *metal.Q4MetalBuf, // [10, total_kv_blocks, 2, 16, 256] BF16
    qsa_v_pool: *metal.Q4MetalBuf, // [10, total_kv_blocks, 2, 16, 256] BF16
    qsa_idx_raw_k: *metal.Q4MetalBuf, // [10, max_slots, max_seq_len, 128] BF16
    qsa_idx_blk_k: *metal.Q4MetalBuf, // [10, max_slots, max_seq_len/4, 128] BF16
    block_tables: *metal.Q4MetalBuf, // [max_slots, max_blocks_per_seq] U32

    // Per-step control & scratch buffers
    token_ids_buf: *metal.Q4MetalBuf, // [max_rows] U32
    slot_ids_buf: *metal.Q4MetalBuf, // [max_rows] U32
    token_pos_buf: *metal.Q4MetalBuf, // [max_rows] U32
    hyper_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    normed_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    hc_down_buf: *metal.Q4MetalBuf, // [max_rows, 260] BF16
    hc_wlow_buf: *metal.Q4MetalBuf, // [max_rows, 256] BF16
    hc_up_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    hc_inject_buf: *metal.Q4MetalBuf, // [max_rows, 4] F32
    sub_in_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16
    sub_out_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16

    // Host-PLE staging + PLE GPU scratch
    ple_emb_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16 (CPU writes 4 KiB/tok from mmap!)
    ple_key_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    ple_val_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16
    ple_gated_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16

    // GDN scratch
    gdn_qkv_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    gdn_conv_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    gdn_z_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    gdn_a_buf: *metal.Q4MetalBuf, // [max_rows, 32] BF16
    gdn_b_buf: *metal.Q4MetalBuf, // [max_rows, 32] BF16
    gdn_y_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    gdn_ynorm_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    gdn_wy_q_buf: *metal.Q4MetalBuf, // [max_rows, 16, 128] BF16
    gdn_wy_k_buf: *metal.Q4MetalBuf, // [max_rows, 16, 128] BF16
    gdn_wy_w_buf: *metal.Q4MetalBuf, // [max_rows, 32, 128] BF16
    gdn_wy_u_buf: *metal.Q4MetalBuf, // [max_rows, 32, 128] BF16
    gdn_wy_p_buf: *metal.Q4MetalBuf, // [max_chunks, 32, 32, 32] F32
    gdn_wy_g_buf: *metal.Q4MetalBuf, // [max_rows, 32] F32

    // QSA scratch
    qsa_qproj_buf: *metal.Q4MetalBuf, // [max_rows, 8192] BF16
    qsa_kproj_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    qsa_vproj_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    qsa_q_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    qsa_gate_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    qsa_idx_qk_buf: *metal.Q4MetalBuf, // [max_rows, 640] BF16
    qsa_qidx_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    qsa_sel_blks_buf: *metal.Q4MetalBuf, // [max_rows, 513] U32
    qsa_sel_cnt_buf: *metal.Q4MetalBuf, // [max_rows] U32
    qsa_attn_buf: *metal.Q4MetalBuf, // [max_rows, 4096] BF16
    qsa_split_o_buf: *metal.Q4MetalBuf, // [16, 16, 32, 256] F32 (8 MiB Split-K partial O)
    qsa_split_ml_buf: *metal.Q4MetalBuf, // [16, 16, 32] float2 (64 KiB Split-K partial m,l)

    // MoE scratch (decode + Token-Sorted Metal 4.0 NAX)
    xsum_buf: *metal.Q4MetalBuf, // [max_rows, 128] F32 hoisted activation group sums
    moe_xsum_sorted_buf: *metal.Q4MetalBuf, // [max_rows * 8, 32] F32 sorted xsum for W13 NAX
    moe_decode_map_buf: *metal.Q4MetalBuf, // Q4DecodeExpertMap (`M <= 16`)
    moe_router_logits_buf: *metal.Q4MetalBuf, // [max_rows, 256] F32
    moe_topk_idx_buf: *metal.Q4MetalBuf, // [max_rows, 8] U32
    moe_topk_w_buf: *metal.Q4MetalBuf, // [max_rows, 8] F32
    moe_act_buf: *metal.Q4MetalBuf, // [max_rows, 8, 512] BF16 (decode OR act_sorted)
    moe_sorted_rk_buf: *metal.Q4MetalBuf, // [max_rows * 8] U32
    moe_tiles_buf: *metal.Q4MetalBuf, // [max_moe_tiles] Q4MoeTileDesc
    moe_tile_cnt_buf: *metal.Q4MetalBuf, // [1] U32
    moe_partial_out_buf: *metal.Q4MetalBuf, // [max_rows * 8, 2048] BF16
    max_moe_tiles: u32,
    moe_sh_g_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    moe_sh_u_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    moe_sh_act_buf: *metal.Q4MetalBuf, // [max_rows, 512] BF16
    moe_sh_out_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16
    moe_sh_gate_buf: *metal.Q4MetalBuf, // [max_rows] BF16

    // Logits & Two-Level Parallel Argmax (`max_slots` rows)
    logits_buf: *metal.Q4MetalBuf, // [max_slots, 248320] BF16
    argmax_val_buf: *metal.Q4MetalBuf, // [max_slots, 256] F32
    argmax_idx_buf: *metal.Q4MetalBuf, // [max_slots, 256] U32
    argmax_buf: *metal.Q4MetalBuf, // [max_slots] U32

    pub fn init(
        allocator: std.mem.Allocator,
        metallib_path: [:0]const u8,
        model_dir: []const u8,
        cfg: EngineConfig,
    ) !Engine {
        const ctx = metal.q4_metal_init(metallib_path.ptr) orelse return error.MetalInitFailed;
        errdefer metal.q4_metal_free(ctx);

        const k = try KernelIds.load(ctx);
        var loaded = try weights_mod.LoadedWeights.loadOrBuild(allocator, ctx, model_dir, cfg.force_rebuild_cache);
        errdefer loaded.deinit();

        var sched = try sched_mod.BatchScheduler.init(allocator, cfg.max_slots, cfg.total_kv_blocks);
        errdefer sched.deinit();

        const max_rows: u32 = @max(cfg.prefill_chunk, @as(u32, cfg.max_slots));
        const blk_sz: u32 = @intCast(sched_mod.kv_block_tokens);
        const max_blocks_per_seq: u32 = (cfg.max_seq_len + blk_sz - 1) / blk_sz;
        const ms: usize = cfg.max_slots;
        const mr: usize = max_rows;
        const mr_pad: usize = ((mr + 31) / 32) * 32;

        const gdn_ssm_bytes = Arch.num_gdn_layers * ms * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_bytes = Arch.num_gdn_layers * ms * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_conv_bytes = ms * Arch.ple_conv_state_len * Arch.hc_dim * 2;
        const qsa_kv_bytes = Arch.num_qsa_layers * @as(usize, cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
        const qsa_idx_raw_bytes = Arch.num_qsa_layers * ms * @as(usize, cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const qsa_idx_blk_bytes = Arch.num_qsa_layers * ms * (@as(usize, cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

        const self = Engine{
            .allocator = allocator,
            .cfg = cfg,
            .ctx = ctx,
            .k = k,
            .weights = loaded,
            .scheduler = sched,
            .schedule = Arch.buildSchedule(),
            .max_rows = max_rows,
            .max_blocks_per_seq = max_blocks_per_seq,

            .gdn_ssm_state = try allocZero(ctx, gdn_ssm_bytes),
            .gdn_conv_state = try allocZero(ctx, gdn_conv_bytes),
            .ple_conv_state = try allocZero(ctx, ple_conv_bytes),
            .qsa_k_pool = try allocShared(ctx, qsa_kv_bytes),
            .qsa_v_pool = try allocShared(ctx, qsa_kv_bytes),
            .qsa_idx_raw_k = try allocZero(ctx, qsa_idx_raw_bytes),
            .qsa_idx_blk_k = try allocZero(ctx, qsa_idx_blk_bytes),
            .block_tables = try allocZero(ctx, ms * @as(usize, max_blocks_per_seq) * 4),

            .token_ids_buf = try allocShared(ctx, mr * 4),
            .slot_ids_buf = try allocShared(ctx, mr * 4),
            .token_pos_buf = try allocShared(ctx, mr * 4),
            .hyper_buf = try allocShared(ctx, mr * Arch.hc_dim * 2),
            .normed_buf = try allocShared(ctx, mr * Arch.hc_dim * 2),
            .hc_down_buf = try allocShared(ctx, mr * (Arch.hc_lowrank + Arch.hc_count) * 2),
            .hc_wlow_buf = try allocShared(ctx, mr * Arch.hc_lowrank * 2),
            .hc_up_buf = try allocShared(ctx, mr * Arch.hc_dim * 2),
            .hc_inject_buf = try allocShared(ctx, mr * Arch.hc_count * 4),
            .sub_in_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),
            .sub_out_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),

            .ple_emb_buf = try allocShared(ctx, mr * Arch.ple_embed_dim * 2),
            .ple_key_buf = try allocShared(ctx, mr * Arch.hc_dim * 2),
            .ple_val_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),
            .ple_gated_buf = try allocShared(ctx, mr * Arch.hc_dim * 2),

            .gdn_qkv_buf = try allocShared(ctx, mr * Arch.gdn_conv_dim * 2),
            .gdn_conv_buf = try allocShared(ctx, mr * Arch.gdn_conv_dim * 2),
            .gdn_z_buf = try allocShared(ctx, mr * Arch.gdn_value_dim * 2),
            .gdn_a_buf = try allocShared(ctx, mr * Arch.gdn_num_v_heads * 2),
            .gdn_b_buf = try allocShared(ctx, mr * Arch.gdn_num_v_heads * 2),
            .gdn_y_buf = try allocShared(ctx, mr * Arch.gdn_value_dim * 2),
            .gdn_ynorm_buf = try allocShared(ctx, mr * Arch.gdn_value_dim * 2),
            .gdn_wy_q_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_k_heads * Arch.gdn_k_head_dim * 2),
            .gdn_wy_k_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_k_heads * Arch.gdn_k_head_dim * 2),
            .gdn_wy_w_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_v_heads * Arch.gdn_k_head_dim * 2),
            .gdn_wy_u_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * 2),
            .gdn_wy_p_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_v_heads * 32 * 2),
            .gdn_wy_g_buf = try allocShared(ctx, mr_pad * Arch.gdn_num_v_heads * 8),

            .qsa_qproj_buf = try allocShared(ctx, mr * Arch.qsa_q_dim * 2 * 2),
            .qsa_kproj_buf = try allocShared(ctx, mr * Arch.qsa_kv_dim * 2),
            .qsa_vproj_buf = try allocShared(ctx, mr * Arch.qsa_kv_dim * 2),
            .qsa_q_buf = try allocShared(ctx, mr * Arch.qsa_q_dim * 2),
            .qsa_gate_buf = try allocShared(ctx, mr * Arch.qsa_q_dim * 2),
            .qsa_idx_qk_buf = try allocShared(ctx, mr * Arch.indexer_proj_out * 2),
            .qsa_qidx_buf = try allocShared(ctx, mr * Arch.indexer_n_heads * Arch.indexer_head_dim * 2),
            .qsa_sel_blks_buf = try allocShared(ctx, mr * (Arch.indexer_block_topk + 1) * 4),
            .qsa_sel_cnt_buf = try allocShared(ctx, mr * 4),
            .qsa_attn_buf = try allocShared(ctx, mr * Arch.qsa_q_dim * 2),
            .qsa_split_o_buf = try allocShared(ctx, 16 * Arch.qsa_num_heads * 32 * Arch.qsa_head_dim * 4),
            .qsa_split_ml_buf = try allocShared(ctx, 16 * Arch.qsa_num_heads * 32 * 8),

            .xsum_buf = try allocShared(ctx, mr * (Arch.hc_dim / 64) * 4),
            .moe_xsum_sorted_buf = try allocShared(ctx, mr * Arch.top_k * (Arch.hidden_size / 64) * 4),
            .moe_decode_map_buf = try allocShared(ctx, @sizeOf(metal.Q4DecodeExpertMap)),
            .moe_router_logits_buf = try allocShared(ctx, mr * Arch.num_experts * 4),
            .moe_topk_idx_buf = try allocShared(ctx, mr * Arch.top_k * 4),
            .moe_topk_w_buf = try allocShared(ctx, mr * Arch.top_k * 4),
            .moe_act_buf = try allocShared(ctx, mr * Arch.top_k * Arch.moe_intermediate_size * 2),
            .moe_sorted_rk_buf = try allocShared(ctx, mr * Arch.top_k * 4),
            .moe_tiles_buf = try allocShared(ctx, (Arch.num_experts + (mr * Arch.top_k + 63) / 64) * @sizeOf(metal.Q4MoeTileDesc)),
            .moe_tile_cnt_buf = try allocShared(ctx, 16),
            .moe_partial_out_buf = try allocShared(ctx, mr * Arch.top_k * Arch.hidden_size * 2),
            .max_moe_tiles = @intCast(Arch.num_experts + (mr * Arch.top_k + 63) / 64),
            .moe_sh_g_buf = try allocShared(ctx, mr * Arch.shared_expert_intermediate_size * 2),
            .moe_sh_u_buf = try allocShared(ctx, mr * Arch.shared_expert_intermediate_size * 2),
            .moe_sh_act_buf = try allocShared(ctx, mr * Arch.shared_expert_intermediate_size * 2),
            .moe_sh_out_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),
            .moe_sh_gate_buf = try allocShared(ctx, mr * 2),

            .logits_buf = try allocShared(ctx, ms * Arch.vocab_size * 2),
            .argmax_val_buf = try allocShared(ctx, ms * 256 * 4),
            .argmax_idx_buf = try allocShared(ctx, ms * 256 * 4),
            .argmax_buf = try allocShared(ctx, ms * 4),
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const bufs = [_]*metal.Q4MetalBuf{
            self.gdn_ssm_state,         self.gdn_conv_state,  self.ple_conv_state,
            self.qsa_k_pool,            self.qsa_v_pool,      self.qsa_idx_raw_k,
            self.qsa_idx_blk_k,         self.block_tables,    self.token_ids_buf,
            self.slot_ids_buf,          self.token_pos_buf,   self.hyper_buf,
            self.normed_buf,            self.hc_down_buf,     self.hc_wlow_buf,
            self.hc_up_buf,             self.hc_inject_buf,   self.sub_in_buf,
            self.sub_out_buf,           self.ple_emb_buf,     self.ple_key_buf,
            self.ple_val_buf,           self.ple_gated_buf,   self.gdn_qkv_buf,
            self.gdn_conv_buf,          self.gdn_z_buf,       self.gdn_a_buf,
            self.gdn_b_buf,             self.gdn_y_buf,       self.gdn_ynorm_buf,
            self.gdn_wy_q_buf,          self.gdn_wy_k_buf,    self.gdn_wy_w_buf,
            self.gdn_wy_u_buf,          self.gdn_wy_p_buf,    self.gdn_wy_g_buf,
            self.qsa_qproj_buf,         self.qsa_kproj_buf,   self.qsa_vproj_buf,
            self.qsa_q_buf,             self.qsa_gate_buf,    self.qsa_idx_qk_buf,
            self.qsa_qidx_buf,          self.qsa_sel_blks_buf, self.qsa_sel_cnt_buf,
            self.qsa_attn_buf,          self.qsa_split_o_buf,  self.qsa_split_ml_buf,
            self.xsum_buf,              self.moe_xsum_sorted_buf, self.moe_decode_map_buf,
            self.moe_router_logits_buf, self.moe_topk_idx_buf,
            self.moe_topk_w_buf,        self.moe_act_buf,     self.moe_sorted_rk_buf,
            self.moe_tiles_buf,         self.moe_tile_cnt_buf, self.moe_partial_out_buf,
            self.moe_sh_g_buf,          self.moe_sh_u_buf,    self.moe_sh_act_buf,
            self.moe_sh_out_buf,        self.moe_sh_gate_buf, self.logits_buf,
            self.argmax_val_buf,        self.argmax_idx_buf,  self.argmax_buf,
        };
        for (bufs) |b| metal.q4_metal_buf_free(b);
        self.scheduler.deinit();
        self.weights.deinit();
        metal.q4_metal_free(self.ctx);
        self.* = undefined;
    }

    fn allocShared(ctx: *metal.Q4MetalCtx, len: usize) !*metal.Q4MetalBuf {
        return metal.q4_metal_alloc_shared(ctx, len) orelse error.MetalAllocFailed;
    }

    fn allocZero(ctx: *metal.Q4MetalCtx, len: usize) !*metal.Q4MetalBuf {
        const b = try allocShared(ctx, len);
        @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(b).?))[0..len], 0);
        return b;
    }

    /// Clear a slot's persistent GDN FP32 states, GDN/PLE conv states, and release KV blocks.
    pub fn resetSlot(self: *Engine, slot_id: u16) void {
        const s: usize = slot_id;
        const ms: usize = self.cfg.max_slots;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ssm_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_ssm_state).?);
        const conv_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_conv_state).?);
        for (0..Arch.num_gdn_layers) |gi| {
            const off_ssm = (gi * ms + s) * gdn_slot_bytes;
            @memset(ssm_base[off_ssm .. off_ssm + gdn_slot_bytes], 0);
            const off_conv = (gi * ms + s) * gdn_conv_slot_bytes;
            @memset(conv_base[off_conv .. off_conv + gdn_conv_slot_bytes], 0);
        }
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;
        const ple_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.ple_conv_state).?);
        @memset(ple_base[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes], 0);
        self.scheduler.releaseSlot(slot_id);
    }

    fn syncSlotBlockTable(self: *Engine, slot_id: u16) void {
        const slot = &self.scheduler.slots[slot_id];
        const btbl_all: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.block_tables).?));
        const dst = btbl_all + @as(usize, slot_id) * @as(usize, self.max_blocks_per_seq);
        for (slot.kv_blocks.items, 0..) |phys_blk, i| {
            dst[i] = phys_blk;
        }
    }

    inline fn encodeXsum(self: *const Engine, x_buf: *metal.Q4MetalBuf, x_off: usize, rows: u32, K: u32) void {
        const px = metal.Q4XsumParams{ .rows = rows, .K = K };
        const groups: u32 = K >> 6;
        metal.q4_metal_set_buf(self.ctx, x_buf, x_off, 0);
        metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 1);
        metal.q4_metal_set_bytes(self.ctx, &px, @sizeOf(metal.Q4XsumParams), 2);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.xsum_gs64, (groups + 15) / 16, rows, 1, 32, 1, 1);
    }

    inline fn encodeQmmEx(
        self: *const Engine,
        x_buf: *metal.Q4MetalBuf,
        x_off: usize,
        lin: weights_mod.QuantLinearRef,
        y_buf: *metal.Q4MetalBuf,
        y_off: usize,
        M: u32,
        xsum_ready: bool,
    ) void {
        const wb = self.weights.gpu_buf;
        // Fast high-occupancy BF16 path for tiny `N <= 32` (`in_proj_a`, `in_proj_b`, `shared_expert_gate`) across ALL M > 1!
        if (lin.mode == 0 and lin.out_dim <= 32 and M > 1) {
            const rm: u32 = if (lin.out_dim == 1) 1 else (if (M >= 64) 8 else 2);
            const params = metal.Q4QmmParams{
                .M = M,
                .N = lin.out_dim,
                .K = lin.in_dim,
                .mode = 0,
                .group_size = lin.group_size,
                .flags = rm,
            };
            metal.q4_metal_set_buf(self.ctx, x_buf, x_off, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(lin.w_off), 1);
            metal.q4_metal_set_buf(self.ctx, y_buf, y_off, 2);
            metal.q4_metal_set_bytes(self.ctx, &params, @sizeOf(metal.Q4QmmParams), 3);
            if (lin.out_dim == 1) {
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_bf16_small_n, M, 1, 1, 128, 1, 1);
            } else {
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_bf16_small_n, (M + rm - 1) / rm, (lin.out_dim + 3) / 4, 1, 128, 1, 1);
            }
            return;
        }

        const use_decode = (M <= 8) or (M <= 16 and (lin.out_dim < 1024 or lin.in_dim < 256));
        const use_nax_m16 = (!use_decode and M <= 16);

        if (!use_decode and !xsum_ready and lin.mode != 0) {
            self.encodeXsum(x_buf, x_off, M, lin.in_dim);
        }
        const params = metal.Q4QmmParams{
            .M = M,
            .N = lin.out_dim,
            .K = lin.in_dim,
            .mode = lin.mode,
            .group_size = lin.group_size,
            .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
        };
        metal.q4_metal_set_buf(self.ctx, x_buf, x_off, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(lin.w_off), 1);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(lin.sc_off), 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(lin.bi_off), 3);
        metal.q4_metal_set_buf(self.ctx, y_buf, y_off, 4);
        metal.q4_metal_set_bytes(self.ctx, &params, @sizeOf(metal.Q4QmmParams), 5);
        if (use_decode) {
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_decode, (lin.out_dim + 3) / 4, 1, 1, 128, 1, 1);
        } else if (use_nax_m16) {
            metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax_m16, (lin.out_dim + 31) / 32, 1, 1, 128, 1, 1);
        } else {
            const bm: u32 = if (M > 32) 64 else 32;
            metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax, (lin.out_dim + 63) / 64, (M + bm - 1) / bm, 1, 128, 1, 1);
        }
    }

    inline fn encodeQmm(
        self: *const Engine,
        x_buf: *metal.Q4MetalBuf,
        x_off: usize,
        lin: weights_mod.QuantLinearRef,
        y_buf: *metal.Q4MetalBuf,
        y_off: usize,
        M: u32,
    ) void {
        self.encodeQmmEx(x_buf, x_off, lin, y_buf, y_off, M, false);
    }

    fn encodeHyperConnReadBody(self: *const Engine, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        const wb = self.weights.gpu_buf;
        if (M <= 16) {
            // Fused HC Down (`TG=32`, Y-tiled 4 rows/TG -> 260..1040 TGs, zero register spill!)
            const p_down = metal.Q4QmmParams{
                .M = M,
                .N = hc.down.out_dim,
                .K = hc.down.in_dim,
                .mode = hc.down.mode,
                .group_size = hc.down.group_size,
                .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
            };
            metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.down.w_off), 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.down.sc_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.down.bi_off), 3);
            metal.q4_metal_set_buf(self.ctx, self.hc_wlow_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_down, @sizeOf(metal.Q4QmmParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_down_decode, hc.down.out_dim, (M + 3) / 4, 1, 32, 1, 1);

            if (M <= 8) {
                // Fused HC Up + sigmoid + 4-stream combine (zero-spill M<=8, zero `hc_up_buf` DRAM traffic!)
                const p_up = metal.Q4QmmParams{
                    .M = M,
                    .N = hc.up.out_dim,
                    .K = hc.up.in_dim,
                    .mode = hc.up.mode,
                    .group_size = hc.up.group_size,
                    .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
                };
                metal.q4_metal_set_buf(self.ctx, self.hc_wlow_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.up.w_off), 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.up.sc_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.up.bi_off), 4);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 5);
                metal.q4_metal_set_bytes(self.ctx, &p_up, @sizeOf(metal.Q4QmmParams), 6);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_up_combine_decode, Arch.hidden_size / 4, 1, 1, 128, 1, 1);
            } else {
                // M = 9..16: Metal 4.0 NAX `q4_qmm_nax_m16` (256 TGs, 1 NAX op/SG!) + vectorized `q4_hc_combine`!
                self.encodeQmm(self.hc_wlow_buf, 0, hc.up, self.hc_up_buf, 0, M);
                const p_comb = metal.Q4HcCombineParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
                metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.hc_up_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 2);
                metal.q4_metal_set_bytes(self.ctx, &p_comb, @sizeOf(metal.Q4HcCombineParams), 3);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_combine, M, 1, 1, 256, 1, 1);
            }
            return;
        }

        self.encodeQmm(self.normed_buf, 0, hc.down, self.hc_down_buf, 0, M);

        const p_down = metal.Q4HcDownActParams{
            .rows = M,
            .lowrank = Arch.hc_lowrank,
            .hc_count = Arch.hc_count,
            .use_combine = if (use_combine) 1 else 0,
        };
        metal.q4_metal_set_buf(self.ctx, self.hc_down_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.hc_wlow_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_down, @sizeOf(metal.Q4HcDownActParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_down_act, M, 1, 1, 256, 1, 1);

        self.encodeQmm(self.hc_wlow_buf, 0, hc.up, self.hc_up_buf, 0, M);

        const p_comb = metal.Q4HcCombineParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.hc_up_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_comb, @sizeOf(metal.Q4HcCombineParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_combine, M, 1, 1, 256, 1, 1);
    }

    fn encodeHyperConnRead(self: *const Engine, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        const wb = self.weights.gpu_buf;
        const p_rms = metal.Q4RmsNormParams{ .rows = M, .dim = Arch.hc_dim, .group_size = Arch.hidden_size, .eps = Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.hc_norm.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, Arch.hc_count, M, 1, 256, 1, 1);
        self.encodeHyperConnReadBody(hc, M, use_combine);
    }

    fn encodeHyperConnInject(self: *const Engine, M: u32) void {
        const p_inj = metal.Q4HcInjectParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_inj, @sizeOf(metal.Q4HcInjectParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_inject, M, 1, 1, 256, 1, 1);
    }

    fn encodeHyperConnInjectRms(self: *const Engine, next_hc: weights_mod.HyperConnRef, M: u32) void {
        const wb = self.weights.gpu_buf;
        const p_rms = metal.Q4RmsNormParams{ .rows = M, .dim = Arch.hc_dim, .group_size = Arch.hidden_size, .eps = Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(next_hc.hc_norm.off), 3);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_inject_rms, Arch.hc_count, M, 1, 256, 1, 1);
    }

    fn encodePleLayer(self: *const Engine, M: u32, single_slot: u32, is_batched: bool) void {
        const wb = self.weights.gpu_buf;
        const pg = self.weights.manifest.ple_gpu;

        // 1. Project CPU-gathered Host-PLE embeddings -> key [M, 8192], value [M, 2048]
        if (M > 8) self.encodeXsum(self.ple_emb_buf, 0, M, Arch.ple_embed_dim);
        self.encodeQmmEx(self.ple_emb_buf, 0, pg.key_proj, self.ple_key_buf, 0, M, M > 8);
        self.encodeQmmEx(self.ple_emb_buf, 0, pg.value_proj, self.ple_val_buf, 0, M, M > 8);

        // 2. GroupRMSNorm on key (in-place via normed_buf) and query (`hyper_buf`)
        const p_rms = metal.Q4RmsNormParams{ .rows = M, .dim = Arch.hc_dim, .group_size = Arch.hidden_size, .eps = Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.ple_key_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.norm_key.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.ple_key_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, Arch.hc_count, M, 1, 256, 1, 1);

        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.norm_query.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, Arch.hc_count, M, 1, 256, 1, 1);

        // 3. Signed-sqrt-sigmoid gate -> `ple_gated_buf [M, 8192]`
        const p_gate = metal.Q4PleGateParams{
            .rows = M,
            .hidden_size = Arch.hidden_size,
            .hc_count = Arch.hc_count,
            .inv_sqrt_d = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.hidden_size))),
        };
        metal.q4_metal_set_buf(self.ctx, self.ple_key_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.ple_val_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 3);
        metal.q4_metal_set_bytes(self.ctx, &p_gate, @sizeOf(metal.Q4PleGateParams), 4);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ple_gate, Arch.hc_count, M, 1, 256, 1, 1);

        // 4. norm_conv(gated) -> `normed_buf`
        metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.norm_conv.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, Arch.hc_count, M, 1, 256, 1, 1);

        // 5. Dilated conv1d (k=4, d=3) + SiLU + add `gated + conv` directly into `hyper_buf`
        const p_conv = metal.Q4PleConvParams{
            .n_tokens = M,
            .channels = Arch.hc_dim,
            .kernel_size = Arch.ple_conv_kernel,
            .dilation = Arch.ple_conv_dilation,
            .state_len = Arch.ple_conv_state_len,
            .single_slot_id = single_slot,
            .is_batched_slots = if (is_batched) 1 else 0,
        };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.conv1d_w.off), 3);
        metal.q4_metal_set_buf(self.ctx, self.ple_conv_state, 0, 4);
        metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 5);
        metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4PleConvParams), 6);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ple_conv_add, Arch.hc_dim / 256, if (is_batched) M else 1, 1, 256, 1, 1);
    }

    fn encodeGdnLayer(self: *const Engine, gdn: weights_mod.GdnLayerRef, gdn_idx: u8, M: u32, single_slot: u32, is_batched: bool) void {
        const wb = self.weights.gpu_buf;
        const ms: usize = self.cfg.max_slots;
        const ssm_layer_off = @as(usize, gdn_idx) * ms * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const conv_layer_off = @as(usize, gdn_idx) * ms * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;

        if (M > 8) self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_qkv, self.gdn_qkv_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_z, self.gdn_z_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_a, self.gdn_a_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_b, self.gdn_b_buf, 0, M, M > 8);

        const p_conv = metal.Q4GdnConvParams{
            .n_tokens = M,
            .channels = Arch.gdn_conv_dim,
            .kernel_size = Arch.gdn_conv_kernel,
            .state_len = Arch.gdn_conv_state_len,
            .single_slot_id = single_slot,
            .is_batched_slots = if (is_batched) 1 else 0,
        };
        metal.q4_metal_set_buf(self.ctx, self.gdn_qkv_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.conv1d_w.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state, conv_layer_off, 2);
        metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 3);
        metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 5);
        const conv_gy: u32 = if (is_batched) M else (if (M > 16) (M + 15) / 16 else 1);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv, Arch.gdn_conv_dim / 64, conv_gy, 1, 64, 1, 1);
        if (!is_batched and M > 16) {
            metal.q4_metal_set_buf(self.ctx, self.gdn_qkv_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state, conv_layer_off, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv_state_save, Arch.gdn_conv_dim / 256, 1, 1, 256, 1, 1);
        }

        const p_step = metal.Q4GdnStepParams{
            .n_tokens = M,
            .n_k = Arch.gdn_num_k_heads,
            .n_v = Arch.gdn_num_v_heads,
            .dk = Arch.gdn_k_head_dim,
            .dv = Arch.gdn_v_head_dim,
            .single_slot_id = single_slot,
            .is_batched_slots = if (is_batched) 1 else 0,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.gdn_k_head_dim))),
        };
        var norm_gate_done = false;
        if (!is_batched and M >= 16) {
            // 2-Pass Full-GPU Metal 4.0 NAX Chunkwise WY GDN Prefill (512 TGs prep + 256 TGs state/out!)
            const num_chunks: u32 = (M + 31) / 32;
            metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_q_buf, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_k_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_w_buf, 0, 7);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_u_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_p_buf, 0, 9);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_g_buf, 0, 10);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 11);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_prep, Arch.gdn_num_v_heads, num_chunks, 1, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_k_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_w_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_u_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_p_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.gdn_wy_g_buf, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 6);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_state_out, Arch.gdn_num_v_heads, Arch.gdn_v_head_dim / 16, 1, 128, 1, 1);
        } else if (is_batched and M >= 2) {
            // Fused Batched GDN Step + RMSNormGated (128..512 TGs -> zero gdn_y_buf round-trip & -30 dispatches!)
            metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_z_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.norm_w.off), 7);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ynorm_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_fused_ng, Arch.gdn_num_v_heads, M, 1, 128, 1, 1);
            norm_gate_done = true;
        } else if (M == 1) {
            // 4-Way DV-Split GDN Step (128 TGs = 2 full waves on 64 cores!)
            metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_split4, Arch.gdn_num_v_heads, 4, 1, 128, 1, 1);
        } else {
            metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step, Arch.gdn_num_v_heads, if (is_batched) M else 1, 1, 128, 1, 1);
        }

        if (!norm_gate_done) {
            const p_ng = metal.Q4GdnNormGateParams{ .rows = M, .n_v = Arch.gdn_num_v_heads, .dv = Arch.gdn_v_head_dim, .eps = Arch.rms_norm_eps };
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.gdn_z_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.norm_w.off), 2);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ynorm_buf, 0, 3);
            metal.q4_metal_set_bytes(self.ctx, &p_ng, @sizeOf(metal.Q4GdnNormGateParams), 4);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_norm_gate, Arch.gdn_num_v_heads, M, 1, 32, 1, 1);
        }

        self.encodeQmm(self.gdn_ynorm_buf, 0, gdn.out_proj, self.sub_out_buf, 0, M);
    }

    fn encodeQsaLayer(self: *const Engine, qsa: weights_mod.QsaLayerRef, qsa_idx: u8, M: u32, is_batched: bool, max_pos: u32) void {
        const wb = self.weights.gpu_buf;
        const ms: usize = self.cfg.max_slots;
        const kv_layer_off = @as(usize, qsa_idx) * @as(usize, self.cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
        const idx_raw_off = @as(usize, qsa_idx) * ms * @as(usize, self.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const idx_blk_off = @as(usize, qsa_idx) * ms * (@as(usize, self.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

        if (M > 8) self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
        self.encodeQmmEx(self.sub_in_buf, 0, qsa.q_proj, self.qsa_qproj_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, qsa.k_proj, self.qsa_kproj_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, qsa.v_proj, self.qsa_vproj_buf, 0, M, M > 8);
        self.encodeQmmEx(self.sub_in_buf, 0, qsa.index_qk_proj, self.qsa_idx_qk_buf, 0, M, M > 8);

        const p_prep = metal.Q4QsaPrepParams{
            .n_tokens = M,
            .n_heads = Arch.qsa_num_heads,
            .n_kv_heads = Arch.qsa_num_kv_heads,
            .head_dim = Arch.qsa_head_dim,
            .rotary_dim = Arch.qsa_rotary_dim,
            .kv_block_tokens = sched_mod.kv_block_tokens,
            .max_blocks_per_seq = self.max_blocks_per_seq,
            .rope_theta = Arch.rope_theta,
            .eps = Arch.rms_norm_eps,
        };
        metal.q4_metal_set_buf(self.ctx, self.qsa_qproj_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.qsa_kproj_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.qsa_vproj_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.q_norm.off), 3);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.k_norm.off), 4);
        metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 5);
        metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 6);
        metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 7);
        metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 8);
        metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 9);
        metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 10);
        metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 11);
        metal.q4_metal_set_bytes(self.ctx, &p_prep, @sizeOf(metal.Q4QsaPrepParams), 12);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_prep, Arch.qsa_num_heads + Arch.qsa_num_kv_heads, M, 1, 32, 1, 1);

        const p_idx = metal.Q4QsaIdxParams{
            .n_tokens = M,
            .n_heads = Arch.indexer_n_heads,
            .head_dim = Arch.indexer_head_dim,
            .rotary_dim = Arch.qsa_rotary_dim,
            .compress_ratio = Arch.indexer_compress_ratio,
            .block_topk = Arch.indexer_block_topk,
            .max_seq_len = self.cfg.max_seq_len,
            .rope_theta = Arch.rope_theta,
            .eps = Arch.rms_norm_eps,
        };
        metal.q4_metal_set_buf(self.ctx, self.qsa_idx_qk_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.idx_q_ln.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.qsa_qidx_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, self.qsa_idx_raw_k, idx_raw_off, 3);
        metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
        metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
        metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 6);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx1, M, 1, 1, 128, 1, 1);

        metal.q4_metal_set_buf(self.ctx, self.qsa_idx_raw_k, idx_raw_off, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.idx_k_ln.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.qsa_idx_blk_k, idx_blk_off, 2);
        metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 3);
        metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx2, M, 1, 1, 32, 1, 1);

        const is_dense_only = (max_pos + 1 <= Arch.indexer_budget);
        if (!is_dense_only) {
            metal.q4_metal_set_buf(self.ctx, self.qsa_qidx_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_idx_blk_k, idx_blk_off, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx3, M, 1, 1, 256, 1, 1);
        }

        const base_flags: u32 = (@as(u32, if (self.cfg.exec_mode == .bit_locked) 1 else 0)) | (@as(u32, if (is_dense_only) 2 else 0));
        var p_attn = metal.Q4QsaAttnParams{
            .n_tokens = M,
            .n_heads = Arch.qsa_num_heads,
            .n_kv_heads = Arch.qsa_num_kv_heads,
            .head_dim = Arch.qsa_head_dim,
            .kv_block_tokens = sched_mod.kv_block_tokens,
            .max_blocks_per_seq = self.max_blocks_per_seq,
            .compress_ratio = Arch.indexer_compress_ratio,
            .max_sel_blocks = Arch.indexer_block_topk + 1,
            .token_budget = Arch.indexer_budget,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.qsa_head_dim))),
            .flags = base_flags,
        };
        if (!is_batched and M >= 16 and is_dense_only) {
            // Metal 4.0 NAX FlashAttention QSA Prefill (`16x32` tiled, register-resident O!)
            metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 3);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_nax_prefill, Arch.qsa_num_heads, (M + 15) / 16, 1, 128, 1, 1);
        } else if (M <= 16) {
            // Zero-SRAM, Zero-Barrier 8:1 GQA Split-K QSA Decode (8x less KV reads + 100% 64-core saturation!)
            const num_splits: u32 = if (M == 1) 32 else if (M <= 4) 16 else if (M <= 8) 8 else 4;
            p_attn.flags = base_flags | (num_splits << 8);
            metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 7);
            metal.q4_metal_set_buf(self.ctx, self.qsa_split_o_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.qsa_split_ml_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_gqa8_splitk, Arch.qsa_num_kv_heads, num_splits, M, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.qsa_split_o_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_split_ml_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 3);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 4);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_combine, Arch.qsa_num_heads, 4, M, 32, 1, 1);
        } else {
            metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 3);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
            metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 7);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn, Arch.qsa_num_heads, M, 1, 128, 1, 1);
        }

        self.encodeQmm(self.qsa_attn_buf, 0, qsa.o_proj, self.sub_out_buf, 0, M);
    }

    fn encodeMoeRoute(self: *const Engine, moe: weights_mod.MoeLayerRef, M: u32) void {
        const wb = self.weights.gpu_buf;
        const p_route = metal.Q4MoeRouteParams{
            .rows = M,
            .hidden_size = Arch.hidden_size,
            .n_experts = Arch.num_experts,
            .top_k = Arch.top_k,
        };
        metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.router_w.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.moe_router_logits_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_route, @sizeOf(metal.Q4MoeRouteParams), 3);
        if (M <= 16) {
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_route_logits, Arch.num_experts / 4, 1, 1, 128, 1, 1);
        } else {
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_route_logits_nax, Arch.num_experts / 32, (M + 31) / 32, 1, 128, 1, 1);
        }

        metal.q4_metal_set_buf(self.ctx, self.moe_router_logits_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_route, @sizeOf(metal.Q4MoeRouteParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_route_select, M, 1, 1, 256, 1, 1);
    }

    fn encodeArgmax(self: *const Engine, rows: u32) void {
        const p_arg = metal.Q4ArgmaxParams{ .rows = rows, .vocab_size = Arch.vocab_size };
        metal.q4_metal_set_buf(self.ctx, self.logits_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.argmax_val_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.argmax_idx_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_arg, @sizeOf(metal.Q4ArgmaxParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.argmax_stage1, 256, rows, 1, 256, 1, 1);

        metal.q4_metal_set_buf(self.ctx, self.argmax_val_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.argmax_idx_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.argmax_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_arg, @sizeOf(metal.Q4ArgmaxParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.argmax_stage2, rows, 1, 1, 256, 1, 1);
    }

    fn encodeMoeLayer(self: *const Engine, moe: weights_mod.MoeLayerRef, M: u32) void {
        const wb = self.weights.gpu_buf;
        self.encodeMoeRoute(moe, M);

        const p_moe = metal.Q4MoeParams{
            .rows = M,
            .hidden_size = Arch.hidden_size,
            .inter_size = Arch.moe_intermediate_size,
            .n_experts = Arch.num_experts,
            .top_k = Arch.top_k,
            .mode = moe.w13.mode,
            .group_size = moe.w13.group_size,
            .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
        };
        if (M == 1) {
            // Direct M==1 Fused MoE (ZERO moe_decode_map, ZERO moe_partial_out_buf, ZERO moe_sum_k!)
            metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 4);
            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_m1, Arch.moe_intermediate_size / 4, Arch.top_k, 1, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 4);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 5);
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 6);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 7);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_m1_fused, Arch.hidden_size / 4, 1, 1, 128, 1, 1);
        } else if (M <= 16) {
            // Zero-Spill Distinct-Expert Map + Weight-Sharing W13 + Slot-Parallel W2 (`M = 2..16`)
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_decode_map, 1, 1, 1, 128, 1, 1);

            const max_entries: u32 = M * @as(u32, Arch.top_k);
            metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 4);
            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_decode_shared, Arch.moe_intermediate_size / 4, max_entries, 1, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 4);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 5);
            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 6);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 7);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_slot_shared, Arch.hidden_size / 16, max_entries, 1, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_sum_k, M, 8, 1, 256, 1, 1);
        } else {
            // Zero-Spill Double-Buffered Occupancy-Aware BM=32/64 NAX MoE (C=32..256 & Prefill!)
            const dyn_tiles: u32 = @min(self.max_moe_tiles, @as(u32, Arch.num_experts) + (M * @as(u32, Arch.top_k) + 63) / 64);
            const p_sort = metal.Q4MoeSortParams{
                .rows = M,
                .top_k = Arch.top_k,
                .n_experts = Arch.num_experts,
                .max_tiles = dyn_tiles,
            };
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 3);
            metal.q4_metal_set_bytes(self.ctx, &p_sort, @sizeOf(metal.Q4MoeSortParams), 4);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_build_tiles, 1, 1, 1, 256, 1, 1);

            self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
            // Pre-gather `x` & `xsum` into contiguous `moe_partial_out_buf` (aliased as `x_sorted`) & `moe_xsum_sorted_buf`
            metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.moe_xsum_sorted_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_gather_x, M * @as(u32, Arch.top_k), 1, 1, 256, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 4);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 5);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 6);
            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 8);
            metal.q4_metal_set_buf(self.ctx, self.moe_xsum_sorted_buf, 0, 9);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_nax, Arch.moe_intermediate_size / 32, dyn_tiles, 1, 128, 1, 1);

            self.encodeXsum(self.moe_act_buf, 0, M * @as(u32, Arch.top_k), Arch.moe_intermediate_size);
            metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 5);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 6);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 7);
            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 8);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 9);
            metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_nax, Arch.hidden_size / 64, dyn_tiles, 1, 128, 1, 1);

            metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_sum_k, M, 8, 1, 256, 1, 1);
        }

        // Shared expert + sigmoid(shared_expert_gate)
        if (M <= 16) {
            // Fused 2-dispatch Shared Expert (`-160` dispatches across 40 layers + zero `moe_sh_out_buf` traffic!)
            const p_gu = metal.Q4QmmParams{
                .M = M,
                .N = moe.shared_gate.out_dim,
                .K = moe.shared_gate.in_dim,
                .mode = moe.shared_gate.mode,
                .group_size = moe.shared_gate.group_size,
                .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
                ._pad0 = moe.shared_expert_gate.mode,
            };
            metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.w_off), 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.sc_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.bi_off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.w_off), 4);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.sc_off), 5);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.bi_off), 6);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.w_off), 7);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_gu, @sizeOf(metal.Q4QmmParams), 10);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.sc_off), 11);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.bi_off), 12);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_gu_swiglu, Arch.shared_expert_intermediate_size / 4, 1, 1, 128, 1, 1);

            const p_dn = metal.Q4QmmParams{
                .M = M,
                .N = moe.shared_down.out_dim,
                .K = moe.shared_down.in_dim,
                .mode = moe.shared_down.mode,
                .group_size = moe.shared_down.group_size,
                .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
            };
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.w_off), 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.sc_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.bi_off), 3);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_dn, @sizeOf(metal.Q4QmmParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_down_gate_add, Arch.hidden_size / 4, 1, 1, 128, 1, 1);
        } else {
            self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
            self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_gate, self.moe_sh_g_buf, 0, M, true);
            self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_up, self.moe_sh_u_buf, 0, M, true);
            self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_expert_gate, self.moe_sh_gate_buf, 0, M, true);
            const sw_cnt: u32 = M * @as(u32, Arch.shared_expert_intermediate_size);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_g_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_u_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &sw_cnt, @sizeOf(u32), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.swiglu, (sw_cnt + 255) / 256, 1, 1, 256, 1, 1);

            self.encodeQmm(self.moe_sh_act_buf, 0, moe.shared_down, self.moe_sh_out_buf, 0, M);

            const p_sh = metal.Q4SharedGateAddParams{ .rows = M, .hidden_size = Arch.hidden_size };
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_out_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &p_sh, @sizeOf(metal.Q4SharedGateAddParams), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_gate_add, M, 1, 1, 256, 1, 1);
        }
    }

    fn encodeFullForward(
        self: *const Engine,
        M: u32,
        single_slot: u32,
        is_batched: bool,
        max_pos: u32,
        compute_logits_rows: u32, // 0 = none, 1 = last row only (prefill), M = all rows (decode batch)
    ) void {
        const m = &self.weights.manifest;
        const wb = self.weights.gpu_buf;

        // 0. Embedding lookup + 4-stream HC tile
        const p_emb = metal.Q4EmbedParams{
            .n_tokens = M,
            .hidden_size = Arch.hidden_size,
            .hc_count = Arch.hc_count,
            .mode = m.embed_tokens.mode,
        };
        metal.q4_metal_set_buf(self.ctx, self.token_ids_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.w_off), 1);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.sc_off), 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.bi_off), 3);
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_emb, @sizeOf(metal.Q4EmbedParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.embed_tile, M, 1, 1, 256, 1, 1);

        // 1..40 Decoder Layers (with fused `hc_inject_rms` across 79 HC boundaries!)
        var normed_ready = false;
        for (self.schedule, 0..) |desc, l| {
            const lw = m.layers[l];
            if (desc.has_ple) {
                self.encodePleLayer(M, single_slot, is_batched);
                normed_ready = false;
            }
            if (normed_ready) {
                self.encodeHyperConnReadBody(lw.attn_hc, M, true);
            } else {
                self.encodeHyperConnRead(lw.attn_hc, M, true);
            }
            if (desc.kind == .gdn) {
                self.encodeGdnLayer(lw.gdn, desc.gdn_idx, M, single_slot, is_batched);
            } else {
                self.encodeQsaLayer(lw.qsa, desc.qsa_idx, M, is_batched, max_pos);
            }
            self.encodeHyperConnInjectRms(lw.mlp_hc, M);

            self.encodeHyperConnReadBody(lw.mlp_hc, M, true);
            self.encodeMoeLayer(lw.moe, M);

            if (l + 1 < Arch.num_layers and !self.schedule[l + 1].has_ple) {
                self.encodeHyperConnInjectRms(m.layers[l + 1].attn_hc, M);
                normed_ready = true;
            } else if (l + 1 == Arch.num_layers and compute_logits_rows > 0) {
                self.encodeHyperConnInjectRms(m.final_hc, M);
                normed_ready = true;
            } else {
                self.encodeHyperConnInject(M);
                normed_ready = false;
            }
        }

        // Final Hyper-Connection mixer + LM Head + Argmax
        if (compute_logits_rows > 0) {
            if (normed_ready) {
                self.encodeHyperConnReadBody(m.final_hc, M, false);
            } else {
                self.encodeHyperConnRead(m.final_hc, M, false);
            }
            const x_row_start: usize = if (compute_logits_rows == 1 and M > 1) @as(usize, M - 1) else 0;
            const x_off = x_row_start * Arch.hidden_size * 2;
            self.encodeQmm(self.sub_in_buf, x_off, m.lm_head, self.logits_buf, 0, compute_logits_rows);
            self.encodeArgmax(compute_logits_rows);
        }
    }

    pub const StepResult = struct {
        next_token: u32,
        gpu_ms: f64,
    };

    /// Prefill a prompt of arbitrary length on `slot_id` in chunks of `cfg.prefill_chunk`.
    /// Returns the greedy next token predicted from the final prompt position and total GPU ms.
    pub fn prefillSlot(self: *Engine, slot_id: u16, tokens: []const u32) !StepResult {
        if (tokens.len == 0) return error.EmptyPrompt;
        const slot = &self.scheduler.slots[slot_id];
        const final_len: u32 = slot.seq_len + @as(u32, @intCast(tokens.len));
        if (final_len > self.cfg.max_seq_len) return error.ContextOverflow;

        try self.scheduler.ensureKvCapacity(slot_id, final_len);
        self.syncSlotBlockTable(slot_id);

        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));

        var total_ms: f64 = 0.0;
        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk = @min(tokens.len - offset, self.cfg.prefill_chunk);
            const is_last = (offset + chunk == tokens.len);

            for (0..chunk) |i| {
                tok_p[i] = tokens[offset + i];
                sl_p[i] = slot_id;
                pos_p[i] = slot.seq_len + @as(u32, @intCast(i));
            }
            // Multi-threaded CPU Host-PLE gather (`4 KiB/token` from zero-VRAM host `mmap`!)
            try self.weights.ple_host.gatherBatchSeqBf16(
                self.allocator,
                tokens[offset .. offset + chunk],
                &slot.ple_history,
                ple_p,
            );
            const max_pos: u32 = slot.seq_len + @as(u32, @intCast(chunk)) - 1;

            metal.q4_metal_begin(self.ctx, 0);
            self.encodeFullForward(@intCast(chunk), slot_id, false, max_pos, if (is_last) 1 else 0);
            total_ms += metal.q4_metal_commit_wait(self.ctx);

            slot.seq_len += @intCast(chunk);
            offset += chunk;
        }
        slot.state = .decode;

        const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
        return .{ .next_token = arg_p[0], .gpu_ms = total_ms };
    }

    /// True continuous-batching decode step across `C = active_slots.len` simultaneous sequences (`1..max_slots`).
    pub fn decodeBatch(
        self: *Engine,
        active_slots: []const u16,
        input_tokens: []const u32,
        out_next_tokens: []u32,
    ) !f64 {
        const C = active_slots.len;
        if (C == 0 or C > self.cfg.max_slots or input_tokens.len != C or out_next_tokens.len != C) {
            return error.InvalidBatchArgs;
        }

        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));

        var max_pos: u32 = 0;
        for (0..C) |i| {
            const sid = active_slots[i];
            const slot = &self.scheduler.slots[sid];
            const next_len = slot.seq_len + 1;
            if (next_len > self.cfg.max_seq_len) return error.ContextOverflow;
            try self.scheduler.ensureKvCapacity(sid, next_len);
            self.syncSlotBlockTable(sid);

            const tok = input_tokens[i];
            tok_p[i] = tok;
            sl_p[i] = sid;
            pos_p[i] = slot.seq_len;
            if (slot.seq_len > max_pos) max_pos = slot.seq_len;
            const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(ple_p + i * Arch.ple_embed_dim);
            self.weights.ple_host.gatherTokenBf16(tok, &slot.ple_history, dst_row);
        }

        metal.q4_metal_begin(self.ctx, 0);
        self.encodeFullForward(@intCast(C), 0, true, max_pos, @intCast(C));
        const gpu_ms = metal.q4_metal_commit_wait(self.ctx);

        const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
        for (0..C) |i| {
            out_next_tokens[i] = arg_p[i];
            const slot = &self.scheduler.slots[active_slots[i]];
            slot.seq_len += 1;
            slot.generated_tokens += 1;
        }
        return gpu_ms;
    }

    /// Return the last computed BF16 logits slice (`row * 248320 .. (row+1) * 248320`) for golden checks / sampling.
    pub fn logitsRowBf16(self: *const Engine, row: usize) []const u16 {
        const lp: [*]const u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.logits_buf).?));
        return lp[row * Arch.vocab_size .. (row + 1) * Arch.vocab_size];
    }

    fn monotonicNs() u64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }

    /// Measure exact hardware GPU timestamps (`GPUEndTime - GPUStartTime`) for both a true
    /// single-CB forward pass and a per-stage breakdown across all 40 layers.
    pub fn profileStep(self: *Engine, rows: u32, ctx_len: u32, is_batched: bool) !ProfileBreakdown {
        if (rows == 0 or rows > self.max_rows) return error.InvalidBatchArgs;
        if (is_batched and rows > self.cfg.max_slots) return error.InvalidBatchArgs;
        const effective_ctx: u32 = @max(ctx_len, if (is_batched) 1 else rows);
        if (effective_ctx > self.cfg.max_seq_len) return error.ContextOverflow;

        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));

        // Ensure KV pages exist for target slots
        if (is_batched) {
            for (0..rows) |i| {
                const sid: u16 = @intCast(i);
                try self.scheduler.ensureKvCapacity(sid, effective_ctx);
                self.syncSlotBlockTable(sid);
            }
        } else {
            try self.scheduler.ensureKvCapacity(0, effective_ctx);
            self.syncSlotBlockTable(0);
        }

        // Measure Host-PLE CPU gather
        var hist = ple_mod.PleTokenHistory{};
        for (0..rows) |i| {
            const tok: u32 = @intCast(100 + (i * 37) % 50000);
            tok_p[i] = tok;
            sl_p[i] = if (is_batched) @intCast(i) else 0;
            pos_p[i] = if (is_batched) (effective_ctx - 1) else (effective_ctx - rows + @as(u32, @intCast(i)));
        }
        const t0 = monotonicNs();
        if (!is_batched and rows >= 32) {
            try self.weights.ple_host.gatherBatchSeqBf16(self.allocator, tok_p[0..rows], &hist, ple_p);
        } else {
            for (0..rows) |i| {
                const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(ple_p + i * Arch.ple_embed_dim);
                if (is_batched) hist.reset();
                self.weights.ple_host.gatherTokenBf16(tok_p[i], &hist, dst_row);
            }
        }
        const t1 = monotonicNs();

        var out = ProfileBreakdown{};
        out.ple_cpu_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;

        const max_pos: u32 = effective_ctx - 1;
        const logits_rows: u32 = if (is_batched) rows else 1;

        // Warmup + 3 timed single-CB runs (take median)
        var cb_times: [3]f64 = undefined;
        for (0..4) |it| {
            metal.q4_metal_begin(self.ctx, 0);
            self.encodeFullForward(rows, 0, is_batched, max_pos, logits_rows);
            const ms = metal.q4_metal_commit_wait(self.ctx);
            if (it > 0) cb_times[it - 1] = ms;
        }
        std.mem.sort(f64, &cb_times, {}, std.sort.asc(f64));
        out.single_cb_ms = cb_times[1];

        // Per-stage hardware GPU timestamp pass
        const m = &self.weights.manifest;
        const wb = self.weights.gpu_buf;
        const ms_slots: usize = self.cfg.max_slots;

        // 0. Embed
        {
            metal.q4_metal_begin(self.ctx, 0);
            const p_emb = metal.Q4EmbedParams{
                .n_tokens = rows,
                .hidden_size = Arch.hidden_size,
                .hc_count = Arch.hc_count,
                .mode = m.embed_tokens.mode,
            };
            metal.q4_metal_set_buf(self.ctx, self.token_ids_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.w_off), 1);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.sc_off), 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(m.embed_tokens.bi_off), 3);
            metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_emb, @sizeOf(metal.Q4EmbedParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.embed_tile, rows, 1, 1, 256, 1, 1);
            out.embed_ms += metal.q4_metal_commit_wait(self.ctx);
        }

        var prof_normed_ready = false;
        for (self.schedule, 0..) |desc, l| {
            const lw = m.layers[l];
            if (desc.has_ple) {
                metal.q4_metal_begin(self.ctx, 0);
                self.encodePleLayer(rows, 0, is_batched);
                out.ple_gpu_ms += metal.q4_metal_commit_wait(self.ctx);
                prof_normed_ready = false;
            }

            // Attn HC read
            metal.q4_metal_begin(self.ctx, 0);
            if (prof_normed_ready) {
                self.encodeHyperConnReadBody(lw.attn_hc, rows, true);
            } else {
                self.encodeHyperConnRead(lw.attn_hc, rows, true);
            }
            out.hc_ms += metal.q4_metal_commit_wait(self.ctx);

            if (desc.kind == .gdn) {
                const gdn = lw.gdn;
                const ssm_layer_off = @as(usize, desc.gdn_idx) * ms_slots * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
                const conv_layer_off = @as(usize, desc.gdn_idx) * ms_slots * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;

                metal.q4_metal_begin(self.ctx, 0);
                if (rows > 8) self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_qkv, self.gdn_qkv_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_z, self.gdn_z_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_a, self.gdn_a_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_b, self.gdn_b_buf, 0, rows, rows > 8);
                out.gdn_qmm_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                const p_conv = metal.Q4GdnConvParams{
                    .n_tokens = rows,
                    .channels = Arch.gdn_conv_dim,
                    .kernel_size = Arch.gdn_conv_kernel,
                    .state_len = Arch.gdn_conv_state_len,
                    .single_slot_id = 0,
                    .is_batched_slots = if (is_batched) 1 else 0,
                };
                metal.q4_metal_set_buf(self.ctx, self.gdn_qkv_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.conv1d_w.off), 1);
                metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state, conv_layer_off, 2);
                metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 5);
                const conv_gy: u32 = if (is_batched) rows else (if (rows > 16) (rows + 15) / 16 else 1);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv, Arch.gdn_conv_dim / 64, conv_gy, 1, 64, 1, 1);
                if (!is_batched and rows > 16) {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_qkv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state, conv_layer_off, 1);
                    metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 2);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv_state_save, Arch.gdn_conv_dim / 256, 1, 1, 256, 1, 1);
                }

                const p_step = metal.Q4GdnStepParams{
                    .n_tokens = rows,
                    .n_k = Arch.gdn_num_k_heads,
                    .n_v = Arch.gdn_num_v_heads,
                    .dk = Arch.gdn_k_head_dim,
                    .dv = Arch.gdn_v_head_dim,
                    .single_slot_id = 0,
                    .is_batched_slots = if (is_batched) 1 else 0,
                    .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.gdn_k_head_dim))),
                };
                var norm_gate_done = false;
                if (!is_batched and rows >= 16) {
                    const num_chunks: u32 = (rows + 31) / 32;
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_q_buf, 0, 5);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_k_buf, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_w_buf, 0, 7);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_u_buf, 0, 8);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_p_buf, 0, 9);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_g_buf, 0, 10);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 11);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_prep, Arch.gdn_num_v_heads, num_chunks, 1, 128, 1, 1);

                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_q_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_k_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_w_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_u_buf, 0, 3);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_p_buf, 0, 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_wy_g_buf, 0, 5);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 6);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 7);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_state_out, Arch.gdn_num_v_heads, Arch.gdn_v_head_dim / 16, 1, 128, 1, 1);
                } else if (is_batched and rows >= 2) {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_z_buf, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.norm_w.off), 7);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ynorm_buf, 0, 8);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 9);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 10);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_fused_ng, Arch.gdn_num_v_heads, rows, 1, 128, 1, 1);
                    norm_gate_done = true;
                } else if (rows == 1) {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 7);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_split4, Arch.gdn_num_v_heads, 4, 1, 128, 1, 1);
                } else {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state, ssm_layer_off, 5);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 7);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step, Arch.gdn_num_v_heads, if (is_batched) rows else 1, 1, 128, 1, 1);
                }

                if (!norm_gate_done) {
                    const p_ng = metal.Q4GdnNormGateParams{ .rows = rows, .n_v = Arch.gdn_num_v_heads, .dv = Arch.gdn_v_head_dim, .eps = Arch.rms_norm_eps };
                    metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_z_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.norm_w.off), 2);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ynorm_buf, 0, 3);
                    metal.q4_metal_set_bytes(self.ctx, &p_ng, @sizeOf(metal.Q4GdnNormGateParams), 4);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_norm_gate, Arch.gdn_num_v_heads, rows, 1, 32, 1, 1);
                }
                out.gdn_recur_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                self.encodeQmm(self.gdn_ynorm_buf, 0, gdn.out_proj, self.sub_out_buf, 0, rows);
                out.gdn_qmm_ms += metal.q4_metal_commit_wait(self.ctx);
            } else {
                const qsa = lw.qsa;
                const kv_layer_off = @as(usize, desc.qsa_idx) * @as(usize, self.cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
                const idx_raw_off = @as(usize, desc.qsa_idx) * ms_slots * @as(usize, self.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
                const idx_blk_off = @as(usize, desc.qsa_idx) * ms_slots * (@as(usize, self.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

                metal.q4_metal_begin(self.ctx, 0);
                if (rows > 8) self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.q_proj, self.qsa_qproj_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.k_proj, self.qsa_kproj_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.v_proj, self.qsa_vproj_buf, 0, rows, rows > 8);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.index_qk_proj, self.qsa_idx_qk_buf, 0, rows, rows > 8);
                out.qsa_qmm_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                const p_prep = metal.Q4QsaPrepParams{
                    .n_tokens = rows,
                    .n_heads = Arch.qsa_num_heads,
                    .n_kv_heads = Arch.qsa_num_kv_heads,
                    .head_dim = Arch.qsa_head_dim,
                    .rotary_dim = Arch.qsa_rotary_dim,
                    .kv_block_tokens = sched_mod.kv_block_tokens,
                    .max_blocks_per_seq = self.max_blocks_per_seq,
                    .rope_theta = Arch.rope_theta,
                    .eps = Arch.rms_norm_eps,
                };
                metal.q4_metal_set_buf(self.ctx, self.qsa_qproj_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.qsa_kproj_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.qsa_vproj_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.q_norm.off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.k_norm.off), 4);
                metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 5);
                metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 6);
                metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 7);
                metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 8);
                metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 9);
                metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 10);
                metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 11);
                metal.q4_metal_set_bytes(self.ctx, &p_prep, @sizeOf(metal.Q4QsaPrepParams), 12);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_prep, Arch.qsa_num_heads + Arch.qsa_num_kv_heads, rows, 1, 32, 1, 1);

                const p_idx = metal.Q4QsaIdxParams{
                    .n_tokens = rows,
                    .n_heads = Arch.indexer_n_heads,
                    .head_dim = Arch.indexer_head_dim,
                    .rotary_dim = Arch.qsa_rotary_dim,
                    .compress_ratio = Arch.indexer_compress_ratio,
                    .block_topk = Arch.indexer_block_topk,
                    .max_seq_len = self.cfg.max_seq_len,
                    .rope_theta = Arch.rope_theta,
                    .eps = Arch.rms_norm_eps,
                };
                metal.q4_metal_set_buf(self.ctx, self.qsa_idx_qk_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.idx_q_ln.off), 1);
                metal.q4_metal_set_buf(self.ctx, self.qsa_qidx_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, self.qsa_idx_raw_k, idx_raw_off, 3);
                metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
                metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 6);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx1, rows, 1, 1, 128, 1, 1);

                metal.q4_metal_set_buf(self.ctx, self.qsa_idx_raw_k, idx_raw_off, 0);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.idx_k_ln.off), 1);
                metal.q4_metal_set_buf(self.ctx, self.qsa_idx_blk_k, idx_blk_off, 2);
                metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 4);
                metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 5);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx2, rows, 1, 1, 32, 1, 1);

                const is_dense_only = (max_pos + 1 <= Arch.indexer_budget);
                if (!is_dense_only) {
                    metal.q4_metal_set_buf(self.ctx, self.qsa_qidx_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_idx_blk_k, idx_blk_off, 1);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 3);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                    metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
                    metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 6);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx3, rows, 1, 1, 256, 1, 1);
                }

                const base_flags: u32 = (@as(u32, if (self.cfg.exec_mode == .bit_locked) 1 else 0)) | (@as(u32, if (is_dense_only) 2 else 0));
                var p_attn = metal.Q4QsaAttnParams{
                    .n_tokens = rows,
                    .n_heads = Arch.qsa_num_heads,
                    .n_kv_heads = Arch.qsa_num_kv_heads,
                    .head_dim = Arch.qsa_head_dim,
                    .kv_block_tokens = sched_mod.kv_block_tokens,
                    .max_blocks_per_seq = self.max_blocks_per_seq,
                    .compress_ratio = Arch.indexer_compress_ratio,
                    .max_sel_blocks = Arch.indexer_block_topk + 1,
                    .token_budget = Arch.indexer_budget,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.qsa_head_dim))),
                    .flags = base_flags,
                };
                if (!is_batched and rows >= 16 and is_dense_only) {
                    metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 2);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 3);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                    metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
                    metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 7);
                    metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 8);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_nax_prefill, Arch.qsa_num_heads, (rows + 15) / 16, 1, 128, 1, 1);
                } else if (rows <= 16) {
                    const num_splits: u32 = if (rows == 1) 32 else if (rows <= 4) 16 else if (rows <= 8) 8 else 4;
                    p_attn.flags = base_flags | (num_splits << 8);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 1);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 2);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 3);
                    metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 4);
                    metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 5);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 7);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_split_o_buf, 0, 8);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_split_ml_buf, 0, 9);
                    metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 10);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_gqa8_splitk, Arch.qsa_num_kv_heads, num_splits, rows, 128, 1, 1);

                    metal.q4_metal_set_buf(self.ctx, self.qsa_split_o_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_split_ml_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 3);
                    metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 4);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_combine, Arch.qsa_num_heads, 4, rows, 32, 1, 1);
                } else {
                    metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_k_pool, kv_layer_off, 2);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_v_pool, kv_layer_off, 3);
                    metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                    metal.q4_metal_set_buf(self.ctx, self.token_pos_buf, 0, 5);
                    metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 7);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 8);
                    metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 9);
                    metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 10);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn, Arch.qsa_num_heads, rows, 1, 128, 1, 1);
                }
                out.qsa_attn_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                self.encodeQmm(self.qsa_attn_buf, 0, qsa.o_proj, self.sub_out_buf, 0, rows);
                out.qsa_qmm_ms += metal.q4_metal_commit_wait(self.ctx);
            }

            // Fused Attn HC inject + MLP HC read
            metal.q4_metal_begin(self.ctx, 0);
            self.encodeHyperConnInjectRms(lw.mlp_hc, rows);
            self.encodeHyperConnReadBody(lw.mlp_hc, rows, true);
            out.hc_ms += metal.q4_metal_commit_wait(self.ctx);

            // MoE stages
            const moe = lw.moe;
            metal.q4_metal_begin(self.ctx, 0);
            self.encodeMoeRoute(moe, rows);
            out.moe_route_ms += metal.q4_metal_commit_wait(self.ctx);

            const p_moe = metal.Q4MoeParams{
                .rows = rows,
                .hidden_size = Arch.hidden_size,
                .inter_size = Arch.moe_intermediate_size,
                .n_experts = Arch.num_experts,
                .top_k = Arch.top_k,
                .mode = moe.w13.mode,
                .group_size = moe.w13.group_size,
                .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
            };
            if (rows == 1) {
                metal.q4_metal_begin(self.ctx, 0);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 4);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 5);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 6);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_m1, Arch.moe_intermediate_size / 4, Arch.top_k, 1, 128, 1, 1);
                out.moe_w13_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 4);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 5);
                metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 6);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 7);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_m1_fused, Arch.hidden_size / 4, 1, 1, 128, 1, 1);
                out.moe_w2_ms += metal.q4_metal_commit_wait(self.ctx);
            } else if (rows <= 16) {
                metal.q4_metal_begin(self.ctx, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_decode_map, 1, 1, 1, 128, 1, 1);

                const max_entries: u32 = rows * @as(u32, Arch.top_k);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 4);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 5);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 6);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_decode_shared, Arch.moe_intermediate_size / 4, max_entries, 1, 128, 1, 1);
                out.moe_w13_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_decode_map_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 4);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 5);
                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 6);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 7);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_slot_shared, Arch.hidden_size / 16, max_entries, 1, 128, 1, 1);

                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_sum_k, rows, 8, 1, 256, 1, 1);
                out.moe_w2_ms += metal.q4_metal_commit_wait(self.ctx);
            } else {
                const dyn_tiles: u32 = @min(self.max_moe_tiles, @as(u32, Arch.num_experts) + (rows * @as(u32, Arch.top_k) + 63) / 64);
                const p_sort = metal.Q4MoeSortParams{
                    .rows = rows,
                    .top_k = Arch.top_k,
                    .n_experts = Arch.num_experts,
                    .max_tiles = dyn_tiles,
                };
                metal.q4_metal_begin(self.ctx, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_idx_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 3);
                metal.q4_metal_set_bytes(self.ctx, &p_sort, @sizeOf(metal.Q4MoeSortParams), 4);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_build_tiles, 1, 1, 1, 256, 1, 1);

                self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, self.moe_xsum_sorted_buf, 0, 4);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 5);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_gather_x, rows * @as(u32, Arch.top_k), 1, 1, 256, 1, 1);

                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.w_off), 4);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.sc_off), 5);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w13.bi_off), 6);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 7);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 8);
                metal.q4_metal_set_buf(self.ctx, self.moe_xsum_sorted_buf, 0, 9);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w13_nax, Arch.moe_intermediate_size / 32, dyn_tiles, 1, 128, 1, 1);
                out.moe_w13_ms += metal.q4_metal_commit_wait(self.ctx);

                metal.q4_metal_begin(self.ctx, 0);
                self.encodeXsum(self.moe_act_buf, 0, rows * @as(u32, Arch.top_k), Arch.moe_intermediate_size);
                metal.q4_metal_set_buf(self.ctx, self.moe_act_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_sorted_rk_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_topk_w_buf, 0, 2);
                metal.q4_metal_set_buf(self.ctx, self.moe_tiles_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, self.moe_tile_cnt_buf, 0, 4);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.w_off), 5);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.sc_off), 6);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.w2.bi_off), 7);
                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 8);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 9);
                metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 10);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_w2_nax, Arch.hidden_size / 64, dyn_tiles, 1, 128, 1, 1);

                metal.q4_metal_set_buf(self.ctx, self.moe_partial_out_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
                metal.q4_metal_set_bytes(self.ctx, &p_moe, @sizeOf(metal.Q4MoeParams), 2);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.moe_sum_k, rows, 8, 1, 256, 1, 1);
                out.moe_w2_ms += metal.q4_metal_commit_wait(self.ctx);
            }

            metal.q4_metal_begin(self.ctx, 0);
            if (rows <= 16) {
                const p_gu = metal.Q4QmmParams{
                    .M = rows,
                    .N = moe.shared_gate.out_dim,
                    .K = moe.shared_gate.in_dim,
                    .mode = moe.shared_gate.mode,
                    .group_size = moe.shared_gate.group_size,
                    .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
                    ._pad0 = moe.shared_expert_gate.mode,
                };
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.w_off), 1);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.sc_off), 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_gate.bi_off), 3);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.w_off), 4);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.sc_off), 5);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_up.bi_off), 6);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.w_off), 7);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 8);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 9);
                metal.q4_metal_set_bytes(self.ctx, &p_gu, @sizeOf(metal.Q4QmmParams), 10);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.sc_off), 11);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_expert_gate.bi_off), 12);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_gu_swiglu, Arch.shared_expert_intermediate_size / 4, 1, 1, 128, 1, 1);

                const p_dn = metal.Q4QmmParams{
                    .M = rows,
                    .N = moe.shared_down.out_dim,
                    .K = moe.shared_down.in_dim,
                    .mode = moe.shared_down.mode,
                    .group_size = moe.shared_down.group_size,
                    .flags = if (self.cfg.exec_mode == .bit_locked) 1 else 0,
                };
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.w_off), 1);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.sc_off), 2);
                metal.q4_metal_set_buf(self.ctx, wb, @intCast(moe.shared_down.bi_off), 3);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 4);
                metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 5);
                metal.q4_metal_set_bytes(self.ctx, &p_dn, @sizeOf(metal.Q4QmmParams), 6);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_down_gate_add, Arch.hidden_size / 4, 1, 1, 128, 1, 1);
            } else {
                self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_gate, self.moe_sh_g_buf, 0, rows, true);
                self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_up, self.moe_sh_u_buf, 0, rows, true);
                self.encodeQmmEx(self.sub_in_buf, 0, moe.shared_expert_gate, self.moe_sh_gate_buf, 0, rows, true);
                const sw_cnt: u32 = rows * @as(u32, Arch.shared_expert_intermediate_size);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_g_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_u_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 2);
                metal.q4_metal_set_bytes(self.ctx, &sw_cnt, @sizeOf(u32), 3);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.swiglu, (sw_cnt + 255) / 256, 1, 1, 256, 1, 1);
                self.encodeQmm(self.moe_sh_act_buf, 0, moe.shared_down, self.moe_sh_out_buf, 0, rows);
                const p_sh = metal.Q4SharedGateAddParams{ .rows = rows, .hidden_size = Arch.hidden_size };
                metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_out_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 2);
                metal.q4_metal_set_bytes(self.ctx, &p_sh, @sizeOf(metal.Q4SharedGateAddParams), 3);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_gate_add, rows, 1, 1, 256, 1, 1);
            }
            out.moe_shared_ms += metal.q4_metal_commit_wait(self.ctx);

            metal.q4_metal_begin(self.ctx, 0);
            if (l + 1 < Arch.num_layers and !self.schedule[l + 1].has_ple) {
                self.encodeHyperConnInjectRms(m.layers[l + 1].attn_hc, rows);
                prof_normed_ready = true;
            } else if (l + 1 == Arch.num_layers) {
                self.encodeHyperConnInjectRms(m.final_hc, rows);
                prof_normed_ready = true;
            } else {
                self.encodeHyperConnInject(rows);
                prof_normed_ready = false;
            }
            out.hc_ms += metal.q4_metal_commit_wait(self.ctx);
        }

        // Final HC + LM Head + Argmax
        metal.q4_metal_begin(self.ctx, 0);
        if (prof_normed_ready) {
            self.encodeHyperConnReadBody(m.final_hc, rows, false);
        } else {
            self.encodeHyperConnRead(m.final_hc, rows, false);
        }
        out.hc_ms += metal.q4_metal_commit_wait(self.ctx);

        const x_row_start: usize = if (logits_rows == 1 and rows > 1) @as(usize, rows - 1) else 0;
        const x_off = x_row_start * Arch.hidden_size * 2;
        metal.q4_metal_begin(self.ctx, 0);
        self.encodeQmm(self.sub_in_buf, x_off, m.lm_head, self.logits_buf, 0, logits_rows);
        out.lm_head_ms += metal.q4_metal_commit_wait(self.ctx);

        metal.q4_metal_begin(self.ctx, 0);
        self.encodeArgmax(logits_rows);
        out.argmax_ms += metal.q4_metal_commit_wait(self.ctx);

        return out;
    }
};
