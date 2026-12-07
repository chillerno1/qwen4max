const std = @import("std");
const metal = @import("metal.zig");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const ple_mod = @import("ple.zig");
const sched_mod = @import("scheduler.zig");
const spec_mod = @import("spec.zig");
const dflash2_mod = @import("dflash2.zig");
const mtp_mod = @import("mtp.zig");
const sampler_mod = @import("sampler.zig");

const Arch = specs.Arch;
pub const max_spec_verify: u32 = spec_mod.max_spec_drafts + 1; // 8

pub const SpecSampleCtx = struct {
    sampler: *sampler_mod.Sampler,
    params: sampler_mod.SamplingParams,
    recent_tokens: []const u32,
};

pub const EngineConfig = struct {
    max_slots: u16 = 16,
    max_seq_len: u32 = 8192,
    total_kv_blocks: u32 = 1024, // 1024 * 16 = 16,384 paged tokens default
    prefill_chunk: u32 = 512,
    kv_mode: specs.KvCacheMode = .bf16,
    exec_mode: specs.ExecutionMode = .flash,
    force_rebuild_cache: bool = false,
};

pub const ForwardOpts = struct {
    state_src_bank: u1 = 0,
    state_dst_bank: u1 = 0,
    capture_dflash_taps: bool = false,
    capture_mtp_hidden: bool = false,
};

const PendingRollback = struct {
    active: bool = false,
    slot_id: u16 = 0,
    src_bank: u1 = 0,
    dst_bank: u1 = 0,
    commit_len: u32 = 0,
};

const PendingDflashCtx = struct {
    slot_id: u16 = 0,
    start_pos: u32 = 0,
    len: u32 = 0,
};

pub const SpecStepResult = struct {
    emitted_count: u32,
    accepted: u32,
    draft_gpu_ms: f64,
    verify_gpu_ms: f64,
    total_gpu_ms: f64,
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
    copy_dflash_tap: c_int,
    ple_conv_verify: c_int,
    ple_conv_rollback: c_int,
    gdn_conv_verify: c_int,
    gdn_conv_rollback_all: c_int,
    gdn_step_verify: c_int,
    gdn_replay_commit: c_int,
    mtp_add_emb: c_int,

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
            .copy_dflash_tap = try req(ctx, "q4_copy_dflash_tap"),
            .ple_conv_verify = try req(ctx, "q4_ple_dilated_conv_verify"),
            .ple_conv_rollback = try req(ctx, "q4_ple_conv_rollback"),
            .gdn_conv_verify = try req(ctx, "q4_gdn_conv_silu_verify"),
            .gdn_conv_rollback_all = try req(ctx, "q4_gdn_conv_rollback_all"),
            .gdn_step_verify = try req(ctx, "q4_gdn_step_verify"),
            .gdn_replay_commit = try req(ctx, "q4_gdn_replay_commit"),
            .mtp_add_emb = try req(ctx, "q4_mtp_add_emb"),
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

    // Persistent per-slot state buffers (unified memory; bank 1 allocated lazily for speculative decode!)
    gdn_ssm_state: [2]?*metal.Q4MetalBuf, // [30, max_slots, 32, 128, 128] FP32
    gdn_conv_state: [2]?*metal.Q4MetalBuf, // [30, max_slots, 3, 8192] BF16
    ple_conv_state: [2]?*metal.Q4MetalBuf, // [max_slots, 9, 8192] BF16
    slot_state_bank: []u1, // active bank per slot (0 or 1)
    pending_rollback: PendingRollback = .{},
    pending_dflash_ctx: PendingDflashCtx = .{},
    dflash_tap_shift: i8 = 0, // 0 => [20,24,28,32,36] (next_attn_in); -1 => [19,23,27,31,35]
    qsa_k_pool: *metal.Q4MetalBuf, // [10, total_kv_blocks, 2, 16, 256] BF16
    qsa_v_pool: *metal.Q4MetalBuf, // [10, total_kv_blocks, 2, 16, 256] BF16
    qsa_idx_raw_k: *metal.Q4MetalBuf, // [10, max_slots, max_seq_len, 128] BF16
    qsa_idx_blk_k: *metal.Q4MetalBuf, // [10, max_slots, max_seq_len/4, 128] BF16
    block_tables: *metal.Q4MetalBuf, // [max_slots, max_blocks_per_seq] U32

    // Lazy speculative verify trace & tap buffers (allocated on `ensureSpecState()`)
    verify_ple_norm_trace: ?*metal.Q4MetalBuf = null, // [8, 8192] BF16
    verify_gdn_qkv_trace: ?*metal.Q4MetalBuf = null, // [30, 8, 8192] BF16
    verify_gdn_conv_trace: ?*metal.Q4MetalBuf = null, // [30, 8, 8192] BF16
    verify_gdn_a_trace: ?*metal.Q4MetalBuf = null, // [30, 8, 32] BF16
    verify_gdn_b_trace: ?*metal.Q4MetalBuf = null, // [30, 8, 32] BF16
    gdn_layer_param_offs_buf: ?*metal.Q4MetalBuf = null, // [30 * 2] U64 (a_log.off, dt_bias.off)
    dflash_taps_buf: ?*metal.Q4MetalBuf = null, // [max_rows, 5, 2048] BF16
    dflash_ctx_pos_buf: ?*metal.Q4MetalBuf = null, // [8] U32
    mtp_hc_hidden_buf: ?*metal.Q4MetalBuf = null, // [max_rows, 8192] BF16
    dflash2: ?dflash2_mod.DFlash2Engine = null,
    mtp: ?mtp_mod.MtpState = null,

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
        const kv_slot_bytes = cfg.kv_mode.slotHeadBytes();
        const qsa_kv_bytes = Arch.num_qsa_layers * @as(usize, cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_slot_bytes;
        const qsa_idx_raw_bytes = Arch.num_qsa_layers * ms * @as(usize, cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const qsa_idx_blk_bytes = Arch.num_qsa_layers * ms * (@as(usize, cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

        const slot_state_bank = try allocator.alloc(u1, ms);
        errdefer allocator.free(slot_state_bank);
        @memset(slot_state_bank, 0);

        const logit_rows: usize = @max(ms, max_spec_verify);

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

            .gdn_ssm_state = .{ try allocZero(ctx, gdn_ssm_bytes), null },
            .gdn_conv_state = .{ try allocZero(ctx, gdn_conv_bytes), null },
            .ple_conv_state = .{ try allocZero(ctx, ple_conv_bytes), null },
            .slot_state_bank = slot_state_bank,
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

            .logits_buf = try allocShared(ctx, logit_rows * Arch.vocab_size * 2),
            .argmax_val_buf = try allocShared(ctx, logit_rows * 256 * 4),
            .argmax_idx_buf = try allocShared(ctx, logit_rows * 256 * 4),
            .argmax_buf = try allocShared(ctx, logit_rows * 4),
        };
        return self;
    }

    /// Lazily allocate ping-pong bank 1 + speculative verify traces + DFlash2 tap staging buffers.
    pub fn ensureSpecState(self: *Engine) !void {
        if (self.gdn_ssm_state[1] != null) return;
        const ms: usize = self.cfg.max_slots;
        const mv: usize = max_spec_verify;
        const gdn_ssm_bytes = Arch.num_gdn_layers * ms * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_bytes = Arch.num_gdn_layers * ms * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_conv_bytes = ms * Arch.ple_conv_state_len * Arch.hc_dim * 2;

        self.gdn_ssm_state[1] = try allocZero(self.ctx, gdn_ssm_bytes);
        self.gdn_conv_state[1] = try allocZero(self.ctx, gdn_conv_bytes);
        self.ple_conv_state[1] = try allocZero(self.ctx, ple_conv_bytes);
        self.verify_ple_norm_trace = try allocShared(self.ctx, mv * Arch.hc_dim * 2);
        self.verify_gdn_qkv_trace = try allocShared(self.ctx, Arch.num_gdn_layers * mv * Arch.gdn_conv_dim * 2);
        self.verify_gdn_conv_trace = try allocShared(self.ctx, Arch.num_gdn_layers * mv * Arch.gdn_conv_dim * 2);
        self.verify_gdn_a_trace = try allocShared(self.ctx, Arch.num_gdn_layers * mv * Arch.gdn_num_v_heads * 2);
        self.verify_gdn_b_trace = try allocShared(self.ctx, Arch.num_gdn_layers * mv * Arch.gdn_num_v_heads * 2);
        self.dflash_taps_buf = try allocShared(self.ctx, @as(usize, self.max_rows) * dflash2_mod.DFlash2Arch.num_taps * Arch.hidden_size * 2);
        self.dflash_ctx_pos_buf = try allocShared(self.ctx, mv * 4);
        self.mtp_hc_hidden_buf = try allocShared(self.ctx, @as(usize, self.max_rows) * Arch.hc_dim * 2);

        const offs_buf = try allocShared(self.ctx, Arch.num_gdn_layers * 2 * @sizeOf(u64));
        const offs_p: [*]u64 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(offs_buf).?));
        for (self.schedule, 0..) |desc, l| {
            if (desc.kind == .gdn) {
                const gdn = self.weights.manifest.layers[l].gdn;
                const gi: usize = desc.gdn_idx;
                offs_p[gi * 2 + 0] = gdn.a_log.off;
                offs_p[gi * 2 + 1] = gdn.dt_bias.off;
            }
        }
        self.gdn_layer_param_offs_buf = offs_buf;
    }

    pub fn attachDFlash2(self: *Engine, draft_dir: []const u8) !void {
        try self.ensureSpecState();
        if (self.dflash2) |*df| df.deinit();
        self.dflash2 = try dflash2_mod.DFlash2Engine.init(
            self.allocator,
            self.ctx,
            draft_dir,
            self.cfg.max_slots,
            self.max_rows,
        );
    }

    pub fn attachMtp(self: *Engine, model_dir: []const u8) !void {
        try self.ensureSpecState();
        if (self.mtp) |*m| m.deinit();
        self.mtp = try mtp_mod.MtpState.init(
            self.allocator,
            self.ctx,
            model_dir,
            self.cfg.max_slots,
            self.cfg.max_seq_len,
            self.cfg.total_kv_blocks,
            self.max_rows,
        );
    }

    pub fn deinit(self: *Engine) void {
        if (self.dflash2) |*df| df.deinit();
        if (self.mtp) |*m| m.deinit();
        const opt_bufs = [_]?*metal.Q4MetalBuf{
            self.gdn_ssm_state[1],          self.gdn_conv_state[1],   self.ple_conv_state[1],
            self.verify_ple_norm_trace,     self.verify_gdn_qkv_trace, self.verify_gdn_conv_trace,
            self.verify_gdn_a_trace,        self.verify_gdn_b_trace,  self.gdn_layer_param_offs_buf,
            self.dflash_taps_buf,           self.dflash_ctx_pos_buf,  self.mtp_hc_hidden_buf,
        };
        for (opt_bufs) |ob| if (ob) |b| metal.q4_metal_buf_free(b);

        const bufs = [_]*metal.Q4MetalBuf{
            self.gdn_ssm_state[0].?,    self.gdn_conv_state[0].?, self.ple_conv_state[0].?,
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
        self.allocator.free(self.slot_state_bank);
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

    /// Clear a slot's persistent GDN FP32 states, GDN/PLE conv states (both banks), and release KV blocks.
    pub fn resetSlot(self: *Engine, slot_id: u16) void {
        const s: usize = slot_id;
        const ms: usize = self.cfg.max_slots;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

        for (0..2) |bank| {
            if (self.gdn_ssm_state[bank]) |ssm_b| {
                const ssm_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(ssm_b).?);
                for (0..Arch.num_gdn_layers) |gi| {
                    const off_ssm = (gi * ms + s) * gdn_slot_bytes;
                    @memset(ssm_base[off_ssm .. off_ssm + gdn_slot_bytes], 0);
                }
            }
            if (self.gdn_conv_state[bank]) |conv_b| {
                const conv_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(conv_b).?);
                for (0..Arch.num_gdn_layers) |gi| {
                    const off_conv = (gi * ms + s) * gdn_conv_slot_bytes;
                    @memset(conv_base[off_conv .. off_conv + gdn_conv_slot_bytes], 0);
                }
            }
            if (self.ple_conv_state[bank]) |ple_b| {
                const ple_base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(ple_b).?);
                @memset(ple_base[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes], 0);
            }
        }
        self.slot_state_bank[s] = 0;
        if (self.pending_rollback.active and self.pending_rollback.slot_id == slot_id) {
            self.pending_rollback.active = false;
        }
        if (self.pending_dflash_ctx.len > 0 and self.pending_dflash_ctx.slot_id == slot_id) {
            self.pending_dflash_ctx.len = 0;
        }
        if (self.mtp) |*m| {
            if (m.pending_extend_len == 0 or m.pending_extend_slot == slot_id) {
                m.resetPending();
            }
        }
        self.scheduler.releaseSlot(slot_id);
    }

    pub fn syncSlotBlockTable(self: *Engine, slot_id: u16) void {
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

    inline fn encodeQmmWithBuf(
        self: *const Engine,
        wb: *metal.Q4MetalBuf,
        x_buf: *metal.Q4MetalBuf,
        x_off: usize,
        lin: weights_mod.QuantLinearRef,
        y_buf: *metal.Q4MetalBuf,
        y_off: usize,
        M: u32,
        xsum_ready: bool,
    ) void {
        // Fast high-occupancy BF16 path for tiny `N <= 32` (`in_proj_a`, `in_proj_b`, `shared_expert_gate`) across ALL M > 1!
        if (lin.mode == 0 and lin.out_dim <= 32 and M > 1 and !(self.cfg.exec_mode == .bit_locked and M <= 8)) {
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

        const use_decode = (M <= 4) or (self.cfg.exec_mode == .bit_locked and M <= 8) or (M <= 16 and (lin.out_dim < 1024 or lin.in_dim < 256));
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
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax_m16, (lin.out_dim + 15) / 16, 1, 1, 128, 1, 1);
        } else {
            const bm: u32 = if (M > 32) 64 else 32;
            metal.q4_metal_set_buf(self.ctx, self.xsum_buf, 0, 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qmm_nax, (lin.out_dim + 63) / 64, (M + bm - 1) / bm, 1, 128, 1, 1);
        }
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
        self.encodeQmmWithBuf(self.weights.gpu_buf, x_buf, x_off, lin, y_buf, y_off, M, xsum_ready);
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
        self.encodeQmmWithBuf(self.weights.gpu_buf, x_buf, x_off, lin, y_buf, y_off, M, false);
    }

    fn encodeHyperConnReadBodyWithBuf(self: *const Engine, wb: *metal.Q4MetalBuf, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        if (M <= 16) {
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
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_down_decode, hc.down.out_dim, (M + 7) / 8, 1, 128, 1, 1);

            if (M <= 8) {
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
                self.encodeQmmWithBuf(wb, self.hc_wlow_buf, 0, hc.up, self.hc_up_buf, 0, M, false);
                const p_comb = metal.Q4HcCombineParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
                metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 0);
                metal.q4_metal_set_buf(self.ctx, self.hc_up_buf, 0, 1);
                metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 2);
                metal.q4_metal_set_bytes(self.ctx, &p_comb, @sizeOf(metal.Q4HcCombineParams), 3);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_combine, M, 1, 1, 256, 1, 1);
            }
            return;
        }

        self.encodeQmmWithBuf(wb, self.normed_buf, 0, hc.down, self.hc_down_buf, 0, M, false);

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

        self.encodeQmmWithBuf(wb, self.hc_wlow_buf, 0, hc.up, self.hc_up_buf, 0, M, false);

        const p_comb = metal.Q4HcCombineParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.hc_up_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_comb, @sizeOf(metal.Q4HcCombineParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_combine, M, 1, 1, 256, 1, 1);
    }

    inline fn encodeHyperConnReadBody(self: *const Engine, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        self.encodeHyperConnReadBodyWithBuf(self.weights.gpu_buf, hc, M, use_combine);
    }

    fn encodeHyperConnReadWithBuf(self: *const Engine, wb: *metal.Q4MetalBuf, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        const p_rms = metal.Q4RmsNormParams{ .rows = M, .dim = Arch.hc_dim, .group_size = Arch.hidden_size, .eps = Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(hc.hc_norm.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, Arch.hc_count, M, 1, 256, 1, 1);
        self.encodeHyperConnReadBodyWithBuf(wb, hc, M, use_combine);
    }

    inline fn encodeHyperConnRead(self: *const Engine, hc: weights_mod.HyperConnRef, M: u32, use_combine: bool) void {
        self.encodeHyperConnReadWithBuf(self.weights.gpu_buf, hc, M, use_combine);
    }

    fn encodeHyperConnInject(self: *const Engine, M: u32) void {
        const p_inj = metal.Q4HcInjectParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_inj, @sizeOf(metal.Q4HcInjectParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_inject, M, 1, 1, 256, 1, 1);
    }

    fn encodeHyperConnInjectRmsWithBuf(self: *const Engine, wb: *metal.Q4MetalBuf, next_hc: weights_mod.HyperConnRef, M: u32) void {
        const p_rms = metal.Q4RmsNormParams{ .rows = M, .dim = Arch.hc_dim, .group_size = Arch.hidden_size, .eps = Arch.rms_norm_eps };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.hc_inject_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(next_hc.hc_norm.off), 3);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_rms, @sizeOf(metal.Q4RmsNormParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.hc_inject_rms, Arch.hc_count, M, 1, 256, 1, 1);
    }

    inline fn encodeHyperConnInjectRms(self: *const Engine, next_hc: weights_mod.HyperConnRef, M: u32) void {
        self.encodeHyperConnInjectRmsWithBuf(self.weights.gpu_buf, next_hc, M);
    }

    fn encodePleLayer(self: *const Engine, M: u32, single_slot: u32, is_batched: bool, opts: ForwardOpts) void {
        const wb = self.weights.gpu_buf;
        const pg = self.weights.manifest.ple_gpu;
        const verify_mode = (opts.state_src_bank != opts.state_dst_bank);

        // 1. Project CPU-gathered Host-PLE embeddings -> key [M, 8192], value [M, 2048]
        const hoist_xs = (M > 4 and !(self.cfg.exec_mode == .bit_locked and M <= 8));
        if (hoist_xs) self.encodeXsum(self.ple_emb_buf, 0, M, Arch.ple_embed_dim);
        self.encodeQmmEx(self.ple_emb_buf, 0, pg.key_proj, self.ple_key_buf, 0, M, hoist_xs);
        self.encodeQmmEx(self.ple_emb_buf, 0, pg.value_proj, self.ple_val_buf, 0, M, hoist_xs);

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

        // 4. norm_conv(gated) -> `normed_buf` (or directly into `verify_ple_norm_trace` in verify mode!)
        const norm_dst = if (verify_mode) self.verify_ple_norm_trace.? else self.normed_buf;
        metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.norm_conv.off), 1);
        metal.q4_metal_set_buf(self.ctx, norm_dst, 0, 2);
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
        if (verify_mode) {
            metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, norm_dst, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.conv1d_w.off), 3);
            metal.q4_metal_set_buf(self.ctx, self.ple_conv_state[opts.state_src_bank].?, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.ple_conv_state[opts.state_dst_bank].?, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4PleConvParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ple_conv_verify, Arch.hc_dim / 256, 1, 1, 256, 1, 1);
        } else {
            metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.ple_gated_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, norm_dst, 0, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(pg.conv1d_w.off), 3);
            metal.q4_metal_set_buf(self.ctx, self.ple_conv_state[opts.state_src_bank].?, 0, 4);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 5);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4PleConvParams), 6);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ple_conv_add, Arch.hc_dim / 256, if (is_batched) M else 1, 1, 256, 1, 1);
        }
    }

    fn encodeGdnLayer(self: *const Engine, gdn: weights_mod.GdnLayerRef, gdn_idx: u8, M: u32, single_slot: u32, is_batched: bool, opts: ForwardOpts) void {
        const wb = self.weights.gpu_buf;
        const ms: usize = self.cfg.max_slots;
        const verify_mode = (opts.state_src_bank != opts.state_dst_bank);
        const ssm_src_buf = self.gdn_ssm_state[opts.state_src_bank].?;
        const ssm_dst_buf = self.gdn_ssm_state[opts.state_dst_bank].?;
        const conv_src_buf = self.gdn_conv_state[opts.state_src_bank].?;
        const conv_dst_buf = self.gdn_conv_state[opts.state_dst_bank].?;

        const ssm_layer_off = @as(usize, gdn_idx) * ms * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const conv_layer_off = @as(usize, gdn_idx) * ms * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;

        const mv: usize = max_spec_verify;
        const qkv_buf = if (verify_mode) self.verify_gdn_qkv_trace.? else self.gdn_qkv_buf;
        const qkv_off: usize = if (verify_mode) @as(usize, gdn_idx) * mv * Arch.gdn_conv_dim * 2 else 0;
        const conv_out_buf = if (verify_mode) self.verify_gdn_conv_trace.? else self.gdn_conv_buf;
        const conv_out_off: usize = if (verify_mode) @as(usize, gdn_idx) * mv * Arch.gdn_conv_dim * 2 else 0;
        const a_buf = if (verify_mode) self.verify_gdn_a_trace.? else self.gdn_a_buf;
        const a_off: usize = if (verify_mode) @as(usize, gdn_idx) * mv * Arch.gdn_num_v_heads * 2 else 0;
        const b_buf = if (verify_mode) self.verify_gdn_b_trace.? else self.gdn_b_buf;
        const b_off: usize = if (verify_mode) @as(usize, gdn_idx) * mv * Arch.gdn_num_v_heads * 2 else 0;

        const hoist_xs = (M > 4 and !(self.cfg.exec_mode == .bit_locked and M <= 8));
        if (hoist_xs) self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_qkv, qkv_buf, qkv_off, M, hoist_xs);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_z, self.gdn_z_buf, 0, M, hoist_xs);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_a, a_buf, a_off, M, hoist_xs);
        self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_b, b_buf, b_off, M, hoist_xs);

        const p_conv = metal.Q4GdnConvParams{
            .n_tokens = M,
            .channels = Arch.gdn_conv_dim,
            .kernel_size = Arch.gdn_conv_kernel,
            .state_len = Arch.gdn_conv_state_len,
            .single_slot_id = single_slot,
            .is_batched_slots = if (is_batched) 1 else 0,
        };
        if (verify_mode) {
            metal.q4_metal_set_buf(self.ctx, qkv_buf, qkv_off, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.conv1d_w.off), 1);
            metal.q4_metal_set_buf(self.ctx, conv_src_buf, conv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, conv_dst_buf, conv_layer_off, 3);
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 5);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv_verify, Arch.gdn_conv_dim / 64, 1, 1, 64, 1, 1);
        } else {
            metal.q4_metal_set_buf(self.ctx, qkv_buf, qkv_off, 0);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.conv1d_w.off), 1);
            metal.q4_metal_set_buf(self.ctx, conv_src_buf, conv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 3);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
            metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 5);
            const conv_gy: u32 = if (is_batched) M else (if (M > 16) (M + 15) / 16 else 1);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv, Arch.gdn_conv_dim / 64, conv_gy, 1, 64, 1, 1);
            if (!is_batched and M > 16) {
                metal.q4_metal_set_buf(self.ctx, qkv_buf, qkv_off, 0);
                metal.q4_metal_set_buf(self.ctx, conv_src_buf, conv_layer_off, 1);
                metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 2);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv_state_save, Arch.gdn_conv_dim / 256, 1, 1, 256, 1, 1);
            }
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
        if (verify_mode) {
            // 4-Way DV-Split Ping-Pong Verify GDN Step (`M <= 8`, 128 TGs, leaves `ssm_src` intact!)
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 0);
            metal.q4_metal_set_buf(self.ctx, a_buf, a_off, 1);
            metal.q4_metal_set_buf(self.ctx, b_buf, b_off, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, ssm_src_buf, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, ssm_dst_buf, ssm_layer_off, 6);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_verify, Arch.gdn_num_v_heads, 4, 1, 128, 1, 1);
        } else if (!is_batched and M >= 16) {
            // 2-Pass Full-GPU Metal 4.0 NAX Chunkwise WY GDN Prefill (512 TGs prep + 256 TGs state/out!)
            const num_chunks: u32 = (M + 31) / 32;
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 0);
            metal.q4_metal_set_buf(self.ctx, a_buf, a_off, 1);
            metal.q4_metal_set_buf(self.ctx, b_buf, b_off, 2);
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
            metal.q4_metal_set_buf(self.ctx, ssm_src_buf, ssm_layer_off, 6);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_state_out, Arch.gdn_num_v_heads, Arch.gdn_v_head_dim / 16, 1, 128, 1, 1);
        } else if (is_batched and M >= 2) {
            // Fused Batched GDN Step + RMSNormGated (128..512 TGs -> zero gdn_y_buf round-trip & -30 dispatches!)
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 0);
            metal.q4_metal_set_buf(self.ctx, a_buf, a_off, 1);
            metal.q4_metal_set_buf(self.ctx, b_buf, b_off, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, ssm_src_buf, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_z_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.norm_w.off), 7);
            metal.q4_metal_set_buf(self.ctx, self.gdn_ynorm_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_fused_ng, Arch.gdn_num_v_heads, M, 1, 128, 1, 1);
            norm_gate_done = true;
        } else if (M == 1) {
            // 4-Way DV-Split GDN Step (128 TGs = 2 full waves on 64 cores!)
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 0);
            metal.q4_metal_set_buf(self.ctx, a_buf, a_off, 1);
            metal.q4_metal_set_buf(self.ctx, b_buf, b_off, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, ssm_src_buf, ssm_layer_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_step_split4, Arch.gdn_num_v_heads, 4, 1, 128, 1, 1);
        } else {
            metal.q4_metal_set_buf(self.ctx, conv_out_buf, conv_out_off, 0);
            metal.q4_metal_set_buf(self.ctx, a_buf, a_off, 1);
            metal.q4_metal_set_buf(self.ctx, b_buf, b_off, 2);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
            metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
            metal.q4_metal_set_buf(self.ctx, ssm_src_buf, ssm_layer_off, 5);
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

    fn encodeQsaLayerCustom(
        self: *const Engine,
        wb: *metal.Q4MetalBuf,
        qsa: weights_mod.QsaLayerRef,
        k_pool: *metal.Q4MetalBuf,
        v_pool: *metal.Q4MetalBuf,
        kv_layer_off: usize,
        idx_raw_k: *metal.Q4MetalBuf,
        idx_raw_off: usize,
        idx_blk_k: *metal.Q4MetalBuf,
        idx_blk_off: usize,
        slot_buf: *metal.Q4MetalBuf,
        slot_off: usize,
        pos_buf: *metal.Q4MetalBuf,
        pos_off: usize,
        M: u32,
        is_batched: bool,
        max_pos: u32,
        kv_mode: u32,
    ) void {
        const hoist_xs = (M > 4 and !(self.cfg.exec_mode == .bit_locked and M <= 8));
        if (hoist_xs) self.encodeXsum(self.sub_in_buf, 0, M, Arch.hidden_size);
        self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, qsa.q_proj, self.qsa_qproj_buf, 0, M, hoist_xs);
        self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, qsa.k_proj, self.qsa_kproj_buf, 0, M, hoist_xs);
        self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, qsa.v_proj, self.qsa_vproj_buf, 0, M, hoist_xs);
        self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, qsa.index_qk_proj, self.qsa_idx_qk_buf, 0, M, hoist_xs);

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
            .kv_mode = kv_mode,
        };
        metal.q4_metal_set_buf(self.ctx, self.qsa_qproj_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.qsa_kproj_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.qsa_vproj_buf, 0, 2);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.q_norm.off), 3);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.k_norm.off), 4);
        metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 5);
        metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 6);
        metal.q4_metal_set_buf(self.ctx, k_pool, kv_layer_off, 7);
        metal.q4_metal_set_buf(self.ctx, v_pool, kv_layer_off, 8);
        metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 9);
        metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 10);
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
        metal.q4_metal_set_buf(self.ctx, idx_raw_k, idx_raw_off, 3);
        metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 4);
        metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 5);
        metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 6);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx1, M, 1, 1, 128, 1, 1);

        metal.q4_metal_set_buf(self.ctx, idx_raw_k, idx_raw_off, 0);
        metal.q4_metal_set_buf(self.ctx, wb, @intCast(qsa.idx_k_ln.off), 1);
        metal.q4_metal_set_buf(self.ctx, idx_blk_k, idx_blk_off, 2);
        metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 3);
        metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_idx, @sizeOf(metal.Q4QsaIdxParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_idx2, M, 1, 1, 32, 1, 1);

        const is_dense_only = (max_pos + 1 <= Arch.indexer_budget);
        if (!is_dense_only) {
            metal.q4_metal_set_buf(self.ctx, self.qsa_qidx_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, idx_blk_k, idx_blk_off, 1);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 2);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 3);
            metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 4);
            metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 5);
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
            .kv_mode = kv_mode,
            .flags = base_flags,
        };
        if (kv_mode == 0 and !is_batched and M >= 16 and is_dense_only) {
            metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.qsa_gate_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, k_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, v_pool, kv_layer_off, 3);
            metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 4);
            metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 7);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 8);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn_nax_prefill, Arch.qsa_num_heads, (M + 15) / 16, 1, 128, 1, 1);
        } else if (M <= 16) {
            const num_splits: u32 = if (self.cfg.exec_mode == .bit_locked) 1 else if (M == 1) 32 else if (M <= 4) 16 else if (M <= 8) 8 else 4;
            p_attn.flags = base_flags | (num_splits << 8);
            metal.q4_metal_set_buf(self.ctx, self.qsa_q_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, k_pool, kv_layer_off, 1);
            metal.q4_metal_set_buf(self.ctx, v_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 3);
            metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 4);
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
            metal.q4_metal_set_buf(self.ctx, k_pool, kv_layer_off, 2);
            metal.q4_metal_set_buf(self.ctx, v_pool, kv_layer_off, 3);
            metal.q4_metal_set_buf(self.ctx, slot_buf, slot_off, 4);
            metal.q4_metal_set_buf(self.ctx, pos_buf, pos_off, 5);
            metal.q4_metal_set_buf(self.ctx, self.block_tables, 0, 6);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_blks_buf, 0, 7);
            metal.q4_metal_set_buf(self.ctx, self.qsa_sel_cnt_buf, 0, 8);
            metal.q4_metal_set_buf(self.ctx, self.qsa_attn_buf, 0, 9);
            metal.q4_metal_set_bytes(self.ctx, &p_attn, @sizeOf(metal.Q4QsaAttnParams), 10);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.qsa_attn, Arch.qsa_num_heads, M, 1, 128, 1, 1);
        }

        self.encodeQmmWithBuf(wb, self.qsa_attn_buf, 0, qsa.o_proj, self.sub_out_buf, 0, M, false);
    }

    inline fn encodeQsaLayer(self: *const Engine, qsa: weights_mod.QsaLayerRef, qsa_idx: u8, M: u32, is_batched: bool, max_pos: u32) void {
        const ms: usize = self.cfg.max_slots;
        const kv_slot_bytes = self.cfg.kv_mode.slotHeadBytes();
        const kv_layer_off = @as(usize, qsa_idx) * @as(usize, self.cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_slot_bytes;
        const idx_raw_off = @as(usize, qsa_idx) * ms * @as(usize, self.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const idx_blk_off = @as(usize, qsa_idx) * ms * (@as(usize, self.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;
        self.encodeQsaLayerCustom(
            self.weights.gpu_buf,
            qsa,
            self.qsa_k_pool,
            self.qsa_v_pool,
            kv_layer_off,
            self.qsa_idx_raw_k,
            idx_raw_off,
            self.qsa_idx_blk_k,
            idx_blk_off,
            self.slot_ids_buf,
            0,
            self.token_pos_buf,
            0,
            M,
            is_batched,
            max_pos,
            @intFromEnum(self.cfg.kv_mode),
        );
    }

    fn encodeMoeRouteWithBuf(self: *const Engine, wb: *metal.Q4MetalBuf, moe: weights_mod.MoeLayerRef, M: u32) void {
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

    inline fn encodeMoeRoute(self: *const Engine, moe: weights_mod.MoeLayerRef, M: u32) void {
        self.encodeMoeRouteWithBuf(self.weights.gpu_buf, moe, M);
    }

    fn encodeArgmaxFromTo(self: *const Engine, logits_off: usize, rows: u32, dst_buf: *metal.Q4MetalBuf, dst_off: usize) void {
        const p_arg = metal.Q4ArgmaxParams{ .rows = rows, .vocab_size = Arch.vocab_size };
        metal.q4_metal_set_buf(self.ctx, self.logits_buf, logits_off, 0);
        metal.q4_metal_set_buf(self.ctx, self.argmax_val_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.argmax_idx_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_arg, @sizeOf(metal.Q4ArgmaxParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.argmax_stage1, 256, rows, 1, 256, 1, 1);

        metal.q4_metal_set_buf(self.ctx, self.argmax_val_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.argmax_idx_buf, 0, 1);
        metal.q4_metal_set_buf(self.ctx, dst_buf, dst_off, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_arg, @sizeOf(metal.Q4ArgmaxParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.argmax_stage2, rows, 1, 1, 256, 1, 1);
    }

    inline fn encodeArgmaxTo(self: *const Engine, rows: u32, dst_buf: *metal.Q4MetalBuf, dst_off: usize) void {
        self.encodeArgmaxFromTo(0, rows, dst_buf, dst_off);
    }

    inline fn encodeArgmax(self: *const Engine, rows: u32) void {
        self.encodeArgmaxTo(rows, self.argmax_buf, 0);
    }

    fn encodeMoeLayerWithBuf(self: *const Engine, wb: *metal.Q4MetalBuf, moe: weights_mod.MoeLayerRef, M: u32) void {
        self.encodeMoeRouteWithBuf(wb, moe, M);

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
        if (M == 1 and self.cfg.exec_mode != .bit_locked) {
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
            self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, moe.shared_gate, self.moe_sh_g_buf, 0, M, true);
            self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, moe.shared_up, self.moe_sh_u_buf, 0, M, true);
            self.encodeQmmWithBuf(wb, self.sub_in_buf, 0, moe.shared_expert_gate, self.moe_sh_gate_buf, 0, M, true);
            const sw_cnt: u32 = M * @as(u32, Arch.shared_expert_intermediate_size);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_g_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_u_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_act_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &sw_cnt, @sizeOf(u32), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.swiglu, (sw_cnt + 255) / 256, 1, 1, 256, 1, 1);

            self.encodeQmmWithBuf(wb, self.moe_sh_act_buf, 0, moe.shared_down, self.moe_sh_out_buf, 0, M, false);

            const p_sh = metal.Q4SharedGateAddParams{ .rows = M, .hidden_size = Arch.hidden_size };
            metal.q4_metal_set_buf(self.ctx, self.sub_out_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_out_buf, 0, 1);
            metal.q4_metal_set_buf(self.ctx, self.moe_sh_gate_buf, 0, 2);
            metal.q4_metal_set_bytes(self.ctx, &p_sh, @sizeOf(metal.Q4SharedGateAddParams), 3);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.shared_gate_add, M, 1, 1, 256, 1, 1);
        }
    }

    inline fn encodeMoeLayer(self: *const Engine, moe: weights_mod.MoeLayerRef, M: u32) void {
        self.encodeMoeLayerWithBuf(self.weights.gpu_buf, moe, M);
    }

    fn encodeFullForward(
        self: *const Engine,
        M: u32,
        single_slot: u32,
        is_batched: bool,
        max_pos: u32,
        compute_logits_rows: u32, // 0 = none, 1 = last row only (prefill), M = all rows (decode batch)
        opts: ForwardOpts,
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
                self.encodePleLayer(M, single_slot, is_batched, opts);
                normed_ready = false;
            }
            if (normed_ready) {
                self.encodeHyperConnReadBody(lw.attn_hc, M, true);
            } else {
                self.encodeHyperConnRead(lw.attn_hc, M, true);
            }
            if (opts.capture_dflash_taps) {
                inline for (dflash2_mod.DFlash2Arch.target_tap_layers, 0..) |tap_l, ti| {
                    const eff_l: usize = @intCast(@as(isize, @intCast(tap_l)) + @as(isize, self.dflash_tap_shift));
                    if (l == eff_l) {
                        const p_tap = metal.Q4TapCopyParams{
                            .rows = M,
                            .hidden_size = Arch.hidden_size,
                            .num_taps = dflash2_mod.DFlash2Arch.num_taps,
                            .tap_idx = @intCast(ti),
                        };
                        metal.q4_metal_set_buf(self.ctx, self.sub_in_buf, 0, 0);
                        metal.q4_metal_set_buf(self.ctx, self.dflash_taps_buf.?, 0, 1);
                        metal.q4_metal_set_bytes(self.ctx, &p_tap, @sizeOf(metal.Q4TapCopyParams), 2);
                        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.copy_dflash_tap, M, 1, 1, 256, 1, 1);
                    }
                }
            }
            if (desc.kind == .gdn) {
                self.encodeGdnLayer(lw.gdn, desc.gdn_idx, M, single_slot, is_batched, opts);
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

        // Capture 4-stream pre-final-HC hidden state for MTP head if requested
        if (opts.capture_mtp_hidden) {
            const p_tap = metal.Q4TapCopyParams{
                .rows = M,
                .hidden_size = Arch.hc_dim,
                .num_taps = 1,
                .tap_idx = 0,
            };
            metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
            metal.q4_metal_set_buf(self.ctx, self.mtp_hc_hidden_buf.?, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_tap, @sizeOf(metal.Q4TapCopyParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.copy_dflash_tap, M, 1, 1, 256, 1, 1);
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

    /// Encode deferred 3-dispatch rollback (PLE conv + ALL 30 GDN convs + ALL 30 GDN FP32 SSMs) into current CB!
    fn encodePendingRollback(self: *Engine) void {
        if (!self.pending_rollback.active) return;
        const rb = self.pending_rollback;

        // 1. PLE dilated conv rollback (1 dispatch)
        const p_ple = metal.Q4PleRollbackParams{
            .channels = Arch.hc_dim,
            .state_len = Arch.ple_conv_state_len,
            .slot_id = rb.slot_id,
            .commit_len = rb.commit_len,
        };
        metal.q4_metal_set_buf(self.ctx, self.ple_conv_state[rb.src_bank].?, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.verify_ple_norm_trace.?, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.ple_conv_state[rb.dst_bank].?, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_ple, @sizeOf(metal.Q4PleRollbackParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.ple_conv_rollback, Arch.hc_dim / 256, 1, 1, 256, 1, 1);

        // 2. ALL 30 GDN conv1d rollbacks (1 dispatch!)
        const p_gdn = metal.Q4GdnReplayParams{
            .n_layers = Arch.num_gdn_layers,
            .n_k = Arch.gdn_num_k_heads,
            .n_v = Arch.gdn_num_v_heads,
            .dk = Arch.gdn_k_head_dim,
            .dv = Arch.gdn_v_head_dim,
            .slot_id = rb.slot_id,
            .max_slots = self.cfg.max_slots,
            .commit_len = rb.commit_len,
            .max_verify = max_spec_verify,
            .conv_dim = Arch.gdn_conv_dim,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.gdn_k_head_dim))),
        };
        metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state[rb.src_bank].?, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.verify_gdn_qkv_trace.?, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state[rb.dst_bank].?, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_gdn, @sizeOf(metal.Q4GdnReplayParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv_rollback_all, Arch.gdn_conv_dim / 256, Arch.num_gdn_layers, 1, 256, 1, 1);

        // 3. ALL 30 GDN FP32 SSM replays (1 dispatch, 3,840 TGs, zero QMMs!)
        metal.q4_metal_set_buf(self.ctx, self.verify_gdn_conv_trace.?, 0, 0);
        metal.q4_metal_set_buf(self.ctx, self.verify_gdn_a_trace.?, 0, 1);
        metal.q4_metal_set_buf(self.ctx, self.verify_gdn_b_trace.?, 0, 2);
        metal.q4_metal_set_buf(self.ctx, self.weights.gpu_buf, 0, 3);
        metal.q4_metal_set_buf(self.ctx, self.gdn_layer_param_offs_buf.?, 0, 4);
        metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[rb.src_bank].?, 0, 5);
        metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[rb.dst_bank].?, 0, 6);
        metal.q4_metal_set_bytes(self.ctx, &p_gdn, @sizeOf(metal.Q4GdnReplayParams), 7);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_replay_commit, Arch.gdn_num_v_heads, 4, Arch.num_gdn_layers, 128, 1, 1);

        self.pending_rollback.active = false;
    }

    fn stagePendingDflashCtxPositions(self: *const Engine) void {
        if (self.pending_dflash_ctx.len == 0) return;
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.dflash_ctx_pos_buf.?).?));
        for (0..self.pending_dflash_ctx.len) |i| {
            pos_p[i] = self.pending_dflash_ctx.start_pos + @as(u32, @intCast(i));
        }
    }

    fn encodePendingDflashCtx(self: *Engine) void {
        if (self.pending_dflash_ctx.len == 0) return;
        if (self.dflash2) |*df| {
            df.encodeContextKvAppend(
                self.dflash_taps_buf.?,
                self.dflash_ctx_pos_buf.?,
                self.pending_dflash_ctx.len,
                self.pending_dflash_ctx.slot_id,
            );
        }
        self.pending_dflash_ctx.len = 0;
    }

    fn encodeMtpForward(
        self: *const Engine,
        tok_buf: *metal.Q4MetalBuf,
        tok_off: usize,
        hc_buf: *metal.Q4MetalBuf,
        hc_off: usize,
        slot_buf: *metal.Q4MetalBuf,
        slot_off: usize,
        pos_buf: *metal.Q4MetalBuf,
        pos_off: usize,
        M: u32,
        max_pos: u32,
        emit_draft_off: ?usize,
    ) void {
        const m = &(self.mtp.?);
        const mw = &m.weights;
        const mwb = mw.gpu_buf;
        const twb = self.weights.gpu_buf;
        const emb_ref = self.weights.manifest.embed_tokens;

        // 1. Target embed_tokens lookup (`hc_count = 1` -> `[M, 2048]` BF16)
        const p_emb = metal.Q4EmbedParams{
            .n_tokens = M,
            .hidden_size = Arch.hidden_size,
            .hc_count = 1,
            .mode = emb_ref.mode,
        };
        metal.q4_metal_set_buf(self.ctx, tok_buf, tok_off, 0);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(emb_ref.w_off), 1);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(emb_ref.sc_off), 2);
        metal.q4_metal_set_buf(self.ctx, twb, @intCast(emb_ref.bi_off), 3);
        metal.q4_metal_set_buf(self.ctx, m.emb_buf, 0, 4);
        metal.q4_metal_set_bytes(self.ctx, &p_emb, @sizeOf(metal.Q4EmbedParams), 5);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.embed_tile, M, 1, 1, 256, 1, 1);

        // 2. GemmaRMSNorm(emb) [M, 2048] -> fc_embedding -> `m.emb_fc_buf` [M, 2048]
        const p_rms_e = metal.Q4RmsNormParams{
            .rows = M,
            .dim = Arch.hidden_size,
            .group_size = Arch.hidden_size,
            .eps = Arch.rms_norm_eps,
        };
        metal.q4_metal_set_buf(self.ctx, m.emb_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, mwb, @intCast(mw.pre_fc_norm_embedding.off), 1);
        metal.q4_metal_set_buf(self.ctx, m.emb_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms_e, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, 1, M, 1, 256, 1, 1);
        self.encodeQmmWithBuf(mwb, m.emb_buf, 0, mw.fc_embedding, m.emb_fc_buf, 0, M, false);

        // 3. Full-row GemmaRMSNorm(hc_hidden) [M, 8192] -> `self.normed_buf` -> `fc_hidden` on `[4*M, 2048]` -> `self.hyper_buf` [M, 8192]
        const p_rms_h = metal.Q4RmsNormParams{
            .rows = M,
            .dim = Arch.hc_dim,
            .group_size = Arch.hc_dim,
            .eps = Arch.rms_norm_eps,
        };
        metal.q4_metal_set_buf(self.ctx, hc_buf, hc_off, 0);
        metal.q4_metal_set_buf(self.ctx, mwb, @intCast(mw.pre_fc_norm_hidden.off), 1);
        metal.q4_metal_set_buf(self.ctx, self.normed_buf, 0, 2);
        metal.q4_metal_set_bytes(self.ctx, &p_rms_h, @sizeOf(metal.Q4RmsNormParams), 3);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.group_rms, 1, M, 1, 256, 1, 1);
        self.encodeQmmWithBuf(mwb, self.normed_buf, 0, mw.fc_hidden, self.hyper_buf, 0, M * @as(u32, Arch.hc_count), false);

        // 4. Broadcast add `hyper_buf[r, s, :] += emb_fc_buf[r, :]`
        const p_add = metal.Q4HcInjectParams{ .rows = M, .hidden_size = Arch.hidden_size, .hc_count = Arch.hc_count };
        metal.q4_metal_set_buf(self.ctx, self.hyper_buf, 0, 0);
        metal.q4_metal_set_buf(self.ctx, m.emb_fc_buf, 0, 1);
        metal.q4_metal_set_bytes(self.ctx, &p_add, @sizeOf(metal.Q4HcInjectParams), 2);
        metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.mtp_add_emb, Arch.hc_count, M, 1, 256, 1, 1);

        // 5. Single MTP QSA + MoE decoder layer (4-stream HC)
        self.encodeHyperConnReadWithBuf(mwb, mw.attn_hc, M, true);
        self.encodeQsaLayerCustom(
            mwb,
            mw.qsa,
            m.k_pool,
            m.v_pool,
            0,
            m.idx_raw_k,
            0,
            m.idx_blk_k,
            0,
            slot_buf,
            slot_off,
            pos_buf,
            pos_off,
            M,
            false,
            max_pos,
            0,
        );
        self.encodeHyperConnInjectRmsWithBuf(mwb, mw.mlp_hc, M);
        self.encodeHyperConnReadBodyWithBuf(mwb, mw.mlp_hc, M, true);
        self.encodeMoeLayerWithBuf(mwb, mw.moe, M);

        // 6. Post-MoE HC inject + optional carry capture, final_hc mixer, target lm_head, argmax -> `m.draft_toks_buf`
        if (emit_draft_off) |draft_off| {
            self.encodeHyperConnInjectRmsWithBuf(mwb, mw.final_hc, M);
            const p_cp = metal.Q4TapCopyParams{
                .rows = 1,
                .hidden_size = Arch.hc_dim,
                .num_taps = 1,
                .tap_idx = 0,
            };
            metal.q4_metal_set_buf(self.ctx, self.hyper_buf, @as(usize, M - 1) * Arch.hc_dim * 2, 0);
            metal.q4_metal_set_buf(self.ctx, m.hc_carry_buf, 0, 1);
            metal.q4_metal_set_bytes(self.ctx, &p_cp, @sizeOf(metal.Q4TapCopyParams), 2);
            metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.copy_dflash_tap, 1, 1, 1, 256, 1, 1);

            self.encodeHyperConnReadBodyWithBuf(mwb, mw.final_hc, M, false);
            const x_off: usize = @as(usize, M - 1) * Arch.hidden_size * 2;
            const mtp_logits_off: usize = (max_spec_verify - 1) * Arch.vocab_size * 2;
            self.encodeQmm(self.sub_in_buf, x_off, self.weights.manifest.lm_head, self.logits_buf, mtp_logits_off, 1);
            self.encodeArgmaxFromTo(mtp_logits_off, 1, m.draft_toks_buf, draft_off);
        } else {
            self.encodeHyperConnInject(M);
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

        // Guard: flush any active slot's deferred rollback / DFlash2 taps / MTP extend before
        // `prefillSlot` overwrites shared staging and tap buffers!
        if (self.pending_rollback.active) {
            self.flushPendingSpec(self.pending_rollback.slot_id);
        }
        if (self.pending_dflash_ctx.len > 0) {
            self.flushPendingSpec(self.pending_dflash_ctx.slot_id);
        }
        if (self.mtp) |*m| {
            if (m.pending_extend_len > 0) {
                self.flushPendingSpec(m.pending_extend_slot);
            }
        }

        const slot = &self.scheduler.slots[slot_id];
        const final_len: u32 = slot.seq_len + @as(u32, @intCast(tokens.len));
        const mtp_extra: u32 = if (self.mtp) |m| @intCast(@max(m.pos_offset, 0)) else 0;
        if (final_len + mtp_extra > self.cfg.max_seq_len) return error.ContextOverflow;

        try self.scheduler.ensureKvCapacity(slot_id, final_len + mtp_extra);
        self.syncSlotBlockTable(slot_id);

        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));
        const bank = self.slot_state_bank[slot_id];
        const has_df = (self.dflash2 != null);
        const has_mtp = (self.mtp != null);

        var total_ms: f64 = 0.0;
        var offset: usize = 0;
        while (offset < tokens.len) {
            const chunk = @min(tokens.len - offset, self.cfg.prefill_chunk);
            const is_last = (offset + chunk == tokens.len);
            const chunk_start_pos: u32 = slot.seq_len;

            for (0..chunk) |i| {
                tok_p[i] = tokens[offset + i];
                sl_p[i] = slot_id;
                pos_p[i] = chunk_start_pos + @as(u32, @intCast(i));
            }
            // Multi-threaded CPU Host-PLE gather (`4 KiB/token` from zero-VRAM host `mmap`!)
            try self.weights.ple_host.gatherBatchSeqBf16(
                self.allocator,
                tokens[offset .. offset + chunk],
                &slot.ple_history,
                ple_p,
            );
            const max_pos: u32 = chunk_start_pos + @as(u32, @intCast(chunk)) - 1;

            metal.q4_metal_begin(self.ctx, 0);
            self.encodeFullForward(@intCast(chunk), slot_id, false, max_pos, if (is_last) 1 else 0, .{
                .state_src_bank = bank,
                .state_dst_bank = bank,
                .capture_dflash_taps = has_df,
                .capture_mtp_hidden = has_mtp,
            });
            if (self.dflash2) |*df| {
                df.encodeContextKvAppend(self.dflash_taps_buf.?, self.token_pos_buf, @intCast(chunk), slot_id);
            }
            total_ms += metal.q4_metal_commit_wait(self.ctx);

            // Populate MTP 1-layer QSA KV cache on shifted tokens `[t_{offset+1}..]` + emit first draft on final chunk!
            if (self.mtp) |*m| {
                const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
                const anchor: u32 = if (is_last) arg_p[0] else 0;
                const pos_off_u: u32 = @intCast(@max(m.pos_offset, 0));
                for (0..chunk) |i| {
                    tok_p[i] = if (offset + i + 1 < tokens.len) tokens[offset + i + 1] else anchor;
                    sl_p[i] = slot_id;
                    pos_p[i] = chunk_start_pos + @as(u32, @intCast(i)) + pos_off_u;
                }
                metal.q4_metal_begin(self.ctx, 0);
                self.encodeMtpForward(
                    self.token_ids_buf,
                    0,
                    self.mtp_hc_hidden_buf.?,
                    0,
                    self.slot_ids_buf,
                    0,
                    self.token_pos_buf,
                    0,
                    @intCast(chunk),
                    max_pos + pos_off_u,
                    if (is_last) 0 else null,
                );
                total_ms += metal.q4_metal_commit_wait(self.ctx);
                if (is_last) {
                    const dp: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.draft_toks_buf).?));
                    m.first_draft_tok = dp[0];
                    m.has_first_draft = true;
                    m.pending_extend_len = 0;
                }
            }

            slot.seq_len += @intCast(chunk);
            offset += chunk;
        }
        slot.state = .decode;

        const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
        return .{ .next_token = arg_p[0], .gpu_ms = total_ms };
    }

    /// Verify `draft_toks[0..actual_depth]` against target logits (`logitsRowBf16(0..actual_depth)`):
    /// - Greedy fast path uses GPU `argmax_buf` directly (`0` CPU scan overhead, bit-locked parity).
    /// - Stochastic path uses exact zero-bias speculative rejection sampling (`Sampler.verifyDraftToken`).
    fn verifyDraftProposals(
        self: *const Engine,
        draft_toks: []const u32,
        actual_depth: u32,
        sample_ctx: ?SpecSampleCtx,
        out_emitted: *[max_spec_verify]u32,
    ) u32 {
        const use_sample = if (sample_ctx) |sc| !sampler_mod.Sampler.isGreedy(sc.params) else false;
        if (!use_sample) {
            const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
            var accepted: u32 = 0;
            while (accepted < actual_depth and arg_p[accepted] == draft_toks[accepted]) : (accepted += 1) {
                out_emitted[accepted] = draft_toks[accepted];
            }
            out_emitted[accepted] = arg_p[accepted];
            return accepted;
        }

        const sc = sample_ctx.?;
        var recent_buf: [64 + max_spec_verify]u32 = undefined;
        const init_len = @min(sc.recent_tokens.len, 64);
        const init_start = sc.recent_tokens.len - init_len;
        @memcpy(recent_buf[0..init_len], sc.recent_tokens[init_start..]);
        var rec_len: usize = init_len;

        var accepted: u32 = 0;
        var rejected_tok: ?u32 = null;
        while (accepted < actual_depth) : (accepted += 1) {
            const win_start = if (rec_len > 64) rec_len - 64 else 0;
            const vr = sc.sampler.verifyDraftToken(
                self.logitsRowBf16(accepted),
                sc.params,
                recent_buf[win_start..rec_len],
                draft_toks[accepted],
            );
            if (vr.accepted) {
                out_emitted[accepted] = draft_toks[accepted];
                recent_buf[rec_len] = draft_toks[accepted];
                rec_len += 1;
            } else {
                rejected_tok = vr.token;
                break;
            }
        }
        if (rejected_tok) |rt| {
            out_emitted[accepted] = rt;
        } else {
            const win_start = if (rec_len > 64) rec_len - 64 else 0;
            out_emitted[accepted] = sc.sampler.sample(
                self.logitsRowBf16(accepted),
                sc.params,
                recent_buf[win_start..rec_len],
            );
        }
        return accepted;
    }

    /// Single-slot DFlash2 speculative decode cycle (`0 <= depth <= 7`, greedy fast path).
    pub fn decodeSpecDFlash2Step(
        self: *Engine,
        slot_id: u16,
        anchor_token: u32,
        depth: u32,
        out_emitted: *[max_spec_verify]u32,
    ) !SpecStepResult {
        return self.decodeSpecDFlash2StepEx(slot_id, anchor_token, depth, null, out_emitted);
    }

    /// Single-slot DFlash2 speculative decode cycle (`0 <= depth <= 7`), supporting both greedy GPU argmax
    /// (`sample_ctx == null`) and exact zero-bias stochastic speculative sampling (`sample_ctx != null`).
    /// - CB1: `[deferred 3-dispatch rollback] + [pending DFlash2 ctx KV append] + [DFlash2 8-tok draft + Top-16 + CandidateSelector]`
    /// - CPU: Host-PLE gather for `[anchor, draft_0..depth-1]` with per-position history snapshots
    /// - CB2: Single-CB target verify `M = 1 + depth` with ping-pong recurrent banks + tap capture!
    /// Writes `emitted_count = accepted + 1` tokens into `out_emitted[0..emitted_count]` (`out_emitted[emitted_count-1]` is the next anchor).
    pub fn decodeSpecDFlash2StepEx(
        self: *Engine,
        slot_id: u16,
        anchor_token: u32,
        depth: u32,
        sample_ctx: ?SpecSampleCtx,
        out_emitted: *[max_spec_verify]u32,
    ) !SpecStepResult {
        const df = &(self.dflash2 orelse return error.DFlash2NotAttached);
        const slot = &self.scheduler.slots[slot_id];
        const base_pos: u32 = slot.seq_len;
        if (base_pos + 1 > self.cfg.max_seq_len) return error.ContextOverflow;

        const avail_extra: u32 = self.cfg.max_seq_len - base_pos - 1;
        const actual_depth: u32 = @min(@min(depth, spec_mod.max_spec_drafts), avail_extra);
        const cur_bank: u1 = self.slot_state_bank[slot_id];

        // Depth == 0 fallback: 1 single CB (flush rollback + flush DFlash2 ctx + plain M=1 target step capturing tap!)
        if (actual_depth == 0) {
            try self.scheduler.ensureKvCapacity(slot_id, base_pos + 1);
            self.syncSlotBlockTable(slot_id);

            const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
            const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
            const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
            const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));
            tok_p[0] = anchor_token;
            sl_p[0] = slot_id;
            pos_p[0] = base_pos;
            self.weights.ple_host.gatherTokenBf16(anchor_token, &slot.ple_history, @ptrCast(ple_p));
            self.stagePendingDflashCtxPositions();

            metal.q4_metal_begin(self.ctx, 0);
            self.encodePendingRollback();
            self.encodePendingDflashCtx();
            self.encodeFullForward(1, slot_id, false, base_pos, 1, .{
                .state_src_bank = cur_bank,
                .state_dst_bank = cur_bank,
                .capture_dflash_taps = true,
            });
            const v_ms = metal.q4_metal_commit_wait(self.ctx);

            if (sample_ctx) |sc| {
                if (!sampler_mod.Sampler.isGreedy(sc.params)) {
                    out_emitted[0] = sc.sampler.sample(self.logitsRowBf16(0), sc.params, sc.recent_tokens);
                } else {
                    const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
                    out_emitted[0] = arg_p[0];
                }
            } else {
                const arg_p: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?));
                out_emitted[0] = arg_p[0];
            }
            slot.seq_len += 1;
            slot.generated_tokens += 1;
            self.pending_dflash_ctx = .{ .slot_id = slot_id, .start_pos = base_pos, .len = 1 };
            return .{
                .emitted_count = 1,
                .accepted = 0,
                .draft_gpu_ms = 0.0,
                .verify_gpu_ms = v_ms,
                .total_gpu_ms = v_ms,
            };
        }

        const M: u32 = 1 + actual_depth;
        try self.scheduler.ensureKvCapacity(slot_id, base_pos + M);
        self.syncSlotBlockTable(slot_id);

        // CB1: Deferred rollback + append committed taps to DFlash2 ring + DFlash2 8-token draft block
        self.stagePendingDflashCtxPositions();
        metal.q4_metal_begin(self.ctx, 0);
        self.encodePendingRollback();
        self.encodePendingDflashCtx();
        df.encodeDraftBlock(&self.weights, anchor_token, base_pos, slot_id);
        const draft_ms = metal.q4_metal_commit_wait(self.ctx);

        var draft_toks: [dflash2_mod.DFlash2Arch.num_proposals]u32 = undefined;
        df.readDraftTokens(&draft_toks);

        // CPU: Stage `[anchor, draft_0..actual_depth-1]` + Host-PLE gather with per-row history snapshots!
        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));

        var ple_hist = slot.ple_history;
        var ple_hist_after: [max_spec_verify]ple_mod.PleTokenHistory = undefined;
        for (0..M) |i| {
            const tok: u32 = if (i == 0) anchor_token else draft_toks[i - 1];
            tok_p[i] = tok;
            sl_p[i] = slot_id;
            pos_p[i] = base_pos + @as(u32, @intCast(i));
            const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(ple_p + i * Arch.ple_embed_dim);
            self.weights.ple_host.gatherTokenBf16(tok, &ple_hist, dst_row);
            ple_hist_after[i] = ple_hist;
        }

        // CB2: Single-CB target verify `M` tokens with ping-pong recurrent banks (`cur_bank -> next_bank`)
        const next_bank: u1 = cur_bank ^ 1;
        metal.q4_metal_begin(self.ctx, 0);
        self.encodeFullForward(M, slot_id, false, base_pos + M - 1, M, .{
            .state_src_bank = cur_bank,
            .state_dst_bank = next_bank,
            .capture_dflash_taps = true,
        });
        const verify_ms = metal.q4_metal_commit_wait(self.ctx);

        // Exact greedy OR stochastic speculative acceptance verification
        const accepted = self.verifyDraftProposals(&draft_toks, actual_depth, sample_ctx, out_emitted);
        const commit_len: u32 = accepted + 1;

        slot.ple_history = ple_hist_after[commit_len - 1];
        slot.seq_len += commit_len;
        slot.generated_tokens += commit_len;
        self.slot_state_bank[slot_id] = next_bank;

        // If ALL drafts accepted (`commit_len == M`), `next_bank` ALREADY holds exact final state -> ZERO rollback!
        // Otherwise arm deferred 3-dispatch rollback (`cur_bank -> next_bank`, replaying `0..commit_len-1`) in next CB1!
        if (commit_len < M) {
            self.pending_rollback = .{
                .active = true,
                .slot_id = slot_id,
                .src_bank = cur_bank,
                .dst_bank = next_bank,
                .commit_len = commit_len,
            };
        } else {
            self.pending_rollback.active = false;
        }
        self.pending_dflash_ctx = .{
            .slot_id = slot_id,
            .start_pos = base_pos,
            .len = commit_len,
        };

        return .{
            .emitted_count = commit_len,
            .accepted = accepted,
            .draft_gpu_ms = draft_ms,
            .verify_gpu_ms = verify_ms,
            .total_gpu_ms = draft_ms + verify_ms,
        };
    }

    /// Single-slot built-in MTP speculative decode cycle (`0 <= depth <= 7`, greedy fast path).
    pub fn decodeSpecMtpStep(
        self: *Engine,
        slot_id: u16,
        anchor_token: u32,
        depth: u32,
        out_emitted: *[max_spec_verify]u32,
    ) !SpecStepResult {
        return self.decodeSpecMtpStepEx(slot_id, anchor_token, depth, null, out_emitted);
    }

    /// Single-slot built-in MTP speculative decode cycle (`0 <= depth <= 7`), supporting both greedy GPU argmax
    /// (`sample_ctx == null`) and exact zero-bias stochastic speculative sampling (`sample_ctx != null`).
    /// - CB1: `[deferred 3-dispatch rollback] + [pending MTP KV extend on committed target hidden states -> draft_0] + [autoregressive MTP steps 1..depth-1 in ONE CB!]`
    /// - CPU: Host-PLE gather for `[anchor, draft_0..depth-1]` with per-position history snapshots
    /// - CB2: Single-CB target verify `M = 1 + depth` with ping-pong recurrent banks + 4-stream `mtp_hc_hidden` capture!
    pub fn decodeSpecMtpStepEx(
        self: *Engine,
        slot_id: u16,
        anchor_token: u32,
        depth: u32,
        sample_ctx: ?SpecSampleCtx,
        out_emitted: *[max_spec_verify]u32,
    ) !SpecStepResult {
        const m = &(self.mtp orelse return error.MtpNotAttached);
        const slot = &self.scheduler.slots[slot_id];
        const base_pos: u32 = slot.seq_len;
        const pos_off_u: u32 = @intCast(@max(m.pos_offset, 0));
        if (base_pos + 1 + pos_off_u > self.cfg.max_seq_len) return error.ContextOverflow;

        const avail_extra: u32 = self.cfg.max_seq_len - base_pos - 1 - pos_off_u;
        const actual_depth: u32 = @min(@min(depth, spec_mod.max_spec_drafts), avail_extra);
        const cur_bank: u1 = self.slot_state_bank[slot_id];

        // Depth == 0 fallback: 1 single CB (flush rollback + flush pending MTP extend + plain M=1 target step capturing mtp_hc_hidden!)
        if (actual_depth == 0) {
            try self.scheduler.ensureKvCapacity(slot_id, base_pos + 1 + pos_off_u);
            self.syncSlotBlockTable(slot_id);

            const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
            const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
            const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
            const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));
            tok_p[0] = anchor_token;
            sl_p[0] = slot_id;
            pos_p[0] = base_pos;
            self.weights.ple_host.gatherTokenBf16(anchor_token, &slot.ple_history, @ptrCast(ple_p));

            const pe_len = m.pending_extend_len;
            const pe_pos = m.pending_extend_pos;
            if (pe_len > 0) {
                const dp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.draft_toks_buf).?));
                const ssp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_slot_buf).?));
                const spp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_pos_buf).?));
                for (0..pe_len) |i| {
                    dp[i] = m.pending_extend_toks[i];
                    ssp[i] = m.pending_extend_slot;
                    spp[i] = pe_pos + @as(u32, @intCast(i)) + pos_off_u;
                }
            }

            metal.q4_metal_begin(self.ctx, 0);
            self.encodePendingRollback();
            if (pe_len > 0) {
                self.encodeMtpForward(
                    m.draft_toks_buf,
                    0,
                    self.mtp_hc_hidden_buf.?,
                    0,
                    m.step_slot_buf,
                    0,
                    m.step_pos_buf,
                    0,
                    pe_len,
                    pe_pos + pe_len - 1 + pos_off_u,
                    null,
                );
                m.pending_extend_len = 0;
            }
            m.has_first_draft = false;
            self.encodeFullForward(1, slot_id, false, base_pos, 1, .{
                .state_src_bank = cur_bank,
                .state_dst_bank = cur_bank,
                .capture_mtp_hidden = true,
            });
            const v_ms = metal.q4_metal_commit_wait(self.ctx);

            const tok0: u32 = if (sample_ctx) |sc|
                if (!sampler_mod.Sampler.isGreedy(sc.params))
                    sc.sampler.sample(self.logitsRowBf16(0), sc.params, sc.recent_tokens)
                else
                    @as([*]const u32, @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?)))[0]
            else
                @as([*]const u32, @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.argmax_buf).?)))[0];
            out_emitted[0] = tok0;
            slot.seq_len += 1;
            slot.generated_tokens += 1;
            m.pending_extend_len = 1;
            m.pending_extend_pos = base_pos;
            m.pending_extend_slot = slot_id;
            m.pending_extend_toks[0] = tok0;
            return .{
                .emitted_count = 1,
                .accepted = 0,
                .draft_gpu_ms = 0.0,
                .verify_gpu_ms = v_ms,
                .total_gpu_ms = v_ms,
            };
        }

        const M: u32 = 1 + actual_depth;
        try self.scheduler.ensureKvCapacity(slot_id, base_pos + M + pos_off_u);
        self.syncSlotBlockTable(slot_id);

        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const ple_p: [*]u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.ple_emb_buf).?));
        const draft_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.draft_toks_buf).?));
        const step_sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_slot_buf).?));
        const step_pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_pos_buf).?));

        const pe_len = m.pending_extend_len;
        const pe_pos = m.pending_extend_pos;
        if (pe_len > 0) {
            for (0..pe_len) |i| {
                tok_p[i] = m.pending_extend_toks[i];
                sl_p[i] = m.pending_extend_slot;
                pos_p[i] = pe_pos + @as(u32, @intCast(i)) + pos_off_u;
            }
        } else if (m.has_first_draft) {
            draft_p[0] = m.first_draft_tok;
        }
        for (1..actual_depth) |k| {
            step_sl_p[k] = slot_id;
            step_pos_p[k] = base_pos + @as(u32, @intCast(k - 1)) + pos_off_u;
        }

        // CB1: Deferred rollback + pending MTP extend (`-> draft_0`) + autoregressive MTP steps `1..actual_depth-1`
        const need_cb1 = self.pending_rollback.active or (pe_len > 0) or (actual_depth > 1);
        var draft_ms: f64 = 0.0;
        if (need_cb1) {
            metal.q4_metal_begin(self.ctx, 0);
            self.encodePendingRollback();
            if (pe_len > 0) {
                self.encodeMtpForward(
                    self.token_ids_buf,
                    0,
                    self.mtp_hc_hidden_buf.?,
                    0,
                    self.slot_ids_buf,
                    0,
                    self.token_pos_buf,
                    0,
                    pe_len,
                    pe_pos + pe_len - 1 + pos_off_u,
                    0,
                );
                m.pending_extend_len = 0;
            }
            for (1..actual_depth) |k| {
                const step_pos: u32 = base_pos + @as(u32, @intCast(k - 1)) + pos_off_u;
                self.encodeMtpForward(
                    m.draft_toks_buf,
                    (k - 1) * 4,
                    m.hc_carry_buf,
                    0,
                    m.step_slot_buf,
                    k * 4,
                    m.step_pos_buf,
                    k * 4,
                    1,
                    step_pos,
                    k * 4,
                );
            }
            draft_ms = metal.q4_metal_commit_wait(self.ctx);
        }
        m.has_first_draft = false;

        var draft_toks: [spec_mod.max_spec_drafts]u32 = undefined;
        for (0..actual_depth) |k| draft_toks[k] = draft_p[k];

        // CPU: Stage `[anchor, draft_0..actual_depth-1]` + Host-PLE gather with per-row history snapshots!
        var ple_hist = slot.ple_history;
        var ple_hist_after: [max_spec_verify]ple_mod.PleTokenHistory = undefined;
        for (0..M) |i| {
            const tok: u32 = if (i == 0) anchor_token else draft_toks[i - 1];
            tok_p[i] = tok;
            sl_p[i] = slot_id;
            pos_p[i] = base_pos + @as(u32, @intCast(i));
            const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(ple_p + i * Arch.ple_embed_dim);
            self.weights.ple_host.gatherTokenBf16(tok, &ple_hist, dst_row);
            ple_hist_after[i] = ple_hist;
        }

        // CB2: Single-CB target verify `M` tokens with ping-pong recurrent banks (`cur_bank -> next_bank`)
        const next_bank: u1 = cur_bank ^ 1;
        metal.q4_metal_begin(self.ctx, 0);
        self.encodeFullForward(M, slot_id, false, base_pos + M - 1, M, .{
            .state_src_bank = cur_bank,
            .state_dst_bank = next_bank,
            .capture_mtp_hidden = true,
        });
        const verify_ms = metal.q4_metal_commit_wait(self.ctx);

        // Exact greedy OR stochastic speculative acceptance verification
        const accepted = self.verifyDraftProposals(&draft_toks, actual_depth, sample_ctx, out_emitted);
        const commit_len: u32 = accepted + 1;

        slot.ple_history = ple_hist_after[commit_len - 1];
        slot.seq_len += commit_len;
        slot.generated_tokens += commit_len;
        self.slot_state_bank[slot_id] = next_bank;

        if (commit_len < M) {
            self.pending_rollback = .{
                .active = true,
                .slot_id = slot_id,
                .src_bank = cur_bank,
                .dst_bank = next_bank,
                .commit_len = commit_len,
            };
        } else {
            self.pending_rollback.active = false;
        }
        m.pending_extend_len = commit_len;
        m.pending_extend_pos = base_pos;
        m.pending_extend_slot = slot_id;
        for (0..commit_len) |i| m.pending_extend_toks[i] = out_emitted[i];

        return .{
            .emitted_count = commit_len,
            .accepted = accepted,
            .draft_gpu_ms = draft_ms,
            .verify_gpu_ms = verify_ms,
            .total_gpu_ms = draft_ms + verify_ms,
        };
    }

    /// Flush any pending deferred rollback on `slot_id` and guarantee its recurrent state lives on bank 0
    /// (required before transitioning a speculative C=1 slot into C>=2 continuous batching or snapshotting state).
    pub fn ensureSlotOnBank0(self: *Engine, slot_id: u16) void {
        if (self.pending_rollback.active and self.pending_rollback.slot_id == slot_id) {
            metal.q4_metal_begin(self.ctx, 0);
            self.encodePendingRollback();
            _ = metal.q4_metal_commit_wait(self.ctx);
        }
        if (self.slot_state_bank[slot_id] == 1) {
            const s: usize = slot_id;
            const ms: usize = self.cfg.max_slots;
            const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
            const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
            const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

            const ssm0: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_ssm_state[0].?).?);
            const ssm1: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_ssm_state[1].?).?);
            const conv0: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_conv_state[0].?).?);
            const conv1: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(self.gdn_conv_state[1].?).?);
            for (0..Arch.num_gdn_layers) |gi| {
                const off_s = (gi * ms + s) * gdn_slot_bytes;
                @memcpy(ssm0[off_s .. off_s + gdn_slot_bytes], ssm1[off_s .. off_s + gdn_slot_bytes]);
                const off_c = (gi * ms + s) * gdn_conv_slot_bytes;
                @memcpy(conv0[off_c .. off_c + gdn_conv_slot_bytes], conv1[off_c .. off_c + gdn_conv_slot_bytes]);
            }
            const ple0: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.ple_conv_state[0].?).?);
            const ple1: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(self.ple_conv_state[1].?).?);
            @memcpy(ple0[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes], ple1[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes]);
            self.slot_state_bank[slot_id] = 0;
        }
    }

    /// Flush deferred speculative rollback, pending DFlash2 context KV append, pending MTP extend, and bank-1 -> bank-0 state.
    pub fn flushPendingSpec(self: *Engine, slot_id: u16) void {
        self.ensureSlotOnBank0(slot_id);
        if (self.pending_dflash_ctx.len > 0 and self.pending_dflash_ctx.slot_id == slot_id) {
            self.stagePendingDflashCtxPositions();
            metal.q4_metal_begin(self.ctx, 0);
            self.encodePendingDflashCtx();
            _ = metal.q4_metal_commit_wait(self.ctx);
        }
        if (self.mtp) |*m| {
            if (m.pending_extend_len > 0 and m.pending_extend_slot == slot_id) {
                const pos_off_u: u32 = @intCast(@max(m.pos_offset, 0));
                const pe_len = m.pending_extend_len;
                const pe_pos = m.pending_extend_pos;
                const dp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.draft_toks_buf).?));
                const ssp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_slot_buf).?));
                const spp: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(m.step_pos_buf).?));
                for (0..pe_len) |i| {
                    dp[i] = m.pending_extend_toks[i];
                    ssp[i] = m.pending_extend_slot;
                    spp[i] = pe_pos + @as(u32, @intCast(i)) + pos_off_u;
                }
                metal.q4_metal_begin(self.ctx, 0);
                self.encodeMtpForward(
                    m.draft_toks_buf,
                    0,
                    self.mtp_hc_hidden_buf.?,
                    0,
                    m.step_slot_buf,
                    0,
                    m.step_pos_buf,
                    0,
                    pe_len,
                    pe_pos + pe_len - 1 + pos_off_u,
                    null,
                );
                _ = metal.q4_metal_commit_wait(self.ctx);
                m.pending_extend_len = 0;
                m.has_first_draft = false;
            }
        }
    }

    /// Overwrite MTP KV at `boundary_pos` (`P - 1`) with `(next_tok, last_target_hc)` when extending a cached prefix.
    pub fn patchMtpBoundaryToken(
        self: *Engine,
        slot_id: u16,
        boundary_pos: u32,
        next_tok: u32,
        last_target_hc_bytes: []const u8,
    ) void {
        const m = &(self.mtp orelse return);
        const pos_off_u: u32 = @intCast(@max(m.pos_offset, 0));
        const tok_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_ids_buf).?));
        const sl_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.slot_ids_buf).?));
        const pos_p: [*]u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.token_pos_buf).?));
        const hc_p: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(self.mtp_hc_hidden_buf.?).?);
        tok_p[0] = next_tok;
        sl_p[0] = slot_id;
        pos_p[0] = boundary_pos + pos_off_u;
        @memcpy(hc_p[0 .. Arch.hc_dim * 2], last_target_hc_bytes[0 .. Arch.hc_dim * 2]);

        metal.q4_metal_begin(self.ctx, 0);
        self.encodeMtpForward(
            self.token_ids_buf,
            0,
            self.mtp_hc_hidden_buf.?,
            0,
            self.slot_ids_buf,
            0,
            self.token_pos_buf,
            0,
            1,
            boundary_pos + pos_off_u,
            null,
        );
        _ = metal.q4_metal_commit_wait(self.ctx);
        m.has_first_draft = false;
        m.pending_extend_len = 0;
    }

    /// Return byte slice of the last captured target 4-stream HC hidden state row (`[8192]` BF16) after `prefillSlot`.
    pub fn lastCapturedMtpHcRow(self: *const Engine, last_chunk_rows: usize) ?[]const u8 {
        const buf = self.mtp_hc_hidden_buf orelse return null;
        if (last_chunk_rows == 0) return null;
        const p: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(buf).?);
        const row_bytes = Arch.hc_dim * 2;
        const off = (last_chunk_rows - 1) * row_bytes;
        return p[off .. off + row_bytes];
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

        if (C > 1) {
            for (active_slots) |sid| self.flushPendingSpec(sid);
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

        const bank: u1 = if (C == 1) self.slot_state_bank[active_slots[0]] else 0;
        metal.q4_metal_begin(self.ctx, 0);
        if (C == 1 and self.pending_rollback.active and self.pending_rollback.slot_id == active_slots[0]) {
            self.encodePendingRollback();
        }
        self.encodeFullForward(@intCast(C), 0, true, max_pos, @intCast(C), .{
            .state_src_bank = bank,
            .state_dst_bank = bank,
        });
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
            self.encodeFullForward(rows, 0, is_batched, max_pos, logits_rows, .{});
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
                self.encodePleLayer(rows, 0, is_batched, .{});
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
                const hoist_xs = (rows > 4 and !(self.cfg.exec_mode == .bit_locked and rows <= 8));
                if (hoist_xs) self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_qkv, self.gdn_qkv_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_z, self.gdn_z_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_a, self.gdn_a_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, gdn.in_proj_b, self.gdn_b_buf, 0, rows, hoist_xs);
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
                metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state[0].?, conv_layer_off, 2);
                metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 3);
                metal.q4_metal_set_buf(self.ctx, self.slot_ids_buf, 0, 4);
                metal.q4_metal_set_bytes(self.ctx, &p_conv, @sizeOf(metal.Q4GdnConvParams), 5);
                const conv_gy: u32 = if (is_batched) rows else (if (rows > 16) (rows + 15) / 16 else 1);
                metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_conv, Arch.gdn_conv_dim / 64, conv_gy, 1, 64, 1, 1);
                if (!is_batched and rows > 16) {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_qkv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_state[0].?, conv_layer_off, 1);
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
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[0].?, ssm_layer_off, 6);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_y_buf, 0, 7);
                    metal.q4_metal_set_bytes(self.ctx, &p_step, @sizeOf(metal.Q4GdnStepParams), 8);
                    metal.q4_metal_dispatch_threadgroups(self.ctx, self.k.gdn_chunk_state_out, Arch.gdn_num_v_heads, Arch.gdn_v_head_dim / 16, 1, 128, 1, 1);
                } else if (is_batched and rows >= 2) {
                    metal.q4_metal_set_buf(self.ctx, self.gdn_conv_buf, 0, 0);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_a_buf, 0, 1);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_b_buf, 0, 2);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.a_log.off), 3);
                    metal.q4_metal_set_buf(self.ctx, wb, @intCast(gdn.dt_bias.off), 4);
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[0].?, ssm_layer_off, 5);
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
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[0].?, ssm_layer_off, 5);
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
                    metal.q4_metal_set_buf(self.ctx, self.gdn_ssm_state[0].?, ssm_layer_off, 5);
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
                const kv_mode_u: u32 = @intFromEnum(self.cfg.kv_mode);
                const kv_slot_bytes = self.cfg.kv_mode.slotHeadBytes();
                const kv_layer_off = @as(usize, desc.qsa_idx) * @as(usize, self.cfg.total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_slot_bytes;
                const idx_raw_off = @as(usize, desc.qsa_idx) * ms_slots * @as(usize, self.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
                const idx_blk_off = @as(usize, desc.qsa_idx) * ms_slots * (@as(usize, self.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

                metal.q4_metal_begin(self.ctx, 0);
                const hoist_xs = (rows > 4 and !(self.cfg.exec_mode == .bit_locked and rows <= 8));
                if (hoist_xs) self.encodeXsum(self.sub_in_buf, 0, rows, Arch.hidden_size);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.q_proj, self.qsa_qproj_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.k_proj, self.qsa_kproj_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.v_proj, self.qsa_vproj_buf, 0, rows, hoist_xs);
                self.encodeQmmEx(self.sub_in_buf, 0, qsa.index_qk_proj, self.qsa_idx_qk_buf, 0, rows, hoist_xs);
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
                    .kv_mode = kv_mode_u,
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
                    .kv_mode = kv_mode_u,
                    .flags = base_flags,
                };
                if (kv_mode_u == 0 and !is_batched and rows >= 16 and is_dense_only) {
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
