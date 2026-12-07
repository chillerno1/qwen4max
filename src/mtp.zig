const std = @import("std");
const metal = @import("metal.zig");
const safetensors = @import("safetensors.zig");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const sched_mod = @import("scheduler.zig");

const Arch = specs.Arch;
const tensor_align: usize = 256;

inline fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

pub const MtpWeights = struct {
    gpu_buf: *metal.Q4MetalBuf,
    total_bytes: usize,

    pre_fc_norm_embedding: weights_mod.TensorSliceRef, // [2048] BF16 (1+w folded)
    pre_fc_norm_hidden: weights_mod.TensorSliceRef, // [8192] BF16 (1+w folded)
    fc_embedding: weights_mod.QuantLinearRef, // [2048, 2048]
    fc_hidden: weights_mod.QuantLinearRef, // [2048, 2048]

    attn_hc: weights_mod.HyperConnRef,
    qsa: weights_mod.QsaLayerRef,
    mlp_hc: weights_mod.HyperConnRef,
    moe: weights_mod.MoeLayerRef,
    final_hc: weights_mod.HyperConnRef,

    const QuantDet = struct {
        mode: u32,
        group_size: u32,
        w_info: *const safetensors.TensorInfo,
        sc_info: ?*const safetensors.TensorInfo = null,
        bi_info: ?*const safetensors.TensorInfo = null,
    };

    fn detectQuantLinear(st: *const safetensors.SafetensorSet, base_name: []const u8, in_dim: u32) !QuantDet {
        var b0: [256]u8 = undefined;
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&b0, "{s}.weight", .{base_name});
        const sc_name = try std.fmt.bufPrint(&b1, "{s}.scales", .{base_name});
        const bi_name = try std.fmt.bufPrint(&b2, "{s}.biases", .{base_name});
        const w_info = st.get(w_name) orelse return error.MissingMtpTensor;
        const sc_info = st.get(sc_name);
        const bi_info = st.get(bi_name);
        if (sc_info == null) {
            return .{ .mode = 0, .group_size = 64, .w_info = w_info };
        }
        const sci = sc_info.?;
        const last_sc: u32 = @intCast(sci.shape[sci.ndim - 1]);
        const gs: u32 = in_dim / last_sc;
        const last_w: u32 = @intCast(w_info.shape[w_info.ndim - 1]);
        const mode: u32 = if (last_w == in_dim / 4)
            (if (gs == 128) @as(u32, 3) else @as(u32, 2))
        else if (last_w == in_dim / 8)
            5
        else if (last_w * 32 == in_dim * 6)
            4
        else
            return error.UnsupportedMtpQuantMode;
        return .{
            .mode = mode,
            .group_size = gs,
            .w_info = w_info,
            .sc_info = sci,
            .bi_info = bi_info orelse return error.MissingMtpBiases,
        };
    }

    const MemWriter = struct {
        base: ?[*]u8, // null during sizing pass, non-null during write pass
        cursor: usize = 0,

        fn allocSlice(self: *MemWriter, len: usize) weights_mod.TensorSliceRef {
            self.cursor = alignUp(self.cursor, tensor_align);
            const off = self.cursor;
            self.cursor += len;
            return .{ .off = off, .len = len };
        }

        fn copyRaw(self: *MemWriter, st: *const safetensors.SafetensorSet, info: *const safetensors.TensorInfo) !weights_mod.TensorSliceRef {
            const ref = self.allocSlice(info.byte_len);
            if (self.base) |b| {
                try st.readTensor(info, b[ref.off .. ref.off + ref.len]);
            }
            return ref;
        }

        fn copyNormBf16(self: *MemWriter, st: *const safetensors.SafetensorSet, name: []const u8, add_one: bool) !weights_mod.TensorSliceRef {
            const info = st.get(name) orelse return error.MissingMtpTensor;
            const n = info.numel();
            const ref = self.allocSlice(n * 2);
            if (self.base) |b| {
                const dst_bytes = b[ref.off .. ref.off + ref.len];
                if (info.dtype == .BF16) {
                    try st.readTensor(info, dst_bytes);
                    if (add_one) {
                        const u16p: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
                        for (0..n) |i| u16p[i] = f32ToBf16(bf16ToF32(u16p[i]) + 1.0);
                    }
                } else {
                    return error.UnsupportedMtpNormDtype;
                }
            }
            return ref;
        }

        fn copyLinear(self: *MemWriter, st: *const safetensors.SafetensorSet, base_name: []const u8, out_dim: u32, in_dim: u32) !weights_mod.QuantLinearRef {
            const d = try detectQuantLinear(st, base_name, in_dim);
            const w_ref = try self.copyRaw(st, d.w_info);
            var out = weights_mod.QuantLinearRef{
                .mode = d.mode,
                .group_size = d.group_size,
                .out_dim = out_dim,
                .in_dim = in_dim,
                .w_off = w_ref.off,
                .w_len = w_ref.len,
            };
            if (d.sc_info) |sci| {
                const sc_ref = try self.copyRaw(st, sci);
                const bi_ref = try self.copyRaw(st, d.bi_info.?);
                out.sc_off = sc_ref.off;
                out.sc_len = sc_ref.len;
                out.bi_off = bi_ref.off;
                out.bi_len = bi_ref.len;
            }
            return out;
        }

        fn copyFusedVertical(
            self: *MemWriter,
            st: *const safetensors.SafetensorSet,
            base1: []const u8,
            n1: u32,
            base2: []const u8,
            n2: u32,
            in_dim: u32,
        ) !weights_mod.QuantLinearRef {
            const d1 = try detectQuantLinear(st, base1, in_dim);
            const d2 = try detectQuantLinear(st, base2, in_dim);
            if (d1.mode != d2.mode or d1.group_size != d2.group_size) return error.MismatchedFusionModes;

            const w_tot = d1.w_info.byte_len + d2.w_info.byte_len;
            const w_ref = self.allocSlice(w_tot);
            if (self.base) |b| {
                try st.readTensor(d1.w_info, b[w_ref.off .. w_ref.off + d1.w_info.byte_len]);
                try st.readTensor(d2.w_info, b[w_ref.off + d1.w_info.byte_len .. w_ref.off + w_tot]);
            }
            var out = weights_mod.QuantLinearRef{
                .mode = d1.mode,
                .group_size = d1.group_size,
                .out_dim = n1 + n2,
                .in_dim = in_dim,
                .w_off = w_ref.off,
                .w_len = w_ref.len,
            };
            if (d1.sc_info) |sc1| {
                const sc2 = d2.sc_info.?;
                const sc_tot = sc1.byte_len + sc2.byte_len;
                const sc_ref = self.allocSlice(sc_tot);
                if (self.base) |b| {
                    try st.readTensor(sc1, b[sc_ref.off .. sc_ref.off + sc1.byte_len]);
                    try st.readTensor(sc2, b[sc_ref.off + sc1.byte_len .. sc_ref.off + sc_tot]);
                }
                const bi1 = d1.bi_info.?;
                const bi2 = d2.bi_info.?;
                const bi_tot = bi1.byte_len + bi2.byte_len;
                const bi_ref = self.allocSlice(bi_tot);
                if (self.base) |b| {
                    try st.readTensor(bi1, b[bi_ref.off .. bi_ref.off + bi1.byte_len]);
                    try st.readTensor(bi2, b[bi_ref.off + bi1.byte_len .. bi_ref.off + bi_tot]);
                }
                out.sc_off = sc_ref.off;
                out.sc_len = sc_ref.len;
                out.bi_off = bi_ref.off;
                out.bi_len = bi_ref.len;
            }
            return out;
        }

        fn copyFusedExpertsW13(self: *MemWriter, allocator: std.mem.Allocator, st: *const safetensors.SafetensorSet) !weights_mod.QuantLinearRef {
            const g_base = "mtp.layers.0.mlp.switch_mlp.gate_proj";
            const u_base = "mtp.layers.0.mlp.switch_mlp.up_proj";
            const dg = try detectQuantLinear(st, g_base, Arch.hidden_size);
            const du = try detectQuantLinear(st, u_base, Arch.hidden_size);
            if (dg.mode != du.mode or dg.group_size != du.group_size) return error.MismatchedFusionModes;

            const E = Arch.num_experts;
            const w_tot = dg.w_info.byte_len + du.w_info.byte_len;
            const w_ref = self.allocSlice(w_tot);
            if (self.base) |b| {
                const g_tmp = try allocator.alloc(u8, dg.w_info.byte_len);
                defer allocator.free(g_tmp);
                const u_tmp = try allocator.alloc(u8, du.w_info.byte_len);
                defer allocator.free(u_tmp);
                try st.readTensor(dg.w_info, g_tmp);
                try st.readTensor(du.w_info, u_tmp);
                const per_g = dg.w_info.byte_len / E;
                const per_u = du.w_info.byte_len / E;
                for (0..E) |e| {
                    const d_off = w_ref.off + e * (per_g + per_u);
                    @memcpy(b[d_off .. d_off + per_g], g_tmp[e * per_g .. (e + 1) * per_g]);
                    @memcpy(b[d_off + per_g .. d_off + per_g + per_u], u_tmp[e * per_u .. (e + 1) * per_u]);
                }
            }

            var out = weights_mod.QuantLinearRef{
                .mode = dg.mode,
                .group_size = dg.group_size,
                .out_dim = @intCast(E * Arch.moe_gate_up_out),
                .in_dim = Arch.hidden_size,
                .w_off = w_ref.off,
                .w_len = w_ref.len,
            };
            if (dg.sc_info) |scg| {
                const scu = du.sc_info.?;
                const sc_tot = scg.byte_len + scu.byte_len;
                const sc_ref = self.allocSlice(sc_tot);
                if (self.base) |b| {
                    const g_tmp = try allocator.alloc(u8, scg.byte_len);
                    defer allocator.free(g_tmp);
                    const u_tmp = try allocator.alloc(u8, scu.byte_len);
                    defer allocator.free(u_tmp);
                    try st.readTensor(scg, g_tmp);
                    try st.readTensor(scu, u_tmp);
                    const per_g = scg.byte_len / E;
                    const per_u = scu.byte_len / E;
                    for (0..E) |e| {
                        const d_off = sc_ref.off + e * (per_g + per_u);
                        @memcpy(b[d_off .. d_off + per_g], g_tmp[e * per_g .. (e + 1) * per_g]);
                        @memcpy(b[d_off + per_g .. d_off + per_g + per_u], u_tmp[e * per_u .. (e + 1) * per_u]);
                    }
                }
                const big = dg.bi_info.?;
                const biu = du.bi_info.?;
                const bi_tot = big.byte_len + biu.byte_len;
                const bi_ref = self.allocSlice(bi_tot);
                if (self.base) |b| {
                    const g_tmp = try allocator.alloc(u8, big.byte_len);
                    defer allocator.free(g_tmp);
                    const u_tmp = try allocator.alloc(u8, biu.byte_len);
                    defer allocator.free(u_tmp);
                    try st.readTensor(big, g_tmp);
                    try st.readTensor(biu, u_tmp);
                    const per_g = big.byte_len / E;
                    const per_u = biu.byte_len / E;
                    for (0..E) |e| {
                        const d_off = bi_ref.off + e * (per_g + per_u);
                        @memcpy(b[d_off .. d_off + per_g], g_tmp[e * per_g .. (e + 1) * per_g]);
                        @memcpy(b[d_off + per_g .. d_off + per_g + per_u], u_tmp[e * per_u .. (e + 1) * per_u]);
                    }
                }
                out.sc_off = sc_ref.off;
                out.sc_len = sc_ref.len;
                out.bi_off = bi_ref.off;
                out.bi_len = bi_ref.len;
            }
            return out;
        }
    };

    fn populate(w: *MemWriter, allocator: std.mem.Allocator, st: *const safetensors.SafetensorSet, fold_one: bool) !MtpWeights {
        var out: MtpWeights = undefined;
        out.pre_fc_norm_embedding = try w.copyNormBf16(st, "mtp.pre_fc_norm_embedding.weight", fold_one);
        out.pre_fc_norm_hidden = try w.copyNormBf16(st, "mtp.pre_fc_norm_hidden.weight", fold_one);
        out.fc_embedding = try w.copyLinear(st, "mtp.fc_embedding", Arch.hidden_size, Arch.hidden_size);
        out.fc_hidden = try w.copyLinear(st, "mtp.fc_hidden", Arch.hidden_size, Arch.hidden_size);

        out.attn_hc = .{
            .hc_norm = try w.copyNormBf16(st, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", fold_one),
            .down = try w.copyFusedVertical(
                st,
                "mtp.layers.0.attn_hyper_connection.input_mix_weight_down",
                Arch.hc_lowrank,
                "mtp.layers.0.attn_hyper_connection.block_inject_weight",
                Arch.hc_count,
                Arch.hc_dim,
            ),
            .up = try w.copyLinear(st, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up", Arch.hc_dim, Arch.hc_lowrank),
        };
        out.qsa = .{
            .q_proj = try w.copyLinear(st, "mtp.layers.0.self_attn.q_proj", Arch.qsa_q_dim * 2, Arch.hidden_size),
            .k_proj = try w.copyLinear(st, "mtp.layers.0.self_attn.k_proj", Arch.qsa_kv_dim, Arch.hidden_size),
            .v_proj = try w.copyLinear(st, "mtp.layers.0.self_attn.v_proj", Arch.qsa_kv_dim, Arch.hidden_size),
            .o_proj = try w.copyLinear(st, "mtp.layers.0.self_attn.o_proj", Arch.hidden_size, Arch.qsa_q_dim),
            .q_norm = try w.copyNormBf16(st, "mtp.layers.0.self_attn.q_norm.weight", fold_one),
            .k_norm = try w.copyNormBf16(st, "mtp.layers.0.self_attn.k_norm.weight", fold_one),
            .index_qk_proj = try w.copyLinear(st, "mtp.layers.0.self_attn.indexer.index_qk_proj", Arch.indexer_proj_out, Arch.hidden_size),
            .idx_q_ln = try w.copyNormBf16(st, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", fold_one),
            .idx_k_ln = try w.copyNormBf16(st, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", fold_one),
        };
        out.mlp_hc = .{
            .hc_norm = try w.copyNormBf16(st, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", fold_one),
            .down = try w.copyFusedVertical(
                st,
                "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",
                Arch.hc_lowrank,
                "mtp.layers.0.mlp_hyper_connection.block_inject_weight",
                Arch.hc_count,
                Arch.hc_dim,
            ),
            .up = try w.copyLinear(st, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", Arch.hc_dim, Arch.hc_lowrank),
        };
        out.moe = .{
            .router_w = try w.copyNormBf16(st, "mtp.layers.0.mlp.gate.weight", false),
            .w13 = try w.copyFusedExpertsW13(allocator, st),
            .w2 = try w.copyLinear(st, "mtp.layers.0.mlp.switch_mlp.down_proj", Arch.num_experts * Arch.hidden_size, Arch.moe_intermediate_size),
            .shared_gate = try w.copyLinear(st, "mtp.layers.0.mlp.shared_expert.gate_proj", Arch.shared_expert_intermediate_size, Arch.hidden_size),
            .shared_up = try w.copyLinear(st, "mtp.layers.0.mlp.shared_expert.up_proj", Arch.shared_expert_intermediate_size, Arch.hidden_size),
            .shared_down = try w.copyLinear(st, "mtp.layers.0.mlp.shared_expert.down_proj", Arch.hidden_size, Arch.shared_expert_intermediate_size),
            .shared_expert_gate = try w.copyLinear(st, "mtp.layers.0.mlp.shared_expert_gate", 1, Arch.hidden_size),
        };
        out.final_hc = .{
            .hc_norm = try w.copyNormBf16(st, "mtp.hyper_connection_mixer.hc_norm.weight", fold_one),
            .down = try w.copyLinear(st, "mtp.hyper_connection_mixer.input_mix_weight_down", Arch.hc_lowrank, Arch.hc_dim),
            .up = try w.copyLinear(st, "mtp.hyper_connection_mixer.input_mix_weight_up", Arch.hc_dim, Arch.hc_lowrank),
        };
        return out;
    }

    pub fn load(allocator: std.mem.Allocator, ctx: *metal.Q4MetalCtx, model_dir: []const u8) !MtpWeights {
        var st = try safetensors.SafetensorSet.openModelDir(allocator, model_dir, true);
        defer st.deinit();

        if (st.get("mtp.pre_fc_norm_embedding.weight") == null) return error.MtpHeadNotFound;

        // Same GemmaRMSNorm 1+w detection as `weights.zig`
        var fold_one = false;
        for (st.tensors.items) |t| {
            if (std.mem.startsWith(u8, t.name, "model.language_model.") or
                (std.mem.startsWith(u8, t.name, "language_model.") and std.mem.indexOf(u8, t.name, ".ngram_embedding.shards.") != null))
            {
                fold_one = true;
                break;
            }
        }

        // Pass 1: sizing
        var sizing = MemWriter{ .base = null };
        _ = try populate(&sizing, allocator, &st, fold_one);
        const total_bytes = alignUp(sizing.cursor, 4096);

        const gpu_buf = metal.q4_metal_alloc_shared(ctx, total_bytes) orelse return error.MetalAllocFailed;
        errdefer metal.q4_metal_buf_free(gpu_buf);
        const dst_ptr: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(gpu_buf).?);
        @memset(dst_ptr[0..total_bytes], 0);

        // Pass 2: materialize into unified Metal buffer
        var writer = MemWriter{ .base = dst_ptr };
        var out = try populate(&writer, allocator, &st, fold_one);
        out.gpu_buf = gpu_buf;
        out.total_bytes = total_bytes;
        return out;
    }

    pub fn deinit(self: *MtpWeights) void {
        metal.q4_metal_buf_free(self.gpu_buf);
    }
};

pub const MtpState = struct {
    weights: MtpWeights,
    // 1-layer paged QSA KV pool (reuses Engine's `block_tables`!)
    k_pool: *metal.Q4MetalBuf, // [total_kv_blocks, 2, 16, 256] BF16
    v_pool: *metal.Q4MetalBuf, // [total_kv_blocks, 2, 16, 256] BF16
    idx_raw_k: *metal.Q4MetalBuf, // [max_slots, max_seq_len, 128] BF16
    idx_blk_k: *metal.Q4MetalBuf, // [max_slots, max_seq_len/4, 128] BF16

    // MTP fusion & single-CB autoregressive draft scratch
    emb_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16
    emb_fc_buf: *metal.Q4MetalBuf, // [max_rows, 2048] BF16
    hc_carry_buf: *metal.Q4MetalBuf, // [1, 8192] BF16
    draft_toks_buf: *metal.Q4MetalBuf, // [8] U32
    step_pos_buf: *metal.Q4MetalBuf, // [8] U32
    step_slot_buf: *metal.Q4MetalBuf, // [8] U32

    // Pending committed target tokens & hidden states to extend MTP KV before next draft!
    pending_extend_len: u32 = 0,
    pending_extend_pos: u32 = 0,
    pending_extend_slot: u16 = 0,
    pending_extend_toks: [8]u32 = @splat(0),
    has_first_draft: bool = false,
    first_draft_tok: u32 = 0,
    pos_offset: i32 = 0, // 0 => pos = [0..L-1] (standard SGLang MTP); 1 => [1..L]

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *metal.Q4MetalCtx,
        model_dir: []const u8,
        max_slots: u16,
        max_seq_len: u32,
        total_kv_blocks: u32,
        max_rows: u32,
    ) !MtpState {
        var w = try MtpWeights.load(allocator, ctx, model_dir);
        errdefer w.deinit();

        const ms: usize = max_slots;
        const mr: usize = max_rows;
        const kv_bytes = @as(usize, total_kv_blocks) * Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
        const idx_raw_bytes = ms * @as(usize, max_seq_len) * Arch.indexer_head_dim * 2;
        const idx_blk_bytes = ms * (@as(usize, max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;

        return .{
            .weights = w,
            .k_pool = try allocShared(ctx, kv_bytes),
            .v_pool = try allocShared(ctx, kv_bytes),
            .idx_raw_k = try allocZero(ctx, idx_raw_bytes),
            .idx_blk_k = try allocZero(ctx, idx_blk_bytes),
            .emb_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),
            .emb_fc_buf = try allocShared(ctx, mr * Arch.hidden_size * 2),
            .hc_carry_buf = try allocShared(ctx, Arch.hc_dim * 2),
            .draft_toks_buf = try allocShared(ctx, 8 * 4),
            .step_pos_buf = try allocShared(ctx, 8 * 4),
            .step_slot_buf = try allocShared(ctx, 8 * 4),
        };
    }

    pub fn deinit(self: *MtpState) void {
        const bufs = [_]*metal.Q4MetalBuf{
            self.k_pool,      self.v_pool,        self.idx_raw_k,  self.idx_blk_k,
            self.emb_buf,     self.emb_fc_buf,    self.hc_carry_buf, self.draft_toks_buf,
            self.step_pos_buf, self.step_slot_buf,
        };
        for (bufs) |b| metal.q4_metal_buf_free(b);
        self.weights.deinit();
    }

    pub fn resetPending(self: *MtpState) void {
        self.pending_extend_len = 0;
        self.has_first_draft = false;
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
};
