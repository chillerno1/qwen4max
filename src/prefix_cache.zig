const std = @import("std");
const specs = @import("specs.zig");
const metal = @import("metal.zig");
const ple_mod = @import("ple.zig");
const sched_mod = @import("scheduler.zig");
const dflash2_mod = @import("dflash2.zig");
const engine_mod = @import("engine.zig");

const Arch = specs.Arch;

pub const PrefixEntry = struct {
    tokens: []u32,
    next_token: u32,
    kv_mode: specs.KvCacheMode,
    last_used_tick: u64,

    // Target recurrent & PLE state
    gdn_ssm: []u8, // [30, 32, 128, 128] F32 (~60 MiB)
    gdn_conv: []u8, // [30, 3, 8192] BF16 (~1.41 MiB)
    ple_conv: []u8, // [9, 8192] BF16 (144 KiB)
    ple_history: ple_mod.PleTokenHistory,

    // Target 10-layer paged QSA KV + indexer state
    num_kv_blocks: usize,
    qsa_k: []u8, // [10, num_kv_blocks, 2, 16, slot_bytes]
    qsa_v: []u8,
    qsa_idx_raw: []u8, // [10, P, 128] BF16
    qsa_idx_blk: []u8, // [10, ceil(P/4), 128] BF16

    // Optional DFlash2 5-layer sliding-window KV ring (`[5, 2048, 256] BF16` each)
    has_dflash: bool = false,
    dflash_k: ?[]u8 = null,
    dflash_v: ?[]u8 = null,

    // Optional MTP 1-layer KV + last target HC hidden state + carry
    has_mtp: bool = false,
    mtp_k: ?[]u8 = null,
    mtp_v: ?[]u8 = null,
    mtp_idx_raw: ?[]u8 = null,
    mtp_idx_blk: ?[]u8 = null,
    mtp_last_target_hc: ?[]u8 = null, // [8192] BF16 (row P-1 of target hc_hidden)
    mtp_hc_carry: ?[]u8 = null, // [8192] BF16 (row P-1 of MTP output hc)
    mtp_first_draft_tok: u32 = 0,

    pub fn deinit(self: *PrefixEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.gdn_ssm);
        allocator.free(self.gdn_conv);
        allocator.free(self.ple_conv);
        allocator.free(self.qsa_k);
        allocator.free(self.qsa_v);
        allocator.free(self.qsa_idx_raw);
        allocator.free(self.qsa_idx_blk);
        if (self.dflash_k) |b| allocator.free(b);
        if (self.dflash_v) |b| allocator.free(b);
        if (self.mtp_k) |b| allocator.free(b);
        if (self.mtp_v) |b| allocator.free(b);
        if (self.mtp_idx_raw) |b| allocator.free(b);
        if (self.mtp_idx_blk) |b| allocator.free(b);
        if (self.mtp_last_target_hc) |b| allocator.free(b);
        if (self.mtp_hc_carry) |b| allocator.free(b);
        self.* = undefined;
    }

    pub fn totalBytes(self: *const PrefixEntry) usize {
        var n: usize = self.tokens.len * 4 + self.gdn_ssm.len + self.gdn_conv.len +
            self.ple_conv.len + self.qsa_k.len + self.qsa_v.len +
            self.qsa_idx_raw.len + self.qsa_idx_blk.len;
        if (self.dflash_k) |b| n += b.len;
        if (self.dflash_v) |b| n += b.len;
        if (self.mtp_k) |b| n += b.len;
        if (self.mtp_v) |b| n += b.len;
        if (self.mtp_idx_raw) |b| n += b.len;
        if (self.mtp_idx_blk) |b| n += b.len;
        if (self.mtp_last_target_hc) |b| n += b.len;
        if (self.mtp_hc_carry) |b| n += b.len;
        return n;
    }
};

pub const RestoreResult = struct {
    matched_tokens: usize = 0,
    exact_next_token: ?u32 = null,
};

/// Bounded LRU exact-prefix recurrent + paged-KV state cache (`<50 ms` TTFT on repeated prompts / multi-turn chat!).
pub const PrefixStateCache = struct {
    allocator: std.mem.Allocator,
    max_entries: usize,
    min_prefix_tokens: usize = 16,
    tick: u64 = 0,
    entries: std.ArrayList(PrefixEntry) = .empty,

    pub fn init(allocator: std.mem.Allocator, max_entries: usize) PrefixStateCache {
        return .{
            .allocator = allocator,
            .max_entries = max_entries,
        };
    }

    pub fn deinit(self: *PrefixStateCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
    }

    pub fn count(self: *const PrefixStateCache) usize {
        return self.entries.items.len;
    }

    pub fn totalBytes(self: *const PrefixStateCache) usize {
        var sum: usize = 0;
        for (self.entries.items) |*e| sum += e.totalBytes();
        return sum;
    }

    /// Find the longest cached entry whose full token slice is a prefix of `tokens`.
    pub fn findBestMatch(self: *PrefixStateCache, tokens: []const u32, kv_mode: specs.KvCacheMode, want_dflash: bool, want_mtp: bool) ?usize {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.entries.items, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (want_dflash and !e.has_dflash) continue;
            if (want_mtp and !e.has_mtp) continue;
            if (e.tokens.len > tokens.len) continue;
            if (e.tokens.len <= best_len) continue;
            if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                best_len = e.tokens.len;
                best_idx = idx;
            }
        }
        if (best_idx) |bi| {
            self.tick += 1;
            self.entries.items[bi].last_used_tick = self.tick;
        }
        return best_idx;
    }

    /// Pick an existing entry index to replace in-place (or evict if full):
    /// 1. If a strict prefix of `tokens` exists (same conversation advancing to a longer turn) and either
    ///    it is an incremental extension (`prefix_len * 2 >= tokens.len`) or the cache is at capacity,
    ///    supersede that longest strict-prefix entry in-place so busy multi-turn agents occupy 1 slot
    ///    each and never evict sleeping concurrent conversations!
    /// 2. Otherwise, if at capacity, evict the global LRU entry.
    pub fn chooseVictimIndex(
        entries: []const PrefixEntry,
        max_entries: usize,
        tokens: []const u32,
        kv_mode: specs.KvCacheMode,
        has_dflash: bool,
        has_mtp: bool,
    ) ?usize {
        var best_prefix_idx: ?usize = null;
        var best_prefix_len: usize = 0;
        for (entries, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (e.has_dflash != has_dflash or e.has_mtp != has_mtp) continue;
            if (e.tokens.len >= tokens.len) continue;
            if (e.tokens.len <= best_prefix_len) continue;
            if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                best_prefix_len = e.tokens.len;
                best_prefix_idx = idx;
            }
        }
        if (best_prefix_idx) |pi| {
            if (best_prefix_len * 2 >= tokens.len or entries.len >= max_entries) {
                return pi;
            }
        }
        if (entries.len >= max_entries and entries.len > 0) {
            var victim: usize = 0;
            var min_tick = entries[0].last_used_tick;
            for (entries[1..], 1..) |*e, idx| {
                if (e.last_used_tick < min_tick) {
                    min_tick = e.last_used_tick;
                    victim = idx;
                }
            }
            return victim;
        }
        return null;
    }

    /// Snapshot the full state of `slot_id` (at `seq_len == tokens.len`) into the LRU cache.
    pub fn saveFromSlot(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        slot_id: u16,
        tokens: []const u32,
        next_token: u32,
        last_target_hc_row: ?[]const u8,
    ) !void {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return;
        const slot = &eng.scheduler.slots[slot_id];
        if (slot.seq_len != tokens.len) return;

        // Avoid duplicate snapshot of exact same token sequence
        for (self.entries.items) |*e| {
            if (e.kv_mode == eng.cfg.kv_mode and e.tokens.len == tokens.len and std.mem.eql(u32, e.tokens, tokens)) {
                self.tick += 1;
                e.last_used_tick = self.tick;
                return;
            }
        }

        // Flush pending speculative rollback / DFlash2 context so bank 0 is exact
        eng.flushPendingSpec(slot_id);

        // Supersede same-conversation strict prefix in-place or evict LRU entry if at capacity
        const will_have_dflash = (eng.dflash2 != null);
        const will_have_mtp = (eng.mtp != null and last_target_hc_row != null);
        if (chooseVictimIndex(self.entries.items, self.max_entries, tokens, eng.cfg.kv_mode, will_have_dflash, will_have_mtp)) |victim| {
            self.entries.items[victim].deinit(self.allocator);
            _ = self.entries.swapRemove(victim);
        }

        const P = tokens.len;
        const s: usize = slot_id;
        const ms: usize = eng.cfg.max_slots;
        const kv_slot_bytes = eng.cfg.kv_mode.slotHeadBytes();
        const blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_slot_bytes;
        const num_blks = (P + sched_mod.kv_block_tokens - 1) / sched_mod.kv_block_tokens;
        const num_idx_blks = (P + Arch.indexer_compress_ratio - 1) / Arch.indexer_compress_ratio;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

        const tok_copy = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(tok_copy);
        const gdn_ssm = try self.allocator.alloc(u8, Arch.num_gdn_layers * gdn_slot_bytes);
        errdefer self.allocator.free(gdn_ssm);
        const gdn_conv = try self.allocator.alloc(u8, Arch.num_gdn_layers * gdn_conv_slot_bytes);
        errdefer self.allocator.free(gdn_conv);
        const ple_conv = try self.allocator.alloc(u8, ple_slot_bytes);
        errdefer self.allocator.free(ple_conv);
        const qsa_k = try self.allocator.alloc(u8, Arch.num_qsa_layers * num_blks * blk_bytes);
        errdefer self.allocator.free(qsa_k);
        const qsa_v = try self.allocator.alloc(u8, Arch.num_qsa_layers * num_blks * blk_bytes);
        errdefer self.allocator.free(qsa_v);
        const qsa_idx_raw = try self.allocator.alloc(u8, Arch.num_qsa_layers * P * Arch.indexer_head_dim * 2);
        errdefer self.allocator.free(qsa_idx_raw);
        const qsa_idx_blk = try self.allocator.alloc(u8, Arch.num_qsa_layers * num_idx_blks * Arch.indexer_head_dim * 2);
        errdefer self.allocator.free(qsa_idx_blk);

        // Copy 30 GDN SSM + conv states + 1 PLE conv state from bank 0
        const ssm_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_ssm_state[0].?).?);
        const conv_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_conv_state[0].?).?);
        for (0..Arch.num_gdn_layers) |gi| {
            const off_s = (gi * ms + s) * gdn_slot_bytes;
            @memcpy(gdn_ssm[gi * gdn_slot_bytes .. (gi + 1) * gdn_slot_bytes], ssm_src[off_s .. off_s + gdn_slot_bytes]);
            const off_c = (gi * ms + s) * gdn_conv_slot_bytes;
            @memcpy(gdn_conv[gi * gdn_conv_slot_bytes .. (gi + 1) * gdn_conv_slot_bytes], conv_src[off_c .. off_c + gdn_conv_slot_bytes]);
        }
        const ple_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.ple_conv_state[0].?).?);
        @memcpy(ple_conv, ple_src[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes]);

        // Copy 10 QSA layers paged KV blocks + indexer keys
        const k_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_k_pool).?);
        const v_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_v_pool).?);
        const idx_raw_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_raw_k).?);
        const idx_blk_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_blk_k).?);
        const kv_layer_stride = @as(usize, eng.cfg.total_kv_blocks) * blk_bytes;
        const raw_slot_stride = @as(usize, eng.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const blk_slot_stride = (@as(usize, eng.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;
        const raw_copy_bytes = P * Arch.indexer_head_dim * 2;
        const blk_copy_bytes = num_idx_blks * Arch.indexer_head_dim * 2;

        for (0..Arch.num_qsa_layers) |qi| {
            const layer_k_base = qi * kv_layer_stride;
            for (0..num_blks) |bi| {
                const phys = slot.kv_blocks.items[bi];
                const src_off = layer_k_base + @as(usize, phys) * blk_bytes;
                const dst_off = (qi * num_blks + bi) * blk_bytes;
                @memcpy(qsa_k[dst_off .. dst_off + blk_bytes], k_pool[src_off .. src_off + blk_bytes]);
                @memcpy(qsa_v[dst_off .. dst_off + blk_bytes], v_pool[src_off .. src_off + blk_bytes]);
            }
            const raw_src_off = (qi * ms + s) * raw_slot_stride;
            @memcpy(qsa_idx_raw[qi * raw_copy_bytes .. (qi + 1) * raw_copy_bytes], idx_raw_pool[raw_src_off .. raw_src_off + raw_copy_bytes]);
            const blk_src_off = (qi * ms + s) * blk_slot_stride;
            @memcpy(qsa_idx_blk[qi * blk_copy_bytes .. (qi + 1) * blk_copy_bytes], idx_blk_pool[blk_src_off .. blk_src_off + blk_copy_bytes]);
        }

        self.tick += 1;
        var entry = PrefixEntry{
            .tokens = tok_copy,
            .next_token = next_token,
            .kv_mode = eng.cfg.kv_mode,
            .last_used_tick = self.tick,
            .gdn_ssm = gdn_ssm,
            .gdn_conv = gdn_conv,
            .ple_conv = ple_conv,
            .ple_history = slot.ple_history,
            .num_kv_blocks = num_blks,
            .qsa_k = qsa_k,
            .qsa_v = qsa_v,
            .qsa_idx_raw = qsa_idx_raw,
            .qsa_idx_blk = qsa_idx_blk,
        };
        errdefer entry.deinit(self.allocator);

        // Optional DFlash2 5-layer ring snapshot
        if (eng.dflash2) |*df| {
            const slot_stride = dflash2_mod.DFlash2Arch.window_size * dflash2_mod.DFlash2Arch.kv_dim * 2;
            const layer_stride = @as(usize, df.max_slots) * slot_stride;
            const df_k = try self.allocator.alloc(u8, dflash2_mod.DFlash2Arch.num_layers * slot_stride);
            const df_v = try self.allocator.alloc(u8, dflash2_mod.DFlash2Arch.num_layers * slot_stride);
            const src_k: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(df.k_ring).?);
            const src_v: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(df.v_ring).?);
            for (0..dflash2_mod.DFlash2Arch.num_layers) |l| {
                const src_off = l * layer_stride + s * slot_stride;
                @memcpy(df_k[l * slot_stride .. (l + 1) * slot_stride], src_k[src_off .. src_off + slot_stride]);
                @memcpy(df_v[l * slot_stride .. (l + 1) * slot_stride], src_v[src_off .. src_off + slot_stride]);
            }
            entry.has_dflash = true;
            entry.dflash_k = df_k;
            entry.dflash_v = df_v;
        }

        // Optional MTP 1-layer KV + last target HC hidden snapshot
        if (eng.mtp) |*m| {
            if (last_target_hc_row) |lhc| {
                const mtp_blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
                const mk = try self.allocator.alloc(u8, num_blks * mtp_blk_bytes);
                const mv = try self.allocator.alloc(u8, num_blks * mtp_blk_bytes);
                const mir = try self.allocator.alloc(u8, raw_copy_bytes);
                const mib = try self.allocator.alloc(u8, blk_copy_bytes);
                const mlhc = try self.allocator.dupe(u8, lhc);
                const mcarry = try self.allocator.alloc(u8, Arch.hc_dim * 2);

                const mk_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.k_pool).?);
                const mv_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.v_pool).?);
                for (0..num_blks) |bi| {
                    const phys = slot.kv_blocks.items[bi];
                    const src_off = @as(usize, phys) * mtp_blk_bytes;
                    @memcpy(mk[bi * mtp_blk_bytes .. (bi + 1) * mtp_blk_bytes], mk_pool[src_off .. src_off + mtp_blk_bytes]);
                    @memcpy(mv[bi * mtp_blk_bytes .. (bi + 1) * mtp_blk_bytes], mv_pool[src_off .. src_off + mtp_blk_bytes]);
                }
                const mir_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.idx_raw_k).?);
                const mib_pool: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.idx_blk_k).?);
                @memcpy(mir, mir_pool[s * raw_slot_stride .. s * raw_slot_stride + raw_copy_bytes]);
                @memcpy(mib, mib_pool[s * blk_slot_stride .. s * blk_slot_stride + blk_copy_bytes]);
                const carry_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.hc_carry_buf).?);
                @memcpy(mcarry, carry_src[0 .. Arch.hc_dim * 2]);

                entry.has_mtp = true;
                entry.mtp_k = mk;
                entry.mtp_v = mv;
                entry.mtp_idx_raw = mir;
                entry.mtp_idx_blk = mib;
                entry.mtp_last_target_hc = mlhc;
                entry.mtp_hc_carry = mcarry;
                entry.mtp_first_draft_tok = m.first_draft_tok;
            }
        }

        try self.entries.append(self.allocator, entry);
    }

    /// Restore the longest matching prefix of `tokens` into a freshly acquired `slot_id`.
    /// Returns `matched_tokens` (0 on miss) and `exact_next_token` if `matched_tokens == tokens.len`.
    pub fn restoreToSlot(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        slot_id: u16,
        tokens: []const u32,
    ) !RestoreResult {
        const want_df = (eng.dflash2 != null);
        const want_mtp = (eng.mtp != null);
        const idx = self.findBestMatch(tokens, eng.cfg.kv_mode, want_df, want_mtp) orelse return .{};
        const e = &self.entries.items[idx];
        const P = e.tokens.len;
        const slot = &eng.scheduler.slots[slot_id];

        try eng.scheduler.ensureKvCapacity(slot_id, @intCast(P));
        eng.syncSlotBlockTable(slot_id);

        const s: usize = slot_id;
        const ms: usize = eng.cfg.max_slots;
        const kv_slot_bytes = eng.cfg.kv_mode.slotHeadBytes();
        const blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_slot_bytes;
        const num_blks = e.num_kv_blocks;
        const num_idx_blks = (P + Arch.indexer_compress_ratio - 1) / Arch.indexer_compress_ratio;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

        // Restore 30 GDN SSM + conv states + 1 PLE conv state into bank 0
        const ssm_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_ssm_state[0].?).?);
        const conv_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_conv_state[0].?).?);
        for (0..Arch.num_gdn_layers) |gi| {
            const off_s = (gi * ms + s) * gdn_slot_bytes;
            @memcpy(ssm_dst[off_s .. off_s + gdn_slot_bytes], e.gdn_ssm[gi * gdn_slot_bytes .. (gi + 1) * gdn_slot_bytes]);
            const off_c = (gi * ms + s) * gdn_conv_slot_bytes;
            @memcpy(conv_dst[off_c .. off_c + gdn_conv_slot_bytes], e.gdn_conv[gi * gdn_conv_slot_bytes .. (gi + 1) * gdn_conv_slot_bytes]);
        }
        const ple_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.ple_conv_state[0].?).?);
        @memcpy(ple_dst[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes], e.ple_conv);

        // Restore 10 QSA layers paged KV blocks + indexer keys
        const k_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_k_pool).?);
        const v_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_v_pool).?);
        const idx_raw_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_raw_k).?);
        const idx_blk_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_blk_k).?);
        const kv_layer_stride = @as(usize, eng.cfg.total_kv_blocks) * blk_bytes;
        const raw_slot_stride = @as(usize, eng.cfg.max_seq_len) * Arch.indexer_head_dim * 2;
        const blk_slot_stride = (@as(usize, eng.cfg.max_seq_len) / Arch.indexer_compress_ratio) * Arch.indexer_head_dim * 2;
        const raw_copy_bytes = P * Arch.indexer_head_dim * 2;
        const blk_copy_bytes = num_idx_blks * Arch.indexer_head_dim * 2;

        for (0..Arch.num_qsa_layers) |qi| {
            const layer_k_base = qi * kv_layer_stride;
            for (0..num_blks) |bi| {
                const phys = slot.kv_blocks.items[bi];
                const dst_off = layer_k_base + @as(usize, phys) * blk_bytes;
                const src_off = (qi * num_blks + bi) * blk_bytes;
                @memcpy(k_pool[dst_off .. dst_off + blk_bytes], e.qsa_k[src_off .. src_off + blk_bytes]);
                @memcpy(v_pool[dst_off .. dst_off + blk_bytes], e.qsa_v[src_off .. src_off + blk_bytes]);
            }
            const raw_dst_off = (qi * ms + s) * raw_slot_stride;
            @memcpy(idx_raw_pool[raw_dst_off .. raw_dst_off + raw_copy_bytes], e.qsa_idx_raw[qi * raw_copy_bytes .. (qi + 1) * raw_copy_bytes]);
            const blk_dst_off = (qi * ms + s) * blk_slot_stride;
            @memcpy(idx_blk_pool[blk_dst_off .. blk_dst_off + blk_copy_bytes], e.qsa_idx_blk[qi * blk_copy_bytes .. (qi + 1) * blk_copy_bytes]);
        }

        // Restore DFlash2 ring if attached
        if (eng.dflash2) |*df| {
            if (e.has_dflash) {
                const slot_stride = dflash2_mod.DFlash2Arch.window_size * dflash2_mod.DFlash2Arch.kv_dim * 2;
                const layer_stride = @as(usize, df.max_slots) * slot_stride;
                const dst_k: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(df.k_ring).?);
                const dst_v: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(df.v_ring).?);
                for (0..dflash2_mod.DFlash2Arch.num_layers) |l| {
                    const dst_off = l * layer_stride + s * slot_stride;
                    @memcpy(dst_k[dst_off .. dst_off + slot_stride], e.dflash_k.?[l * slot_stride .. (l + 1) * slot_stride]);
                    @memcpy(dst_v[dst_off .. dst_off + slot_stride], e.dflash_v.?[l * slot_stride .. (l + 1) * slot_stride]);
                }
            }
        }

        // Restore MTP 1-layer KV if attached
        if (eng.mtp) |*m| {
            if (e.has_mtp) {
                const mtp_blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
                const mk_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.k_pool).?);
                const mv_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.v_pool).?);
                for (0..num_blks) |bi| {
                    const phys = slot.kv_blocks.items[bi];
                    const dst_off = @as(usize, phys) * mtp_blk_bytes;
                    @memcpy(mk_pool[dst_off .. dst_off + mtp_blk_bytes], e.mtp_k.?[bi * mtp_blk_bytes .. (bi + 1) * mtp_blk_bytes]);
                    @memcpy(mv_pool[dst_off .. dst_off + mtp_blk_bytes], e.mtp_v.?[bi * mtp_blk_bytes .. (bi + 1) * mtp_blk_bytes]);
                }
                const mir_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.idx_raw_k).?);
                const mib_pool: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.idx_blk_k).?);
                @memcpy(mir_pool[s * raw_slot_stride .. s * raw_slot_stride + raw_copy_bytes], e.mtp_idx_raw.?);
                @memcpy(mib_pool[s * blk_slot_stride .. s * blk_slot_stride + blk_copy_bytes], e.mtp_idx_blk.?);

                if (P == tokens.len) {
                    const carry_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.hc_carry_buf).?);
                    @memcpy(carry_dst[0 .. Arch.hc_dim * 2], e.mtp_hc_carry.?);
                    m.first_draft_tok = e.mtp_first_draft_tok;
                    m.has_first_draft = true;
                    m.pending_extend_len = 0;
                } else {
                    // Rewrite MTP position `P - 1` with `(tokens[P], last_target_hc)` before suffix prefill!
                    eng.patchMtpBoundaryToken(slot_id, @intCast(P - 1), tokens[P], e.mtp_last_target_hc.?);
                }
            }
        }

        slot.ple_history = e.ple_history;
        slot.seq_len = @intCast(P);
        slot.state = if (P == tokens.len) .decode else .prefill;
        eng.slot_state_bank[slot_id] = 0;

        return .{
            .matched_tokens = P,
            .exact_next_token = if (P == tokens.len) e.next_token else null,
        };
    }
};

test "PrefixStateCache supersedes same-conversation strict prefixes without evicting sleeping agents" {
    const allocator = std.testing.allocator;
    var entries: std.ArrayList(PrefixEntry) = .empty;
    defer {
        for (entries.items) |*e| allocator.free(e.tokens);
        entries.deinit(allocator);
    }

    const makeDummy = struct {
        fn mk(alloc: std.mem.Allocator, toks: []const u32, tick: u64) !PrefixEntry {
            return .{
                .tokens = try alloc.dupe(u32, toks),
                .next_token = 0,
                .kv_mode = .q8,
                .last_used_tick = tick,
                .gdn_ssm = &.{},
                .gdn_conv = &.{},
                .ple_conv = &.{},
                .ple_history = .{},
                .num_kv_blocks = 0,
                .qsa_k = &.{},
                .qsa_v = &.{},
                .qsa_idx_raw = &.{},
                .qsa_idx_blk = &.{},
                .has_dflash = true,
            };
        }
    }.mk;

    // 4-slot cache: sleeping parent (agent 0) + 3 active sub-agents (agents 1..3)
    const max_entries: usize = 4;
    var tick: u64 = 1;
    try entries.append(allocator, try makeDummy(allocator, &.{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 }, tick));
    tick += 1;

    var agent_seqs: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty };
    defer for (&agent_seqs) |*s| s.deinit(allocator);
    for (0..3) |a| {
        for (0..10) |k| try agent_seqs[a].append(allocator, @intCast((a + 1) * 1000 + k));
        try entries.append(allocator, try makeDummy(allocator, agent_seqs[a].items, tick));
        tick += 1;
    }

    // Advance all 3 sub-agents by 20 turns each (60 saves total inside a 4-slot cache!)
    for (0..20) |turn| {
        for (0..3) |a| {
            try agent_seqs[a].append(allocator, @intCast(50_000 + turn * 10 + a));
            try agent_seqs[a].append(allocator, @intCast(60_000 + turn * 10 + a));
            if (PrefixStateCache.chooseVictimIndex(entries.items, max_entries, agent_seqs[a].items, .q8, true, false)) |v| {
                allocator.free(entries.items[v].tokens);
                _ = entries.swapRemove(v);
            }
            try entries.append(allocator, try makeDummy(allocator, agent_seqs[a].items, tick));
            tick += 1;
        }
    }

    // Cache stays at 4 entries AND sleeping parent (token 10..19) is STILL intact!
    try std.testing.expectEqual(@as(usize, 4), entries.items.len);
    var found_parent = false;
    for (entries.items) |*e| {
        if (e.tokens.len == 10 and e.tokens[0] == 10 and e.tokens[9] == 19) found_parent = true;
    }
    try std.testing.expect(found_parent);
}
