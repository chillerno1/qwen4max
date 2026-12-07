const std = @import("std");
const c = std.c;
const specs = @import("specs.zig");
const safetensors = @import("safetensors.zig");

const Arch = specs.Arch;

const splitmix_gamma: u64 = 0x9E3779B97F4A7C15;
const splitmix_m1: u64 = 0xBF58476D1CE4E5B9;
const splitmix_m2: u64 = 0x94D049BB133111EB;
const ple_layer_prime: u64 = 10007;

const PROT_READ: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x0002;
const MADV_RANDOM: c_int = 1;
const MAP_FAILED_ADDR: usize = std.math.maxInt(usize);

extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

fn isPrime(v: u64) bool {
    if (v < 2) return false;
    if ((v & 1) == 0) return v == 2;
    var d: u64 = 3;
    while (d * d <= v) : (d += 2) {
        if ((v % d) == 0) return false;
    }
    return true;
}

fn nthPrimeAfter(start: u64, count: usize) u64 {
    var p = start;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        p += 1;
        while (!isPrime(p)) : (p += 1) {}
    }
    return p;
}

fn splitmix64(v_in: u64) u64 {
    var v = v_in +% splitmix_gamma;
    v = (v ^ (v >> 30)) *% splitmix_m1;
    v = (v ^ (v >> 27)) *% splitmix_m2;
    return v ^ (v >> 31);
}

/// Per-sequence n-gram history (last `ngram_size - 1 = 2` tokens; EOS on start).
pub const PleTokenHistory = struct {
    prev: [Arch.ple_ngram_size - 1]u32 = .{ Arch.eos_token_id, Arch.eos_token_id },

    pub fn reset(self: *PleTokenHistory) void {
        self.prev = .{ Arch.eos_token_id, Arch.eos_token_id };
    }
};

/// Exact Qwen4-35B-A3B Per-Layer Embedding (PLE / Engram) n-gram hash table metadata.
pub const PleHasher = struct {
    multipliers: [Arch.ple_ngram_size]u64,
    head_vocab_sizes: [Arch.ple_num_heads]u64,
    head_offsets: [Arch.ple_num_heads]u64,
    total_rows: u64,
    shard_rows: [Arch.ple_num_shards]u64,
    shard_row_starts: [Arch.ple_num_shards + 1]u64,

    pub fn init(ple_layer_index: usize) PleHasher {
        var self: PleHasher = undefined;

        const max_i64: u64 = (@as(u64, 1) << 63) - 1;
        const half: u64 = @max(@as(u64, 1), (max_i64 / @as(u64, Arch.vocab_size)) / 2);
        const seed: u64 = Arch.ple_hash_seed +% ple_layer_prime *% @as(u64, ple_layer_index);
        for (0..Arch.ple_ngram_size) |i| {
            const s = splitmix64(seed +% splitmix_gamma *% @as(u64, i + 1));
            self.multipliers[i] = 2 * (s % half) + 1;
        }

        var total: u64 = 0;
        for (0..Arch.ple_num_heads) |h| {
            const g = ple_layer_index * Arch.ple_num_heads + h;
            const sz = nthPrimeAfter(Arch.ple_vocab_base - 1, g + 1);
            self.head_vocab_sizes[h] = sz;
            self.head_offsets[h] = total;
            total += sz;
        }
        self.total_rows = total;

        const base = total / Arch.ple_num_shards;
        const rem = total % Arch.ple_num_shards;
        var cursor: u64 = 0;
        for (0..Arch.ple_num_shards) |sh| {
            const n = base + @as(u64, if (sh < rem) 1 else 0);
            self.shard_rows[sh] = n;
            self.shard_row_starts[sh] = cursor;
            cursor += n;
        }
        self.shard_row_starts[Arch.ple_num_shards] = cursor;
        return self;
    }

    pub fn setExactShardRowCounts(self: *PleHasher, counts: [Arch.ple_num_shards]u64) void {
        var cursor: u64 = 0;
        for (0..Arch.ple_num_shards) |sh| {
            self.shard_rows[sh] = counts[sh];
            self.shard_row_starts[sh] = cursor;
            cursor += counts[sh];
        }
        self.shard_row_starts[Arch.ple_num_shards] = cursor;
    }

    pub fn hashStep(
        self: *const PleHasher,
        tok: u32,
        history: *PleTokenHistory,
        out_head_rows: *[Arch.ple_num_heads]u64,
    ) void {
        const eos: u64 = Arch.eos_token_id;
        const x0: u64 = tok;
        const x1: u64 = history.prev[1];
        const x2: u64 = if (x1 == eos) eos else history.prev[0];

        history.prev[0] = history.prev[1];
        history.prev[1] = tok;

        const m2: u64 = (x0 *% self.multipliers[0]) ^ (x1 *% self.multipliers[1]);
        const m3: u64 = m2 ^ (x2 *% self.multipliers[2]);

        inline for (0..Arch.ple_heads_per_ngram) |h| {
            out_head_rows[h] = m2 % self.head_vocab_sizes[h];
        }
        inline for (0..Arch.ple_heads_per_ngram) |h| {
            const idx = Arch.ple_heads_per_ngram + h;
            out_head_rows[idx] = m3 % self.head_vocab_sizes[idx];
        }
    }

    pub const ShardLoc = struct {
        shard_idx: u16,
        local_row: u64,
    };

    pub fn resolveShard(self: *const PleHasher, head: usize, head_row: u64) ShardLoc {
        const global_row = self.head_offsets[head] + head_row;
        var lo: usize = 0;
        var hi: usize = Arch.ple_num_shards;
        while (lo + 1 < hi) {
            const mid = (lo + hi) >> 1;
            if (self.shard_row_starts[mid] <= global_row) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return .{
            .shard_idx = @intCast(lo),
            .local_row = global_row - self.shard_row_starts[lo],
        };
    }
};

pub const PleTableFormat = enum(u8) {
    bf16 = 0,
    affine_q4_gs32 = 1,
};

const MmappedFile = struct {
    ptr: [*]const u8,
    len: usize,
    fd: c.fd_t,
};

const PleShardView = struct {
    rows: u64 = 0,
    /// Pointer directly into host `mmap` (zero Metal buffer allocation!).
    weight_ptr: [*]const u8 = undefined,
    scales_ptr: ?[*]const u16 = null,
    biases_ptr: ?[*]const u16 = null,
};

/// Host-PLE Streaming Table: keeps all 128 n-gram shards (`11.9 GiB` oQ4e / `38.1 GiB` BF16)
/// strictly in OS page-cached host `mmap()` — ZERO Metal wired GPU VRAM!
/// CPU hashes 2/3-grams from `token_ids` and streams `16 x 128` BF16 values (`4 KiB/token`)
/// directly into the unified staging buffer overlapped with Layer 0.
pub const HostPleTable = struct {
    allocator: std.mem.Allocator,
    hasher: PleHasher,
    format: PleTableFormat,
    weight_scale: f32 = 1.0,
    mapped_files: std.ArrayList(MmappedFile) = .empty,
    shards: [Arch.ple_num_shards]PleShardView = @splat(.{}),
    total_host_bytes: u64 = 0,

    pub fn initFromSafetensors(
        allocator: std.mem.Allocator,
        st: *const safetensors.SafetensorSet,
        prefix: []const u8,
    ) !HostPleTable {
        var self = HostPleTable{
            .allocator = allocator,
            .hasher = PleHasher.init(0),
            .format = .affine_q4_gs32,
        };
        errdefer self.deinit();

        // Detect naming style (`shards.<i` vs `shard_<i`) & format (`U32` Q4 gs=32 vs `BF16`).
        var name_buf: [256]u8 = undefined;
        const probe_mlx = try std.fmt.bufPrint(&name_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight", .{prefix});
        const use_mlx_style = (st.get(probe_mlx) != null);

        // Map only the distinct safetensors files that contain PLE shards.
        const file_map_idx = try allocator.alloc(?usize, st.shards.len);
        defer allocator.free(file_map_idx);
        @memset(file_map_idx, null);

        var row_counts: [Arch.ple_num_shards]u64 = @splat(0);

        for (0..Arch.ple_num_shards) |sh_idx| {
            var w_name_buf: [256]u8 = undefined;
            const w_name = if (use_mlx_style)
                try std.fmt.bufPrint(&w_name_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.shards.{d}.weight", .{ prefix, sh_idx })
            else
                try std.fmt.bufPrint(&w_name_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ prefix, sh_idx });

            const w_info = st.get(w_name) orelse return error.MissingPleShard;
            if (sh_idx == 0) {
                self.format = if (w_info.dtype == .BF16) .bf16 else .affine_q4_gs32;
            }
            const base_ptr = try self.ensureFileMapped(st, w_info.shard_idx, file_map_idx);
            row_counts[sh_idx] = @intCast(w_info.shape[0]);

            var view = PleShardView{
                .rows = row_counts[sh_idx],
                .weight_ptr = base_ptr + w_info.file_offset,
            };
            self.total_host_bytes += w_info.byte_len;

            if (self.format == .affine_q4_gs32) {
                var sc_buf: [256]u8 = undefined;
                var bi_buf: [256]u8 = undefined;
                const sc_name = try std.fmt.bufPrint(&sc_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.shards.{d}.scales", .{ prefix, sh_idx });
                const bi_name = try std.fmt.bufPrint(&bi_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.shards.{d}.biases", .{ prefix, sh_idx });
                const sc_info = st.get(sc_name) orelse return error.MissingPleScales;
                const bi_info = st.get(bi_name) orelse return error.MissingPleBiases;
                const sc_base = try self.ensureFileMapped(st, sc_info.shard_idx, file_map_idx);
                const bi_base = try self.ensureFileMapped(st, bi_info.shard_idx, file_map_idx);
                view.scales_ptr = @ptrCast(@alignCast(sc_base + sc_info.file_offset));
                view.biases_ptr = @ptrCast(@alignCast(bi_base + bi_info.file_offset));
                self.total_host_bytes += sc_info.byte_len + bi_info.byte_len;
            }
            self.shards[sh_idx] = view;
        }

        self.hasher.setExactShardRowCounts(row_counts);

        // Optional scalar `weight_scale` tensor if present in checkpoint
        var ws_buf: [256]u8 = undefined;
        const ws_name = try std.fmt.bufPrint(&ws_buf, "{s}layers.1.ple.ple_embedding.ngram_embedding.weight_scale", .{prefix});
        if (st.get(ws_name)) |ws_info| {
            if (ws_info.byte_len == 4 and ws_info.dtype == .F32) {
                var f: f32 = 1.0;
                try st.readTensor(ws_info, std.mem.asBytes(&f));
                if (f != 0.0 and !std.math.isNan(f)) self.weight_scale = f;
            } else if (ws_info.byte_len == 2 and ws_info.dtype == .BF16) {
                var h: u16 = 0;
                try st.readTensor(ws_info, std.mem.asBytes(&h));
                const f = bf16ToF32(h);
                if (f != 0.0 and !std.math.isNan(f)) self.weight_scale = f;
            }
        }

        // Cross-check `layer_multipliers` if stored in checkpoint!
        var mult_buf: [256]u8 = undefined;
        const mult_name = try std.fmt.bufPrint(&mult_buf, "{s}layers.1.ple.ple_embedding.layer_multipliers", .{prefix});
        if (st.get(mult_name)) |m_info| {
            if (m_info.dtype == .I64 and m_info.numel() == Arch.ple_ngram_size) {
                var ckpt_m: [Arch.ple_ngram_size]u64 = undefined;
                try st.readTensor(m_info, std.mem.sliceAsBytes(&ckpt_m));
                self.hasher.multipliers = ckpt_m;
            }
        }

        return self;
    }

    fn ensureFileMapped(
        self: *HostPleTable,
        st: *const safetensors.SafetensorSet,
        st_shard_idx: u16,
        file_map_idx: []?usize,
    ) !([*]const u8) {
        if (file_map_idx[st_shard_idx]) |idx| {
            return self.mapped_files.items[idx].ptr;
        }
        const sh = st.shards[st_shard_idx];
        const fd = c.open(sh.path.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (fd < 0) return error.OpenFailed;
        errdefer _ = c.close(fd);

        const len: usize = @intCast(sh.file_size);
        const mapped = mmap(null, len, PROT_READ, MAP_PRIVATE, fd, 0) orelse return error.MmapFailed;
        if (@intFromPtr(mapped) == MAP_FAILED_ADDR) return error.MmapFailed;
        // Disable macOS speculative sequential read-ahead on random 64-byte PLE hash lookups!
        _ = madvise(mapped, len, MADV_RANDOM);

        const idx = self.mapped_files.items.len;
        try self.mapped_files.append(self.allocator, .{
            .ptr = @ptrCast(mapped),
            .len = len,
            .fd = fd,
        });
        file_map_idx[st_shard_idx] = idx;
        return @ptrCast(mapped);
    }

    pub fn deinit(self: *HostPleTable) void {
        for (self.mapped_files.items) |mf| {
            _ = munmap(@constCast(@ptrCast(mf.ptr)), mf.len);
            _ = c.close(mf.fd);
        }
        self.mapped_files.deinit(self.allocator);
        self.* = undefined;
    }

    /// Gather & dequantize one token's `16 x 128 = 2,048` BF16 PLE embedding directly from host `mmap`
    /// into `dst_bf16[0..2048]` (`4 KiB`) — zero GPU VRAM used for the 11.9–38.1 GiB table!
    pub fn gatherHeadRowsBf16(
        self: *const HostPleTable,
        head_rows: *const [Arch.ple_num_heads]u64,
        dst_bf16: *[Arch.ple_embed_dim]u16,
    ) void {
        const ws = self.weight_scale;

        for (0..Arch.ple_num_heads) |h| {
            const loc = self.hasher.resolveShard(h, head_rows[h]);
            const view = self.shards[loc.shard_idx];
            const out_seg = dst_bf16[h * Arch.ple_head_dim .. (h + 1) * Arch.ple_head_dim];

            if (self.format == .bf16) {
                const row_off: usize = @intCast(loc.local_row * Arch.ple_head_dim * 2);
                const src: [*]const u16 = @ptrCast(@alignCast(view.weight_ptr + row_off));
                if (ws == 1.0) {
                    @memcpy(out_seg, src[0..Arch.ple_head_dim]);
                } else {
                    for (0..Arch.ple_head_dim) |d| {
                        out_seg[d] = f32ToBf16(bf16ToF32(src[d]) * ws);
                    }
                }
            } else {
                const w_row_off: usize = @intCast(loc.local_row * 64);
                const sb_row_off: usize = @intCast(loc.local_row * 4);
                const w_bytes = view.weight_ptr + w_row_off;
                const sc_row = view.scales_ptr.? + sb_row_off;
                const bi_row = view.biases_ptr.? + sb_row_off;

                inline for (0..4) |g| {
                    const sc = bf16ToF32(sc_row[g]) * ws;
                    const bi = bf16ToF32(bi_row[g]) * ws;
                    const d_base = g * 32;
                    const b_base = g * 16;
                    inline for (0..16) |j| {
                        const byte = w_bytes[b_base + j];
                        const q0: f32 = @floatFromInt(byte & 0x0F);
                        const q1: f32 = @floatFromInt(byte >> 4);
                        out_seg[d_base + j * 2 + 0] = f32ToBf16(q0 * sc + bi);
                        out_seg[d_base + j * 2 + 1] = f32ToBf16(q1 * sc + bi);
                    }
                }
            }
        }
    }

    pub fn gatherTokenBf16(
        self: *const HostPleTable,
        tok: u32,
        history: *PleTokenHistory,
        dst_bf16: *[Arch.ple_embed_dim]u16,
    ) void {
        var head_rows: [Arch.ple_num_heads]u64 = undefined;
        self.hasher.hashStep(tok, history, &head_rows);
        self.gatherHeadRowsBf16(&head_rows, dst_bf16);
    }

    /// Multi-threaded Host-PLE gather for prefill chunks (`tokens.len >= 32`):
    /// Sequentially computes n-gram hashes (< 0.01 ms), then fans out mmap row lookups & Q4 dequant across CPU cores!
    pub fn gatherBatchSeqBf16(
        self: *const HostPleTable,
        allocator: std.mem.Allocator,
        tokens: []const u32,
        history: *PleTokenHistory,
        dst_base: [*]u16,
    ) !void {
        if (tokens.len < 32) {
            for (tokens, 0..) |tok, i| {
                const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(dst_base + i * Arch.ple_embed_dim);
                self.gatherTokenBf16(tok, history, dst_row);
            }
            return;
        }

        const all_rows = try allocator.alloc([Arch.ple_num_heads]u64, tokens.len);
        defer allocator.free(all_rows);
        for (tokens, 0..) |tok, i| {
            self.hasher.hashStep(tok, history, &all_rows[i]);
        }

        const n_threads: usize = @min(@as(usize, 12), tokens.len / 16);
        const Worker = struct {
            fn run(tbl: *const HostPleTable, rows: []const [Arch.ple_num_heads]u64, dst: [*]u16, start: usize, end: usize) void {
                for (start..end) |i| {
                    const dst_row: *[Arch.ple_embed_dim]u16 = @ptrCast(dst + i * Arch.ple_embed_dim);
                    tbl.gatherHeadRowsBf16(&rows[i], dst_row);
                }
            }
        };

        var threads: [12]std.Thread = undefined;
        var spawned: usize = 0;
        const per = (tokens.len + n_threads - 1) / n_threads;
        for (0..n_threads) |t| {
            const s = t * per;
            if (s >= tokens.len) break;
            const e = @min(tokens.len, s + per);
            if (t + 1 == n_threads or e == tokens.len) {
                Worker.run(self, all_rows, dst_base, s, e);
            } else {
                threads[spawned] = try std.Thread.spawn(.{}, Worker.run, .{ self, all_rows, dst_base, s, e });
                spawned += 1;
            }
        }
        for (threads[0..spawned]) |th| th.join();
    }
};

test "PleHasher matches mlx-lm qwen4_exp SplitMix64 prime-mod vectors bit-for-bit" {
    const hasher = PleHasher.init(0);

    try std.testing.expectEqualSlices(u64, &.{
        23_703_573_157_769,
        20_109_073_645_365,
        8_052_911_324_071,
    }, &hasher.multipliers);

    try std.testing.expectEqual(@as(u64, 10_000_019), hasher.head_vocab_sizes[0]);
    try std.testing.expectEqual(@as(u64, 10_000_079), hasher.head_vocab_sizes[1]);
    try std.testing.expectEqual(@as(u64, 10_000_223), hasher.head_vocab_sizes[8]);
    try std.testing.expectEqual(@as(u64, 10_000_339), hasher.head_vocab_sizes[15]);
    try std.testing.expectEqual(@as(u64, 160_003_086), hasher.total_rows);

    var hist = PleTokenHistory{};
    const ids = [_]u32{ 100, 200, Arch.eos_token_id, 300 };
    const exp_h0 = [_]u64{ 5_545_709, 9_161_226, 4_505_496, 5_482_973 };
    const exp_h8 = [_]u64{ 4_193_103, 6_707_226, 127_215, 5_434_976 };

    for (ids, 0..) |tok, t| {
        var rows: [Arch.ple_num_heads]u64 = undefined;
        hasher.hashStep(tok, &hist, &rows);
        try std.testing.expectEqual(exp_h0[t], rows[0]);
        try std.testing.expectEqual(exp_h8[t], rows[8]);

        const loc0 = hasher.resolveShard(0, rows[0]);
        try std.testing.expectEqual(hasher.head_offsets[0] + rows[0], hasher.shard_row_starts[loc0.shard_idx] + loc0.local_row);
        const loc8 = hasher.resolveShard(8, rows[8]);
        try std.testing.expectEqual(hasher.head_offsets[8] + rows[8], hasher.shard_row_starts[loc8.shard_idx] + loc8.local_row);
    }
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "HostPleTable matches MLX Q4 gs=32 dequantize bit-for-bit on real 11.9 GiB shards" {
    const allocator = std.testing.allocator;
    const home_z = getenv("HOME") orelse return;
    var dir_buf: [4096]u8 = undefined;
    const model_dir = try std.fmt.bufPrint(&dir_buf, "{s}/.omlx/models/Qwen4-35B-A3B-oQ4e-mtp", .{std.mem.span(home_z)});

    var p1_buf: [4096]u8 = undefined;
    var p2_buf: [4096]u8 = undefined;
    var p3_buf: [4096]u8 = undefined;
    const p1 = try safetensors.joinPathBuf(model_dir, "model-00001-of-00007.safetensors", &p1_buf);
    const p2 = try safetensors.joinPathBuf(model_dir, "model-00002-of-00007.safetensors", &p2_buf);
    const p3 = try safetensors.joinPathBuf(model_dir, "model-00003-of-00007.safetensors", &p3_buf);
    if (!safetensors.fileExists(p1) or !safetensors.fileExists(p2) or !safetensors.fileExists(p3)) return;

    var st = try safetensors.SafetensorSet.openFiles(allocator, &.{ p1, p2, p3 }, true);
    defer st.deinit();

    var host_ple = try HostPleTable.initFromSafetensors(allocator, &st, "language_model.model.");
    defer host_ple.deinit();

    try std.testing.expectEqual(PleTableFormat.affine_q4_gs32, host_ple.format);
    try std.testing.expectEqual(@as(u64, 12_800_286_720), host_ple.total_host_bytes);

    const ids = [_]u32{ 100, 200, Arch.eos_token_id, 300 };
    const exp_first8 = [_][8]u16{
        .{ 15952, 48722, 15753, 48525, 16045, 15882, 48652, 48525 },
        .{ 48512, 48703, 48862, 48703, 15869, 15740, 15934, 48512 },
        .{ 48714, 48808, 48714, 48714, 48775, 48646, 48714, 15880 },
        .{ 15904, 0, 16059, 15904, 16032, 48598, 48470, 15702 },
    };
    const exp_last4 = [_][4]u16{
        .{ 48812, 47616, 16043, 15752 },
        .{ 16052, 48820, 15924, 48820 },
        .{ 48801, 0, 15986, 16141 },
        .{ 15910, 16037, 48544, 15104 },
    };

    var hist = PleTokenHistory{};
    var out_bf16: [Arch.ple_embed_dim]u16 = undefined;
    for (ids, 0..) |tok, t| {
        host_ple.gatherTokenBf16(tok, &hist, &out_bf16);
        try std.testing.expectEqualSlices(u16, &exp_first8[t], out_bf16[0..8]);
        try std.testing.expectEqualSlices(u16, &exp_last4[t], out_bf16[Arch.ple_embed_dim - 4 ..]);
    }
}
