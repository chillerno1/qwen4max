const std = @import("std");
const specs = @import("specs.zig");

const Arch = specs.Arch;

const splitmix_gamma: u64 = 0x9E3779B97F4A7C15;
const splitmix_m1: u64 = 0xBF58476D1CE4E5B9;
const splitmix_m2: u64 = 0x94D049BB133111EB;
const ple_layer_prime: u64 = 10007;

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
/// Because lookups depend ONLY on `token_ids`, CPU gathers `16 x 128` BF16 values (`4 KiB/token`)
/// directly from host `mmap` (zero Metal buffer allocation, zero GPU wired VRAM!) overlapped with Layer 0.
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

        // Even shard partition matching `split_ngram_parts = 128` (exact checkpoint overrides applied on load).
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

    /// Compute the 16 per-head row indices (0..head_vocab_sizes[h]-1) for one token step
    /// and advance `history` in place (`_shift_right_ignore_eos` semantics).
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

    /// Resolve `(head, head_row)` to `(shard_idx, local_row)` across the 128 PLE shards.
    pub fn resolveShard(self: *const PleHasher, head: usize, head_row: u64) ShardLoc {
        const global_row = self.head_offsets[head] + head_row;
        // Binary search in `shard_row_starts` (only 7 iterations for 128 shards).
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

        // Verify shard resolution round-trips cleanly.
        const loc0 = hasher.resolveShard(0, rows[0]);
        try std.testing.expectEqual(hasher.head_offsets[0] + rows[0], hasher.shard_row_starts[loc0.shard_idx] + loc0.local_row);
        const loc8 = hasher.resolveShard(8, rows[8]);
        try std.testing.expectEqual(hasher.head_offsets[8] + rows[8], hasher.shard_row_starts[loc8.shard_idx] + loc8.local_row);
    }
}
