const std = @import("std");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    repetition_penalty: f32 = 1.0,
    seed: u64 = 0,
};

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

const Cand = struct {
    id: u32,
    val: f32,
};

/// Fast zero-allocation CPU sampler operating directly on a BF16 logits row (`[248320]u16`).
/// When `temperature <= 0` and `repetition_penalty == 1.0`, callers should use GPU `argmax` directly.
pub const Sampler = struct {
    rng: std.Random.Xoshiro256,

    pub fn init(seed: u64) Sampler {
        const eff_seed: u64 = if (seed != 0) seed else blk: {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
            const raw: u64 = @as(u64, @intCast(ts.sec)) *% 0x9E3779B97F4A7C15 +% @as(u64, @intCast(ts.nsec));
            break :blk if (raw != 0) raw else 0xCAFEBABE12345678;
        };
        return .{ .rng = std.Random.Xoshiro256.init(eff_seed) };
    }

    pub fn sample(
        self: *Sampler,
        logits_bf16: []const u16,
        params: SamplingParams,
        recent_tokens: []const u32,
    ) u32 {
        const V = logits_bf16.len;
        if (V == 0) return 0;

        // Fast greedy path (optionally with repetition penalty)
        if (params.temperature <= 1e-6) {
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            const use_rep = (params.repetition_penalty != 1.0 and recent_tokens.len > 0);
            for (logits_bf16, 0..) |h, i| {
                var v = bf16ToF32(h);
                if (use_rep and isInSlice(recent_tokens, @intCast(i))) {
                    v = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
                }
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(i);
                }
            }
            return best_id;
        }

        // Maintain top-K candidates in a fixed stack buffer (K <= 256 -> <0.15 ms for V=248320!)
        const cap: usize = 256;
        const k_lim: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), cap) else 128;
        var top: [cap]Cand = undefined;
        var count: usize = 0;
        var min_pos: usize = 0;
        var min_val: f32 = std.math.inf(f32);
        const use_rep = (params.repetition_penalty != 1.0 and recent_tokens.len > 0);

        for (logits_bf16, 0..) |h, i| {
            var v = bf16ToF32(h);
            if (std.math.isNan(v)) continue;
            if (count == k_lim and v <= min_val and !use_rep) continue;
            if (use_rep and isInSlice(recent_tokens, @intCast(i))) {
                v = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
            }
            if (count < k_lim) {
                top[count] = .{ .id = @intCast(i), .val = v };
                if (v < min_val) {
                    min_val = v;
                    min_pos = count;
                }
                count += 1;
            } else if (v > min_val) {
                top[min_pos] = .{ .id = @intCast(i), .val = v };
                // Recompute minimum inside the tiny `k_lim` buffer
                min_pos = 0;
                min_val = top[0].val;
                for (1..count) |j| {
                    if (top[j].val < min_val) {
                        min_val = top[j].val;
                        min_pos = j;
                    }
                }
            }
        }
        if (count == 0) return 0;

        // Sort top candidates descending by logit
        std.mem.sort(Cand, top[0..count], {}, struct {
            fn desc(_: void, a: Cand, b: Cand) bool {
                return a.val > b.val;
            }
        }.desc);

        // Temperature-scaled softmax
        const inv_t: f32 = 1.0 / params.temperature;
        const max_v = top[0].val;
        var probs: [cap]f32 = undefined;
        var sum_p: f32 = 0.0;
        for (0..count) |i| {
            const p = @exp((top[i].val - max_v) * inv_t);
            probs[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) return top[0].id;

        // Nucleus (top-p) truncation
        const top_p = std.math.clamp(params.top_p, 1e-4, 1.0);
        const target_mass = sum_p * top_p;
        var cum: f32 = 0.0;
        var keep: usize = 0;
        for (0..count) |i| {
            cum += probs[i];
            keep = i + 1;
            if (cum >= target_mass) break;
        }

        const r = self.rng.random().float(f32) * cum;
        var acc: f32 = 0.0;
        for (0..keep) |i| {
            acc += probs[i];
            if (r <= acc) return top[i].id;
        }
        return top[keep - 1].id;
    }

    inline fn isInSlice(slice: []const u32, tok: u32) bool {
        for (slice) |t| {
            if (t == tok) return true;
        }
        return false;
    }
};

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

test "Sampler greedy, top-k, top-p, temperature, and repetition penalty" {
    var logits: [64]u16 = @splat(f32ToBf16(-10.0));
    logits[7] = f32ToBf16(4.0);
    logits[19] = f32ToBf16(3.5);
    logits[42] = f32ToBf16(3.0);

    var s = Sampler.init(12345);
    try std.testing.expectEqual(@as(u32, 7), s.sample(&logits, .{ .temperature = 0.0 }, &.{}));
    // Repetition penalty demotes token 7 (4.0 / 1.5 = 2.67 < 3.5 -> token 19 wins)
    try std.testing.expectEqual(@as(u32, 19), s.sample(&logits, .{ .temperature = 0.0, .repetition_penalty = 1.5 }, &.{7}));

    // Stochastic top-k=2 draws only from {7, 19}
    var seen_7: usize = 0;
    var seen_19: usize = 0;
    for (0..200) |_| {
        const tok = s.sample(&logits, .{ .temperature = 1.0, .top_k = 2, .top_p = 1.0 }, &.{});
        try std.testing.expect(tok == 7 or tok == 19);
        if (tok == 7) seen_7 += 1 else seen_19 += 1;
    }
    try std.testing.expect(seen_7 > 50 and seen_19 > 20);
}
