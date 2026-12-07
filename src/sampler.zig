const std = @import("std");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    repetition_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    seed: u64 = 0,
};

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

const Cand = struct {
    id: u32,
    val: f32,
};

pub const VerifyResult = struct {
    accepted: bool,
    token: u32,
};

/// Fast zero-allocation CPU sampler operating directly on a BF16 logits row (`[248320]u16`).
/// Supports greedy argmax, temperature, top-k, nucleus (top-p), repetition & presence penalties,
/// and exact zero-bias speculative rejection sampling (`verifyDraftToken`).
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

    pub fn isGreedy(params: SamplingParams) bool {
        return params.temperature <= 1e-6 and params.repetition_penalty == 1.0 and params.presence_penalty == 0.0;
    }

    const DistCap: usize = 256;
    const FilteredDist = struct {
        top: [DistCap]Cand = undefined,
        probs: [DistCap]f32 = undefined,
        keep: usize = 0,
        cum: f32 = 0.0,
    };

    inline fn applyPenalties(v_in: f32, params: SamplingParams) f32 {
        var v = v_in;
        if (params.repetition_penalty != 1.0) {
            v = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
        }
        if (params.presence_penalty != 0.0) {
            v -= params.presence_penalty;
        }
        return v;
    }

    fn buildFilteredDist(
        logits_bf16: []const u16,
        params: SamplingParams,
        recent_tokens: []const u32,
    ) FilteredDist {
        var dist = FilteredDist{};
        const k_lim: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), DistCap) else 128;
        var count: usize = 0;
        var min_pos: usize = 0;
        var min_val: f32 = std.math.inf(f32);
        const use_pen = ((params.repetition_penalty != 1.0 or params.presence_penalty != 0.0) and recent_tokens.len > 0);
        // When penalties can only decrease logits (rep >= 1.0 and pres >= 0.0), any raw logit <= min_val can skip the recent-token check!
        const pen_only_lowers = (params.repetition_penalty >= 1.0 and params.presence_penalty >= 0.0);

        for (logits_bf16, 0..) |h, i| {
            var v = bf16ToF32(h);
            if (std.math.isNan(v)) continue;
            if (count == k_lim and v <= min_val and (!use_pen or pen_only_lowers)) continue;
            if (use_pen and isInSlice(recent_tokens, @intCast(i))) {
                v = applyPenalties(v, params);
            }
            if (count < k_lim) {
                dist.top[count] = .{ .id = @intCast(i), .val = v };
                if (v < min_val) {
                    min_val = v;
                    min_pos = count;
                }
                count += 1;
            } else if (v > min_val) {
                dist.top[min_pos] = .{ .id = @intCast(i), .val = v };
                min_pos = 0;
                min_val = dist.top[0].val;
                for (1..count) |j| {
                    if (dist.top[j].val < min_val) {
                        min_val = dist.top[j].val;
                        min_pos = j;
                    }
                }
            }
        }
        if (count == 0) return dist;

        std.mem.sort(Cand, dist.top[0..count], {}, struct {
            fn desc(_: void, a: Cand, b: Cand) bool {
                return a.val > b.val;
            }
        }.desc);

        const inv_t: f32 = 1.0 / params.temperature;
        const max_v = dist.top[0].val;
        var sum_p: f32 = 0.0;
        for (0..count) |i| {
            const p = @exp((dist.top[i].val - max_v) * inv_t);
            dist.probs[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            dist.probs[0] = 1.0;
            dist.keep = 1;
            dist.cum = 1.0;
            return dist;
        }

        const top_p = std.math.clamp(params.top_p, 1e-4, 1.0);
        const target_mass = sum_p * top_p;
        var cum: f32 = 0.0;
        var keep: usize = 0;
        for (0..count) |i| {
            cum += dist.probs[i];
            keep = i + 1;
            if (cum >= target_mass) break;
        }
        dist.keep = keep;
        dist.cum = cum;
        return dist;
    }

    pub fn sample(
        self: *Sampler,
        logits_bf16: []const u16,
        params: SamplingParams,
        recent_tokens: []const u32,
    ) u32 {
        const V = logits_bf16.len;
        if (V == 0) return 0;

        // Fast greedy path (optionally with repetition / presence penalty)
        if (params.temperature <= 1e-6) {
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            const use_pen = ((params.repetition_penalty != 1.0 or params.presence_penalty != 0.0) and recent_tokens.len > 0);
            const pen_only_lowers = (params.repetition_penalty >= 1.0 and params.presence_penalty >= 0.0);
            for (logits_bf16, 0..) |h, i| {
                var v = bf16ToF32(h);
                if (v <= best_v and (!use_pen or pen_only_lowers)) continue;
                if (use_pen and isInSlice(recent_tokens, @intCast(i))) {
                    v = applyPenalties(v, params);
                }
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(i);
                }
            }
            return best_id;
        }

        const dist = buildFilteredDist(logits_bf16, params, recent_tokens);
        if (dist.keep == 0) return 0;

        const r = self.rng.random().float(f32) * dist.cum;
        var acc: f32 = 0.0;
        for (0..dist.keep) |i| {
            acc += dist.probs[i];
            if (r <= acc) return dist.top[i].id;
        }
        return dist.top[dist.keep - 1].id;
    }

    /// Exact zero-bias speculative verification for deterministic draft token `draft_tok` against
    /// target distribution `p` (Leviathan et al.):
    /// - Accepts `draft_tok` with probability `p(draft_tok)`.
    /// - On rejection, samples from exact residual `p'(x) = p(x) / (1 - p(draft_tok))` for `x != draft_tok`.
    /// Provably preserves `P(out = x) == p(x)` for every token `x` in vocabulary!
    pub fn verifyDraftToken(
        self: *Sampler,
        logits_bf16: []const u16,
        params: SamplingParams,
        recent_tokens: []const u32,
        draft_tok: u32,
    ) VerifyResult {
        if (params.temperature <= 1e-6) {
            const best = self.sample(logits_bf16, params, recent_tokens);
            return .{ .accepted = (best == draft_tok), .token = best };
        }

        const dist = buildFilteredDist(logits_bf16, params, recent_tokens);
        if (dist.keep == 0) return .{ .accepted = (draft_tok == 0), .token = 0 };

        var draft_idx: ?usize = null;
        var p_draft_unnorm: f32 = 0.0;
        for (0..dist.keep) |i| {
            if (dist.top[i].id == draft_tok) {
                draft_idx = i;
                p_draft_unnorm = dist.probs[i];
                break;
            }
        }

        const p_accept = p_draft_unnorm / dist.cum;
        if (p_accept > 0.0) {
            const u = self.rng.random().float(f32);
            if (u < p_accept) {
                return .{ .accepted = true, .token = draft_tok };
            }
        }

        // Rejected: sample from residual distribution `p(x)` over `x != draft_tok`
        const res_cum = dist.cum - p_draft_unnorm;
        if (res_cum <= 1e-12) {
            // Degenerate point mass on `draft_tok`
            return .{ .accepted = true, .token = draft_tok };
        }
        const r = self.rng.random().float(f32) * res_cum;
        var acc: f32 = 0.0;
        var last_valid: u32 = dist.top[0].id;
        for (0..dist.keep) |i| {
            if (draft_idx != null and i == draft_idx.?) continue;
            last_valid = dist.top[i].id;
            acc += dist.probs[i];
            if (r <= acc) return .{ .accepted = false, .token = dist.top[i].id };
        }
        return .{ .accepted = false, .token = last_valid };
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

test "Sampler greedy, top-k, top-p, temperature, penalties, and exact speculative verification" {
    var logits: [64]u16 = @splat(f32ToBf16(-10.0));
    logits[7] = f32ToBf16(4.0);
    logits[19] = f32ToBf16(3.5);
    logits[42] = f32ToBf16(3.0);

    var s = Sampler.init(12345);
    try std.testing.expectEqual(@as(u32, 7), s.sample(&logits, .{ .temperature = 0.0 }, &.{}));
    // Repetition penalty demotes token 7 (4.0 / 1.5 = 2.67 < 3.5 -> token 19 wins)
    try std.testing.expectEqual(@as(u32, 19), s.sample(&logits, .{ .temperature = 0.0, .repetition_penalty = 1.5 }, &.{7}));
    // Presence penalty demotes token 7 (4.0 - 1.0 = 3.0 < 3.5 -> token 19 wins)
    try std.testing.expectEqual(@as(u32, 19), s.sample(&logits, .{ .temperature = 0.0, .presence_penalty = 1.0 }, &.{7}));

    // Stochastic top-k=2 draws only from {7, 19}
    var seen_7: usize = 0;
    var seen_19: usize = 0;
    for (0..200) |_| {
        const tok = s.sample(&logits, .{ .temperature = 1.0, .top_k = 2, .top_p = 1.0 }, &.{});
        try std.testing.expect(tok == 7 or tok == 19);
        if (tok == 7) seen_7 += 1 else seen_19 += 1;
    }
    try std.testing.expect(seen_7 > 50 and seen_19 > 20);

    // Exact zero-bias speculative rejection sampling: verify empirical distribution matches softmax(4.0, 3.5, 3.0)
    // regardless of whether `draft_tok` is 7, 19, or an out-of-top-k token 5!
    const p7_true = @exp(@as(f64, 0.0)) / (@exp(@as(f64, 0.0)) + @exp(@as(f64, -0.5)) + @exp(@as(f64, -1.0)));
    const p19_true = @exp(@as(f64, -0.5)) / (@exp(@as(f64, 0.0)) + @exp(@as(f64, -0.5)) + @exp(@as(f64, -1.0)));
    const p42_true = @exp(@as(f64, -1.0)) / (@exp(@as(f64, 0.0)) + @exp(@as(f64, -0.5)) + @exp(@as(f64, -1.0)));
    const N: usize = 12_000;
    for ([_]u32{ 7, 19, 5 }) |draft_tok| {
        var c7: usize = 0;
        var c19: usize = 0;
        var c42: usize = 0;
        for (0..N) |_| {
            const vr = s.verifyDraftToken(&logits, .{ .temperature = 1.0, .top_k = 3, .top_p = 1.0 }, &.{}, draft_tok);
            if (vr.token == 7) c7 += 1 else if (vr.token == 19) c19 += 1 else if (vr.token == 42) c42 += 1 else unreachable;
        }
        try std.testing.expect(@abs(@as(f64, @floatFromInt(c7)) / @as(f64, N) - p7_true) < 0.02);
        try std.testing.expect(@abs(@as(f64, @floatFromInt(c19)) / @as(f64, N) - p19_true) < 0.02);
        try std.testing.expect(@abs(@as(f64, @floatFromInt(c42)) / @as(f64, N) - p42_true) < 0.02);
    }
}
