const std = @import("std");

pub const SpecMode = enum {
    off,
    dflash2,
    mtp,
};

pub const max_spec_drafts: u32 = 7;

/// GPU-timed adaptive speculative draft-depth controller (`0..7` drafts, `1..8` verify tokens).
/// Tracks per-position conditional acceptance probabilities `p[0..6]` and measured GPU cycle times
/// `cycle_ms[0..7]` (`GPUEndTime - GPUStartTime`), selecting `argmax_d E[emitted(d)] / E[cycle_ms(d)]`.
pub const DepthController = struct {
    max_depth: u32 = max_spec_drafts,
    fixed_depth: ?u32 = null,
    cur_depth: u32 = max_spec_drafts,
    /// Conditional acceptance probability at draft position j given 0..j-1 accepted.
    cond_p: [max_spec_drafts]f32 = .{ 0.86, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60 },
    cycle_ms: [max_spec_drafts + 1]f32 = dflash2_ratios,
    calibrated: bool = false,
    cycles: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,
    full_accept_streak: u32 = 0,
    depth_hist: [max_spec_drafts + 1]u64 = @splat(0),
    ratios: [max_spec_drafts + 1]f32 = dflash2_ratios,

    /// Measured DFlash2 cycle ratios (`d=0` plain 6.5 ms vs `d=1..7` flat 1.76 ms draft + 7.9..14.1 ms verify).
    const dflash2_ratios = [max_spec_drafts + 1]f32{ 1.00, 1.49, 1.66, 1.85, 2.09, 2.20, 2.30, 2.44 };
    /// Measured built-in MTP cycle ratios (`d=0` plain 6.5 ms vs `d=1..7` +0.62 ms/step draft + verify).
    const mtp_ratios = [max_spec_drafts + 1]f32{ 1.00, 1.32, 1.58, 1.86, 2.20, 2.39, 2.57, 2.79 };

    pub fn init(fixed_depth: ?u32, max_depth: u32) DepthController {
        return initForMode(.dflash2, fixed_depth, max_depth);
    }

    pub fn initForMode(mode: SpecMode, fixed_depth: ?u32, max_depth: u32) DepthController {
        const clamped_max = @min(max_depth, max_spec_drafts);
        const r = if (mode == .mtp) mtp_ratios else dflash2_ratios;
        const cp = if (mode == .mtp)
            [max_spec_drafts]f32{ 0.90, 0.65, 0.30, 0.12, 0.06, 0.04, 0.03 }
        else
            [max_spec_drafts]f32{ 0.86, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60 };
        const init_d: u32 = if (fixed_depth) |fd|
            @min(fd, clamped_max)
        else if (mode == .mtp)
            @min(@as(u32, 2), clamped_max)
        else
            clamped_max;
        return .{
            .max_depth = clamped_max,
            .fixed_depth = if (fixed_depth) |fd| @min(fd, clamped_max) else null,
            .cur_depth = init_d,
            .cond_p = cp,
            .cycle_ms = r,
            .ratios = r,
        };
    }

    pub fn nextDepth(self: *const DepthController) u32 {
        if (self.fixed_depth) |fd| return fd;
        return self.cur_depth;
    }

    pub fn recordCycle(self: *DepthController, depth_used: u32, accepted: u32, elapsed_ms: f32) void {
        self.cycles += 1;
        self.total_drafted += depth_used;
        self.total_accepted += accepted;
        if (depth_used <= max_spec_drafts) self.depth_hist[depth_used] += 1;
        if (self.fixed_depth != null) return;

        if (elapsed_ms > 0 and !self.calibrated) {
            self.calibrated = true;
            const base_ms = elapsed_ms / self.ratios[depth_used];
            for (&self.cycle_ms, self.ratios) |*cost, ratio| cost.* = base_ms * ratio;
        } else if (elapsed_ms > 0) {
            self.cycle_ms[depth_used] += 0.15 * (elapsed_ms - self.cycle_ms[depth_used]);
        }

        const obs_len = @min(depth_used, accepted + 1);
        for (self.cond_p[0..obs_len], 0..) |*p, j| {
            const hit: f32 = if (j < accepted) 1.0 else 0.0;
            p.* += 0.14 * (hit - p.*);
        }

        var best_depth: u32 = 0;
        var best_score: f32 = 1.0 / self.cycle_ms[0];
        var current_score: f32 = best_score;
        var tokens: f32 = 1.0;
        var survival: f32 = 1.0;
        for (1..self.max_depth + 1) |d| {
            survival *= self.cond_p[d - 1];
            tokens += survival;
            const score = tokens / self.cycle_ms[d];
            if (d == self.cur_depth) current_score = score;
            if (score > best_score) {
                best_score = score;
                best_depth = @intCast(d);
            }
        }
        if (best_score > current_score * 1.02) self.cur_depth = best_depth;

        if (depth_used > 0 and accepted == depth_used) {
            self.full_accept_streak += 1;
            if (self.full_accept_streak >= 2 and self.cur_depth < self.max_depth) {
                const step: u32 = if (self.max_depth >= 6) 2 else 1;
                self.cur_depth = @min(self.cur_depth + step, self.max_depth);
                self.full_accept_streak = 0;
            }
        } else {
            self.full_accept_streak = 0;
        }
        if (self.cycles % 16 == 0 and self.cur_depth == 0 and self.max_depth > 0) {
            self.cur_depth = 1;
        }
    }

    pub fn meanTokensPerCycle(self: *const DepthController) f64 {
        if (self.cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.cycles + self.total_accepted)) / @as(f64, @floatFromInt(self.cycles));
    }

    pub fn acceptRate(self: *const DepthController) f64 {
        if (self.total_drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.total_drafted));
    }
};

test "DepthController conditional acceptance and timing selection" {
    var ctrl = DepthController.init(null, 7);
    const prior = ctrl.cond_p;
    ctrl.recordCycle(4, 2, 12.0);
    try std.testing.expect(ctrl.cond_p[0] > prior[0] and ctrl.cond_p[1] > prior[1] and ctrl.cond_p[2] < prior[2]);
    try std.testing.expectEqualSlices(f32, prior[3..], ctrl.cond_p[3..]);

    ctrl.cond_p = @splat(0.0);
    ctrl.recordCycle(4, 0, 12.0);
    try std.testing.expectEqual(@as(u32, 0), ctrl.nextDepth());

    var fixed = DepthController.init(5, 7);
    fixed.recordCycle(5, 0, 20.0);
    try std.testing.expectEqual(@as(u32, 5), fixed.nextDepth());
}
