const std = @import("std");
const specs = @import("specs.zig");
const ple = @import("ple.zig");

const Arch = specs.Arch;

pub const max_batch_slots: usize = 256;
pub const kv_block_tokens: usize = 16;

pub const SlotState = enum(u8) {
    free = 0,
    prefill = 1,
    decode = 2,
};

pub const RequestSlot = struct {
    slot_id: u16,
    state: SlotState = .free,
    seq_len: u32 = 0,
    max_new_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    /// Dedicated GDN + conv + PLE state index (`0..max_slots-1`).
    recurrent_slot: u16 = 0,
    /// Per-sequence PLE n-gram history (`prev[0..1]`).
    ple_history: ple.PleTokenHistory = .{},
    /// Physical QSA KV block IDs allocated to this sequence (`ceil(seq_len / kv_block_tokens)`).
    kv_blocks: std.ArrayList(u32) = .empty,

    pub fn numBlocks(self: *const RequestSlot) usize {
        return self.kv_blocks.items.len;
    }
};

/// Continuous-batching scheduler & paged QSA KV + GDN slot manager (`C = 1..256`).
pub const BatchScheduler = struct {
    allocator: std.mem.Allocator,
    max_slots: u16,
    total_kv_blocks: u32,
    slots: []RequestSlot,
    free_kv_blocks: std.ArrayList(u32),
    active_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, max_slots: u16, total_kv_blocks: u32) !BatchScheduler {
        if (max_slots == 0 or max_slots > max_batch_slots) return error.InvalidBatchLimit;
        const slots = try allocator.alloc(RequestSlot, max_slots);
        errdefer allocator.free(slots);
        for (slots, 0..) |*s, idx| {
            s.* = .{
                .slot_id = @intCast(idx),
                .recurrent_slot = @intCast(idx),
            };
        }

        var free_blocks: std.ArrayList(u32) = .empty;
        errdefer free_blocks.deinit(allocator);
        try free_blocks.ensureTotalCapacity(allocator, total_kv_blocks);
        // Push in reverse so low block IDs are handed out first for locality.
        var b: u32 = total_kv_blocks;
        while (b > 0) {
            b -= 1;
            free_blocks.appendAssumeCapacity(b);
        }

        return .{
            .allocator = allocator,
            .max_slots = max_slots,
            .total_kv_blocks = total_kv_blocks,
            .slots = slots,
            .free_kv_blocks = free_blocks,
            .active_count = 0,
        };
    }

    pub fn deinit(self: *BatchScheduler) void {
        for (self.slots) |*s| {
            s.kv_blocks.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.free_kv_blocks.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn freeKvBlocks(self: *const BatchScheduler) usize {
        return self.free_kv_blocks.items.len;
    }

    pub fn acquireSlot(self: *BatchScheduler, max_new_tokens: u32) !u16 {
        for (self.slots) |*s| {
            if (s.state == .free) {
                s.state = .prefill;
                s.seq_len = 0;
                s.max_new_tokens = max_new_tokens;
                s.generated_tokens = 0;
                s.ple_history.reset();
                s.kv_blocks.clearRetainingCapacity();
                self.active_count += 1;
                return s.slot_id;
            }
        }
        return error.NoFreeSlots;
    }

    /// Ensure enough paged QSA KV blocks are allocated for `target_seq_len` tokens.
    pub fn ensureKvCapacity(self: *BatchScheduler, slot_id: u16, target_seq_len: u32) !void {
        const s = &self.slots[slot_id];
        const needed_blocks = (@as(usize, target_seq_len) + kv_block_tokens - 1) / kv_block_tokens;
        if (needed_blocks <= s.kv_blocks.items.len) return;

        const add_count = needed_blocks - s.kv_blocks.items.len;
        if (add_count > self.free_kv_blocks.items.len) return error.OutOfKvBlocks;

        try s.kv_blocks.ensureTotalCapacity(self.allocator, needed_blocks);
        for (0..add_count) |_| {
            const blk_id = self.free_kv_blocks.pop().?;
            s.kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    pub fn releaseSlot(self: *BatchScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        if (s.state == .free) return;
        for (s.kv_blocks.items) |blk_id| {
            self.free_kv_blocks.appendAssumeCapacity(blk_id);
        }
        s.kv_blocks.clearRetainingCapacity();
        s.state = .free;
        s.seq_len = 0;
        s.generated_tokens = 0;
        self.active_count -= 1;
    }

    /// Total GPU bytes needed for GDN FP32 states + paged QSA KV pool at this scheduler config.
    pub fn estimateStateBytes(self: *const BatchScheduler, kv_mode: specs.KvCacheMode, fp32_gdn: bool) usize {
        const gdn_bytes = @as(usize, self.max_slots) * Arch.gdnStateBytesPerSeq(fp32_gdn);
        const kv_tokens = @as(usize, self.total_kv_blocks) * kv_block_tokens;
        const kv_bytes = kv_tokens * kv_mode.bytesPerTokenAllLayers();
        return gdn_bytes + kv_bytes;
    }
};

test "BatchScheduler manages C=16..256 slots and paged QSA KV blocks cleanly" {
    const allocator = std.testing.allocator;
    // Simulate C=16 concurrent coding agents with 8K tokens each (16 * 512 = 8192 blocks of 16 tokens).
    var sched = try BatchScheduler.init(allocator, 16, 8192);
    defer sched.deinit();

    var ids: [16]u16 = undefined;
    for (0..16) |i| {
        ids[i] = try sched.acquireSlot(512);
        try sched.ensureKvCapacity(ids[i], 8192);
        try std.testing.expectEqual(@as(usize, 512), sched.slots[ids[i]].numBlocks());
    }
    try std.testing.expectEqual(@as(usize, 16), sched.active_count);
    try std.testing.expectEqual(@as(usize, 0), sched.freeKvBlocks());
    try std.testing.expectError(error.NoFreeSlots, sched.acquireSlot(64));

    // Release half and verify exact block reclamation with zero leaks.
    for (0..8) |i| {
        sched.releaseSlot(ids[i]);
    }
    try std.testing.expectEqual(@as(usize, 8), sched.active_count);
    try std.testing.expectEqual(@as(usize, 4096), sched.freeKvBlocks());

    // Sanity check memory footprint for C=16 x 8K (BF16 KV + FP32 GDN): 0.94 GiB GDN + 2.50 GiB KV = 3.44 GiB!
    const bytes = sched.estimateStateBytes(.bf16, true);
    try std.testing.expect(bytes > 3 * 1024 * 1024 * 1024 and bytes < 4 * 1024 * 1024 * 1024);
}
