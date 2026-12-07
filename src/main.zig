const std = @import("std");
const c = @import("metal.zig");

pub const specs = @import("specs.zig");
pub const safetensors = @import("safetensors.zig");
pub const ple = @import("ple.zig");
pub const scheduler = @import("scheduler.zig");
pub const tokenizer = @import("tokenizer.zig");

const stdout_print = std.debug.print;

fn bufPrintZ(buf: *[4096]u8, comptime fmt: []const u8, args: anytype) ![:0]const u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn resolveMetallibPath(buf: *[4096]u8) ![:0]const u8 {
    var exe_buf: [4096]u8 = undefined;
    var sz: u32 = @intCast(exe_buf.len);
    if (std.c._NSGetExecutablePath(&exe_buf, &sz) == 0) {
        const exe_slice = std.mem.sliceTo(&exe_buf, 0);
        if (std.mem.lastIndexOfScalar(u8, exe_slice, '/')) |slash| {
            const dir = exe_slice[0..slash];
            const cand = try bufPrintZ(buf, "{s}/qwen4max.metallib", .{dir});
            if (safetensors.fileExists(cand)) return cand;
        }
    }
    const local = try bufPrintZ(buf, "zig-out/bin/qwen4max.metallib", .{});
    if (safetensors.fileExists(local)) return local;
    return try bufPrintZ(buf, "qwen4max.metallib", .{});
}

fn runBenchHw() !void {
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    const ctx = c.q4_metal_init(lib_path.ptr) orelse return error.MetalInitFailed;
    defer c.q4_metal_free(ctx);

    const dev_name = std.mem.span(c.q4_metal_device_name(ctx));
    const working_set_gib = @as(f64, @floatFromInt(c.q4_metal_recommended_working_set(ctx))) / (1024.0 * 1024.0 * 1024.0);
    stdout_print("qwen4max Metal 4.0 NAX Hardware Probe\n", .{});
    stdout_print("  Device: {s} (recommended working set: {d:.1} GiB)\n", .{ dev_name, working_set_gib });

    // 1. Streaming R+W bandwidth probe (2 GiB copy = 4 GiB total traffic)
    {
        const k_bw = c.q4_metal_get_kernel(ctx, "q4_bench_bw_copy");
        if (k_bw < 0) return error.KernelNotFound;
        const n_bytes: usize = 2 * 1024 * 1024 * 1024;
        const src = c.q4_metal_alloc_shared(ctx, n_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(src);
        const dst = c.q4_metal_alloc_shared(ctx, n_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(dst);
        @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(src)))[0..n_bytes], 0x5A);

        const params = c.Q4BwProbeParams{ .n_vec4 = @intCast(n_bytes / 16), ._pad0 = 0, ._pad1 = 0, ._pad2 = 0 };
        // Warmup + 3 timed runs
        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            c.q4_metal_begin(ctx, 0);
            c.q4_metal_set_buf(ctx, src, 0, 0);
            c.q4_metal_set_buf(ctx, dst, 0, 1);
            c.q4_metal_set_bytes(ctx, &params, @sizeOf(c.Q4BwProbeParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_bw, 4096, 1, 1, 256, 1, 1);
            const ms = c.q4_metal_commit_wait(ctx);
            if (it > 0 and ms > 0.0 and ms < best_ms) best_ms = ms;
        }
        const gbps = (@as(f64, @floatFromInt(n_bytes * 2)) / 1e9) / (best_ms / 1000.0);
        stdout_print("  Streaming R+W Bandwidth (2 GiB copy): {d:.1} GB/s ({d:.2} ms)\n", .{ gbps, best_ms });
    }

    // 2. Dense BF16 NAX 4096^3 GEMM probe
    {
        const k_bf16 = c.q4_metal_get_kernel(ctx, "q4_bench_nax_bf16");
        if (k_bf16 < 0) return error.KernelNotFound;
        const dim: u32 = 4096;
        const bytes: usize = @as(usize, dim) * @as(usize, dim) * 2;
        const out_bytes: usize = @as(usize, dim) * @as(usize, dim) * 4;
        const a = c.q4_metal_alloc_shared(ctx, bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(a);
        const b = c.q4_metal_alloc_shared(ctx, bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(b);
        const out = c.q4_metal_alloc_shared(ctx, out_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out);
        const params = c.Q4GemmProbeParams{ .M = dim, .N = dim, .K = dim, .flags = 0 };

        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            c.q4_metal_begin(ctx, 0);
            c.q4_metal_set_buf(ctx, a, 0, 0);
            c.q4_metal_set_buf(ctx, b, 0, 1);
            c.q4_metal_set_buf(ctx, out, 0, 2);
            c.q4_metal_set_bytes(ctx, &params, @sizeOf(c.Q4GemmProbeParams), 3);
            c.q4_metal_dispatch_threadgroups(ctx, k_bf16, dim / 64, dim / 64, 1, 128, 1, 1);
            const ms = c.q4_metal_commit_wait(ctx);
            if (it > 0 and ms > 0.0 and ms < best_ms) best_ms = ms;
        }
        const tflops = (2.0 * 4096.0 * 4096.0 * 4096.0 / 1e12) / (best_ms / 1000.0);
        stdout_print("  Dense BF16 NAX GEMM (4096^3):         {d:.2} TFLOP/s ({d:.2} ms)\n", .{ tflops, best_ms });
    }

    // 3. Dense INT8 NAX 4096^3 GEMM probe (FITQ i8 x i8 -> i32 ceiling!)
    {
        const k_i8 = c.q4_metal_get_kernel(ctx, "q4_bench_nax_i8");
        if (k_i8 < 0) return error.KernelNotFound;
        const dim: u32 = 4096;
        const in_bytes: usize = @as(usize, dim) * @as(usize, dim);
        const out_bytes: usize = @as(usize, dim) * @as(usize, dim) * 4;
        const a = c.q4_metal_alloc_shared(ctx, in_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(a);
        const b = c.q4_metal_alloc_shared(ctx, in_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(b);
        const out = c.q4_metal_alloc_shared(ctx, out_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out);
        const params = c.Q4GemmProbeParams{ .M = dim, .N = dim, .K = dim, .flags = 0 };

        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            c.q4_metal_begin(ctx, 0);
            c.q4_metal_set_buf(ctx, a, 0, 0);
            c.q4_metal_set_buf(ctx, b, 0, 1);
            c.q4_metal_set_buf(ctx, out, 0, 2);
            c.q4_metal_set_bytes(ctx, &params, @sizeOf(c.Q4GemmProbeParams), 3);
            c.q4_metal_dispatch_threadgroups(ctx, k_i8, dim / 64, dim / 64, 1, 128, 1, 1);
            const ms = c.q4_metal_commit_wait(ctx);
            if (it > 0 and ms > 0.0 and ms < best_ms) best_ms = ms;
        }
        const tops = (2.0 * 4096.0 * 4096.0 * 4096.0 / 1e12) / (best_ms / 1000.0);
        stdout_print("  Dense INT8 NAX GEMM (4096^3, FITQ):   {d:.2} TOP/s ({d:.2} ms)\n", .{ tops, best_ms });
    }
}

fn runInspect(allocator: std.mem.Allocator, model_dir: []const u8) !void {
    var st = try safetensors.SafetensorSet.openModelDir(allocator, model_dir, true);
    defer st.deinit();

    var trunk_bytes: u64 = 0;
    var ple_bytes: u64 = 0;
    var mtp_bytes: u64 = 0;
    var ple_tensors: usize = 0;
    var mtp_tensors: usize = 0;
    for (st.tensors.items) |t| {
        if (safetensors.isPleTableTensorName(t.name)) {
            ple_bytes += t.byte_len;
            ple_tensors += 1;
        } else if (std.mem.startsWith(u8, t.name, "mtp.")) {
            mtp_bytes += t.byte_len;
            mtp_tensors += 1;
        } else {
            trunk_bytes += t.byte_len;
        }
    }

    const gib = 1024.0 * 1024.0 * 1024.0;
    stdout_print("Checkpoint inspection: {s}\n", .{model_dir});
    stdout_print("  Shards:          {d}\n", .{st.shards.len});
    stdout_print("  Text tensors:    {d} (skipped vision: {d}, {d:.2} GiB)\n", .{
        st.count(),
        st.skipped_vision_count,
        @as(f64, @floatFromInt(st.skipped_vision_bytes)) / gib,
    });
    stdout_print("  GPU Text Trunk:  {d:.2} GiB\n", .{@as(f64, @floatFromInt(trunk_bytes)) / gib});
    stdout_print("  Host-PLE Table:  {d:.2} GiB ({d} tensors — kept out of GPU VRAM)\n", .{
        @as(f64, @floatFromInt(ple_bytes)) / gib,
        ple_tensors,
    });
    stdout_print("  MTP Head:        {d:.2} GiB ({d} tensors)\n", .{
        @as(f64, @floatFromInt(mtp_bytes)) / gib,
        mtp_tensors,
    });
}

fn printUsage() void {
    stdout_print(
        \\qwen4max 0.1.0 — Zig + Metal 4.0 (NAX) Engine for Qwen4-35B-A3B
        \\
        \\Commands:
        \\  bench-hw                          Measure Metal 4.0 NAX BW, BF16 TFLOP/s, and INT8 TOP/s
        \\  inspect  --model <dir>            Inspect checkpoint tensors, GPU trunk vs Host-PLE split
        \\  generate --model <dir> ...        (Milestone 1) Run text generation
        \\  serve    --model <dir> ...        (Milestone 5) Continuous-batching OpenAI HTTP server
        \\
        \\Environment:
        \\  QWEN4MAX_MODEL_DIR                Default checkpoint directory if --model is omitted
        \\
    , .{});
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    if (args.len < 2) {
        printUsage();
        return;
    }

    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "bench-hw")) {
        try runBenchHw();
        return;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        var model_dir: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
                i += 1;
                model_dir = args[i];
            }
        }
        if (model_dir == null) {
            if (getenv("QWEN4MAX_MODEL_DIR")) |env_p| {
                model_dir = std.mem.span(env_p);
            }
        }
        const path = model_dir orelse {
            stdout_print("error: specify --model <dir> or set QWEN4MAX_MODEL_DIR\n", .{});
            return error.MissingModelPath;
        };
        try runInspect(allocator, path);
        return;
    }

    printUsage();
}

test {
    _ = specs;
    _ = safetensors;
    _ = ple;
    _ = scheduler;
    _ = tokenizer;
    _ = @import("kernel_tests.zig");
}
