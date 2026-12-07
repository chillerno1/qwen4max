const std = @import("std");
const metal = @import("metal.zig");

pub const specs = @import("specs.zig");
pub const safetensors = @import("safetensors.zig");
pub const ple = @import("ple.zig");
pub const scheduler = @import("scheduler.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const weights = @import("weights.zig");
pub const engine = @import("engine.zig");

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

fn resolveModelDir(cli_model: ?[]const u8) ![]const u8 {
    if (cli_model) |m| return m;
    if (getenv("QWEN4MAX_MODEL_DIR")) |env_p| return std.mem.span(env_p);
    stdout_print("error: specify --model <dir> or set QWEN4MAX_MODEL_DIR\n", .{});
    return error.MissingModelPath;
}

fn runBenchHw() !void {
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    const ctx = metal.q4_metal_init(lib_path.ptr) orelse return error.MetalInitFailed;
    defer metal.q4_metal_free(ctx);

    const dev_name = std.mem.span(metal.q4_metal_device_name(ctx));
    const working_set_gib = @as(f64, @floatFromInt(metal.q4_metal_recommended_working_set(ctx))) / (1024.0 * 1024.0 * 1024.0);
    stdout_print("qwen4max Metal 4.0 NAX Hardware Probe\n", .{});
    stdout_print("  Device: {s} (recommended working set: {d:.1} GiB)\n", .{ dev_name, working_set_gib });

    // 1. Streaming R+W bandwidth probe (2 GiB copy = 4 GiB total traffic)
    {
        const k_bw = metal.q4_metal_get_kernel(ctx, "q4_bench_bw_copy");
        if (k_bw < 0) return error.KernelNotFound;
        const n_bytes: usize = 2 * 1024 * 1024 * 1024;
        const src = metal.q4_metal_alloc_shared(ctx, n_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(src);
        const dst = metal.q4_metal_alloc_shared(ctx, n_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(dst);
        @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(src)))[0..n_bytes], 0x5A);

        const params = metal.Q4BwProbeParams{ .n_vec4 = @intCast(n_bytes / 16) };
        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            metal.q4_metal_begin(ctx, 0);
            metal.q4_metal_set_buf(ctx, src, 0, 0);
            metal.q4_metal_set_buf(ctx, dst, 0, 1);
            metal.q4_metal_set_bytes(ctx, &params, @sizeOf(metal.Q4BwProbeParams), 2);
            metal.q4_metal_dispatch_threadgroups(ctx, k_bw, 4096, 1, 1, 256, 1, 1);
            const ms = metal.q4_metal_commit_wait(ctx);
            if (it > 0 and ms > 0.0 and ms < best_ms) best_ms = ms;
        }
        const gbps = (@as(f64, @floatFromInt(n_bytes * 2)) / 1e9) / (best_ms / 1000.0);
        stdout_print("  Streaming R+W Bandwidth (2 GiB copy): {d:.1} GB/s ({d:.2} ms)\n", .{ gbps, best_ms });
    }

    // 2. Dense BF16 NAX 4096^3 GEMM probe
    {
        const k_bf16 = metal.q4_metal_get_kernel(ctx, "q4_bench_nax_bf16");
        if (k_bf16 < 0) return error.KernelNotFound;
        const dim: u32 = 4096;
        const bytes: usize = @as(usize, dim) * @as(usize, dim) * 2;
        const out_bytes: usize = @as(usize, dim) * @as(usize, dim) * 4;
        const a = metal.q4_metal_alloc_shared(ctx, bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(a);
        const b = metal.q4_metal_alloc_shared(ctx, bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(b);
        const out = metal.q4_metal_alloc_shared(ctx, out_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(out);
        const params = metal.Q4GemmProbeParams{ .M = dim, .N = dim, .K = dim };

        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            metal.q4_metal_begin(ctx, 0);
            metal.q4_metal_set_buf(ctx, a, 0, 0);
            metal.q4_metal_set_buf(ctx, b, 0, 1);
            metal.q4_metal_set_buf(ctx, out, 0, 2);
            metal.q4_metal_set_bytes(ctx, &params, @sizeOf(metal.Q4GemmProbeParams), 3);
            metal.q4_metal_dispatch_threadgroups(ctx, k_bf16, dim / 64, dim / 64, 1, 128, 1, 1);
            const ms = metal.q4_metal_commit_wait(ctx);
            if (it > 0 and ms > 0.0 and ms < best_ms) best_ms = ms;
        }
        const tflops = (2.0 * 4096.0 * 4096.0 * 4096.0 / 1e12) / (best_ms / 1000.0);
        stdout_print("  Dense BF16 NAX GEMM (4096^3):         {d:.2} TFLOP/s ({d:.2} ms)\n", .{ tflops, best_ms });
    }

    // 3. Dense INT8 NAX 4096^3 GEMM probe (FITQ i8 x i8 -> i32 ceiling!)
    {
        const k_i8 = metal.q4_metal_get_kernel(ctx, "q4_bench_nax_i8");
        if (k_i8 < 0) return error.KernelNotFound;
        const dim: u32 = 4096;
        const in_bytes: usize = @as(usize, dim) * @as(usize, dim);
        const out_bytes: usize = @as(usize, dim) * @as(usize, dim) * 4;
        const a = metal.q4_metal_alloc_shared(ctx, in_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(a);
        const b = metal.q4_metal_alloc_shared(ctx, in_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(b);
        const out = metal.q4_metal_alloc_shared(ctx, out_bytes) orelse return error.AllocFailed;
        defer metal.q4_metal_buf_free(out);
        const params = metal.Q4GemmProbeParams{ .M = dim, .N = dim, .K = dim };

        var best_ms: f64 = 1e9;
        for (0..4) |it| {
            metal.q4_metal_begin(ctx, 0);
            metal.q4_metal_set_buf(ctx, a, 0, 0);
            metal.q4_metal_set_buf(ctx, b, 0, 1);
            metal.q4_metal_set_buf(ctx, out, 0, 2);
            metal.q4_metal_set_bytes(ctx, &params, @sizeOf(metal.Q4GemmProbeParams), 3);
            metal.q4_metal_dispatch_threadgroups(ctx, k_i8, dim / 64, dim / 64, 1, 128, 1, 1);
            const ms = metal.q4_metal_commit_wait(ctx);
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

fn runGenerate(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var prompt: []const u8 = "What is 17 * 23? Answer with just the number.";
    var max_tokens: u32 = 64;
    var max_ctx: u32 = 8192;
    var use_chat: bool = true;
    var effort: tokenizer.ReasoningEffort = .off;
    var bit_locked: bool = false;
    var rebuild_cache: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, args[i], "--max-tokens") and i + 1 < args.len) {
            i += 1;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--effort") and i + 1 < args.len) {
            i += 1;
            effort = tokenizer.ReasoningEffort.fromString(args[i]) orelse .off;
        } else if (std.mem.eql(u8, args[i], "--raw")) {
            use_chat = false;
        } else if (std.mem.eql(u8, args[i], "--bit-locked")) {
            bit_locked = true;
        } else if (std.mem.eql(u8, args[i], "--rebuild-cache")) {
            rebuild_cache = true;
        }
    }

    const model_dir = try resolveModelDir(model_arg);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    var tok = try tokenizer.Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    const prompt_ids = if (use_chat)
        try tok.encodeChat(allocator, &.{.{ .role = "user", .content = prompt }}, effort, true)
    else
        try tok.encode(allocator, prompt, true);
    defer allocator.free(prompt_ids);

    const blk_sz: u32 = @intCast(scheduler.kv_block_tokens);
    const blocks_needed: u32 = @max(@as(u32, 256), (max_ctx + blk_sz - 1) / blk_sz);
    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_slots = 1,
        .max_seq_len = max_ctx,
        .total_kv_blocks = blocks_needed,
        .prefill_chunk = 512,
        .exec_mode = if (bit_locked) .bit_locked else .flash,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();

    const gib = 1024.0 * 1024.0 * 1024.0;
    stdout_print("Loaded Qwen4-35B-A3B: GPU trunk={d:.2} GiB (zero-copy mmap), Host-PLE={d:.2} GiB (0 GPU VRAM)\n", .{
        @as(f64, @floatFromInt(eng.weights.mapped_len)) / gib,
        @as(f64, @floatFromInt(eng.weights.ple_host.total_host_bytes)) / gib,
    });
    stdout_print("Prompt tokens: {d}\n---\n", .{prompt_ids.len});

    const slot_id = try eng.scheduler.acquireSlot(max_tokens);
    const pf = try eng.prefillSlot(slot_id, prompt_ids);
    const pf_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (pf.gpu_ms / 1000.0);

    var cur_tok = pf.next_token;
    var gen_count: u32 = 0;
    var dec_gpu_ms: f64 = 0.0;

    while (gen_count < max_tokens) {
        if (cur_tok == tokenizer.SpecialTokens.im_end or cur_tok == tokenizer.SpecialTokens.endoftext) break;
        const piece = tok.id_to_bytes[cur_tok];
        stdout_print("{s}", .{piece});
        gen_count += 1;
        if (gen_count >= max_tokens) break;

        var next_arr: [1]u32 = undefined;
        const step_ms = try eng.decodeBatch(&.{slot_id}, &.{cur_tok}, &next_arr);
        dec_gpu_ms += step_ms;
        cur_tok = next_arr[0];
    }

    const dec_steps = if (gen_count > 1) gen_count - 1 else 1;
    const dec_tps = @as(f64, @floatFromInt(dec_steps)) / (@max(dec_gpu_ms, 0.001) / 1000.0);
    stdout_print("\n---\nPrefill: {d} tok in {d:.2} ms ({d:.1} tok/s) | Decode: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{
        prompt_ids.len, pf.gpu_ms, pf_tps, gen_count, dec_gpu_ms, dec_tps,
    });
}

fn runBenchBatch(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var batch: u16 = 16;
    var ctx_len: u32 = 512;
    var steps: u32 = 32;
    var rebuild_cache: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--batch") and i + 1 < args.len) {
            i += 1;
            batch = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--steps") and i + 1 < args.len) {
            i += 1;
            steps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--rebuild-cache")) {
            rebuild_cache = true;
        }
    }

    const model_dir = try resolveModelDir(model_arg);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    const max_seq = ctx_len + steps + 64;
    const blk_sz: u32 = @intCast(scheduler.kv_block_tokens);
    const blks_per_seq: u32 = (max_seq + blk_sz - 1) / blk_sz;
    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_slots = batch,
        .max_seq_len = max_seq,
        .total_kv_blocks = @as(u32, batch) * blks_per_seq,
        .prefill_chunk = 512,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();

    const prompt = try allocator.alloc(u32, ctx_len);
    defer allocator.free(prompt);
    for (0..ctx_len) |t| prompt[t] = @intCast(100 + (t % 10000));

    const slots = try allocator.alloc(u16, batch);
    defer allocator.free(slots);
    const cur_toks = try allocator.alloc(u32, batch);
    defer allocator.free(cur_toks);
    const next_toks = try allocator.alloc(u32, batch);
    defer allocator.free(next_toks);

    var pf_ms: f64 = 0.0;
    for (0..batch) |b| {
        slots[b] = try eng.scheduler.acquireSlot(steps);
        const pf = try eng.prefillSlot(slots[b], prompt);
        cur_toks[b] = pf.next_token;
        pf_ms += pf.gpu_ms;
    }

    var dec_ms: f64 = 0.0;
    for (0..steps) |_| {
        dec_ms += try eng.decodeBatch(slots, cur_toks, next_toks);
        @memcpy(cur_toks, next_toks);
    }

    const pf_tps = @as(f64, @floatFromInt(@as(usize, batch) * ctx_len)) / (pf_ms / 1000.0);
    const agg_tps = @as(f64, @floatFromInt(@as(usize, batch) * steps)) / (dec_ms / 1000.0);
    stdout_print("Continuous Batching Benchmark (C={d}, ctx={d}, steps={d}):\n", .{ batch, ctx_len, steps });
    stdout_print("  Prefill: {d:.1} tok/s ({d:.1} ms total)\n", .{ pf_tps, pf_ms });
    stdout_print("  Decode:  {d:.1} tok/s aggregate ({d:.1} tok/s/stream, {d:.2} ms/step)\n", .{
        agg_tps,
        agg_tps / @as(f64, @floatFromInt(batch)),
        dec_ms / @as(f64, @floatFromInt(steps)),
    });
}

fn runProfile(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var ctx_len: u32 = 512;
    var rebuild_cache: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--rebuild-cache")) {
            rebuild_cache = true;
        }
    }

    const model_dir = try resolveModelDir(model_arg);
    var lib_buf: [4096]u8 = undefined;
    const lib_path = try resolveMetallibPath(&lib_buf);

    const max_seq: u32 = @max(ctx_len + 64, 4096);
    const blk_sz: u32 = @intCast(scheduler.kv_block_tokens);
    const blks_per_seq: u32 = (max_seq + blk_sz - 1) / blk_sz;
    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_slots = 16,
        .max_seq_len = max_seq,
        .total_kv_blocks = 16 * blks_per_seq,
        .prefill_chunk = 2048,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();

    const cases = [_]struct { label: []const u8, rows: u32, batched: bool }{
        .{ .label = "C=1 dec ", .rows = 1, .batched = true },
        .{ .label = "C=4 dec ", .rows = 4, .batched = true },
        .{ .label = "C=16 dec", .rows = 16, .batched = true },
        .{ .label = "512 pf  ", .rows = 512, .batched = false },
        .{ .label = "2048 pf ", .rows = 2048, .batched = false },
    };

    stdout_print("qwen4max Metal 4.0 Hardware Stage Profile (ctx={d}, BF16 KV):\n", .{ctx_len});
    stdout_print("  Mode     |  1-CB ms |   tok/s |  PLEcpu |   HC   | GDNqmm | GDNrec | QSAqmm | QSAatn |  Route | MoEW13 |  MoEW2 | Shared | LMhead | Argmax\n", .{});
    stdout_print("  ---------+----------+---------+---------+--------+--------+--------+--------+--------+--------+--------+--------+--------+--------+-------\n", .{});
    for (cases) |tc| {
        const p = try eng.profileStep(tc.rows, ctx_len, tc.batched);
        const tps = @as(f64, @floatFromInt(tc.rows)) / (@max(p.single_cb_ms, 0.001) / 1000.0);
        stdout_print("  {s} | {d:8.2} | {d:7.1} | {d:7.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2} | {d:6.2}\n", .{
            tc.label,
            p.single_cb_ms,
            tps,
            p.ple_cpu_ms,
            p.hc_ms,
            p.gdn_qmm_ms,
            p.gdn_recur_ms,
            p.qsa_qmm_ms,
            p.qsa_attn_ms,
            p.moe_route_ms,
            p.moe_w13_ms,
            p.moe_w2_ms,
            p.moe_shared_ms,
            p.lm_head_ms,
            p.argmax_ms,
        });
    }
}

fn printUsage() void {
    stdout_print(
        \\qwen4max 0.1.0 — Zig + Metal 4.0 (NAX) Engine for Qwen4-35B-A3B
        \\
        \\Commands:
        \\  bench-hw                                  Measure Metal 4.0 NAX BW, BF16 TFLOP/s, INT8 TOP/s
        \\  inspect     --model <dir>                 Inspect checkpoint GPU trunk vs Host-PLE split
        \\  generate    --model <dir> --prompt "..."  Run text generation (--effort off|low|high|xhigh, --raw, --bit-locked)
        \\  bench-batch --model <dir> --batch 16      Benchmark C=1..256 continuous batching throughput
        \\  profile     --model <dir> --ctx 512       Hardware GPU stage profiler (C=1, C=4, C=16, 512 prefill)
        \\
        \\Environment:
        \\  QWEN4MAX_MODEL_DIR                        Default checkpoint directory if --model is omitted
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
        var model_arg: ?[]const u8 = null;
        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
                i += 1;
                model_arg = args[i];
            }
        }
        try runInspect(allocator, try resolveModelDir(model_arg));
        return;
    }
    if (std.mem.eql(u8, cmd, "generate")) {
        try runGenerate(allocator, args);
        return;
    }
    if (std.mem.eql(u8, cmd, "bench-batch")) {
        try runBenchBatch(allocator, args);
        return;
    }
    if (std.mem.eql(u8, cmd, "profile")) {
        try runProfile(allocator, args);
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
    _ = weights;
    _ = engine;
    _ = @import("kernel_tests.zig");
}
