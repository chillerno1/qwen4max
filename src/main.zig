const std = @import("std");
const metal = @import("metal.zig");

pub const specs = @import("specs.zig");
pub const safetensors = @import("safetensors.zig");
pub const ple = @import("ple.zig");
pub const scheduler = @import("scheduler.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const weights = @import("weights.zig");
pub const spec = @import("spec.zig");
pub const dflash2 = @import("dflash2.zig");
pub const mtp = @import("mtp.zig");
pub const sampler = @import("sampler.zig");
pub const prefix_cache = @import("prefix_cache.zig");
pub const server = @import("server.zig");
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

fn resolveDraftModelDir(buf: *[4096]u8, cli_draft: ?[]const u8, model_dir: []const u8) ![]const u8 {
    if (cli_draft) |d| return d;
    if (getenv("QWEN4MAX_DRAFT_DIR")) |env_p| return std.mem.span(env_p);
    // Try sibling `<parent(model_dir)>/Qwen4-35B-A3B-Dflash2`
    const trimmed = std.mem.trimEnd(u8, model_dir, "/");
    if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |slash| {
        const cand = try bufPrintZ(buf, "{s}/Qwen4-35B-A3B-Dflash2", .{trimmed[0..slash]});
        var st_buf: [4096]u8 = undefined;
        const st_file = try bufPrintZ(&st_buf, "{s}/model.safetensors", .{cand});
        if (safetensors.fileExists(st_file)) return cand;
    }
    stdout_print("error: specify --draft-model <dir> or set QWEN4MAX_DRAFT_DIR\n", .{});
    return error.MissingDraftModelPath;
}

fn runGenerate(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var draft_arg: ?[]const u8 = null;
    var prompt: []const u8 = "What is 17 * 23? Answer with just the number.";
    var max_tokens: u32 = 64;
    var max_ctx: u32 = 8192;
    var use_chat: bool = true;
    var effort: tokenizer.ReasoningEffort = .off;
    var bit_locked: bool = false;
    var rebuild_cache: bool = false;
    var spec_mode: spec.SpecMode = .off;
    var spec_depth: ?u32 = null;
    var tap_shift: i8 = 0;
    var mtp_pos_offset: i32 = 0;
    var kv_mode: specs.KvCacheMode = .bf16;
    var verify_parity: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--draft-model") and i + 1 < args.len) {
            i += 1;
            draft_arg = args[i];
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
        } else if (std.mem.eql(u8, args[i], "--spec") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "dflash2")) {
                spec_mode = .dflash2;
            } else if (std.mem.eql(u8, args[i], "mtp")) {
                spec_mode = .mtp;
            } else {
                spec_mode = .off;
            }
        } else if (std.mem.eql(u8, args[i], "--spec-depth") and i + 1 < args.len) {
            i += 1;
            spec_depth = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--tap-shift") and i + 1 < args.len) {
            i += 1;
            tap_shift = try std.fmt.parseInt(i8, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--mtp-pos-offset") and i + 1 < args.len) {
            i += 1;
            mtp_pos_offset = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--kv-mode") and i + 1 < args.len) {
            i += 1;
            kv_mode = specs.KvCacheMode.fromString(args[i]) orelse return error.InvalidKvMode;
        } else if (std.mem.eql(u8, args[i], "--verify-parity")) {
            verify_parity = true;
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
        .kv_mode = kv_mode,
        .exec_mode = if (bit_locked) .bit_locked else .flash,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();
    eng.dflash_tap_shift = tap_shift;

    const gib = 1024.0 * 1024.0 * 1024.0;
    stdout_print("Loaded Qwen4-35B-A3B: GPU trunk={d:.2} GiB (zero-copy mmap), Host-PLE={d:.2} GiB (0 GPU VRAM)\n", .{
        @as(f64, @floatFromInt(eng.weights.mapped_len)) / gib,
        @as(f64, @floatFromInt(eng.weights.ple_host.total_host_bytes)) / gib,
    });

    // Optional baseline reference pass for `--verify-parity`
    var plain_ids: std.ArrayList(u32) = .empty;
    defer plain_ids.deinit(allocator);
    if (verify_parity and spec_mode != .off) {
        const s0 = try eng.scheduler.acquireSlot(max_tokens);
        const pf0 = try eng.prefillSlot(s0, prompt_ids);
        var t0 = pf0.next_token;
        var p_dec_ms: f64 = 0.0;
        while (plain_ids.items.len < max_tokens) {
            if (t0 == tokenizer.SpecialTokens.im_end or t0 == tokenizer.SpecialTokens.endoftext) break;
            try plain_ids.append(allocator, t0);
            if (plain_ids.items.len >= max_tokens) break;
            var next_arr: [1]u32 = undefined;
            p_dec_ms += try eng.decodeBatch(&.{s0}, &.{t0}, &next_arr);
            t0 = next_arr[0];
        }
        const p_steps = if (plain_ids.items.len > 1) plain_ids.items.len - 1 else 1;
        stdout_print("Plain baseline: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{
            plain_ids.items.len,
            p_dec_ms,
            @as(f64, @floatFromInt(p_steps)) / (@max(p_dec_ms, 0.001) / 1000.0),
        });
        eng.resetSlot(s0);
    }

    var draft_buf: [4096]u8 = undefined;
    if (spec_mode == .dflash2) {
        const draft_dir = try resolveDraftModelDir(&draft_buf, draft_arg, model_dir);
        try eng.attachDFlash2(draft_dir);
        const df_mib = @as(f64, @floatFromInt(eng.dflash2.?.weights.total_bytes)) / (1024.0 * 1024.0);
        stdout_print("Attached DFlash2 drafter: {d:.1} MiB BF16 (5L causal conv + CandidateSelector)\n", .{df_mib});
    } else if (spec_mode == .mtp) {
        try eng.attachMtp(model_dir);
        eng.mtp.?.pos_offset = mtp_pos_offset;
        const mtp_mib = @as(f64, @floatFromInt(eng.mtp.?.weights.total_bytes)) / (1024.0 * 1024.0);
        stdout_print("Attached built-in MTP head: {d:.1} MiB (1L QSA+MoE, pos_offset={d})\n", .{ mtp_mib, mtp_pos_offset });
    }

    stdout_print("Prompt tokens: {d}\n---\n", .{prompt_ids.len});

    const slot_id = try eng.scheduler.acquireSlot(max_tokens);
    const pf = try eng.prefillSlot(slot_id, prompt_ids);
    const pf_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (pf.gpu_ms / 1000.0);

    var out_ids: std.ArrayList(u32) = .empty;
    defer out_ids.deinit(allocator);

    var cur_tok = pf.next_token;
    var gen_count: u32 = 0;
    var dec_gpu_ms: f64 = 0.0;
    var draft_gpu_ms: f64 = 0.0;
    var verify_gpu_ms: f64 = 0.0;
    const default_max_depth: u32 = if (spec_mode == .mtp) 3 else spec.max_spec_drafts;
    var ctrl = spec.DepthController.initForMode(spec_mode, spec_depth, if (spec_depth) |fd| @max(fd, default_max_depth) else default_max_depth);

    if (spec_mode == .dflash2 or spec_mode == .mtp) {
        outer: while (gen_count < max_tokens) {
            if (cur_tok == tokenizer.SpecialTokens.im_end or cur_tok == tokenizer.SpecialTokens.endoftext) break;
            stdout_print("{s}", .{tok.id_to_bytes[cur_tok]});
            try out_ids.append(allocator, cur_tok);
            gen_count += 1;
            if (gen_count >= max_tokens) break;

            const rem_toks: u32 = max_tokens - gen_count;
            const d_want: u32 = @min(ctrl.nextDepth(), if (rem_toks > 1) rem_toks - 1 else 0);
            var emitted: [engine.max_spec_verify]u32 = undefined;
            const res = if (spec_mode == .dflash2)
                try eng.decodeSpecDFlash2Step(slot_id, cur_tok, d_want, &emitted)
            else
                try eng.decodeSpecMtpStep(slot_id, cur_tok, d_want, &emitted);
            dec_gpu_ms += res.total_gpu_ms;
            draft_gpu_ms += res.draft_gpu_ms;
            verify_gpu_ms += res.verify_gpu_ms;
            ctrl.recordCycle(d_want, res.accepted, @floatCast(res.total_gpu_ms));

            // Emit any accepted draft tokens `0 .. emitted_count - 2`
            if (res.emitted_count > 1) {
                for (0..res.emitted_count - 1) |j| {
                    const t_acc = emitted[j];
                    if (t_acc == tokenizer.SpecialTokens.im_end or t_acc == tokenizer.SpecialTokens.endoftext) break :outer;
                    stdout_print("{s}", .{tok.id_to_bytes[t_acc]});
                    try out_ids.append(allocator, t_acc);
                    gen_count += 1;
                    if (gen_count >= max_tokens) break :outer;
                }
            }
            cur_tok = emitted[res.emitted_count - 1];
        }
    } else {
        while (gen_count < max_tokens) {
            if (cur_tok == tokenizer.SpecialTokens.im_end or cur_tok == tokenizer.SpecialTokens.endoftext) break;
            stdout_print("{s}", .{tok.id_to_bytes[cur_tok]});
            try out_ids.append(allocator, cur_tok);
            gen_count += 1;
            if (gen_count >= max_tokens) break;

            var next_arr: [1]u32 = undefined;
            const step_ms = try eng.decodeBatch(&.{slot_id}, &.{cur_tok}, &next_arr);
            dec_gpu_ms += step_ms;
            cur_tok = next_arr[0];
        }
    }

    const dec_steps = if (gen_count > 1) gen_count - 1 else 1;
    const dec_tps = @as(f64, @floatFromInt(dec_steps)) / (@max(dec_gpu_ms, 0.001) / 1000.0);
    stdout_print("\n---\nPrefill: {d} tok in {d:.2} ms ({d:.1} tok/s) | Decode: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{
        prompt_ids.len, pf.gpu_ms, pf_tps, gen_count, dec_gpu_ms, dec_tps,
    });
    if (spec_mode != .off and ctrl.cycles > 0) {
        stdout_print("Spec ({s}): AL={d:.2} tok/cycle | accept={d:.1}% ({d}/{d} over {d} cycles) | draft={d:.2} ms/cyc | verify={d:.2} ms/cyc\n", .{
            @tagName(spec_mode),
            ctrl.meanTokensPerCycle(),
            ctrl.acceptRate() * 100.0,
            ctrl.total_accepted,
            ctrl.total_drafted,
            ctrl.cycles,
            draft_gpu_ms / @as(f64, @floatFromInt(ctrl.cycles)),
            verify_gpu_ms / @as(f64, @floatFromInt(ctrl.cycles)),
        });
    }
    if (verify_parity and spec_mode != .off) {
        const min_len = @min(plain_ids.items.len, out_ids.items.len);
        var first_diff: ?usize = null;
        for (0..min_len) |idx| {
            if (plain_ids.items[idx] != out_ids.items[idx]) {
                first_diff = idx;
                break;
            }
        }
        if (first_diff == null and plain_ids.items.len == out_ids.items.len) {
            stdout_print("Parity Check: {d}/{d} EXACT MATCH!\n", .{ out_ids.items.len, plain_ids.items.len });
        } else {
            const idx = first_diff orelse min_len;
            const p_id: u32 = if (idx < plain_ids.items.len) plain_ids.items[idx] else 0xFFFFFFFF;
            const s_id: u32 = if (idx < out_ids.items.len) out_ids.items[idx] else 0xFFFFFFFF;
            stdout_print("Parity Check FAILED at token {d}: plain={d} vs spec={d} (len plain={d}, spec={d})\n", .{
                idx, p_id, s_id, plain_ids.items.len, out_ids.items.len,
            });
            return error.SpecParityMismatch;
        }
    }
}

fn runBenchBatch(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var batch: u16 = 16;
    var ctx_len: u32 = 512;
    var steps: u32 = 32;
    var kv_mode: specs.KvCacheMode = .bf16;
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
        } else if (std.mem.eql(u8, args[i], "--kv-mode") and i + 1 < args.len) {
            i += 1;
            kv_mode = specs.KvCacheMode.fromString(args[i]) orelse return error.InvalidKvMode;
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
        .kv_mode = kv_mode,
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
    var kv_mode: specs.KvCacheMode = .bf16;
    var rebuild_cache: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            ctx_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--kv-mode") and i + 1 < args.len) {
            i += 1;
            kv_mode = specs.KvCacheMode.fromString(args[i]) orelse return error.InvalidKvMode;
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
        .kv_mode = kv_mode,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();

    const cases = [_]struct { label: []const u8, rows: u32, batched: bool }{
        .{ .label = "C=1 dec ", .rows = 1, .batched = true },
        .{ .label = "C=4 dec ", .rows = 4, .batched = true },
        .{ .label = "C=8 dec ", .rows = 8, .batched = true },
        .{ .label = "C=16 dec", .rows = 16, .batched = true },
        .{ .label = "512 pf  ", .rows = 512, .batched = false },
        .{ .label = "2048 pf ", .rows = 2048, .batched = false },
    };

    stdout_print("qwen4max Metal 4.0 Hardware Stage Profile (ctx={d}, {s} KV):\n", .{ ctx_len, @tagName(kv_mode) });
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

fn runServe(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    var model_arg: ?[]const u8 = null;
    var draft_arg: ?[]const u8 = null;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var model_name: []const u8 = "Qwen4-35B-A3B";
    var max_batch: u16 = 16;
    var max_ctx: u32 = 8192;
    var kv_mode: specs.KvCacheMode = .bf16;
    var spec_mode: spec.SpecMode = .off;
    var spec_depth: ?u32 = null;
    var prefix_entries: usize = 8;
    var default_temperature: f32 = 0.6;
    var default_top_p: f32 = 0.95;
    var default_top_k: u32 = 20;
    var default_presence_penalty: f32 = 0.0;
    var bit_locked: bool = false;
    var rebuild_cache: bool = false;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--model") and i + 1 < args.len) {
            i += 1;
            model_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--draft-model") and i + 1 < args.len) {
            i += 1;
            draft_arg = args[i];
        } else if (std.mem.eql(u8, args[i], "--model-name") and i + 1 < args.len) {
            i += 1;
            model_name = args[i];
        } else if (std.mem.eql(u8, args[i], "--host") and i + 1 < args.len) {
            i += 1;
            host = args[i];
        } else if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if ((std.mem.eql(u8, args[i], "--max-batch") or std.mem.eql(u8, args[i], "--batch")) and i + 1 < args.len) {
            i += 1;
            max_batch = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--ctx") and i + 1 < args.len) {
            i += 1;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--kv-mode") and i + 1 < args.len) {
            i += 1;
            kv_mode = specs.KvCacheMode.fromString(args[i]) orelse return error.InvalidKvMode;
        } else if (std.mem.eql(u8, args[i], "--spec") and i + 1 < args.len) {
            i += 1;
            if (std.mem.eql(u8, args[i], "dflash2")) {
                spec_mode = .dflash2;
            } else if (std.mem.eql(u8, args[i], "mtp")) {
                spec_mode = .mtp;
            } else {
                spec_mode = .off;
            }
        } else if (std.mem.eql(u8, args[i], "--spec-depth") and i + 1 < args.len) {
            i += 1;
            spec_depth = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--prefix-cache") and i + 1 < args.len) {
            i += 1;
            prefix_entries = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--temperature") and i + 1 < args.len) {
            i += 1;
            default_temperature = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--top-p") and i + 1 < args.len) {
            i += 1;
            default_top_p = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, args[i], "--top-k") and i + 1 < args.len) {
            i += 1;
            default_top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--presence-penalty") and i + 1 < args.len) {
            i += 1;
            default_presence_penalty = try std.fmt.parseFloat(f32, args[i]);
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

    const blk_sz: u32 = @intCast(scheduler.kv_block_tokens);
    const blks_per_seq: u32 = (max_ctx + blk_sz - 1) / blk_sz;
    var eng = try engine.Engine.init(allocator, lib_path, model_dir, .{
        .max_slots = max_batch,
        .max_seq_len = max_ctx,
        .total_kv_blocks = @as(u32, max_batch) * blks_per_seq,
        .prefill_chunk = 512,
        .kv_mode = kv_mode,
        .exec_mode = if (bit_locked) .bit_locked else .flash,
        .force_rebuild_cache = rebuild_cache,
    });
    defer eng.deinit();

    var draft_buf: [4096]u8 = undefined;
    if (spec_mode == .dflash2) {
        const draft_dir = try resolveDraftModelDir(&draft_buf, draft_arg, model_dir);
        try eng.attachDFlash2(draft_dir);
    } else if (spec_mode == .mtp) {
        try eng.attachMtp(model_dir);
    }

    const gib = 1024.0 * 1024.0 * 1024.0;
    stdout_print("Loaded Qwen4-35B-A3B: GPU trunk={d:.2} GiB, Host-PLE={d:.2} GiB, StatePool={d:.2} GiB ({s} KV)\n", .{
        @as(f64, @floatFromInt(eng.weights.mapped_len)) / gib,
        @as(f64, @floatFromInt(eng.weights.ple_host.total_host_bytes)) / gib,
        @as(f64, @floatFromInt(eng.scheduler.estimateStateBytes(kv_mode, true))) / gib,
        @tagName(kv_mode),
    });

    var srv = server.Server.init(allocator, .{
        .host = host,
        .port = port,
        .model_name = model_name,
        .max_batch = max_batch,
        .spec_mode = spec_mode,
        .spec_depth = spec_depth,
        .prefix_cache_entries = prefix_entries,
        .default_temperature = default_temperature,
        .default_top_p = default_top_p,
        .default_top_k = default_top_k,
        .default_presence_penalty = default_presence_penalty,
    }, &eng, &tok);
    defer srv.deinit();

    try srv.serve();
}

fn printUsage() void {
    stdout_print(
        \\qwen4max 0.1.0 — Zig + Metal 4.0 (NAX) Engine for Qwen4-35B-A3B
        \\
        \\Commands:
        \\  bench-hw                                  Measure Metal 4.0 NAX BW, BF16 TFLOP/s, INT8 TOP/s
        \\  inspect     --model <dir>                 Inspect checkpoint GPU trunk vs Host-PLE split
        \\  generate    --model <dir> --prompt "..."  Run text generation (--spec off|dflash2|mtp, --kv-mode bf16|q8|q4, --verify-parity, --bit-locked)
        \\  serve       --model <dir> [--port 8080]   OpenAI HTTP/SSE continuous-batching server (--max-batch, --ctx, --kv-mode, --spec, --prefix-cache)
        \\  bench-batch --model <dir> --batch 16      Benchmark C=1..256 continuous batching throughput (--kv-mode bf16|q8|q4)
        \\  profile     --model <dir> --ctx 512       Hardware GPU stage profiler (C=1, C=4, C=8, C=16, 512/2048 prefill)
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
    if (std.mem.eql(u8, cmd, "serve")) {
        try runServe(allocator, args);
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
    _ = spec;
    _ = dflash2;
    _ = mtp;
    _ = sampler;
    _ = prefix_cache;
    _ = server;
    _ = engine;
    _ = @import("kernel_tests.zig");
}
