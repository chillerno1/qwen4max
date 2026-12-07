const std = @import("std");
const c = @import("metal.zig");
const safetensors = @import("safetensors.zig");
const specs = @import("specs.zig");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    // Round-to-nearest-even to BF16
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    const bits: u32 = @as(u32, h) << 16;
    return @bitCast(bits);
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn softplusF32(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn openTestMetal() !*c.Q4MetalCtx {
    const paths = [_][:0]const u8{
        "zig-out/bin/qwen4max.metallib",
        "./qwen4max.metallib",
    };
    for (paths) |p| {
        if (safetensors.fileExists(p)) {
            return c.q4_metal_init(p.ptr) orelse error.MetalInitFailed;
        }
    }
    return error.MetallibNotFound;
}

fn deterministicVal(idx: usize) f32 {
    // Deterministic pseudo-random float in [-0.75, 0.75]
    var x: u64 = (@as(u64, idx) +% 1) *% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFFFF)) / 16777216.0;
    return (u - 0.5) * 1.5;
}

test "GPU vs CPU oracle: q4_qmm_decode & q4_qmm_nax across BF16, Q8(64/128), Q6(64), Q4(64)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_nax = c.q4_metal_get_kernel(ctx, "q4_qmm_nax");
    try std.testing.expect(k_dec >= 0 and k_nax >= 0);

    const N: usize = 70; // non-multiple of 32 & 4
    const K: usize = 256;

    const modes = [_]struct { mode: u32, gs: usize, bits: usize }{
        .{ .mode = 0, .gs = 64, .bits = 16 },
        .{ .mode = 2, .gs = 64, .bits = 8 },
        .{ .mode = 3, .gs = 128, .bits = 8 },
        .{ .mode = 4, .gs = 64, .bits = 6 },
        .{ .mode = 5, .gs = 64, .bits = 4 },
    };
    const m_cases = [_]usize{ 3, 37 }; // decode (M<=8) and NAX (M>8, non-multiple of 32)

    for (modes) |mc| {
        // Synthesize quantized weight + exact CPU dequantized reference matrix `w_ref [N, K]`
        const w_ref = try alloc.alloc(f32, N * K);
        defer alloc.free(w_ref);

        const n_groups = K / mc.gs;
        const w_bytes: usize = switch (mc.bits) {
            16 => N * K * 2,
            8 => N * K,
            6 => N * ((K * 3) / 4),
            4 => N * (K / 2),
            else => unreachable,
        };
        const w_buf = c.q4_metal_alloc_shared(ctx, w_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_buf);
        const sc_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc_buf);
        const bi_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi_buf);

        const w_raw: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w_buf).?);
        @memset(w_raw[0..w_bytes], 0);
        const sc_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_buf).?));
        const bi_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_buf).?));

        if (mc.bits == 16) {
            const wb: [*]u16 = @ptrCast(@alignCast(w_raw));
            for (0..N * K) |i| {
                const h = f32ToBf16(deterministicVal(i + 17));
                wb[i] = h;
                w_ref[i] = bf16ToF32(h);
            }
        } else {
            const max_q: u32 = (@as(u32, 1) << @intCast(mc.bits)) - 1;
            for (0..N) |n| {
                for (0..n_groups) |g| {
                    const sc_h = f32ToBf16(0.02 + 0.01 * @abs(deterministicVal(n * 31 + g)));
                    const bi_h = f32ToBf16(-0.3 * @as(f32, @floatFromInt(max_q)) * 0.01 + 0.05 * deterministicVal(n * 7 + g));
                    sc_ptr[n * n_groups + g] = sc_h;
                    bi_ptr[n * n_groups + g] = bi_h;
                    const sc = bf16ToF32(sc_h);
                    const bi = bf16ToF32(bi_h);

                    for (0..mc.gs) |j| {
                        const k = g * mc.gs + j;
                        const q: u32 = @intCast((n * 13 + k * 7 + mc.bits) % (max_q + 1));
                        w_ref[n * K + k] = @as(f32, @floatFromInt(q)) * sc + bi;

                        if (mc.bits == 8) {
                            w_raw[n * K + k] = @intCast(q);
                        } else if (mc.bits == 4) {
                            const bidx = n * (K / 2) + (k / 2);
                            if ((k & 1) == 0) {
                                w_raw[bidx] |= @intCast(q & 0xF);
                            } else {
                                w_raw[bidx] |= @intCast((q & 0xF) << 4);
                            }
                        } else if (mc.bits == 6) {
                            // Little-endian bit stream: 6 bits per weight
                            const bit_pos = (n * K + k) * 6;
                            const byte_idx = bit_pos / 8;
                            const bit_off: u3 = @intCast(bit_pos % 8);
                            const shifted: u16 = @as(u16, @intCast(q & 0x3F)) << bit_off;
                            w_raw[byte_idx] |= @intCast(shifted & 0xFF);
                            if (bit_off > 2) {
                                w_raw[byte_idx + 1] |= @intCast((shifted >> 8) & 0xFF);
                            }
                        }
                    }
                }
            }
        }

        for (m_cases) |M| {
            const x_buf = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(x_buf);
            const y_buf = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(y_buf);

            const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
            const x_f32 = try alloc.alloc(f32, M * K);
            defer alloc.free(x_f32);
            for (0..M * K) |i| {
                const h = f32ToBf16(deterministicVal(i + 9001 + M));
                xp[i] = h;
                x_f32[i] = bf16ToF32(h);
            }

            const params = c.Q4QmmParams{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .mode = mc.mode,
                .group_size = @intCast(mc.gs),
            };
            const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
            const xs_buf = c.q4_metal_alloc_shared(ctx, M * (K / 64) * 4) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(xs_buf);

            c.q4_metal_begin(ctx, 0);
            if (M > 8 and mc.mode != 0) {
                const px = c.Q4XsumParams{ .rows = @intCast(M), .K = @intCast(K) };
                c.q4_metal_set_buf(ctx, x_buf, 0, 0);
                c.q4_metal_set_buf(ctx, xs_buf, 0, 1);
                c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 2);
                c.q4_metal_dispatch_threadgroups(ctx, k_xs, @intCast(((K / 64) + 15) / 16), @intCast(M), 1, 32, 1, 1);
            }
            c.q4_metal_set_buf(ctx, x_buf, 0, 0);
            c.q4_metal_set_buf(ctx, w_buf, 0, 1);
            c.q4_metal_set_buf(ctx, sc_buf, 0, 2);
            c.q4_metal_set_buf(ctx, bi_buf, 0, 3);
            c.q4_metal_set_buf(ctx, y_buf, 0, 4);
            c.q4_metal_set_bytes(ctx, &params, @sizeOf(c.Q4QmmParams), 5);
            if (M <= 8) {
                c.q4_metal_dispatch_threadgroups(ctx, k_dec, @intCast((N + 3) / 4), 1, 1, 128, 1, 1);
            } else {
                const bm: usize = if (M > 32) 64 else 32;
                c.q4_metal_set_buf(ctx, xs_buf, 0, 6);
                c.q4_metal_dispatch_threadgroups(ctx, k_nax, @intCast((N + 63) / 64), @intCast((M + bm - 1) / bm), 1, 128, 1, 1);
            }
            _ = c.q4_metal_commit_wait(ctx);

            const yp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_buf).?));
            var max_rel_err: f32 = 0.0;
            for (0..M) |m| {
                for (0..N) |n| {
                    var ref: f32 = 0.0;
                    for (0..K) |k| ref += x_f32[m * K + k] * w_ref[n * K + k];
                    const got = bf16ToF32(yp[m * N + n]);
                    const denom = @max(@abs(ref), 1.0);
                    const rel = @abs(got - ref) / denom;
                    if (rel > max_rel_err) max_rel_err = rel;
                }
            }
            if (max_rel_err >= 0.015) {
                std.debug.print("FAIL mode={d} bits={d} gs={d} M={d} max_rel_err={d:.5}\n", .{ mc.mode, mc.bits, mc.gs, M, max_rel_err });
            }
            try std.testing.expect(max_rel_err < 0.015);
        }
    }
}

test "GPU vs CPU oracle: GatedDeltaNet strict FP32 recurrence & RMSNormGated(sigmoid)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_conv = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu");
    const k_step = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_norm = c.q4_metal_get_kernel(ctx, "q4_gdn_rmsnorm_gated");
    try std.testing.expect(k_conv >= 0 and k_step >= 0 and k_norm >= 0);

    const T: usize = 5;
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv; // 8192

    const mixed_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(mixed_buf);
    const cw_buf = c.q4_metal_alloc_shared(ctx, conv_dim * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw_buf);
    const cst_buf = c.q4_metal_alloc_shared(ctx, 3 * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cst_buf);
    const cout_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cout_buf);
    const a_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_buf);
    const b_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_buf);
    const alog_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(alog_buf);
    const dt_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_buf);
    const ssm_buf = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_buf);
    const y_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_buf);
    const z_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(z_buf);
    const nw_buf = c.q4_metal_alloc_shared(ctx, dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_buf);
    const final_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(final_buf);
    const slots_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slots_buf);

    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(cst_buf).?))[0 .. 3 * conv_dim * 2], 0);
    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(ssm_buf).?))[0 .. n_v * dv * dk * 4], 0);

    const mixed_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(mixed_buf).?));
    const cw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw_buf).?));
    const a_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_buf).?));
    const b_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_buf).?));
    const alog_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(alog_buf).?));
    const dt_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_buf).?));
    const z_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(z_buf).?));
    const nw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_buf).?));

    for (0..T * conv_dim) |i| mixed_p[i] = f32ToBf16(deterministicVal(i + 11));
    for (0..conv_dim * 4) |i| cw_p[i] = f32ToBf16(deterministicVal(i + 70001));
    for (0..T * n_v) |i| {
        a_p[i] = f32ToBf16(deterministicVal(i + 555));
        b_p[i] = f32ToBf16(deterministicVal(i + 999));
    }
    for (0..n_v) |i| {
        alog_p[i] = f32ToBf16(-1.5 + 0.5 * deterministicVal(i + 33));
        dt_p[i] = f32ToBf16(0.2 * deterministicVal(i + 77));
    }
    for (0..T * n_v * dv) |i| z_p[i] = f32ToBf16(deterministicVal(i + 4444));
    for (0..dv) |i| nw_p[i] = f32ToBf16(1.0 + 0.2 * deterministicVal(i + 888));

    const p_conv = c.Q4GdnConvParams{ .n_tokens = T, .channels = conv_dim, .kernel_size = 4, .state_len = 3, .single_slot_id = 0, .is_batched_slots = 0 };
    const p_step = c.Q4GdnStepParams{ .n_tokens = T, .n_k = n_k, .n_v = n_v, .dk = dk, .dv = dv, .single_slot_id = 0, .is_batched_slots = 0, .q_inv_scale = 1.0 / @sqrt(128.0) };
    const p_norm = c.Q4GdnNormGateParams{ .rows = T, .n_v = n_v, .dv = dv, .eps = 1e-6 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, mixed_buf, 0, 0);
    c.q4_metal_set_buf(ctx, cw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, cst_buf, 0, 2);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slots_buf, 0, 4);
    c.q4_metal_set_bytes(ctx, &p_conv, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_conv, conv_dim / 256, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_buf, 0, 5);
    c.q4_metal_set_buf(ctx, y_buf, 0, 6);
    c.q4_metal_set_buf(ctx, slots_buf, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_step, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_step, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, y_buf, 0, 0);
    c.q4_metal_set_buf(ctx, z_buf, 0, 1);
    c.q4_metal_set_buf(ctx, nw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, final_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &p_norm, @sizeOf(c.Q4GdnNormGateParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_norm, n_v, T, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    // CPU reference check on head hv = 5 (hk = 2) across all T = 5 steps!
    const hv: usize = 5;
    const hk: usize = hv >> 1;
    const cout_cpu = try alloc.alloc(f32, T * conv_dim);
    defer alloc.free(cout_cpu);
    for (0..conv_dim) |ch| {
        var h0: f32 = 0;
        var h1: f32 = 0;
        var h2: f32 = 0;
        const w0 = bf16ToF32(cw_p[ch * 4 + 0]);
        const w1 = bf16ToF32(cw_p[ch * 4 + 1]);
        const w2 = bf16ToF32(cw_p[ch * 4 + 2]);
        const w3 = bf16ToF32(cw_p[ch * 4 + 3]);
        for (0..T) |t| {
            const x = bf16ToF32(mixed_p[t * conv_dim + ch]);
            cout_cpu[t * conv_dim + ch] = bf16ToF32(f32ToBf16(siluF32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x)));
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
    }

    const st_cpu = try alloc.alloc(f32, dv * dk);
    defer alloc.free(st_cpu);
    @memset(st_cpu, 0.0);

    const final_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(final_buf).?));
    var max_err: f32 = 0.0;
    for (0..T) |t| {
        var qv: [dk]f32 = undefined;
        var kv: [dk]f32 = undefined;
        var vv: [dv]f32 = undefined;
        var qsq: f32 = 0;
        var ksq: f32 = 0;
        for (0..dk) |i| {
            qv[i] = cout_cpu[t * conv_dim + hk * dk + i];
            kv[i] = cout_cpu[t * conv_dim + n_k * dk + hk * dk + i];
            qsq += qv[i] * qv[i];
            ksq += kv[i] * kv[i];
        }
        const qs = (1.0 / @sqrt(qsq + 1e-6)) * (1.0 / @sqrt(128.0));
        const ks = 1.0 / @sqrt(ksq + 1e-6);
        for (0..dk) |i| {
            qv[i] *= qs;
            kv[i] *= ks;
        }
        for (0..dv) |i| vv[i] = cout_cpu[t * conv_dim + 2 * n_k * dk + hv * dv + i];

        const g = @exp(-@exp(bf16ToF32(alog_p[hv])) * softplusF32(bf16ToF32(a_p[t * n_v + hv]) + bf16ToF32(dt_p[hv])));
        const beta = sigmoidF32(bf16ToF32(b_p[t * n_v + hv]));

        var yv: [dv]f32 = undefined;
        var ysq: f32 = 0;
        for (0..dv) |r| {
            var kv_mem: f32 = 0;
            for (0..dk) |k| {
                st_cpu[r * dk + k] *= g;
                kv_mem += st_cpu[r * dk + k] * kv[k];
            }
            const delta = (vv[r] - kv_mem) * beta;
            var yo: f32 = 0;
            for (0..dk) |k| {
                st_cpu[r * dk + k] += kv[k] * delta;
                yo += st_cpu[r * dk + k] * qv[k];
            }
            yv[r] = bf16ToF32(f32ToBf16(yo));
            ysq += yv[r] * yv[r];
        }
        const inv_rms = 1.0 / @sqrt(ysq / @as(f32, @floatFromInt(dv)) + 1e-6);
        for (0..dv) |r| {
            const ref = yv[r] * inv_rms * bf16ToF32(nw_p[r]) * sigmoidF32(bf16ToF32(z_p[(t * n_v + hv) * dv + r]));
            const got = bf16ToF32(final_p[(t * n_v + hv) * dv + r]);
            const err = @abs(got - ref);
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err < 0.02);
}

test "GPU vs CPU oracle: QSA paged KV, sparse top-512 indexer (>2048 ctx), and sigmoid gate" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_idx1 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_write_q_rawk");
    const k_idx2 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_pool_blocks");
    const k_idx3 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_select_topk");
    const k_attn = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    try std.testing.expect(k_prep >= 0 and k_idx1 >= 0 and k_idx2 >= 0 and k_idx3 >= 0 and k_attn >= 0);

    // Test sparse mode with small budget (`block_topk=8` -> `token_budget=32`, `seq_len=50` -> 12 complete blocks + 1 tail!)
    const S: usize = 50;
    const n_heads: usize = 16;
    const n_kv: usize = 2;
    const D: usize = 256;
    const blk_toks: usize = 16;
    const max_blks: usize = 4; // 64 tokens capacity
    const idx_heads: usize = 4;
    const idx_dim: usize = 128;
    const topk_blks: usize = 8; // budget = 32 tokens; S=50 forces sparse top-8 + tail!

    const qproj_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_buf);
    const kproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_buf);
    const vproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_buf);
    const qnw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qnw_buf);
    const knw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(knw_buf);
    const q_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const kpool_buf = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kpool_buf);
    const vpool_buf = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vpool_buf);
    const slot_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slot_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, max_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);

    const idx_qk_buf = c.q4_metal_alloc_shared(ctx, S * (idx_heads + 1) * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_qk_buf);
    const qln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qln_buf);
    const kln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kln_buf);
    const qidx_buf = c.q4_metal_alloc_shared(ctx, S * idx_heads * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qidx_buf);
    const rawk_buf = c.q4_metal_alloc_shared(ctx, 64 * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rawk_buf);
    const blkk_buf = c.q4_metal_alloc_shared(ctx, 16 * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(blkk_buf);
    const sel_buf = c.q4_metal_alloc_shared(ctx, S * (topk_blks + 1) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_buf);
    const scnt_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scnt_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    // Populate with deterministic values & permuted physical block table [2, 0, 3, 1] to verify paging!
    const slot_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(slot_buf).?));
    const pos_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btbl_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    for (0..S) |t| {
        slot_p[t] = 0;
        pos_p[t] = @intCast(t);
    }
    btbl_p[0] = 2;
    btbl_p[1] = 0;
    btbl_p[2] = 3;
    btbl_p[3] = 1;

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_buf).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_buf).?));
    const qnwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qnw_buf).?));
    const knwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(knw_buf).?));
    const iqkp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_qk_buf).?));
    const qlnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qln_buf).?));
    const klnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kln_buf).?));

    for (0..S * n_heads * 2 * D) |i| qp[i] = f32ToBf16(deterministicVal(i + 101));
    for (0..S * n_kv * D) |i| {
        kp[i] = f32ToBf16(deterministicVal(i + 202));
        vp[i] = f32ToBf16(deterministicVal(i + 303));
    }
    for (0..D) |i| {
        qnwp[i] = f32ToBf16(1.0);
        knwp[i] = f32ToBf16(1.0);
    }
    for (0..S * (idx_heads + 1) * idx_dim) |i| iqkp[i] = f32ToBf16(deterministicVal(i + 404));
    for (0..idx_dim) |i| {
        qlnp[i] = f32ToBf16(1.0);
        klnp[i] = f32ToBf16(1.0);
    }

    const p_prep = c.Q4QsaPrepParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .rotary_dim = 64,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };
    const p_idx = c.Q4QsaIdxParams{
        .n_tokens = S,
        .n_heads = idx_heads,
        .head_dim = idx_dim,
        .rotary_dim = 64,
        .compress_ratio = 4,
        .block_topk = topk_blks,
        .max_seq_len = 64,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };
    const p_attn = c.Q4QsaAttnParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .compress_ratio = 4,
        .max_sel_blocks = topk_blks + 1,
        .token_budget = topk_blks * 4,
        .scale = 1.0 / @sqrt(256.0),
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, qproj_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kproj_buf, 0, 1);
    c.q4_metal_set_buf(ctx, vproj_buf, 0, 2);
    c.q4_metal_set_buf(ctx, qnw_buf, 0, 3);
    c.q4_metal_set_buf(ctx, knw_buf, 0, 4);
    c.q4_metal_set_buf(ctx, q_buf, 0, 5);
    c.q4_metal_set_buf(ctx, g_buf, 0, 6);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 7);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 8);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 9);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 10);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 11);
    c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_heads + n_kv, S, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, idx_qk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, qln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, qidx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, rawk_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx1, S, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, rawk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 2);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx2, S, 1, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, qidx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 1);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 2);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, S, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 2);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 7);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 8);
    c.q4_metal_set_buf(ctx, out_buf, 0, 9);
    c.q4_metal_set_bytes(ctx, &p_attn, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_attn, n_heads, S, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    // Check dense mode for pos=10 (<=32) and sparse mode for pos=49 (>32)!
    const scnt_p: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(scnt_buf).?));
    const sel_p: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_buf).?));
    try std.testing.expectEqual(@as(u32, 0), scnt_p[10]);
    try std.testing.expectEqual(@as(u32, topk_blks + 1), scnt_p[49]);
    // Last selected block for pos=49 (kv_len=50) must be tail block `50 / 4 = 12`!
    try std.testing.expectEqual(@as(u32, 12), sel_p[49 * (topk_blks + 1) + topk_blks]);

    // Verify sparse attention output for row=49, head=9 (kvh=1) against CPU FP32 over the exact selected blocks!
    const row: usize = 49;
    const h: usize = 9;
    const kvh: usize = 1;
    const q_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(q_buf).?));
    const g_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_buf).?));
    const kp_pool: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kpool_buf).?));
    const vp_pool: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vpool_buf).?));
    const out_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));

    var keys_sel: std.ArrayList(usize) = .empty;
    defer keys_sel.deinit(alloc);
    for (0..topk_blks + 1) |bi| {
        const blk = sel_p[row * (topk_blks + 1) + bi];
        for (0..4) |o| {
            const p_kv = blk * 4 + o;
            if (p_kv <= row) try keys_sel.append(alloc, p_kv);
        }
    }
    var scores = try alloc.alloc(f32, keys_sel.items.len);
    defer alloc.free(scores);
    var max_s: f32 = -1e30;
    for (keys_sel.items, 0..) |kv_pos, si| {
        const phys = btbl_p[kv_pos / blk_toks];
        const off = kv_pos % blk_toks;
        const base = ((phys * n_kv + kvh) * blk_toks + off) * D;
        var dot: f32 = 0;
        for (0..D) |d| dot += bf16ToF32(q_p[(row * n_heads + h) * D + d]) * bf16ToF32(kp_pool[base + d]);
        scores[si] = dot / @sqrt(256.0);
        if (scores[si] > max_s) max_s = scores[si];
    }
    var denom: f32 = 0;
    for (scores) |*s| {
        s.* = @exp(s.* - max_s);
        denom += s.*;
    }
    var max_err: f32 = 0;
    for (0..D) |d| {
        var acc: f32 = 0;
        for (keys_sel.items, 0..) |kv_pos, si| {
            const phys = btbl_p[kv_pos / blk_toks];
            const off = kv_pos % blk_toks;
            const base = ((phys * n_kv + kvh) * blk_toks + off) * D;
            acc += (scores[si] / denom) * bf16ToF32(vp_pool[base + d]);
        }
        const ref = acc * sigmoidF32(bf16ToF32(g_p[(row * n_heads + h) * D + d]));
        const got = bf16ToF32(out_p[(row * n_heads + h) * D + d]);
        const err = @abs(got - ref);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err < 0.01);
}

test "GPU vs CPU oracle: MoE router (softmax over top-8) + Q4 W13 SwiGLU + W2 + argmax" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_route = c.q4_metal_get_kernel(ctx, "q4_moe_route");
    const k_argmax = c.q4_metal_get_kernel(ctx, "q4_argmax_rows");
    try std.testing.expect(k_route >= 0 and k_argmax >= 0);

    const H: usize = 2048;
    const E: usize = 256;
    const x_buf = c.q4_metal_alloc_shared(ctx, H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, E * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, 8 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const w_buf = c.q4_metal_alloc_shared(ctx, 8 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_buf);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const rwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    for (0..H) |i| xp[i] = f32ToBf16(deterministicVal(i + 3));
    for (0..E * H) |i| rwp[i] = f32ToBf16(deterministicVal(i + 5003));

    const pr = c.Q4MoeRouteParams{ .rows = 1, .hidden_size = H, .n_experts = E, .top_k = 8 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_route, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const got_idx: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const got_w: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_buf).?));
    var sum_w: f32 = 0;
    for (0..8) |k| sum_w += got_w[k];
    try std.testing.expect(@abs(sum_w - 1.0) < 1e-4);

    // Verify top-1 expert matches CPU FP32 dot product exactly
    var best_e: u32 = 0;
    var best_v: f32 = -1e30;
    for (0..E) |e| {
        var dot: f32 = 0;
        for (0..H) |d| dot += bf16ToF32(xp[d]) * bf16ToF32(rwp[e * H + d]);
        if (dot > best_v) {
            best_v = dot;
            best_e = @intCast(e);
        }
    }
    try std.testing.expectEqual(best_e, got_idx[0]);

    // Also test full 248,320-vocab argmax!
    const V: usize = specs.Arch.vocab_size;
    const l_buf = c.q4_metal_alloc_shared(ctx, V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(l_buf);
    const out_t = c.q4_metal_alloc_shared(ctx, 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_t);
    const lp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(l_buf).?));
    for (0..V) |v| lp[v] = f32ToBf16(-1.0);
    lp[248_045] = f32ToBf16(12.5);
    const pa = c.Q4ArgmaxParams{ .rows = 1, .vocab_size = V };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, l_buf, 0, 0);
    c.q4_metal_set_buf(ctx, out_t, 0, 1);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_argmax, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);
    const tok_got = @as(*const u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_t).?))).*;
    try std.testing.expectEqual(@as(u32, 248_045), tok_got);
}

test "GPU vs CPU oracle: 4-stream GatedResidual HC & PLE gate + dilated conv (k=4, d=3)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_rms = c.q4_metal_get_kernel(ctx, "q4_group_rms_norm_bf16");
    const k_down = c.q4_metal_get_kernel(ctx, "q4_hc_down_act");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_hc_combine");
    const k_inj = c.q4_metal_get_kernel(ctx, "q4_hc_inject");
    const k_pgate = c.q4_metal_get_kernel(ctx, "q4_ple_gate");
    const k_pconv = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_add");
    try std.testing.expect(k_rms >= 0 and k_down >= 0 and k_comb >= 0 and k_inj >= 0 and k_pgate >= 0 and k_pconv >= 0);

    // 1. Test HC combine + inject on rows=2, H=2048, hc=4
    const rows: usize = 2;
    const H: usize = 2048;
    const HC: usize = 4;
    const HC_DIM: usize = H * HC;

    const hyp_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hyp_buf);
    const norm_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(norm_buf);
    const nw_buf = c.q4_metal_alloc_shared(ctx, HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_buf);
    const down_buf = c.q4_metal_alloc_shared(ctx, rows * 260 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(down_buf);
    const wlow_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wlow_buf);
    const inj_buf = c.q4_metal_alloc_shared(ctx, rows * HC * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(inj_buf);
    const up_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(up_buf);
    const mix_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(mix_buf);

    const hyp_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hyp_buf).?));
    const nw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_buf).?));
    const down_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(down_buf).?));
    const up_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(up_buf).?));
    for (0..rows * HC_DIM) |i| {
        hyp_p[i] = f32ToBf16(deterministicVal(i + 23));
        up_p[i] = f32ToBf16(deterministicVal(i + 711));
    }
    for (0..HC_DIM) |i| nw_p[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 91));
    for (0..rows * 260) |i| down_p[i] = f32ToBf16(deterministicVal(i + 307));

    const p_rms = c.Q4RmsNormParams{ .rows = rows, .dim = HC_DIM, .group_size = H, .eps = 1e-6 };
    const p_down = c.Q4HcDownActParams{ .rows = rows, .lowrank = 256, .hc_count = HC, .use_combine = 1 };
    const p_comb = c.Q4HcCombineParams{ .rows = rows, .hidden_size = H, .hc_count = HC };
    const p_inj = c.Q4HcInjectParams{ .rows = rows, .hidden_size = H, .hc_count = HC };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, hyp_buf, 0, 0);
    c.q4_metal_set_buf(ctx, nw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, norm_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_rms, @sizeOf(c.Q4RmsNormParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_rms, HC, rows, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, down_buf, 0, 0);
    c.q4_metal_set_buf(ctx, wlow_buf, 0, 1);
    c.q4_metal_set_buf(ctx, inj_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_down, @sizeOf(c.Q4HcDownActParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_down, rows, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, norm_buf, 0, 0);
    c.q4_metal_set_buf(ctx, up_buf, 0, 1);
    c.q4_metal_set_buf(ctx, mix_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_comb, @sizeOf(c.Q4HcCombineParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_comb, rows, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, hyp_buf, 0, 0);
    c.q4_metal_set_buf(ctx, mix_buf, 0, 1);
    c.q4_metal_set_buf(ctx, inj_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_inj, @sizeOf(c.Q4HcInjectParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_inj, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const mix_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(mix_buf).?));
    const norm_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(norm_buf).?));
    const inj_p: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_buf).?));
    for (0..HC) |s| {
        const exp_inj = 2.0 * sigmoidF32(bf16ToF32(down_p[256 + s]) * 0.25);
        try std.testing.expect(@abs(inj_p[s] - exp_inj) < 1e-4);
    }
    var max_err: f32 = 0;
    for (0..H) |d| {
        var acc: f32 = 0;
        for (0..HC) |s| acc += sigmoidF32(bf16ToF32(up_p[s * H + d])) * bf16ToF32(norm_p[s * H + d]);
        const err = @abs(bf16ToF32(mix_p[d]) - acc * 0.25);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err < 0.01);

    // 2. Test PLE dilated conv1d (k=4, d=3, state_len=9) over T=12 contiguous tokens!
    const T: usize = 12;
    const C: usize = 256;
    const h_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ple);
    const g_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_ple);
    const ng_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ng_ple);
    const cw_ple = c.q4_metal_alloc_shared(ctx, C * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw_ple);
    const st_ple = c.q4_metal_alloc_shared(ctx, 9 * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(st_ple);
    const sl_ple = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_ple);

    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(st_ple).?))[0 .. 9 * C * 2], 0);
    const hp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ple).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_ple).?));
    const ngp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ng_ple).?));
    const cwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw_ple).?));
    const h_orig = try alloc.alloc(f32, T * C);
    defer alloc.free(h_orig);
    for (0..T * C) |i| {
        hp[i] = f32ToBf16(deterministicVal(i + 10));
        h_orig[i] = bf16ToF32(hp[i]);
        gp[i] = f32ToBf16(deterministicVal(i + 20));
        ngp[i] = f32ToBf16(deterministicVal(i + 30));
    }
    for (0..C * 4) |i| cwp[i] = f32ToBf16(deterministicVal(i + 40));

    const p_pc = c.Q4PleConvParams{ .n_tokens = T, .channels = C, .kernel_size = 4, .dilation = 3, .state_len = 9, .single_slot_id = 0, .is_batched_slots = 0 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, h_ple, 0, 0);
    c.q4_metal_set_buf(ctx, g_ple, 0, 1);
    c.q4_metal_set_buf(ctx, ng_ple, 0, 2);
    c.q4_metal_set_buf(ctx, cw_ple, 0, 3);
    c.q4_metal_set_buf(ctx, st_ple, 0, 4);
    c.q4_metal_set_buf(ctx, sl_ple, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_pc, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_pconv, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    var ple_err: f32 = 0;
    for (0..C) |ch| {
        const w0 = bf16ToF32(cwp[ch * 4 + 0]);
        const w1 = bf16ToF32(cwp[ch * 4 + 1]);
        const w2 = bf16ToF32(cwp[ch * 4 + 2]);
        const w3 = bf16ToF32(cwp[ch * 4 + 3]);
        for (0..T) |t| {
            const x0 = if (t >= 9) bf16ToF32(ngp[(t - 9) * C + ch]) else 0.0;
            const x1 = if (t >= 6) bf16ToF32(ngp[(t - 6) * C + ch]) else 0.0;
            const x2 = if (t >= 3) bf16ToF32(ngp[(t - 3) * C + ch]) else 0.0;
            const x3 = bf16ToF32(ngp[t * C + ch]);
            const ref = h_orig[t * C + ch] + bf16ToF32(gp[t * C + ch]) + siluF32(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
            const got = bf16ToF32(hp[t * C + ch]);
            const err = @abs(got - ref);
            if (err > ple_err) ple_err = err;
        }
    }
    try std.testing.expect(ple_err < 0.02);
}

test "GPU vs CPU oracle: MoE Q4 W13 SwiGLU + W2 weighted reduction + shared_expert_gate" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_w13 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_act");
    const k_w2 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_reduce");
    const k_sh = c.q4_metal_get_kernel(ctx, "q4_shared_gate_add");
    try std.testing.expect(k_w13 >= 0 and k_w2 >= 0 and k_sh >= 0);

    const rows: usize = 2;
    const H: usize = 256;
    const I: usize = 64;
    const E: usize = 4;
    const K_TOP: usize = 2;

    const x_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const w13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_buf);
    const sc13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc13_buf);
    const bi13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi13_buf);
    const act_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_buf);
    const w2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_buf);
    const sc2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc2_buf);
    const bi2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi2_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);
    const sh_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sh_buf);
    const shg_buf = c.q4_metal_alloc_shared(ctx, rows * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(shg_buf);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const idxp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const rwp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    const w13p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w13_buf).?);
    const sc13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc13_buf).?));
    const bi13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi13_buf).?));
    const w2p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w2_buf).?);
    const sc2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc2_buf).?));
    const bi2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi2_buf).?));
    const shp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sh_buf).?));
    const shgp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(shg_buf).?));

    for (0..rows * H) |i| {
        xp[i] = f32ToBf16(deterministicVal(i + 5));
        shp[i] = f32ToBf16(deterministicVal(i + 505));
    }
    idxp[0] = 2;
    idxp[1] = 0;
    idxp[2] = 3;
    idxp[3] = 1;
    rwp[0] = 0.6;
    rwp[1] = 0.4;
    rwp[2] = 0.7;
    rwp[3] = 0.3;
    shgp[0] = f32ToBf16(0.8);
    shgp[1] = f32ToBf16(-0.5);

    @memset(w13p[0 .. E * 2 * I * (H / 2)], 0);
    @memset(w2p[0 .. E * H * (I / 2)], 0);
    const w13_ref = try alloc.alloc(f32, E * 2 * I * H);
    defer alloc.free(w13_ref);
    const w2_ref = try alloc.alloc(f32, E * H * I);
    defer alloc.free(w2_ref);

    for (0..E * 2 * I) |r| {
        for (0..H / 64) |g| {
            const sch = f32ToBf16(0.05);
            const bih = f32ToBf16(-0.35);
            sc13p[r * (H / 64) + g] = sch;
            bi13p[r * (H / 64) + g] = bih;
            for (0..64) |j| {
                const k = g * 64 + j;
                const q: u8 = @intCast((r * 7 + k * 3) & 0xF);
                w13_ref[r * H + k] = @as(f32, @floatFromInt(q)) * bf16ToF32(sch) + bf16ToF32(bih);
                const bi = r * (H / 2) + (k / 2);
                if ((k & 1) == 0) w13p[bi] |= q else w13p[bi] |= (q << 4);
            }
        }
    }
    for (0..E * H) |r| {
        const sch = f32ToBf16(0.04);
        const bih = f32ToBf16(-0.28);
        sc2p[r] = sch;
        bi2p[r] = bih;
        for (0..I) |k| {
            const q: u8 = @intCast((r * 5 + k * 11) & 0xF);
            w2_ref[r * I + k] = @as(f32, @floatFromInt(q)) * bf16ToF32(sch) + bf16ToF32(bih);
            const bi = r * (I / 2) + (k / 2);
            if ((k & 1) == 0) w2p[bi] |= q else w2p[bi] |= (q << 4);
        }
    }

    const pm = c.Q4MoeParams{ .rows = rows, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };
    const psh = c.Q4SharedGateAddParams{ .rows = rows, .hidden_size = H };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13, I / 4, rows * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, out_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2, H / 4, rows, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, out_buf, 0, 0);
    c.q4_metal_set_buf(ctx, sh_buf, 0, 1);
    c.q4_metal_set_buf(ctx, shg_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &psh, @sizeOf(c.Q4SharedGateAddParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_sh, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const outp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    var max_err: f32 = 0;
    for (0..rows) |r| {
        const sg = sigmoidF32(bf16ToF32(shgp[r]));
        for (0..H) |d| {
            var acc: f32 = 0;
            for (0..K_TOP) |k| {
                const e = idxp[r * K_TOP + k];
                const rw = rwp[r * K_TOP + k];
                var e_out: f32 = 0;
                for (0..I) |i| {
                    var gv: f32 = 0;
                    var uv: f32 = 0;
                    for (0..H) |h| {
                        const xv = bf16ToF32(xp[r * H + h]);
                        gv += xv * w13_ref[(e * 2 * I + i) * H + h];
                        uv += xv * w13_ref[(e * 2 * I + I + i) * H + h];
                    }
                    const act_v = bf16ToF32(f32ToBf16(siluF32(gv) * uv));
                    e_out += act_v * w2_ref[(e * H + d) * I + i];
                }
                acc += rw * e_out;
            }
            const ref = acc + sg * bf16ToF32(shp[r * H + d]);
            const got = bf16ToF32(outp[r * H + d]);
            const err = @abs(got - ref) / @max(@abs(ref), 1.0);
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err < 0.02);
}

test "GPU vs GPU parity: Token-Sorted Exact-Factored NAX MoE (M=45) vs decode MoE" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_w13_dec = c.q4_metal_get_kernel(ctx, "q4_moe_w13_act");
    const k_w2_dec = c.q4_metal_get_kernel(ctx, "q4_moe_w2_reduce");
    const k_build = c.q4_metal_get_kernel(ctx, "q4_moe_build_tiles");
    const k_w13_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w13_nax");
    const k_w2_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w2_nax");
    const k_sum_k = c.q4_metal_get_kernel(ctx, "q4_moe_sum_k");
    try std.testing.expect(k_w13_dec >= 0 and k_w2_dec >= 0 and k_build >= 0 and k_w13_nax >= 0 and k_w2_nax >= 0 and k_sum_k >= 0);

    const rows: usize = 45;
    const H: usize = 256;
    const I: usize = 64;
    const E: usize = 16;
    const K_TOP: usize = 4;
    const max_tiles: usize = 64;

    const x_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const w13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_buf);
    const sc13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc13_buf);
    const bi13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi13_buf);
    const w2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_buf);
    const sc2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc2_buf);
    const bi2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi2_buf);

    const act_dec = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_dec);
    const out_dec = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_dec);

    const sorted_rk = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sorted_rk);
    const tiles_buf = c.q4_metal_alloc_shared(ctx, max_tiles * @sizeOf(c.Q4MoeTileDesc)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tiles_buf);
    const tcnt_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tcnt_buf);
    const act_sorted = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_sorted);
    const partial_out = c.q4_metal_alloc_shared(ctx, rows * K_TOP * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(partial_out);
    const out_nax = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_nax);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const idxp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const rwp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    const w13p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w13_buf).?);
    const sc13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc13_buf).?));
    const bi13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi13_buf).?));
    const w2p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w2_buf).?);
    const sc2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc2_buf).?));
    const bi2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi2_buf).?));

    for (0..rows * H) |i| xp[i] = f32ToBf16(deterministicVal(i + 13));
    for (0..rows) |r| {
        for (0..K_TOP) |k| {
            // Make expert 0 hot (>32 tokens!) to exercise multi-tile splitting!
            idxp[r * K_TOP + k] = if (k == 0) 0 else @intCast((r * 3 + k * 5) % E);
            rwp[r * K_TOP + k] = 0.25;
        }
    }
    for (0..E * 2 * I * (H / 2)) |i| w13p[i] = @intCast((i * 37 + 11) & 0xFF);
    for (0..E * 2 * I * (H / 64)) |i| {
        sc13p[i] = f32ToBf16(0.03);
        bi13p[i] = f32ToBf16(-0.21);
    }
    for (0..E * H * (I / 2)) |i| w2p[i] = @intCast((i * 53 + 7) & 0xFF);
    for (0..E * H * (I / 64)) |i| {
        sc2p[i] = f32ToBf16(0.04);
        bi2p[i] = f32ToBf16(-0.28);
    }

    const pm = c.Q4MoeParams{ .rows = rows, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };
    const ps = c.Q4MoeSortParams{ .rows = rows, .top_k = K_TOP, .n_experts = E, .max_tiles = max_tiles };

    // Reference: decode MoE
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_dec, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_dec, I / 4, rows * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_dec, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, out_dec, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_dec, H / 4, rows, 1, 128, 1, 1);

    // Accelerated: Zero-`As` Double-Buffered BM=32/64 NAX MoE + hoisted xsum + moe_gather_x!
    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    const k_gx = c.q4_metal_get_kernel(ctx, "q4_moe_gather_x");
    try std.testing.expect(k_xs >= 0 and k_gx >= 0);
    const xs_x = c.q4_metal_alloc_shared(ctx, rows * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_x);
    const xs_x_sorted = c.q4_metal_alloc_shared(ctx, rows * K_TOP * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_x_sorted);
    const xs_a = c.q4_metal_alloc_shared(ctx, rows * K_TOP * (I / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_a);

    const pxx = c.Q4XsumParams{ .rows = rows, .K = H };
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, xs_x, 0, 1);
    c.q4_metal_set_bytes(ctx, &pxx, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((H / 64) + 15) / 16, rows, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, idx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4MoeSortParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_build, 1, 1, 1, 256, 1, 1);

    // Pre-gather x & xsum into contiguous partial_out (aliased as x_sorted) & xs_x_sorted!
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, xs_x, 0, 1);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 2);
    c.q4_metal_set_buf(ctx, partial_out, 0, 3);
    c.q4_metal_set_buf(ctx, xs_x_sorted, 0, 4);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gx, rows * K_TOP, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 5);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 6);
    c.q4_metal_set_buf(ctx, act_sorted, 0, 7);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 8);
    c.q4_metal_set_buf(ctx, xs_x_sorted, 0, 9);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_nax, I / 32, max_tiles, 1, 128, 1, 1);

    const pxa = c.Q4XsumParams{ .rows = rows * K_TOP, .K = I };
    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, xs_a, 0, 1);
    c.q4_metal_set_bytes(ctx, &pxa, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((I / 64) + 15) / 16, rows * K_TOP, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 3);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 6);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 7);
    c.q4_metal_set_buf(ctx, partial_out, 0, 8);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 9);
    c.q4_metal_set_buf(ctx, xs_a, 0, 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_nax, H / 64, max_tiles, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, out_nax, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const p_dec: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_dec).?));
    const p_nax: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
    var max_rel: f32 = 0;
    for (0..rows * H) |i| {
        const a = bf16ToF32(p_dec[i]);
        const b = bf16ToF32(p_nax[i]);
        const rel = @abs(a - b) / @max(@abs(a), 1.0);
        if (rel > max_rel) max_rel = rel;
    }
    try std.testing.expect(max_rel < 0.02);

    // Also verify Distinct-Expert Map + Weight-Sharing W13 + Slot-Parallel W2 (`M = 16`)!
    const k_dmap = c.q4_metal_get_kernel(ctx, "q4_moe_decode_map");
    const k_dw13 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_decode_shared");
    const k_dw2 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_slot_shared");
    try std.testing.expect(k_dmap >= 0 and k_dw13 >= 0 and k_dw2 >= 0);

    const dmap_buf = c.q4_metal_alloc_shared(ctx, @sizeOf(c.Q4DecodeExpertMap)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dmap_buf);
    const out_sh = c.q4_metal_alloc_shared(ctx, 16 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_sh);
    const pm16 = c.Q4MoeParams{ .rows = 16, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_dmap, 1, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_sorted, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_dw13, I / 4, 16 * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, partial_out, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_dw2, H / 16, 16 * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, out_sh, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, 16, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const p_sh: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_sh).?));
    var max_rel_sh: f32 = 0;
    for (0..16 * H) |i| {
        const a = bf16ToF32(p_dec[i]);
        const b = bf16ToF32(p_sh[i]);
        const rel = @abs(a - b) / @max(@abs(a), 1.0);
        if (rel > max_rel_sh) max_rel_sh = rel;
    }
    try std.testing.expect(max_rel_sh < 0.02);
}

test "GPU vs GPU parity: Chunkwise WY GDN Prefill (BT=32, T=73) vs Sequential FP32 GDN" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_seq = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_wy = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_wy");
    try std.testing.expect(k_seq >= 0 and k_wy >= 0);

    const T: usize = 73; // 2 full 32-token chunks + 9-token tail
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv;

    const cout_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cout_buf);
    const a_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_buf);
    const b_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_buf);
    const alog_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(alog_buf);
    const dt_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_buf);
    const ssm_seq = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_seq);
    const ssm_wy = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_wy);
    const y_seq = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_seq);
    const y_wy = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_wy);
    const sl_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_buf);

    // Seed identical non-zero initial state S0 to also test state carryover across chunks!
    const st_s: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_seq).?));
    const st_w: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_wy).?));
    for (0..n_v * dv * dk) |i| {
        const v = deterministicVal(i + 1000) * 0.1;
        st_s[i] = v;
        st_w[i] = v;
    }

    const cp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cout_buf).?));
    const ap: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_buf).?));
    const bp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_buf).?));
    const alp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(alog_buf).?));
    const dtp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_buf).?));
    for (0..T * conv_dim) |i| cp[i] = f32ToBf16(deterministicVal(i + 77));
    for (0..T * n_v) |i| {
        ap[i] = f32ToBf16(deterministicVal(i + 301));
        bp[i] = f32ToBf16(deterministicVal(i + 601));
    }
    for (0..n_v) |i| {
        alp[i] = f32ToBf16(-2.0 + 0.5 * deterministicVal(i + 19));
        dtp[i] = f32ToBf16(-1.0 + 0.5 * deterministicVal(i + 47));
    }

    const ps = c.Q4GdnStepParams{
        .n_tokens = T,
        .n_k = n_k,
        .n_v = n_v,
        .dk = dk,
        .dv = dv,
        .single_slot_id = 0,
        .is_batched_slots = 0,
        .q_inv_scale = 1.0 / @sqrt(128.0),
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_seq, 0, 5);
    c.q4_metal_set_buf(ctx, y_seq, 0, 6);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 7);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_seq, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_wy, 0, 5);
    c.q4_metal_set_buf(ctx, y_wy, 0, 6);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_wy, n_v, 1, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const ys_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_seq).?));
    const yw_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_wy).?));
    var max_y_err: f32 = 0;
    for (0..T * n_v * dv) |i| {
        const e = @abs(bf16ToF32(ys_p[i]) - bf16ToF32(yw_p[i]));
        if (e > max_y_err) max_y_err = e;
    }
    var max_s_err: f32 = 0;
    for (0..n_v * dv * dk) |i| {
        const e = @abs(st_s[i] - st_w[i]);
        if (e > max_s_err) max_s_err = e;
    }
    try std.testing.expect(max_y_err < 0.02);
    try std.testing.expect(max_s_err < 0.02);

    // Also verify 2-Pass Full-GPU Metal 4.0 NAX Chunkwise WY GDN (`q4_gdn_chunk_prep` + `q4_gdn_chunk_state_out`)!
    const k_prep = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_prep");
    const k_stout = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_state_out");
    try std.testing.expect(k_prep >= 0 and k_stout >= 0);

    const num_chunks: u32 = (T + 31) / 32;
    const T_pad: usize = @as(usize, num_chunks) * 32;
    const wy_q = c.q4_metal_alloc_shared(ctx, T_pad * n_k * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_q);
    const wy_k = c.q4_metal_alloc_shared(ctx, T_pad * n_k * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_k);
    const wy_w = c.q4_metal_alloc_shared(ctx, T_pad * n_v * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_w);
    const wy_u = c.q4_metal_alloc_shared(ctx, T_pad * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_u);
    const wy_p = c.q4_metal_alloc_shared(ctx, T_pad * n_v * 32 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_p);
    const wy_g = c.q4_metal_alloc_shared(ctx, T_pad * n_v * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_g);
    const ssm_nax = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_nax);
    const y_nax = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_nax);
    const st_n: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_nax).?));
    for (0..n_v * dv * dk) |i| st_n[i] = deterministicVal(i + 1000) * 0.1;

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, wy_q, 0, 5);
    c.q4_metal_set_buf(ctx, wy_k, 0, 6);
    c.q4_metal_set_buf(ctx, wy_w, 0, 7);
    c.q4_metal_set_buf(ctx, wy_u, 0, 8);
    c.q4_metal_set_buf(ctx, wy_p, 0, 9);
    c.q4_metal_set_buf(ctx, wy_g, 0, 10);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 11);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_v, num_chunks, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, wy_q, 0, 0);
    c.q4_metal_set_buf(ctx, wy_k, 0, 1);
    c.q4_metal_set_buf(ctx, wy_w, 0, 2);
    c.q4_metal_set_buf(ctx, wy_u, 0, 3);
    c.q4_metal_set_buf(ctx, wy_p, 0, 4);
    c.q4_metal_set_buf(ctx, wy_g, 0, 5);
    c.q4_metal_set_buf(ctx, ssm_nax, 0, 6);
    c.q4_metal_set_buf(ctx, y_nax, 0, 7);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_stout, n_v, dv / 16, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yn_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_nax).?));
    var max_yn_err: f32 = 0;
    for (0..T * n_v * dv) |i| {
        const e = @abs(bf16ToF32(ys_p[i]) - bf16ToF32(yn_p[i]));
        if (e > max_yn_err) max_yn_err = e;
    }
    var max_sn_err: f32 = 0;
    for (0..n_v * dv * dk) |i| {
        const e = @abs(st_s[i] - st_n[i]);
        if (e > max_sn_err) max_sn_err = e;
    }
    try std.testing.expect(max_yn_err < 0.02);
    try std.testing.expect(max_sn_err < 0.02);
}

test "GPU vs GPU parity: Parallel MoE Router + Two-Level Argmax" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_route_ref = c.q4_metal_get_kernel(ctx, "q4_moe_route");
    const k_rl = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits");
    const k_rln = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits_nax");
    const k_rs = c.q4_metal_get_kernel(ctx, "q4_moe_route_select");
    const k_arg1 = c.q4_metal_get_kernel(ctx, "q4_argmax_stage1");
    const k_arg2 = c.q4_metal_get_kernel(ctx, "q4_argmax_stage2");
    try std.testing.expect(k_route_ref >= 0 and k_rl >= 0 and k_rln >= 0 and k_rs >= 0 and k_arg1 >= 0 and k_arg2 >= 0);

    // 1. Router parity for M=1, M=4, and M=37 (NAX)
    const H: usize = 2048;
    const E: usize = 256;
    const K_TOP: usize = 8;
    const max_m: usize = 37;
    const x_buf = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, E * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const logits_buf = c.q4_metal_alloc_shared(ctx, max_m * E * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(logits_buf);
    const idx_ref = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_ref);
    const w_ref = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_ref);
    const idx_got = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_got);
    const w_got = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_got);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const rwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    for (0..max_m * H) |i| xp[i] = f32ToBf16(deterministicVal(i + 5));
    for (0..E * H) |i| rwp[i] = f32ToBf16(deterministicVal(i + 97) * 0.1);

    for ([_]u32{ 1, 4, 37 }) |M| {
        const pr = c.Q4MoeRouteParams{ .rows = M, .hidden_size = H, .n_experts = E, .top_k = K_TOP };
        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, x_buf, 0, 0);
        c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
        c.q4_metal_set_buf(ctx, idx_ref, 0, 2);
        c.q4_metal_set_buf(ctx, w_ref, 0, 3);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 4);
        c.q4_metal_dispatch_threadgroups(ctx, k_route_ref, M, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, x_buf, 0, 0);
        c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
        c.q4_metal_set_buf(ctx, logits_buf, 0, 2);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
        if (M <= 8) {
            c.q4_metal_dispatch_threadgroups(ctx, k_rl, E / 4, 1, 1, 128, 1, 1);
        } else {
            c.q4_metal_dispatch_threadgroups(ctx, k_rln, E / 32, (M + 31) / 32, 1, 128, 1, 1);
        }
        c.q4_metal_set_buf(ctx, logits_buf, 0, 0);
        c.q4_metal_set_buf(ctx, idx_got, 0, 1);
        c.q4_metal_set_buf(ctx, w_got, 0, 2);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_rs, M, 1, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const ir: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_ref).?));
        const ig: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_got).?));
        const wr: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_ref).?));
        const wg: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_got).?));
        for (0..M * K_TOP) |i| {
            try std.testing.expectEqual(ir[i], ig[i]);
            try std.testing.expect(@abs(wr[i] - wg[i]) < 1e-4);
        }
    }

    // 2. Two-Level Parallel Argmax with exact tie-break (lowest token ID wins!)
    const V: usize = 248_320;
    const rows: usize = 3;
    const v_buf = c.q4_metal_alloc_shared(ctx, rows * V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(v_buf);
    const pv_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pv_buf);
    const pi_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pi_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, rows * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(v_buf).?));
    @memset(vp[0 .. rows * V], f32ToBf16(-5.0));
    vp[0 * V + 123_456] = f32ToBf16(12.5);
    vp[0 * V + 200_000] = f32ToBf16(12.5); // tie -> 123_456 must win!
    vp[1 * V + 0] = f32ToBf16(3.25);
    vp[2 * V + (V - 1)] = f32ToBf16(99.0);

    const pa = c.Q4ArgmaxParams{ .rows = rows, .vocab_size = V };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, v_buf, 0, 0);
    c.q4_metal_set_buf(ctx, pv_buf, 0, 1);
    c.q4_metal_set_buf(ctx, pi_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_arg1, 256, rows, 1, 256, 1, 1);
    c.q4_metal_set_buf(ctx, pv_buf, 0, 0);
    c.q4_metal_set_buf(ctx, pi_buf, 0, 1);
    c.q4_metal_set_buf(ctx, out_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_arg2, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const op: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    try std.testing.expectEqual(@as(u32, 123_456), op[0]);
    try std.testing.expectEqual(@as(u32, 0), op[1]);
    try std.testing.expectEqual(@as(u32, V - 1), op[2]);
}

test "GPU vs GPU parity: NAX FlashAttention QSA Prefill (M=73, pos0=16, paged) vs q4_qsa_attn_paged" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ref = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    const k_nax = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_prefill");
    try std.testing.expect(k_ref >= 0 and k_nax >= 0);

    const M: usize = 73; // 4 full 16-row tiles + 9-row tail!
    const pos0: usize = 16; // non-zero chunked prefill offset!
    const total_kv: usize = pos0 + M; // 89 tokens -> 6 KV blocks of 16
    const n_heads: usize = 16;
    const n_kv: usize = 2;
    const D: usize = 256;
    const blk_toks: usize = 16;
    const max_blks: usize = 8;

    const q_buf = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const k_pool = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(k_pool);
    const v_pool = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(v_pool);
    const sl_buf = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, max_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);
    const sel_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_b);
    const sel_c = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_c);
    const out_ref = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_ref);
    const out_nax = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_nax);

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(q_buf).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(k_pool).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(v_pool).?));
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_buf).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    const scp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_c).?));

    for (0..M * n_heads * D) |i| {
        qp[i] = f32ToBf16(deterministicVal(i + 17) * 1.5);
        gp[i] = f32ToBf16(deterministicVal(i + 89));
    }
    for (0..max_blks * n_kv * blk_toks * D) |i| {
        kp[i] = f32ToBf16(deterministicVal(i + 211) * 1.5);
        vp[i] = f32ToBf16(deterministicVal(i + 503));
    }
    // Non-contiguous physical KV block mapping to stress paged block_tables!
    const perm = [_]u32{ 5, 2, 7, 0, 4, 1, 6, 3 };
    for (0..max_blks) |b| btp[b] = perm[b];
    for (0..M) |r| {
        slp[r] = 0;
        posp[r] = @intCast(pos0 + r);
        scp[r] = 0;
    }
    _ = total_kv;

    const pa = c.Q4QsaAttnParams{
        .n_tokens = M,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .compress_ratio = 64,
        .max_sel_blocks = 33,
        .token_budget = 2048,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .flags = 2, // dense_only fast path
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, k_pool, 0, 2);
    c.q4_metal_set_buf(ctx, v_pool, 0, 3);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_b, 0, 7);
    c.q4_metal_set_buf(ctx, sel_c, 0, 8);
    c.q4_metal_set_buf(ctx, out_ref, 0, 9);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_heads, M, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, k_pool, 0, 2);
    c.q4_metal_set_buf(ctx, v_pool, 0, 3);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, out_nax, 0, 7);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4QsaAttnParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_nax, n_heads, (M + 15) / 16, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const pr: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_ref).?));
    const pn: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
    var max_err: f32 = 0.0;
    for (0..M * n_heads * D) |i| {
        const e = @abs(bf16ToF32(pr[i]) - bf16ToF32(pn[i]));
        if (e > max_err) max_err = e;
    }
    try std.testing.expect(max_err < 0.02);

    // Also verify Wave 3B-1 Zero-SRAM 8:1 GQA Split-K QSA Decode (M=1 with num_splits=32 > kv_len AND M=4)!
    const k_sk = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_splitk");
    const k_cb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_combine");
    try std.testing.expect(k_sk >= 0 and k_cb >= 0);
    const sp_o = c.q4_metal_alloc_shared(ctx, 16 * n_heads * 32 * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sp_o);
    const sp_ml = c.q4_metal_alloc_shared(ctx, 16 * n_heads * 32 * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sp_ml);
    const out_sk = c.q4_metal_alloc_shared(ctx, 4 * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_sk);

    // M = 1 (pos = 16 -> kv_len = 17 < num_splits = 32, exercises empty splits!)
    var pa1 = pa;
    pa1.n_tokens = 1;
    pa1.flags = 2 | (32 << 8);
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, k_pool, 0, 1);
    c.q4_metal_set_buf(ctx, v_pool, 0, 2);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 5);
    c.q4_metal_set_buf(ctx, sel_b, 0, 6);
    c.q4_metal_set_buf(ctx, sel_c, 0, 7);
    c.q4_metal_set_buf(ctx, sp_o, 0, 8);
    c.q4_metal_set_buf(ctx, sp_ml, 0, 9);
    c.q4_metal_set_bytes(ctx, &pa1, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_sk, n_kv, 32, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, sp_o, 0, 0);
    c.q4_metal_set_buf(ctx, sp_ml, 0, 1);
    c.q4_metal_set_buf(ctx, g_buf, 0, 2);
    c.q4_metal_set_buf(ctx, out_sk, 0, 3);
    c.q4_metal_set_bytes(ctx, &pa1, @sizeOf(c.Q4QsaAttnParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_cb, n_heads, 4, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const psk: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_sk).?));
    var max_sk_err: f32 = 0.0;
    for (0..n_heads * D) |i| {
        const v = bf16ToF32(psk[i]);
        try std.testing.expect(!std.math.isNan(v));
        const e = @abs(bf16ToF32(pr[i]) - v);
        if (e > max_sk_err) max_sk_err = e;
    }
    try std.testing.expect(max_sk_err < 0.02);
}

test "GPU vs GPU parity: Wave 3B-1 Zero-Barrier NAX M=16 + GDN Split4 + MoE M=1 Fused" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    // 1. q4_qmm_nax_m16 vs q4_qmm_decode on M=16, N=128, K=512 (Q8 gs=64)
    const k_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_m16 = c.q4_metal_get_kernel(ctx, "q4_qmm_nax_m16");
    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    try std.testing.expect(k_dec >= 0 and k_m16 >= 0 and k_xs >= 0);

    const M: usize = 16;
    const N: usize = 128;
    const K: usize = 512;
    const xb = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xb);
    const wb = c.q4_metal_alloc_shared(ctx, N * K) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wb);
    const scb = c.q4_metal_alloc_shared(ctx, N * (K / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scb);
    const bib = c.q4_metal_alloc_shared(ctx, N * (K / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bib);
    const xsb = c.q4_metal_alloc_shared(ctx, M * (K / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xsb);
    const y_ref = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ref);
    const y_m16 = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_m16);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(xb).?));
    const wp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(wb).?);
    const scp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(scb).?));
    const bip: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bib).?));
    for (0..M * K) |i| xp[i] = f32ToBf16(deterministicVal(i + 31));
    for (0..N * K) |i| wp[i] = @intCast((i * 17 + 5) & 0xFF);
    for (0..N * (K / 64)) |i| {
        scp[i] = f32ToBf16(0.01);
        bip[i] = f32ToBf16(-1.28);
    }

    const pq = c.Q4QmmParams{ .M = M, .N = N, .K = K, .mode = 2, .group_size = 64 };
    const px = c.Q4XsumParams{ .rows = M, .K = K };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, wb, 0, 1);
    c.q4_metal_set_buf(ctx, scb, 0, 2);
    c.q4_metal_set_buf(ctx, bib, 0, 3);
    c.q4_metal_set_buf(ctx, y_ref, 0, 4);
    c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_dec, N / 4, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, xsb, 0, 1);
    c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((K / 64) + 15) / 16, M, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, wb, 0, 1);
    c.q4_metal_set_buf(ctx, scb, 0, 2);
    c.q4_metal_set_buf(ctx, bib, 0, 3);
    c.q4_metal_set_buf(ctx, y_m16, 0, 4);
    c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
    c.q4_metal_set_buf(ctx, xsb, 0, 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_m16, N / 16, 1, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yr: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ref).?));
    const ym: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_m16).?));
    var max_rel: f32 = 0.0;
    for (0..M * N) |i| {
        const a = bf16ToF32(yr[i]);
        const b = bf16ToF32(ym[i]);
        try std.testing.expect(!std.math.isNan(b));
        const r = @abs(a - b) / @max(@abs(a), 1.0);
        if (r > max_rel) max_rel = r;
    }
    try std.testing.expect(max_rel < 0.02);
}

test "GPU vs GPU parity: Fused q4_hc_inject_rms vs q4_hc_inject + q4_group_rms_norm_bf16" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_inj = c.q4_metal_get_kernel(ctx, "q4_hc_inject");
    const k_rms = c.q4_metal_get_kernel(ctx, "q4_group_rms_norm_bf16");
    const k_fused = c.q4_metal_get_kernel(ctx, "q4_hc_inject_rms");
    try std.testing.expect(k_inj >= 0 and k_rms >= 0 and k_fused >= 0);

    const H: usize = 2048;
    const HC: usize = 4;
    const DIM: usize = H * HC;
    const max_m: usize = 16;

    const h_ref = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ref);
    const h_fus = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_fus);
    const sub_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sub_b);
    const inj_b = c.q4_metal_alloc_shared(ctx, max_m * HC * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(inj_b);
    const nw_b = c.q4_metal_alloc_shared(ctx, DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_b);
    const n_ref = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(n_ref);
    const n_fus = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(n_fus);

    const hrp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ref).?));
    const hfp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_fus).?));
    const sp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sub_b).?));
    const ip: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_b).?));
    const wp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_b).?));
    for (0..max_m * H) |i| sp[i] = f32ToBf16(deterministicVal(i + 17));
    for (0..max_m * HC) |i| ip[i] = 0.5 + 0.4 * deterministicVal(i + 83);
    for (0..DIM) |i| wp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 41));

    for ([_]u32{ 1, 16 }) |M| {
        for (0..M * DIM) |i| {
            const v = f32ToBf16(deterministicVal(i + 101));
            hrp[i] = v;
            hfp[i] = v;
        }
        const pinj = c.Q4HcInjectParams{ .rows = M, .hidden_size = H, .hc_count = HC };
        const prms = c.Q4RmsNormParams{ .rows = M, .dim = DIM, .group_size = H, .eps = 1e-6 };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, sub_b, 0, 1);
        c.q4_metal_set_buf(ctx, inj_b, 0, 2);
        c.q4_metal_set_bytes(ctx, &pinj, @sizeOf(c.Q4HcInjectParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_inj, M, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, nw_b, 0, 1);
        c.q4_metal_set_buf(ctx, n_ref, 0, 2);
        c.q4_metal_set_bytes(ctx, &prms, @sizeOf(c.Q4RmsNormParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_rms, HC, M, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, h_fus, 0, 0);
        c.q4_metal_set_buf(ctx, sub_b, 0, 1);
        c.q4_metal_set_buf(ctx, inj_b, 0, 2);
        c.q4_metal_set_buf(ctx, nw_b, 0, 3);
        c.q4_metal_set_buf(ctx, n_fus, 0, 4);
        c.q4_metal_set_bytes(ctx, &prms, @sizeOf(c.Q4RmsNormParams), 5);
        c.q4_metal_dispatch_threadgroups(ctx, k_fused, HC, M, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const nrp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(n_ref).?));
        const nfp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(n_fus).?));
        for (0..M * DIM) |i| {
            try std.testing.expectEqual(hrp[i], hfp[i]);
            const diff = @abs(bf16ToF32(nrp[i]) - bf16ToF32(nfp[i]));
            try std.testing.expect(diff < 0.01);
        }
    }
}

test "GPU parity: Milestone 3 GDN Verify + 1-Dispatch Replay Commit (commit_len=1..7) BIT-EXACT" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ref = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_ver = c.q4_metal_get_kernel(ctx, "q4_gdn_step_verify");
    const k_rep = c.q4_metal_get_kernel(ctx, "q4_gdn_replay_commit");
    try std.testing.expect(k_ref >= 0 and k_ver >= 0 and k_rep >= 0);

    const n_layers: usize = 2;
    const M: usize = 8;
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv; // 8192
    const ssm_layer_elems = n_v * dv * dk;

    const conv_b = c.q4_metal_alloc_shared(ctx, n_layers * M * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(conv_b);
    const a_b = c.q4_metal_alloc_shared(ctx, n_layers * M * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_b);
    const b_b = c.q4_metal_alloc_shared(ctx, n_layers * M * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_b);
    const w_blob = c.q4_metal_alloc_shared(ctx, n_layers * 2 * 256) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_blob);
    const offs_b = c.q4_metal_alloc_shared(ctx, n_layers * 2 * @sizeOf(u64)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(offs_b);

    const ssm_init = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_init);
    const ssm_ref = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_ref);
    const ssm_dst = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_dst);

    const y_ref = c.q4_metal_alloc_shared(ctx, M * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ref);
    const y_ver = c.q4_metal_alloc_shared(ctx, M * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ver);
    const sl_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    @memset(@as([*]u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?)))[0..M], 0);

    const cp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(conv_b).?));
    const ap: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_b).?));
    const bp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_b).?));
    const wp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w_blob).?);
    const op: [*]u64 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(offs_b).?));
    const s0p: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_init).?));

    for (0..n_layers * M * conv_dim) |i| cp[i] = f32ToBf16(deterministicVal(i + 13));
    for (0..n_layers * M * n_v) |i| {
        ap[i] = f32ToBf16(0.2 * deterministicVal(i + 47));
        bp[i] = f32ToBf16(0.5 * deterministicVal(i + 91));
    }
    for (0..n_layers) |l| {
        const a_off: usize = (l * 2 + 0) * 256;
        const dt_off: usize = (l * 2 + 1) * 256;
        op[l * 2 + 0] = a_off;
        op[l * 2 + 1] = dt_off;
        const al: [*]u16 = @ptrCast(@alignCast(wp + a_off));
        const db: [*]u16 = @ptrCast(@alignCast(wp + dt_off));
        for (0..n_v) |h| {
            al[h] = f32ToBf16(-1.5 + 0.05 * @as(f32, @floatFromInt(h + l)));
            db[h] = f32ToBf16(-0.3 + 0.02 * @as(f32, @floatFromInt(h)));
        }
    }
    for (0..n_layers * ssm_layer_elems) |i| s0p[i] = 0.05 * deterministicVal(i + 7);

    // 1. Verify full M=8 output & final state match sequential q4_gdn_step bit-for-bit!
    const srp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_ref).?));
    const sdp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_dst).?));
    @memcpy(srp[0 .. n_layers * ssm_layer_elems], s0p[0 .. n_layers * ssm_layer_elems]);

    const p_full = c.Q4GdnStepParams{
        .n_tokens = M,
        .n_k = n_k,
        .n_v = n_v,
        .dk = dk,
        .dv = dv,
        .single_slot_id = 0,
        .is_batched_slots = 0,
        .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
    };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, conv_b, 0, 0);
    c.q4_metal_set_buf(ctx, a_b, 0, 1);
    c.q4_metal_set_buf(ctx, b_b, 0, 2);
    c.q4_metal_set_buf(ctx, w_blob, 0, 3);
    c.q4_metal_set_buf(ctx, w_blob, 256, 4);
    c.q4_metal_set_buf(ctx, ssm_ref, 0, 5);
    c.q4_metal_set_buf(ctx, y_ref, 0, 6);
    c.q4_metal_set_buf(ctx, sl_b, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_full, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, conv_b, 0, 0);
    c.q4_metal_set_buf(ctx, a_b, 0, 1);
    c.q4_metal_set_buf(ctx, b_b, 0, 2);
    c.q4_metal_set_buf(ctx, w_blob, 0, 3);
    c.q4_metal_set_buf(ctx, w_blob, 256, 4);
    c.q4_metal_set_buf(ctx, ssm_init, 0, 5);
    c.q4_metal_set_buf(ctx, ssm_dst, 0, 6);
    c.q4_metal_set_buf(ctx, y_ver, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_full, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_ver, n_v, 4, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yrp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ref).?));
    const yvp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ver).?));
    for (0..M * n_v * dv) |i| try std.testing.expectEqual(yrp[i], yvp[i]);
    for (0..ssm_layer_elems) |i| try std.testing.expectEqual(srp[i], sdp[i]);

    // 2. Verify 1-dispatch multi-layer replay commit matches sequential q4_gdn_step across ALL commit_len = 1..7!
    for (1..M) |clen| {
        @memcpy(srp[0 .. n_layers * ssm_layer_elems], s0p[0 .. n_layers * ssm_layer_elems]);
        const p_sub = c.Q4GdnStepParams{
            .n_tokens = @intCast(clen),
            .n_k = n_k,
            .n_v = n_v,
            .dk = dk,
            .dv = dv,
            .single_slot_id = 0,
            .is_batched_slots = 0,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
        };
        const p_rep = c.Q4GdnReplayParams{
            .n_layers = n_layers,
            .n_k = n_k,
            .n_v = n_v,
            .dk = dk,
            .dv = dv,
            .slot_id = 0,
            .max_slots = 1,
            .commit_len = @intCast(clen),
            .max_verify = M,
            .conv_dim = conv_dim,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
        };
        c.q4_metal_begin(ctx, 0);
        for (0..n_layers) |l| {
            c.q4_metal_set_buf(ctx, conv_b, l * M * conv_dim * 2, 0);
            c.q4_metal_set_buf(ctx, a_b, l * M * n_v * 2, 1);
            c.q4_metal_set_buf(ctx, b_b, l * M * n_v * 2, 2);
            c.q4_metal_set_buf(ctx, w_blob, (l * 2 + 0) * 256, 3);
            c.q4_metal_set_buf(ctx, w_blob, (l * 2 + 1) * 256, 4);
            c.q4_metal_set_buf(ctx, ssm_ref, l * ssm_layer_elems * 4, 5);
            c.q4_metal_set_buf(ctx, y_ref, 0, 6);
            c.q4_metal_set_buf(ctx, sl_b, 0, 7);
            c.q4_metal_set_bytes(ctx, &p_sub, @sizeOf(c.Q4GdnStepParams), 8);
            c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_v, 1, 1, 128, 1, 1);
        }
        c.q4_metal_set_buf(ctx, conv_b, 0, 0);
        c.q4_metal_set_buf(ctx, a_b, 0, 1);
        c.q4_metal_set_buf(ctx, b_b, 0, 2);
        c.q4_metal_set_buf(ctx, w_blob, 0, 3);
        c.q4_metal_set_buf(ctx, offs_b, 0, 4);
        c.q4_metal_set_buf(ctx, ssm_init, 0, 5);
        c.q4_metal_set_buf(ctx, ssm_dst, 0, 6);
        c.q4_metal_set_bytes(ctx, &p_rep, @sizeOf(c.Q4GdnReplayParams), 7);
        c.q4_metal_dispatch_threadgroups(ctx, k_rep, n_v, 4, n_layers, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        for (0..n_layers * ssm_layer_elems) |i| {
            try std.testing.expectEqual(srp[i], sdp[i]);
        }
    }
}

test "GPU parity: Milestone 3 PLE & GDN Conv Verify + 1-Dispatch Rollback BIT-EXACT" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ple_ref = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_add");
    const k_ple_ver = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_verify");
    const k_ple_rb = c.q4_metal_get_kernel(ctx, "q4_ple_conv_rollback");
    const k_gdn_ref = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu");
    const k_gdn_ver = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu_verify");
    const k_gdn_rb = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_rollback_all");
    try std.testing.expect(k_ple_ref >= 0 and k_ple_ver >= 0 and k_ple_rb >= 0 and k_gdn_ref >= 0 and k_gdn_ver >= 0 and k_gdn_rb >= 0);

    const C: usize = 512;
    const M: usize = 8;
    const ple_sl: usize = 9;
    const gdn_sl: usize = 3;

    const h_ref = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ref);
    const h_ver = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ver);
    const gated = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gated);
    const x_tr = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_tr);
    const cw = c.q4_metal_alloc_shared(ctx, C * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw);
    const sl_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    @memset(@as([*]u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?)))[0..M], 0);

    const ps_init = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_init);
    const ps_ref = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_ref);
    const ps_dst = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_dst);

    const gs_init = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_init);
    const gs_ref = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_ref);
    const gs_dst = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_dst);

    const hrp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ref).?));
    const hvp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ver).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gated).?));
    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_tr).?));
    const cwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw).?));
    const psi: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_init).?));
    const psr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_ref).?));
    const psd: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_dst).?));
    const gsi: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_init).?));
    const gsr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_ref).?));
    const gsd: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_dst).?));

    for (0..M * C) |i| {
        const v = f32ToBf16(deterministicVal(i + 5));
        hrp[i] = v;
        hvp[i] = v;
        gp[i] = f32ToBf16(deterministicVal(i + 29));
        xp[i] = f32ToBf16(deterministicVal(i + 61));
    }
    for (0..C * 4) |i| cwp[i] = f32ToBf16(0.25 * deterministicVal(i + 11));
    for (0..ple_sl * C) |i| psi[i] = f32ToBf16(deterministicVal(i + 101));
    for (0..gdn_sl * C) |i| gsi[i] = f32ToBf16(deterministicVal(i + 203));

    // Check full M=8 verify parity + commit_len=1..7 rollback parity for BOTH PLE and GDN convs!
    @memcpy(psr[0 .. ple_sl * C], psi[0 .. ple_sl * C]);
    @memcpy(gsr[0 .. gdn_sl * C], gsi[0 .. gdn_sl * C]);
    const pp_full = c.Q4PleConvParams{ .n_tokens = M, .channels = C, .kernel_size = 4, .dilation = 3, .state_len = ple_sl, .single_slot_id = 0, .is_batched_slots = 0 };
    const pg_full = c.Q4GdnConvParams{ .n_tokens = M, .channels = C, .kernel_size = 4, .state_len = gdn_sl, .single_slot_id = 0, .is_batched_slots = 0 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, h_ref, 0, 0);
    c.q4_metal_set_buf(ctx, gated, 0, 1);
    c.q4_metal_set_buf(ctx, x_tr, 0, 2);
    c.q4_metal_set_buf(ctx, cw, 0, 3);
    c.q4_metal_set_buf(ctx, ps_ref, 0, 4);
    c.q4_metal_set_buf(ctx, sl_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &pp_full, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_ple_ref, C / 256, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, h_ver, 0, 0);
    c.q4_metal_set_buf(ctx, gated, 0, 1);
    c.q4_metal_set_buf(ctx, x_tr, 0, 2);
    c.q4_metal_set_buf(ctx, cw, 0, 3);
    c.q4_metal_set_buf(ctx, ps_init, 0, 4);
    c.q4_metal_set_buf(ctx, ps_dst, 0, 5);
    c.q4_metal_set_bytes(ctx, &pp_full, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_ple_ver, C / 256, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    try std.testing.expectEqualSlices(u16, hrp[0 .. M * C], hvp[0 .. M * C]);
    try std.testing.expectEqualSlices(u16, psr[0 .. ple_sl * C], psd[0 .. ple_sl * C]);

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_tr, 0, 0);
    c.q4_metal_set_buf(ctx, cw, 0, 1);
    c.q4_metal_set_buf(ctx, gs_ref, 0, 2);
    c.q4_metal_set_buf(ctx, h_ref, 0, 3);
    c.q4_metal_set_buf(ctx, sl_b, 0, 4);
    c.q4_metal_set_bytes(ctx, &pg_full, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ref, C / 64, 1, 1, 64, 1, 1);

    c.q4_metal_set_buf(ctx, x_tr, 0, 0);
    c.q4_metal_set_buf(ctx, cw, 0, 1);
    c.q4_metal_set_buf(ctx, gs_init, 0, 2);
    c.q4_metal_set_buf(ctx, gs_dst, 0, 3);
    c.q4_metal_set_buf(ctx, h_ver, 0, 4);
    c.q4_metal_set_bytes(ctx, &pg_full, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ver, C / 64, 1, 1, 64, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    try std.testing.expectEqualSlices(u16, hrp[0 .. M * C], hvp[0 .. M * C]);
    try std.testing.expectEqualSlices(u16, gsr[0 .. gdn_sl * C], gsd[0 .. gdn_sl * C]);

    for (1..M) |clen| {
        @memcpy(psr[0 .. ple_sl * C], psi[0 .. ple_sl * C]);
        @memcpy(gsr[0 .. gdn_sl * C], gsi[0 .. gdn_sl * C]);
        const pp_sub = c.Q4PleConvParams{ .n_tokens = @intCast(clen), .channels = C, .kernel_size = 4, .dilation = 3, .state_len = ple_sl, .single_slot_id = 0, .is_batched_slots = 0 };
        const prb = c.Q4PleRollbackParams{ .channels = C, .state_len = ple_sl, .slot_id = 0, .commit_len = @intCast(clen) };
        const pg_sub = c.Q4GdnConvParams{ .n_tokens = @intCast(clen), .channels = C, .kernel_size = 4, .state_len = gdn_sl, .single_slot_id = 0, .is_batched_slots = 0 };
        const grb = c.Q4GdnReplayParams{ .n_layers = 1, .n_k = 1, .n_v = 1, .dk = 128, .dv = 128, .slot_id = 0, .max_slots = 1, .commit_len = @intCast(clen), .max_verify = M, .conv_dim = C, .q_inv_scale = 1.0 };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, gated, 0, 1);
        c.q4_metal_set_buf(ctx, x_tr, 0, 2);
        c.q4_metal_set_buf(ctx, cw, 0, 3);
        c.q4_metal_set_buf(ctx, ps_ref, 0, 4);
        c.q4_metal_set_buf(ctx, sl_b, 0, 5);
        c.q4_metal_set_bytes(ctx, &pp_sub, @sizeOf(c.Q4PleConvParams), 6);
        c.q4_metal_dispatch_threadgroups(ctx, k_ple_ref, C / 256, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, ps_init, 0, 0);
        c.q4_metal_set_buf(ctx, x_tr, 0, 1);
        c.q4_metal_set_buf(ctx, ps_dst, 0, 2);
        c.q4_metal_set_bytes(ctx, &prb, @sizeOf(c.Q4PleRollbackParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_ple_rb, C / 256, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, x_tr, 0, 0);
        c.q4_metal_set_buf(ctx, cw, 0, 1);
        c.q4_metal_set_buf(ctx, gs_ref, 0, 2);
        c.q4_metal_set_buf(ctx, h_ref, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_bytes(ctx, &pg_sub, @sizeOf(c.Q4GdnConvParams), 5);
        c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ref, C / 64, 1, 1, 64, 1, 1);

        c.q4_metal_set_buf(ctx, gs_init, 0, 0);
        c.q4_metal_set_buf(ctx, x_tr, 0, 1);
        c.q4_metal_set_buf(ctx, gs_dst, 0, 2);
        c.q4_metal_set_bytes(ctx, &grb, @sizeOf(c.Q4GdnReplayParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_gdn_rb, C / 256, 1, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        try std.testing.expectEqualSlices(u16, psr[0 .. ple_sl * C], psd[0 .. ple_sl * C]);
        try std.testing.expectEqualSlices(u16, gsr[0 .. gdn_sl * C], gsd[0 .. gdn_sl * C]);
    }
}

test "GPU vs CPU parity: Milestone 3 DFlash2 Grouped Dynamic Causal Conv" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_dflash_conv_prepare");
    const k_fin = c.q4_metal_get_kernel(ctx, "q4_dflash_conv_finish_add_rms");
    try std.testing.expect(k_prep >= 0 and k_fin >= 0);

    const B: usize = 8;
    const H: usize = 2048;
    const G: usize = 128;
    const GS: usize = 16;

    const proj_b = c.q4_metal_alloc_shared(ctx, B * 4 * G * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(proj_b);
    const x_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_b);
    const base0_b = c.q4_metal_alloc_shared(ctx, 2 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(base0_b);
    const base1_b = c.q4_metal_alloc_shared(ctx, 2 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(base1_b);
    const y_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_b);
    const d1_b = c.q4_metal_alloc_shared(ctx, B * 2 * G * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(d1_b);
    const res_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(res_b);
    const nw_b = c.q4_metal_alloc_shared(ctx, H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_b);
    const norm_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(norm_b);

    const pp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(proj_b).?));
    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?));
    const b0p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(base0_b).?));
    const b1p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(base1_b).?));
    const rp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(res_b).?));
    const nwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_b).?));
    for (0..B * 4 * G) |i| pp[i] = f32ToBf16(0.2 * deterministicVal(i + 17));
    for (0..B * H) |i| {
        xp[i] = f32ToBf16(deterministicVal(i + 3));
        rp[i] = f32ToBf16(deterministicVal(i + 71));
    }
    for (0..2 * H) |i| {
        b0p[i] = f32ToBf16(0.5 * deterministicVal(i + 23));
        b1p[i] = f32ToBf16(0.5 * deterministicVal(i + 53));
    }
    for (0..H) |i| nwp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 97));

    var res_orig: [B * H]u16 = undefined;
    @memcpy(&res_orig, rp[0 .. B * H]);

    const p = c.Q4DflashConvParams{ .rows = B, .hidden_size = H, .block_size = B, .num_groups = G, .group_size = GS, .eps = 1e-6, .has_residual = 1 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, proj_b, 0, 0);
    c.q4_metal_set_buf(ctx, x_b, 0, 1);
    c.q4_metal_set_buf(ctx, base0_b, 0, 2);
    c.q4_metal_set_buf(ctx, y_b, 0, 3);
    c.q4_metal_set_buf(ctx, d1_b, 0, 4);
    c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4DflashConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, B, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, y_b, 0, 0);
    c.q4_metal_set_buf(ctx, d1_b, 0, 1);
    c.q4_metal_set_buf(ctx, base1_b, 0, 2);
    c.q4_metal_set_buf(ctx, res_b, 0, 3);
    c.q4_metal_set_buf(ctx, nw_b, 0, 4);
    c.q4_metal_set_buf(ctx, norm_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4DflashConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_fin, B, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_b).?));
    const np: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(norm_b).?));

    var cpu_y: [B * H]u16 = undefined;
    for (0..B) |t| {
        for (0..H) |ch| {
            const g = ch / GS;
            const d0_0 = bf16ToF32(pp[t * 4 * G + g]);
            const d0_1 = bf16ToF32(pp[t * 4 * G + G + g]);
            var acc = (bf16ToF32(b0p[ch]) + d0_0) * bf16ToF32(xp[t * H + ch]);
            if (t >= 1) acc += (bf16ToF32(b0p[H + ch]) + d0_1) * bf16ToF32(xp[(t - 1) * H + ch]);
            cpu_y[t * H + ch] = f32ToBf16(acc);
            try std.testing.expect(@abs(bf16ToF32(cpu_y[t * H + ch]) - bf16ToF32(yp[t * H + ch])) <= 0.02);
        }
    }
    for (0..B) |t| {
        var s_row: [H]f32 = undefined;
        var sq: f32 = 0.0;
        for (0..H) |ch| {
            const g = ch / GS;
            const d1_0 = bf16ToF32(pp[t * 4 * G + 2 * G + g]);
            const d1_1 = bf16ToF32(pp[t * 4 * G + 3 * G + g]);
            var acc = (bf16ToF32(b1p[ch]) + d1_0) * bf16ToF32(yp[t * H + ch]);
            if (t >= 1) acc += (bf16ToF32(b1p[H + ch]) + d1_1) * bf16ToF32(yp[(t - 1) * H + ch]);
            const c_bf = bf16ToF32(f32ToBf16(acc));
            const s_val = c_bf + bf16ToF32(res_orig[t * H + ch]);
            s_row[ch] = s_val;
            sq += s_val * s_val;
            try std.testing.expect(@abs(bf16ToF32(f32ToBf16(s_val)) - bf16ToF32(rp[t * H + ch])) <= 0.02);
        }
        const inv_rms = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + 1e-6);
        for (0..H) |ch| {
            const exp_n = s_row[ch] * inv_rms * bf16ToF32(nwp[ch]);
            try std.testing.expect(@abs(exp_n - bf16ToF32(np[t * H + ch])) <= 0.03);
        }
    }
}

test "GPU vs CPU parity: Milestone 3 Top-16 Exact + CandidateSelector Walk + MTP AddEmb" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_s1 = c.q4_metal_get_kernel(ctx, "q4_topk16_stage1");
    const k_s2 = c.q4_metal_get_kernel(ctx, "q4_topk16_stage2");
    const k_walk = c.q4_metal_get_kernel(ctx, "q4_dflash_selector_walk");
    const k_mtp = c.q4_metal_get_kernel(ctx, "q4_mtp_add_emb");
    try std.testing.expect(k_s1 >= 0 and k_s2 >= 0 and k_walk >= 0 and k_mtp >= 0);

    // 1. Exact Top-16 over 248,320 vocab with planted winners + deterministic tie-break
    const V: usize = 248_320;
    const P: usize = 7;
    const K: usize = 16;
    const R: usize = 256;

    const lb = c.q4_metal_alloc_shared(ctx, P * V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(lb);
    const pvb = c.q4_metal_alloc_shared(ctx, P * 256 * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pvb);
    const pib = c.q4_metal_alloc_shared(ctx, P * 256 * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pib);
    const cib = c.q4_metal_alloc_shared(ctx, P * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cib);
    const cvb = c.q4_metal_alloc_shared(ctx, P * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cvb);

    const lp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(lb).?));
    @memset(lp[0 .. P * V], f32ToBf16(-5.0));

    // Plant 20 distinct sorted winners per row (including a tie at ranks 3 & 4 -> smaller ID must win!)
    var exp_ids: [P][K]u32 = undefined;
    for (0..P) |row| {
        const base = row * V;
        for (0..K) |rank| {
            const tok_id: usize = (rank * 13_579 + row * 997 + 42) % V;
            const score: f32 = 20.0 - @as(f32, @floatFromInt(rank));
            lp[base + tok_id] = f32ToBf16(score);
            exp_ids[row][rank] = @intCast(tok_id);
        }
    }

    const ptk = c.Q4Topk16Params{ .rows = P, .vocab_size = V, .top_k = K, .num_chunks = 256 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, lb, 0, 0);
    c.q4_metal_set_buf(ctx, pvb, 0, 1);
    c.q4_metal_set_buf(ctx, pib, 0, 2);
    c.q4_metal_set_bytes(ctx, &ptk, @sizeOf(c.Q4Topk16Params), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_s1, 256, P, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, pvb, 0, 0);
    c.q4_metal_set_buf(ctx, pib, 0, 1);
    c.q4_metal_set_buf(ctx, cib, 0, 2);
    c.q4_metal_set_buf(ctx, cvb, 0, 3);
    c.q4_metal_set_bytes(ctx, &ptk, @sizeOf(c.Q4Topk16Params), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_s2, P, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const cip: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cib).?));
    const cvp: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cvb).?));
    for (0..P) |row| {
        for (0..K) |rank| {
            try std.testing.expectEqual(exp_ids[row][rank], cip[row * K + rank]);
            try std.testing.expectEqual(@as(f32, 20.0 - @as(f32, @floatFromInt(rank))), cvp[row * K + rank]);
        }
    }

    // 2. CandidateSelector greedy path walk against exact CPU reference
    const small_v: usize = 2048;
    const hp_b = c.q4_metal_alloc_shared(ctx, P * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hp_b);
    const pred_b = c.q4_metal_alloc_shared(ctx, small_v * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pred_b);
    const succ_b = c.q4_metal_alloc_shared(ctx, small_v * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(succ_b);
    const dt_b = c.q4_metal_alloc_shared(ctx, P * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_b);

    const ci_mut: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cib).?));
    const cv_mut: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cvb).?));
    const hpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hp_b).?));
    const prp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pred_b).?));
    const sup: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(succ_b).?));
    for (0..P * K) |i| {
        ci_mut[i] = @intCast((i * 37 + 11) % small_v);
        cv_mut[i] = 1.0 * deterministicVal(i + 3);
    }
    for (0..P * R) |i| hpp[i] = f32ToBf16(deterministicVal(i + 19));
    for (0..small_v * R) |i| {
        prp[i] = f32ToBf16(deterministicVal(i + 41));
        sup[i] = f32ToBf16(deterministicVal(i + 83));
    }

    const anchor: u32 = 77;
    const pw = c.Q4DflashWalkParams{ .n_slots = P, .top_k = K, .rank = R, .anchor_token = anchor };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cib, 0, 0);
    c.q4_metal_set_buf(ctx, cvb, 0, 1);
    c.q4_metal_set_buf(ctx, hp_b, 0, 2);
    c.q4_metal_set_buf(ctx, pred_b, 0, 3);
    c.q4_metal_set_buf(ctx, succ_b, 0, 4);
    c.q4_metal_set_buf(ctx, dt_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &pw, @sizeOf(c.Q4DflashWalkParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_walk, 1, 1, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const dtp: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_b).?));
    var prev_tok = anchor;
    for (0..P) |e| {
        var best_sc: f32 = -std.math.inf(f32);
        var best_tok: u32 = ci_mut[e * K];
        for (0..K) |ci| {
            const cid = ci_mut[e * K + ci];
            var dp: f32 = 0.0;
            for (0..R) |r| {
                dp += bf16ToF32(hpp[e * R + r]) * bf16ToF32(prp[@as(usize, prev_tok) * R + r]) * bf16ToF32(sup[@as(usize, cid) * R + r]);
            }
            const sc = cv_mut[e * K + ci] + dp;
            if (sc > best_sc) {
                best_sc = sc;
                best_tok = cid;
            }
        }
        try std.testing.expectEqual(best_tok, dtp[e]);
        prev_tok = best_tok;
    }

    // 3. q4_mtp_add_emb broadcast across 4 HC streams
    const rows: usize = 3;
    const H: usize = 2048;
    const hy_b = c.q4_metal_alloc_shared(ctx, rows * 4 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hy_b);
    const em_b = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(em_b);
    const hyp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hy_b).?));
    const emp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(em_b).?));
    var hy_orig: [rows * 4 * H]u16 = undefined;
    for (0..rows * 4 * H) |i| {
        const v = f32ToBf16(deterministicVal(i + 5));
        hyp[i] = v;
        hy_orig[i] = v;
    }
    for (0..rows * H) |i| emp[i] = f32ToBf16(deterministicVal(i + 37));

    const pm = c.Q4HcInjectParams{ .rows = rows, .hidden_size = H, .hc_count = 4 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, hy_b, 0, 0);
    c.q4_metal_set_buf(ctx, em_b, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4HcInjectParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_mtp, 4, rows, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    for (0..rows) |r| {
        for (0..4) |s| {
            for (0..H) |d| {
                const idx = (r * 4 + s) * H + d;
                const exp = f32ToBf16(bf16ToF32(hy_orig[idx]) + bf16ToF32(emp[r * H + d]));
                try std.testing.expectEqual(exp, hyp[idx]);
            }
        }
    }
}

test "GPU vs GPU parity: Q8 and Q4 paged QSA KV compression vs BF16 (append + paged + splitk)" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_paged = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    const k_splitk = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_splitk");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_combine");
    try std.testing.expect(k_prep >= 0 and k_paged >= 0 and k_splitk >= 0 and k_comb >= 0);

    const T: u32 = 36; // spans 3 KV blocks of 16 tokens
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const num_blks: u32 = 4;

    const qproj_b = c.q4_metal_alloc_shared(ctx, T * H * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_b);
    const kproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_b);
    const vproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_b);
    const qn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qn_b);
    const kn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kn_b);
    const q_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, num_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_b);
    const spl_o = c.q4_metal_alloc_shared(ctx, 16 * H * 8 * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(spl_o);
    const spl_ml = c.q4_metal_alloc_shared(ctx, 16 * H * 8 * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(spl_ml);

    const qpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_b).?));
    const kpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_b).?));
    const vpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_b).?));
    const qnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qn_b).?));
    const knp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kn_b).?));
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    for (0..T * H * 2 * D) |i| qpp[i] = f32ToBf16(deterministicVal(i + 1) * 0.7);
    for (0..T * KVH * D) |i| {
        kpp[i] = f32ToBf16(deterministicVal(i + 101) * 0.8);
        vpp[i] = f32ToBf16(deterministicVal(i + 701) * 0.9);
    }
    for (0..D) |d| {
        qnp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 3));
        knp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 19));
    }
    for (0..T) |t| {
        slp[t] = 0;
        posp[t] = @intCast(t);
    }
    // Non-identity physical block order to test paged addressing
    btp[0] = 2;
    btp[1] = 0;
    btp[2] = 3;
    btp[3] = 1;

    var ref_paged: [T * H * D]f32 = undefined;
    var ref_splitk: [H * D]f32 = undefined;

    const modes = [_]struct { mode: u32, slot_bytes: usize, max_tol: f32 }{
        .{ .mode = 0, .slot_bytes = 512, .max_tol = 0.0 },
        .{ .mode = 1, .slot_bytes = 272, .max_tol = 0.015 },
        .{ .mode = 2, .slot_bytes = 160, .max_tol = 0.09 },
    };

    const out_paged = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_paged);
    const out_splitk = c.q4_metal_alloc_shared(ctx, H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_splitk);

    for (modes) |mc| {
        const pool_bytes = @as(usize, num_blks) * KVH * blk_toks * mc.slot_bytes;
        const kp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);

        const p_prep = c.Q4QsaPrepParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .rotary_dim = 64,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
            .kv_mode = mc.mode,
        };
        const p_paged = c.Q4QsaAttnParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = 513,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 2, // dense-only
        };
        const p_split = c.Q4QsaAttnParams{
            .n_tokens = 1,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = 513,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 2 | (4 << 8), // dense-only, 4 splits
        };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
        c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
        c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
        c.q4_metal_set_buf(ctx, qn_b, 0, 3);
        c.q4_metal_set_buf(ctx, kn_b, 0, 4);
        c.q4_metal_set_buf(ctx, q_b, 0, 5);
        c.q4_metal_set_buf(ctx, g_b, 0, 6);
        c.q4_metal_set_buf(ctx, kp_b, 0, 7);
        c.q4_metal_set_buf(ctx, vp_b, 0, 8);
        c.q4_metal_set_buf(ctx, sl_b, 0, 9);
        c.q4_metal_set_buf(ctx, pos_b, 0, 10);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
        c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
        c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, T, 1, 32, 1, 1);

        // Test paged attention over all T rows
        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_paged, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_paged, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_paged, H, T, 1, 128, 1, 1);

        // Test split-K GQA8 decode attention on last row (T - 1)
        const last_q_off: usize = (T - 1) * H * D * 2;
        const last_pos_off: usize = (T - 1) * 4;
        c.q4_metal_set_buf(ctx, q_b, last_q_off, 0);
        c.q4_metal_set_buf(ctx, kp_b, 0, 1);
        c.q4_metal_set_buf(ctx, vp_b, 0, 2);
        c.q4_metal_set_buf(ctx, sl_b, last_pos_off, 3);
        c.q4_metal_set_buf(ctx, pos_b, last_pos_off, 4);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 5);
        c.q4_metal_set_buf(ctx, sel_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, spl_o, 0, 8);
        c.q4_metal_set_buf(ctx, spl_ml, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_split, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_splitk, KVH, 4, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, spl_o, 0, 0);
        c.q4_metal_set_buf(ctx, spl_ml, 0, 1);
        c.q4_metal_set_buf(ctx, g_b, last_q_off, 2);
        c.q4_metal_set_buf(ctx, out_splitk, 0, 3);
        c.q4_metal_set_bytes(ctx, &p_split, @sizeOf(c.Q4QsaAttnParams), 4);
        c.q4_metal_dispatch_threadgroups(ctx, k_comb, H, 4, 1, 32, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const op: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_paged).?));
        const os: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_splitk).?));
        if (mc.mode == 0) {
            for (0..T * H * D) |i| ref_paged[i] = bf16ToF32(op[i]);
            for (0..H * D) |i| ref_splitk[i] = bf16ToF32(os[i]);
        } else {
            var max_ep: f32 = 0;
            for (0..T * H * D) |i| {
                const e = @abs(bf16ToF32(op[i]) - ref_paged[i]);
                if (e > max_ep) max_ep = e;
            }
            var max_es: f32 = 0;
            var max_cross: f32 = 0;
            for (0..H * D) |i| {
                const sv = bf16ToF32(os[i]);
                const pv = bf16ToF32(op[(T - 1) * H * D + i]);
                const e = @abs(sv - ref_splitk[i]);
                const ce = @abs(sv - pv);
                if (e > max_es) max_es = e;
                if (ce > max_cross) max_cross = ce;
            }
            try std.testing.expect(max_ep < mc.max_tol);
            try std.testing.expect(max_es < mc.max_tol);
            try std.testing.expect(max_cross < 0.01);
        }
    }
}
