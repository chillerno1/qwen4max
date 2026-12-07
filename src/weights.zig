const std = @import("std");
const c = std.c;
const metal = @import("metal.zig");
const specs = @import("specs.zig");
const safetensors = @import("safetensors.zig");
const ple = @import("ple.zig");

const Arch = specs.Arch;
const BufRef = specs.BufRef;

const PROT_READ: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x0002;
const MAP_FAILED_ADDR: usize = std.math.maxInt(usize);

extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

pub const cache_magic: [8]u8 = "Q4MW0001".*;
pub const cache_version: u32 = 1;
pub const page_align: usize = 16384;
pub const tensor_align: usize = 64;

inline fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

pub const QuantLinearRef = extern struct {
    mode: u32 = 0, // 0=bf16, 2=q8_gs64, 3=q8_gs128, 4=q6_gs64, 5=q4_gs64
    group_size: u32 = 64,
    out_dim: u32 = 0,
    in_dim: u32 = 0,
    w_off: u64 = 0,
    w_len: u64 = 0,
    sc_off: u64 = 0,
    sc_len: u64 = 0,
    bi_off: u64 = 0,
    bi_len: u64 = 0,
};

pub const TensorSliceRef = extern struct {
    off: u64 = 0,
    len: u64 = 0,
};

pub const HyperConnRef = extern struct {
    hc_norm: TensorSliceRef = .{}, // [8192] BF16 (1+w folded)
    down: QuantLinearRef = .{}, // [260, 8192] (fused down+inject) or [256, 8192] (final)
    up: QuantLinearRef = .{}, // [8192, 256]
};

pub const GdnLayerRef = extern struct {
    in_proj_qkv: QuantLinearRef = .{}, // [8192, 2048]
    in_proj_z: QuantLinearRef = .{}, // [4096, 2048]
    in_proj_a: QuantLinearRef = .{}, // [32, 2048]
    in_proj_b: QuantLinearRef = .{}, // [32, 2048]
    out_proj: QuantLinearRef = .{}, // [2048, 4096]
    conv1d_w: TensorSliceRef = .{}, // [8192, 4] BF16
    a_log: TensorSliceRef = .{}, // [32] BF16
    dt_bias: TensorSliceRef = .{}, // [32] BF16
    norm_w: TensorSliceRef = .{}, // [128] BF16 (NOT 1+w folded!)
};

pub const QsaLayerRef = extern struct {
    q_proj: QuantLinearRef = .{}, // [8192, 2048] (interleaved Q + gate)
    k_proj: QuantLinearRef = .{}, // [512, 2048]
    v_proj: QuantLinearRef = .{}, // [512, 2048]
    o_proj: QuantLinearRef = .{}, // [2048, 4096]
    q_norm: TensorSliceRef = .{}, // [256] BF16 (1+w folded)
    k_norm: TensorSliceRef = .{}, // [256] BF16 (1+w folded)
    index_qk_proj: QuantLinearRef = .{}, // [640, 2048]
    idx_q_ln: TensorSliceRef = .{}, // [128] BF16 (1+w folded)
    idx_k_ln: TensorSliceRef = .{}, // [128] BF16 (1+w folded)
};

pub const MoeLayerRef = extern struct {
    router_w: TensorSliceRef = .{}, // [256, 2048] BF16
    w13: QuantLinearRef = .{}, // [256 * 1024, 2048] fused gate(0..511) + up(512..1023) per expert
    w2: QuantLinearRef = .{}, // [256 * 2048, 512]
    shared_gate: QuantLinearRef = .{}, // [512, 2048]
    shared_up: QuantLinearRef = .{}, // [512, 2048]
    shared_down: QuantLinearRef = .{}, // [2048, 512]
    shared_expert_gate: QuantLinearRef = .{}, // [1, 2048]
};

pub const LayerWeightsRef = extern struct {
    is_qsa: u32 = 0,
    _pad0: u32 = 0,
    attn_hc: HyperConnRef = .{},
    mlp_hc: HyperConnRef = .{},
    gdn: GdnLayerRef = .{},
    qsa: QsaLayerRef = .{},
    moe: MoeLayerRef = .{},
};

pub const PleGpuWeightsRef = extern struct {
    key_proj: QuantLinearRef = .{}, // [8192, 2048]
    value_proj: QuantLinearRef = .{}, // [2048, 2048]
    norm_key: TensorSliceRef = .{}, // [8192] BF16 (1+w folded)
    norm_query: TensorSliceRef = .{}, // [8192] BF16 (1+w folded)
    norm_conv: TensorSliceRef = .{}, // [8192] BF16 (1+w folded)
    conv1d_w: TensorSliceRef = .{}, // [8192, 4] BF16
};

pub const WeightManifest = extern struct {
    magic: [8]u8 = cache_magic,
    version: u32 = cache_version,
    format: u32 = 0, // 0=oQ4e, 2=BF16
    source_fingerprint: u64 = 0,
    total_file_bytes: u64 = 0,
    embed_tokens: QuantLinearRef = .{},
    lm_head: QuantLinearRef = .{},
    final_hc: HyperConnRef = .{},
    ple_gpu: PleGpuWeightsRef = .{},
    layers: [Arch.num_layers]LayerWeightsRef = @splat(.{}),
};

pub const LoadedWeights = struct {
    allocator: std.mem.Allocator,
    manifest: WeightManifest,
    /// Zero-copy `mmap` of `qwen4max.weights` wrapped as a Metal shared buffer (text trunk ONLY).
    mapped_ptr: [*]u8,
    mapped_len: usize,
    fd: c.fd_t,
    gpu_buf: *metal.Q4MetalBuf,
    /// Host-only `mmap` PLE n-gram table (11.9 GiB oQ4e / 38.1 GiB BF16 — ZERO GPU VRAM!).
    ple_host: ple.HostPleTable,

    pub fn deinit(self: *LoadedWeights) void {
        self.ple_host.deinit();
        metal.q4_metal_buf_free(self.gpu_buf);
        _ = munmap(@ptrCast(self.mapped_ptr), self.mapped_len);
        _ = c.close(self.fd);
        self.* = undefined;
    }

    pub fn loadOrBuild(
        allocator: std.mem.Allocator,
        metal_ctx: *metal.Q4MetalCtx,
        model_dir: []const u8,
        force_rebuild: bool,
    ) !LoadedWeights {
        var st = try safetensors.SafetensorSet.openModelDir(allocator, model_dir, true);
        defer st.deinit();

        const prefix = detectPrefix(&st) orelse return error.UnrecognizedCheckpointLayout;
        const fold_one = shouldFoldOne(&st);
        const fingerprint = computeSourceFingerprint(&st);

        // Always open Host-PLE table via OS `mmap` (zero Metal wired VRAM!).
        var ple_host = try ple.HostPleTable.initFromSafetensors(allocator, &st, prefix);
        errdefer ple_host.deinit();

        var cache_path_buf: [4096]u8 = undefined;
        const cache_path = try safetensors.joinPathBuf(model_dir, "qwen4max.weights", &cache_path_buf);

        if (!force_rebuild and safetensors.fileExists(cache_path)) {
            if (tryOpenCached(allocator, metal_ctx, cache_path, fingerprint, ple_host)) |loaded| {
                return loaded;
            } else |_| {
                // Stale or mismatched schema — rebuild cleanly.
            }
        }

        try buildCacheFile(allocator, &st, prefix, fold_one, fingerprint, cache_path);
        return try tryOpenCached(allocator, metal_ctx, cache_path, fingerprint, ple_host);
    }
};

fn detectPrefix(st: *const safetensors.SafetensorSet) ?[]const u8 {
    const candidates = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "model.",
    };
    for (candidates) |pref| {
        var buf: [128]u8 = undefined;
        const probe = std.fmt.bufPrint(&buf, "{s}embed_tokens.weight", .{pref}) catch continue;
        if (st.get(probe) != null) return pref;
    }
    return null;
}

fn lmHeadPrefix(model_prefix: []const u8) []const u8 {
    if (std.mem.eql(u8, model_prefix, "language_model.model.")) return "language_model.";
    return "";
}

fn shouldFoldOne(st: *const safetensors.SafetensorSet) bool {
    for (st.tensors.items) |t| {
        if (std.mem.startsWith(u8, t.name, "model.language_model.")) return true;
        if (std.mem.startsWith(u8, t.name, "language_model.") and
            std.mem.indexOf(u8, t.name, ".ngram_embedding.shards.") != null)
        {
            return true;
        }
    }
    return false;
}

fn computeSourceFingerprint(st: *const safetensors.SafetensorSet) u64 {
    var h: u64 = 0xCBF29CE484222325;
    for (st.shards) |sh| {
        h = (h ^ sh.file_size) *% 0x100000001B3;
        h = (h ^ @as(u64, @bitCast(sh.mtime_sec))) *% 0x100000001B3;
    }
    h = (h ^ @as(u64, st.count())) *% 0x100000001B3;
    return h;
}

fn tryOpenCached(
    allocator: std.mem.Allocator,
    metal_ctx: *metal.Q4MetalCtx,
    cache_path: []const u8,
    expected_fp: u64,
    ple_host: ple.HostPleTable,
) !LoadedWeights {
    var path_z_buf: [4096]u8 = undefined;
    const path_z = try safetensors.toPosixPathBuf(cache_path, &path_z_buf);
    const fd = c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    errdefer _ = c.close(fd);

    var st_stat: c.Stat = undefined;
    if (c.fstat(fd, &st_stat) != 0) return error.StatFailed;
    const file_size: usize = @intCast(st_stat.size);
    if (file_size < @sizeOf(WeightManifest) or (file_size & (page_align - 1)) != 0) {
        return error.InvalidCacheFile;
    }

    var manifest: WeightManifest = undefined;
    try safetensors.preadExact(fd, std.mem.asBytes(&manifest), 0);
    if (!std.mem.eql(u8, &manifest.magic, &cache_magic) or
        manifest.version != cache_version or
        manifest.source_fingerprint != expected_fp or
        manifest.total_file_bytes != file_size)
    {
        return error.StaleCacheFile;
    }

    const mapped = mmap(null, file_size, PROT_READ, MAP_PRIVATE, fd, 0) orelse return error.MmapFailed;
    if (@intFromPtr(mapped) == MAP_FAILED_ADDR) return error.MmapFailed;
    errdefer _ = munmap(mapped, file_size);

    const gpu_buf = metal.q4_metal_wrap_nocopy(metal_ctx, mapped, file_size) orelse return error.MetalWrapFailed;
    return .{
        .allocator = allocator,
        .manifest = manifest,
        .mapped_ptr = @ptrCast(mapped),
        .mapped_len = file_size,
        .fd = fd,
        .gpu_buf = gpu_buf,
        .ple_host = ple_host,
    };
}

const CacheWriter = struct {
    allocator: std.mem.Allocator,
    fd: c.fd_t,
    cursor: usize,
    scratch: []u8,

    fn init(allocator: std.mem.Allocator, fd: c.fd_t) !CacheWriter {
        const start = alignUp(@sizeOf(WeightManifest), page_align);
        return .{
            .allocator = allocator,
            .fd = fd,
            .cursor = start,
            .scratch = try allocator.alloc(u8, 64 * 1024 * 1024), // 64 MiB reusable copy buffer
        };
    }

    fn deinit(self: *CacheWriter) void {
        self.allocator.free(self.scratch);
    }

    fn ensureScratch(self: *CacheWriter, need: usize) ![]u8 {
        if (need > self.scratch.len) {
            self.scratch = try self.allocator.realloc(self.scratch, alignUp(need, 1024 * 1024));
        }
        return self.scratch[0..need];
    }

    fn writeBytes(self: *CacheWriter, data: []const u8) !TensorSliceRef {
        self.cursor = alignUp(self.cursor, tensor_align);
        const off = self.cursor;
        try safetensors.pwriteExact(self.fd, data, off);
        self.cursor += data.len;
        return .{ .off = off, .len = data.len };
    }

    fn copyRawTensor(self: *CacheWriter, st: *const safetensors.SafetensorSet, name: []const u8) !TensorSliceRef {
        const info = st.get(name) orelse {
            std.debug.print("[qwen4max weights] missing tensor: {s}\n", .{name});
            return error.TensorNotFound;
        };
        const buf = try self.ensureScratch(info.byte_len);
        try st.readTensor(info, buf);
        return self.writeBytes(buf);
    }

    fn copyBf16Tensor(self: *CacheWriter, st: *const safetensors.SafetensorSet, name: []const u8, add_one: bool) !TensorSliceRef {
        const info = st.get(name) orelse {
            std.debug.print("[qwen4max weights] missing tensor: {s}\n", .{name});
            return error.TensorNotFound;
        };
        const n = info.numel();
        const raw = try self.ensureScratch(info.byte_len);
        try st.readTensor(info, raw);

        if (info.dtype == .BF16 and !add_one) {
            return self.writeBytes(raw);
        }

        const out_u16 = try self.allocator.alloc(u16, n);
        defer self.allocator.free(out_u16);

        if (info.dtype == .BF16) {
            const src_u16: [*]const u16 = @ptrCast(@alignCast(raw.ptr));
            for (0..n) |i| {
                const v = bf16ToF32(src_u16[i]) + (if (add_one) @as(f32, 1.0) else @as(f32, 0.0));
                out_u16[i] = f32ToBf16(v);
            }
        } else if (info.dtype == .F32) {
            const src_f32: [*]const f32 = @ptrCast(@alignCast(raw.ptr));
            for (0..n) |i| {
                out_u16[i] = f32ToBf16(src_f32[i] + (if (add_one) @as(f32, 1.0) else @as(f32, 0.0)));
            }
        } else {
            return error.UnsupportedDType;
        }
        return self.writeBytes(std.mem.sliceAsBytes(out_u16));
    }

    /// Reads depthwise conv1d `[C, 1, 4]` (PyTorch) or `[C, 4, 1]` (MLX) -> contiguous `[C, 4]` BF16!
    fn copyConv1dBf16(self: *CacheWriter, st: *const safetensors.SafetensorSet, name: []const u8) !TensorSliceRef {
        // Both `[C, 1, 4]` and `[C, 4, 1]` have IDENTICAL flat row-major layout `[C * 4]`!
        return self.copyBf16Tensor(st, name, false);
    }

    fn detectQuantLinear(st: *const safetensors.SafetensorSet, base_name: []const u8, out_dim: u32, in_dim: u32) !struct {
        mode: u32,
        group_size: u32,
        w_info: *const safetensors.TensorInfo,
        sc_info: ?*const safetensors.TensorInfo,
        bi_info: ?*const safetensors.TensorInfo,
    } {
        var b0: [256]u8 = undefined;
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&b0, "{s}.weight", .{base_name});
        const sc_name = try std.fmt.bufPrint(&b1, "{s}.scales", .{base_name});
        const bi_name = try std.fmt.bufPrint(&b2, "{s}.biases", .{base_name});

        const w_info = st.get(w_name) orelse {
            std.debug.print("[qwen4max weights] missing linear: {s}\n", .{w_name});
            return error.TensorNotFound;
        };
        _ = out_dim;
        const sc_info = st.get(sc_name);
        const bi_info = st.get(bi_name);

        if (sc_info == null) {
            return .{ .mode = 0, .group_size = 64, .w_info = w_info, .sc_info = null, .bi_info = null };
        }
        const sci = sc_info.?;
        const last_sb = sci.shape[sci.ndim - 1];
        const gs: u32 = @intCast(in_dim / @as(u32, @intCast(last_sb)));
        const last_w_u32 = w_info.shape[w_info.ndim - 1];
        // Infer bits from packed u32 columns vs in_dim!
        const mode: u32 = if (last_w_u32 * 4 == in_dim)
            (if (gs == 128) @as(u32, 3) else @as(u32, 2))
        else if (last_w_u32 * 16 == in_dim * 3)
            4 // Q6 gs=64
        else if (last_w_u32 * 8 == in_dim)
            5 // Q4 gs=64
        else
            return error.UnsupportedQuantLayout;

        return .{
            .mode = mode,
            .group_size = gs,
            .w_info = w_info,
            .sc_info = sci,
            .bi_info = bi_info orelse return error.MissingBiases,
        };
    }

    fn copyQuantLinear(
        self: *CacheWriter,
        st: *const safetensors.SafetensorSet,
        base_name: []const u8,
        out_dim: u32,
        in_dim: u32,
    ) !QuantLinearRef {
        const d = try detectQuantLinear(st, base_name, out_dim, in_dim);
        const w_buf = try self.ensureScratch(d.w_info.byte_len);
        try st.readTensor(d.w_info, w_buf);
        const w_ref = try self.writeBytes(w_buf);

        var out = QuantLinearRef{
            .mode = d.mode,
            .group_size = d.group_size,
            .out_dim = out_dim,
            .in_dim = in_dim,
            .w_off = w_ref.off,
            .w_len = w_ref.len,
        };
        if (d.sc_info) |sci| {
            const sc_buf = try self.ensureScratch(sci.byte_len);
            try st.readTensor(sci, sc_buf);
            const sc_ref = try self.writeBytes(sc_buf);
            out.sc_off = sc_ref.off;
            out.sc_len = sc_ref.len;

            const bii = d.bi_info.?;
            const bi_buf = try self.ensureScratch(bii.byte_len);
            try st.readTensor(bii, bi_buf);
            const bi_ref = try self.writeBytes(bi_buf);
            out.bi_off = bi_ref.off;
            out.bi_len = bi_ref.len;
        }
        return out;
    }

    /// Vertically fuse two quantized linears `[N1, K]` + `[N2, K]` -> `[N1+N2, K]`
    /// (used for `input_mix_weight_down [256, 8192]` + `block_inject_weight [4, 8192]`).
    fn copyFusedVerticalLinear(
        self: *CacheWriter,
        st: *const safetensors.SafetensorSet,
        base1: []const u8,
        n1: u32,
        base2: []const u8,
        n2: u32,
        in_dim: u32,
    ) !QuantLinearRef {
        const d1 = try detectQuantLinear(st, base1, n1, in_dim);
        const d2 = try detectQuantLinear(st, base2, n2, in_dim);
        if (d1.mode != d2.mode or d1.group_size != d2.group_size) return error.MismatchedFusionModes;

        const total_w = d1.w_info.byte_len + d2.w_info.byte_len;
        const w_buf = try self.ensureScratch(total_w);
        try st.readTensor(d1.w_info, w_buf[0..d1.w_info.byte_len]);
        try st.readTensor(d2.w_info, w_buf[d1.w_info.byte_len..total_w]);
        const w_ref = try self.writeBytes(w_buf[0..total_w]);

        var out = QuantLinearRef{
            .mode = d1.mode,
            .group_size = d1.group_size,
            .out_dim = n1 + n2,
            .in_dim = in_dim,
            .w_off = w_ref.off,
            .w_len = w_ref.len,
        };
        if (d1.sc_info) |sc1| {
            const sc2 = d2.sc_info.?;
            const tot_sc = sc1.byte_len + sc2.byte_len;
            const sc_buf = try self.ensureScratch(tot_sc);
            try st.readTensor(sc1, sc_buf[0..sc1.byte_len]);
            try st.readTensor(sc2, sc_buf[sc1.byte_len..tot_sc]);
            const sc_ref = try self.writeBytes(sc_buf[0..tot_sc]);
            out.sc_off = sc_ref.off;
            out.sc_len = sc_ref.len;

            const bi1 = d1.bi_info.?;
            const bi2 = d2.bi_info.?;
            const tot_bi = bi1.byte_len + bi2.byte_len;
            const bi_buf = try self.ensureScratch(tot_bi);
            try st.readTensor(bi1, bi_buf[0..bi1.byte_len]);
            try st.readTensor(bi2, bi_buf[bi1.byte_len..tot_bi]);
            const bi_ref = try self.writeBytes(bi_buf[0..tot_bi]);
            out.bi_off = bi_ref.off;
            out.bi_len = bi_ref.len;
        }
        return out;
    }

    /// Fuse `switch_mlp.gate_proj [E, I, H_p]` + `switch_mlp.up_proj [E, I, H_p]`
    /// per expert into `[E, 2*I, H_p]` (`0..I-1` = gate, `I..2I-1` = up), or read BF16 `experts.gate_up_proj`.
    fn copyFusedExpertsW13(
        self: *CacheWriter,
        st: *const safetensors.SafetensorSet,
        prefix: []const u8,
        layer_idx: usize,
    ) !QuantLinearRef {
        var b0: [256]u8 = undefined;
        var b1: [256]u8 = undefined;
        const gate_base = try std.fmt.bufPrint(&b0, "{s}layers.{d}.mlp.switch_mlp.gate_proj", .{ prefix, layer_idx });
        const up_base = try std.fmt.bufPrint(&b1, "{s}layers.{d}.mlp.switch_mlp.up_proj", .{ prefix, layer_idx });

        var probe_buf: [256]u8 = undefined;
        const gate_w_name = try std.fmt.bufPrint(&probe_buf, "{s}.weight", .{gate_base});
        if (st.get(gate_w_name) == null) {
            // BF16 HF layout: `mlp.experts.gate_up_proj` [256, 1024, 2048]
            const hf_name = try std.fmt.bufPrint(&probe_buf, "{s}layers.{d}.mlp.experts.gate_up_proj", .{ prefix, layer_idx });
            const w_ref = try self.copyRawTensor(st, hf_name);
            return .{
                .mode = 0,
                .group_size = 64,
                .out_dim = Arch.num_experts * Arch.moe_gate_up_out,
                .in_dim = Arch.hidden_size,
                .w_off = w_ref.off,
                .w_len = w_ref.len,
            };
        }

        const dg = try detectQuantLinear(st, gate_base, Arch.moe_intermediate_size, Arch.hidden_size);
        const du = try detectQuantLinear(st, up_base, Arch.moe_intermediate_size, Arch.hidden_size);
        if (dg.mode != du.mode) return error.MismatchedFusionModes;

        const w_ref = try self.interleaveExperts(st, dg.w_info, du.w_info);
        var out = QuantLinearRef{
            .mode = dg.mode,
            .group_size = dg.group_size,
            .out_dim = Arch.num_experts * Arch.moe_gate_up_out,
            .in_dim = Arch.hidden_size,
            .w_off = w_ref.off,
            .w_len = w_ref.len,
        };
        if (dg.sc_info) |scg| {
            const sc_ref = try self.interleaveExperts(st, scg, du.sc_info.?);
            const bi_ref = try self.interleaveExperts(st, dg.bi_info.?, du.bi_info.?);
            out.sc_off = sc_ref.off;
            out.sc_len = sc_ref.len;
            out.bi_off = bi_ref.off;
            out.bi_len = bi_ref.len;
        }
        return out;
    }

    fn interleaveExperts(
        self: *CacheWriter,
        st: *const safetensors.SafetensorSet,
        g_info: *const safetensors.TensorInfo,
        u_info: *const safetensors.TensorInfo,
    ) !TensorSliceRef {
        const E = Arch.num_experts;
        const g_per_e = g_info.byte_len / E;
        const u_per_e = u_info.byte_len / E;
        const g_all = try self.allocator.alloc(u8, g_info.byte_len);
        defer self.allocator.free(g_all);
        const u_all = try self.allocator.alloc(u8, u_info.byte_len);
        defer self.allocator.free(u_all);
        try st.readTensor(g_info, g_all);
        try st.readTensor(u_info, u_all);

        const total = g_info.byte_len + u_info.byte_len;
        const fused = try self.ensureScratch(total);
        for (0..E) |e| {
            const dst_base = e * (g_per_e + u_per_e);
            @memcpy(fused[dst_base .. dst_base + g_per_e], g_all[e * g_per_e .. (e + 1) * g_per_e]);
            @memcpy(fused[dst_base + g_per_e .. dst_base + g_per_e + u_per_e], u_all[e * u_per_e .. (e + 1) * u_per_e]);
        }
        return self.writeBytes(fused[0..total]);
    }
};

fn buildCacheFile(
    allocator: std.mem.Allocator,
    st: *const safetensors.SafetensorSet,
    prefix: []const u8,
    fold_one: bool,
    fingerprint: u64,
    cache_path: []const u8,
) !void {
    var tmp_path_buf: [4096]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_path_buf, "{s}.tmp", .{cache_path});
    var tmp_z_buf: [4096]u8 = undefined;
    const tmp_z = try safetensors.toPosixPathBuf(tmp_path, &tmp_z_buf);

    const fd = c.open(tmp_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    errdefer {
        _ = c.close(fd);
        _ = c.unlink(tmp_z.ptr);
    }

    var cw = try CacheWriter.init(allocator, fd);
    defer cw.deinit();

    var manifest = WeightManifest{
        .source_fingerprint = fingerprint,
    };

    var n0: [256]u8 = undefined;
    var n1: [256]u8 = undefined;

    // 1. Embeddings & LM head
    const embed_base = try std.fmt.bufPrint(&n0, "{s}embed_tokens", .{prefix});
    manifest.embed_tokens = try cw.copyQuantLinear(st, embed_base, Arch.vocab_size, Arch.hidden_size);
    manifest.format = if (manifest.embed_tokens.mode == 0) 2 else 0;

    const lmp = lmHeadPrefix(prefix);
    const lm_base = try std.fmt.bufPrint(&n0, "{s}lm_head", .{lmp});
    manifest.lm_head = try cw.copyQuantLinear(st, lm_base, Arch.vocab_size, Arch.hidden_size);

    // 2. Final Hyper-Connection mixer (`use_combine = false`, 256 down rows)
    manifest.final_hc = .{
        .hc_norm = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}hyper_connection_mixer.hc_norm.weight", .{prefix}), fold_one),
        .down = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}hyper_connection_mixer.input_mix_weight_down", .{prefix}), Arch.hc_lowrank, Arch.hc_dim),
        .up = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}hyper_connection_mixer.input_mix_weight_up", .{prefix}), Arch.hc_dim, Arch.hc_lowrank),
    };

    // 3. PLE Layer 1 GPU weights (the 11.9-38.1 GiB n-gram table stays strictly in HostPleTable!)
    manifest.ple_gpu = .{
        .key_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.key_proj", .{prefix}), Arch.hc_dim, Arch.ple_embed_dim),
        .value_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.value_proj", .{prefix}), Arch.hidden_size, Arch.ple_embed_dim),
        .norm_key = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.norm_key.weight", .{prefix}), fold_one),
        .norm_query = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.norm_query.weight", .{prefix}), fold_one),
        .norm_conv = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.norm_conv.weight", .{prefix}), fold_one),
        .conv1d_w = try cw.copyConv1dBf16(st, try std.fmt.bufPrint(&n0, "{s}layers.1.ple.conv1d.weight", .{prefix})),
    };

    // 4. All 40 Decoder Layers
    const sched = Arch.buildSchedule();
    for (sched, 0..) |desc, l| {
        var lw = LayerWeightsRef{
            .is_qsa = if (desc.kind == .qsa) 1 else 0,
        };

        // Attention & MLP 4-stream Hyper-Connections (vertically fused down[256] + inject[4] -> [260, 8192])
        lw.attn_hc = .{
            .hc_norm = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.attn_hyper_connection.hc_norm.weight", .{ prefix, l }), fold_one),
            .down = try cw.copyFusedVerticalLinear(
                st,
                try std.fmt.bufPrint(&n0, "{s}layers.{d}.attn_hyper_connection.input_mix_weight_down", .{ prefix, l }),
                Arch.hc_lowrank,
                try std.fmt.bufPrint(&n1, "{s}layers.{d}.attn_hyper_connection.block_inject_weight", .{ prefix, l }),
                Arch.hc_count,
                Arch.hc_dim,
            ),
            .up = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.attn_hyper_connection.input_mix_weight_up", .{ prefix, l }), Arch.hc_dim, Arch.hc_lowrank),
        };
        lw.mlp_hc = .{
            .hc_norm = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp_hyper_connection.hc_norm.weight", .{ prefix, l }), fold_one),
            .down = try cw.copyFusedVerticalLinear(
                st,
                try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp_hyper_connection.input_mix_weight_down", .{ prefix, l }),
                Arch.hc_lowrank,
                try std.fmt.bufPrint(&n1, "{s}layers.{d}.mlp_hyper_connection.block_inject_weight", .{ prefix, l }),
                Arch.hc_count,
                Arch.hc_dim,
            ),
            .up = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp_hyper_connection.input_mix_weight_up", .{ prefix, l }), Arch.hc_dim, Arch.hc_lowrank),
        };

        if (desc.kind == .gdn) {
            lw.gdn = .{
                .in_proj_qkv = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.in_proj_qkv", .{ prefix, l }), Arch.gdn_conv_dim, Arch.hidden_size),
                .in_proj_z = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.in_proj_z", .{ prefix, l }), Arch.gdn_value_dim, Arch.hidden_size),
                .in_proj_a = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.in_proj_a", .{ prefix, l }), Arch.gdn_num_v_heads, Arch.hidden_size),
                .in_proj_b = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.in_proj_b", .{ prefix, l }), Arch.gdn_num_v_heads, Arch.hidden_size),
                .out_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.out_proj", .{ prefix, l }), Arch.hidden_size, Arch.gdn_value_dim),
                .conv1d_w = try cw.copyConv1dBf16(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, l })),
                .a_log = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.A_log", .{ prefix, l }), false),
                .dt_bias = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, l }), false),
                .norm_w = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, l }), false), // NOT 1+w folded!
            };
        } else {
            lw.qsa = .{
                .q_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.q_proj", .{ prefix, l }), Arch.qsa_q_dim * 2, Arch.hidden_size),
                .k_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.k_proj", .{ prefix, l }), Arch.qsa_kv_dim, Arch.hidden_size),
                .v_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.v_proj", .{ prefix, l }), Arch.qsa_kv_dim, Arch.hidden_size),
                .o_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.o_proj", .{ prefix, l }), Arch.hidden_size, Arch.qsa_q_dim),
                .q_norm = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, l }), fold_one),
                .k_norm = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, l }), fold_one),
                .index_qk_proj = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.indexer.index_qk_proj", .{ prefix, l }), Arch.indexer_proj_out, Arch.hidden_size),
                .idx_q_ln = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.indexer.q_layernorm.weight", .{ prefix, l }), fold_one),
                .idx_k_ln = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.self_attn.indexer.k_layernorm.weight", .{ prefix, l }), fold_one),
            };
        }

        // MoE (`router_w` BF16 + fused `w13` + `w2` + shared expert + `shared_expert_gate`)
        const down_sw = try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.switch_mlp.down_proj", .{ prefix, l });
        const down_w_probe = try std.fmt.bufPrint(&n1, "{s}.weight", .{down_sw});
        const w2_ref = if (st.get(down_w_probe) != null)
            try cw.copyQuantLinear(st, down_sw, Arch.num_experts * Arch.hidden_size, Arch.moe_intermediate_size)
        else blk: {
            const hf_down = try std.fmt.bufPrint(&n1, "{s}layers.{d}.mlp.experts.down_proj", .{ prefix, l });
            const r = try cw.copyRawTensor(st, hf_down);
            break :blk QuantLinearRef{
                .mode = 0,
                .group_size = 64,
                .out_dim = Arch.num_experts * Arch.hidden_size,
                .in_dim = Arch.moe_intermediate_size,
                .w_off = r.off,
                .w_len = r.len,
            };
        };

        lw.moe = .{
            .router_w = try cw.copyBf16Tensor(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.gate.weight", .{ prefix, l }), false),
            .w13 = try cw.copyFusedExpertsW13(st, prefix, l),
            .w2 = w2_ref,
            .shared_gate = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.shared_expert.gate_proj", .{ prefix, l }), Arch.shared_expert_intermediate_size, Arch.hidden_size),
            .shared_up = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.shared_expert.up_proj", .{ prefix, l }), Arch.shared_expert_intermediate_size, Arch.hidden_size),
            .shared_down = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.shared_expert.down_proj", .{ prefix, l }), Arch.hidden_size, Arch.shared_expert_intermediate_size),
            .shared_expert_gate = try cw.copyQuantLinear(st, try std.fmt.bufPrint(&n0, "{s}layers.{d}.mlp.shared_expert_gate", .{ prefix, l }), 1, Arch.hidden_size),
        };

        manifest.layers[l] = lw;
    }

    // Pad file size to exact 16 KiB page boundary for `newBufferWithBytesNoCopy`!
    const total_padded = alignUp(cw.cursor, page_align);
    if (total_padded > cw.cursor) {
        const pad_len = total_padded - cw.cursor;
        const zeros = try cw.ensureScratch(pad_len);
        @memset(zeros, 0);
        try safetensors.pwriteExact(fd, zeros, cw.cursor);
    }
    manifest.total_file_bytes = total_padded;
    try safetensors.pwriteExact(fd, std.mem.asBytes(&manifest), 0);
    _ = c.close(fd);

    var dst_z_buf: [4096]u8 = undefined;
    const dst_z = try safetensors.toPosixPathBuf(cache_path, &dst_z_buf);
    if (c.rename(tmp_z.ptr, dst_z.ptr) != 0) return error.RenameFailed;
}

test "WeightManifest layout is compact and page-header safe" {
    try std.testing.expect(@sizeOf(WeightManifest) < 128 * 1024);
    try std.testing.expectEqual(@as(usize, 40), @as(WeightManifest, .{}).layers.len);
}
