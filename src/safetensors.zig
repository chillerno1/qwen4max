const std = @import("std");
const c = std.c;

pub const max_ndim: usize = 6;
pub const max_header_bytes: u64 = 128 * 1024 * 1024; // 128 MiB sanity ceiling

pub const SafetensorsError = error{
    OpenFailed,
    StatFailed,
    ReadFailed,
    WriteFailed,
    UnexpectedEof,
    InvalidHeaderLength,
    InvalidHeaderJson,
    InvalidTensorEntry,
    UnsupportedDType,
    TooManyDimensions,
    InvalidDataOffsets,
    ByteLengthMismatch,
    DuplicateTensorName,
    MissingWeightMap,
    ShardTensorMissing,
    TensorNotFound,
    DTypeMismatch,
    ShapeMismatch,
    PathTooLong,
};

pub const DType = enum(u8) {
    F32,
    BF16,
    F16,
    U32,
    I32,
    U16,
    I16,
    U8,
    I8,
    F64,
    I64,
    U64,
    BOOL,
    F8_E4M3,
    F8_E5M2,

    pub fn fromString(s: []const u8) SafetensorsError!DType {
        if (std.mem.eql(u8, s, "F32")) return .F32;
        if (std.mem.eql(u8, s, "BF16")) return .BF16;
        if (std.mem.eql(u8, s, "F16")) return .F16;
        if (std.mem.eql(u8, s, "U32")) return .U32;
        if (std.mem.eql(u8, s, "I32")) return .I32;
        if (std.mem.eql(u8, s, "U16")) return .U16;
        if (std.mem.eql(u8, s, "I16")) return .I16;
        if (std.mem.eql(u8, s, "U8")) return .U8;
        if (std.mem.eql(u8, s, "I8")) return .I8;
        if (std.mem.eql(u8, s, "F64")) return .F64;
        if (std.mem.eql(u8, s, "I64")) return .I64;
        if (std.mem.eql(u8, s, "U64")) return .U64;
        if (std.mem.eql(u8, s, "BOOL")) return .BOOL;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .F8_E4M3;
        if (std.mem.eql(u8, s, "F8_E5M2")) return .F8_E5M2;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .BOOL, .U8, .I8, .F8_E4M3, .F8_E5M2 => 1,
            .BF16, .F16, .U16, .I16 => 2,
            .F32, .U32, .I32 => 4,
            .F64, .I64, .U64 => 8,
        };
    }

    pub fn name(self: DType) []const u8 {
        return @tagName(self);
    }
};

pub const TensorInfo = struct {
    name: []const u8,
    dtype: DType,
    ndim: u8,
    shape: [max_ndim]usize = @splat(0),
    shard_idx: u16,
    rel_start: u64,
    rel_end: u64,
    file_offset: u64,
    byte_len: usize,

    pub fn shapeSlice(self: *const TensorInfo) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn numel(self: *const TensorInfo) usize {
        var prod: usize = 1;
        for (self.shape[0..self.ndim]) |dim| {
            prod *= dim;
        }
        return prod;
    }

    pub fn expectedBytes(self: *const TensorInfo) usize {
        return self.numel() * self.dtype.byteSize();
    }

    pub fn check(self: *const TensorInfo, expected_dtype: DType, expected_shape: []const usize) SafetensorsError!void {
        if (self.dtype != expected_dtype) return error.DTypeMismatch;
        if (self.ndim != expected_shape.len) return error.ShapeMismatch;
        for (expected_shape, 0..) |dim, idx| {
            if (self.shape[idx] != dim) return error.ShapeMismatch;
        }
        if (self.byte_len != self.expectedBytes()) return error.ByteLengthMismatch;
    }
};

pub const ShardFile = struct {
    path: [:0]const u8,
    fd: c.fd_t,
    file_size: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
    header_len: u64,
    data_base: u64,
};

pub fn isVisionTensorName(tensor_name: []const u8) bool {
    return std.mem.startsWith(u8, tensor_name, "vision_tower.") or
        std.mem.startsWith(u8, tensor_name, "model.visual.") or
        std.mem.startsWith(u8, tensor_name, "visual.");
}

pub fn isPleTableTensorName(tensor_name: []const u8) bool {
    return std.mem.indexOf(u8, tensor_name, "ngram_embedding.") != null;
}

pub fn preadExact(fd: c.fd_t, dst: []u8, start_offset: u64) SafetensorsError!void {
    var done: usize = 0;
    while (done < dst.len) {
        const rem = dst.len - done;
        const chunk = @min(rem, 0x4000_0000);
        const off: c.off_t = @intCast(start_offset + done);
        const rc = c.pread(fd, dst[done..].ptr, chunk, off);
        if (rc < 0) {
            if (std.c._errno().* == @backingInt(c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

pub fn pwriteExact(fd: c.fd_t, src: []const u8, start_offset: u64) SafetensorsError!void {
    var done: usize = 0;
    while (done < src.len) {
        const rem = src.len - done;
        const chunk = @min(rem, 0x4000_0000);
        const off: c.off_t = @intCast(start_offset + done);
        const rc = c.pwrite(fd, src[done..].ptr, chunk, off);
        if (rc < 0) {
            if (std.c._errno().* == @backingInt(c.E.INTR)) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        done += @intCast(rc);
    }
}

pub fn toPosixPathBuf(path: []const u8, buf: *[4096]u8) SafetensorsError![:0]const u8 {
    if (path.len >= buf.len) return error.PathTooLong;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

pub fn fileExists(path: []const u8) bool {
    var buf: [4096]u8 = undefined;
    const path_z = toPosixPathBuf(path, &buf) catch return false;
    const fd = c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return false;
    _ = c.close(fd);
    return true;
}

pub fn readEntireFileAlloc(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var buf: [4096]u8 = undefined;
    const path_z = try toPosixPathBuf(path, &buf);
    const fd = c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = c.close(fd);

    var st: c.Stat = undefined;
    if (c.fstat(fd, &st) != 0) return error.StatFailed;
    const sz: usize = @intCast(st.size);
    const out = try allocator.alloc(u8, sz);
    errdefer allocator.free(out);
    try preadExact(fd, out, 0);
    return out;
}

pub const SafetensorSet = struct {
    arena: std.heap.ArenaAllocator,
    shards: []ShardFile,
    tensors: std.ArrayList(TensorInfo),
    by_name: std.StringHashMapUnmanaged(usize),
    skipped_vision_count: usize = 0,
    skipped_vision_bytes: u64 = 0,

    pub fn deinit(self: *SafetensorSet) void {
        for (self.shards) |sh| {
            if (sh.fd >= 0) {
                _ = c.close(sh.fd);
            }
        }
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn count(self: *const SafetensorSet) usize {
        return self.tensors.items.len;
    }

    pub fn get(self: *const SafetensorSet, name: []const u8) ?*const TensorInfo {
        const idx = self.by_name.get(name) orelse return null;
        return &self.tensors.items[idx];
    }

    pub fn require(
        self: *const SafetensorSet,
        name: []const u8,
        expected_dtype: DType,
        expected_shape: []const usize,
    ) SafetensorsError!*const TensorInfo {
        const info = self.get(name) orelse return error.TensorNotFound;
        try info.check(expected_dtype, expected_shape);
        return info;
    }

    pub fn readTensor(self: *const SafetensorSet, info: *const TensorInfo, dst: []u8) SafetensorsError!void {
        if (dst.len != info.byte_len) return error.ByteLengthMismatch;
        const fd = self.shards[info.shard_idx].fd;
        try preadExact(fd, dst, info.file_offset);
    }

    pub fn openFile(
        backing_allocator: std.mem.Allocator,
        file_path: []const u8,
        skip_vision: bool,
    ) !SafetensorSet {
        return openFiles(backing_allocator, &.{file_path}, skip_vision);
    }

    pub fn openFiles(
        backing_allocator: std.mem.Allocator,
        file_paths: []const []const u8,
        skip_vision: bool,
    ) !SafetensorSet {
        var self = SafetensorSet{
            .arena = std.heap.ArenaAllocator.init(backing_allocator),
            .shards = &.{},
            .tensors = .empty,
            .by_name = .empty,
        };
        errdefer self.deinit();

        const alloc = self.arena.allocator();
        const shards = try alloc.alloc(ShardFile, file_paths.len);
        for (file_paths, 0..) |fp, idx| {
            const owned_z = try alloc.allocSentinel(u8, fp.len, 0);
            @memcpy(owned_z, fp);
            shards[idx] = .{
                .path = owned_z,
                .fd = -1,
                .file_size = 0,
                .mtime_sec = 0,
                .mtime_nsec = 0,
                .header_len = 0,
                .data_base = 0,
            };
        }
        self.shards = shards;

        for (0..file_paths.len) |idx| {
            try self.openAndParseShard(backing_allocator, @intCast(idx), skip_vision, null);
        }
        return self;
    }

    pub fn openIndex(
        backing_allocator: std.mem.Allocator,
        index_path: []const u8,
        skip_vision: bool,
    ) !SafetensorSet {
        var self = SafetensorSet{
            .arena = std.heap.ArenaAllocator.init(backing_allocator),
            .shards = &.{},
            .tensors = .empty,
            .by_name = .empty,
        };
        errdefer self.deinit();

        const index_bytes = try readEntireFileAlloc(backing_allocator, index_path);
        defer backing_allocator.free(index_bytes);

        var parsed = std.json.parseFromSlice(std.json.Value, backing_allocator, index_bytes, .{}) catch {
            return error.InvalidHeaderJson;
        };
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidHeaderJson;
        const wm_val = parsed.value.object.get("weight_map") orelse return error.MissingWeightMap;
        if (wm_val != .object) return error.MissingWeightMap;

        const base_dir = dirName(index_path);
        const alloc = self.arena.allocator();

        var shard_name_to_idx: std.StringHashMapUnmanaged(u16) = .empty;
        defer shard_name_to_idx.deinit(backing_allocator);

        var shard_rel_names: std.ArrayList([]const u8) = .empty;
        defer shard_rel_names.deinit(backing_allocator);

        var expected_owner: std.StringHashMapUnmanaged(u16) = .empty;
        defer expected_owner.deinit(backing_allocator);

        var it = wm_val.object.iterator();
        while (it.next()) |entry| {
            const tname = entry.key_ptr.*;
            if (entry.value_ptr.* != .string) return error.InvalidHeaderJson;
            const shard_rel = entry.value_ptr.*.string;

            const gop = try shard_name_to_idx.getOrPut(backing_allocator, shard_rel);
            if (!gop.found_existing) {
                const idx: u16 = @intCast(shard_rel_names.items.len);
                gop.value_ptr.* = idx;
                try shard_rel_names.append(backing_allocator, shard_rel);
            }
            if (!(skip_vision and isVisionTensorName(tname))) {
                try expected_owner.put(backing_allocator, tname, gop.value_ptr.*);
            }
        }

        try self.tensors.ensureTotalCapacity(alloc, expected_owner.count());
        try self.by_name.ensureTotalCapacity(alloc, @intCast(expected_owner.count()));

        const shards = try alloc.alloc(ShardFile, shard_rel_names.items.len);
        for (shards) |*sh| {
            sh.* = .{
                .path = "",
                .fd = -1,
                .file_size = 0,
                .mtime_sec = 0,
                .mtime_nsec = 0,
                .header_len = 0,
                .data_base = 0,
            };
        }
        self.shards = shards;

        for (shard_rel_names.items, 0..) |rel, idx| {
            const full_path = try joinPathZ(alloc, base_dir, rel);
            self.shards[idx].path = full_path;
            try self.openAndParseShard(backing_allocator, @intCast(idx), skip_vision, &expected_owner);
        }

        if (self.tensors.items.len != expected_owner.count()) {
            return error.ShardTensorMissing;
        }

        return self;
    }

    pub fn openModelDir(
        backing_allocator: std.mem.Allocator,
        model_path: []const u8,
        skip_vision: bool,
    ) !SafetensorSet {
        if (std.mem.endsWith(u8, model_path, ".index.json")) {
            return openIndex(backing_allocator, model_path, skip_vision);
        }
        if (std.mem.endsWith(u8, model_path, ".safetensors")) {
            return openFile(backing_allocator, model_path, skip_vision);
        }

        var path_buf: [4096]u8 = undefined;
        const idx_path = try joinPathBuf(model_path, "model.safetensors.index.json", &path_buf);
        if (fileExists(idx_path)) {
            return openIndex(backing_allocator, idx_path, skip_vision);
        }

        const single_path = try joinPathBuf(model_path, "model.safetensors", &path_buf);
        if (fileExists(single_path)) {
            return openFile(backing_allocator, single_path, skip_vision);
        }

        return error.OpenFailed;
    }

    fn openAndParseShard(
        self: *SafetensorSet,
        scratch_alloc: std.mem.Allocator,
        shard_idx: u16,
        skip_vision: bool,
        expected_owner: ?*const std.StringHashMapUnmanaged(u16),
    ) !void {
        const sh = &self.shards[shard_idx];
        const fd = c.open(sh.path.ptr, .{ .ACCMODE = .RDONLY }, @as(c.mode_t, 0));
        if (fd < 0) return error.OpenFailed;
        sh.fd = fd;

        var st: c.Stat = undefined;
        if (c.fstat(fd, &st) != 0) return error.StatFailed;
        if (st.size < 8) return error.InvalidHeaderLength;
        sh.file_size = @intCast(st.size);
        const mt = st.mtime();
        sh.mtime_sec = @intCast(mt.sec);
        sh.mtime_nsec = @intCast(mt.nsec);

        var len_bytes: [8]u8 = undefined;
        try preadExact(fd, &len_bytes, 0);
        const hdr_len = std.mem.readInt(u64, &len_bytes, .little);
        if (hdr_len == 0 or hdr_len > max_header_bytes) return error.InvalidHeaderLength;
        if (8 + hdr_len > sh.file_size) return error.InvalidHeaderLength;

        sh.header_len = hdr_len;
        sh.data_base = 8 + hdr_len;

        const hdr_buf = try scratch_alloc.alloc(u8, @intCast(hdr_len));
        defer scratch_alloc.free(hdr_buf);
        try preadExact(fd, hdr_buf, 8);

        var parsed = std.json.parseFromSlice(std.json.Value, scratch_alloc, hdr_buf, .{}) catch {
            return error.InvalidHeaderJson;
        };
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidHeaderJson;

        const alloc = self.arena.allocator();
        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const raw_name = entry.key_ptr.*;
            if (std.mem.eql(u8, raw_name, "__metadata__")) continue;

            if (entry.value_ptr.* != .object) return error.InvalidTensorEntry;
            const obj = entry.value_ptr.*.object;

            const offsets_val = obj.get("data_offsets") orelse return error.InvalidTensorEntry;
            if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidDataOffsets;
            const off0_v = offsets_val.array.items[0];
            const off1_v = offsets_val.array.items[1];
            if (off0_v != .integer or off1_v != .integer or off0_v.integer < 0 or off1_v.integer < 0) {
                return error.InvalidDataOffsets;
            }
            const rel_start: u64 = @intCast(off0_v.integer);
            const rel_end: u64 = @intCast(off1_v.integer);
            if (rel_end < rel_start or sh.data_base + rel_end > sh.file_size) {
                return error.InvalidDataOffsets;
            }

            if (skip_vision and isVisionTensorName(raw_name)) {
                self.skipped_vision_count += 1;
                self.skipped_vision_bytes += (rel_end - rel_start);
                continue;
            }

            if (expected_owner) |owners| {
                const exp_shard = owners.get(raw_name) orelse continue;
                if (exp_shard != shard_idx) continue;
            }

            const dtype_val = obj.get("dtype") orelse return error.InvalidTensorEntry;
            if (dtype_val != .string) return error.InvalidTensorEntry;
            const dtype = try DType.fromString(dtype_val.string);

            const shape_val = obj.get("shape") orelse return error.InvalidTensorEntry;
            if (shape_val != .array) return error.InvalidTensorEntry;
            if (shape_val.array.items.len > max_ndim) return error.TooManyDimensions;

            var shape: [max_ndim]usize = @splat(0);
            for (shape_val.array.items, 0..) |dim_v, d_idx| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidTensorEntry;
                shape[d_idx] = @intCast(dim_v.integer);
            }

            const owned_name = try alloc.dupe(u8, raw_name);
            const byte_len: usize = @intCast(rel_end - rel_start);
            const info = TensorInfo{
                .name = owned_name,
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .shard_idx = shard_idx,
                .rel_start = rel_start,
                .rel_end = rel_end,
                .file_offset = sh.data_base + rel_start,
                .byte_len = byte_len,
            };

            if (info.expectedBytes() != byte_len) return error.ByteLengthMismatch;

            const gop = try self.by_name.getOrPut(alloc, owned_name);
            if (gop.found_existing) return error.DuplicateTensorName;
            const tensor_idx = self.tensors.items.len;
            try self.tensors.append(alloc, info);
            gop.value_ptr.* = tensor_idx;
        }
    }
};

fn dirName(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        if (slash == 0) return "/";
        return path[0..slash];
    }
    return ".";
}

pub fn joinPathZ(alloc: std.mem.Allocator, dir: []const u8, leaf: []const u8) ![:0]u8 {
    const trim_dir = if (dir.len > 1 and dir[dir.len - 1] == '/') dir[0 .. dir.len - 1] else dir;
    const need_sep = !(trim_dir.len == 1 and trim_dir[0] == '/');
    const total = trim_dir.len + @as(usize, if (need_sep) 1 else 0) + leaf.len;
    const out = try alloc.allocSentinel(u8, total, 0);
    @memcpy(out[0..trim_dir.len], trim_dir);
    var pos = trim_dir.len;
    if (need_sep) {
        out[pos] = '/';
        pos += 1;
    }
    @memcpy(out[pos .. pos + leaf.len], leaf);
    return out;
}

pub fn joinPathBuf(dir: []const u8, leaf: []const u8, buf: *[4096]u8) SafetensorsError![]const u8 {
    const trim_dir = if (dir.len > 1 and dir[dir.len - 1] == '/') dir[0 .. dir.len - 1] else dir;
    const need_sep = !(trim_dir.len == 1 and trim_dir[0] == '/');
    const total = trim_dir.len + @as(usize, if (need_sep) 1 else 0) + leaf.len;
    if (total > buf.len) return error.PathTooLong;
    @memcpy(buf[0..trim_dir.len], trim_dir);
    var pos = trim_dir.len;
    if (need_sep) {
        buf[pos] = '/';
        pos += 1;
    }
    @memcpy(buf[pos .. pos + leaf.len], leaf);
    return buf[0..total];
}

test "SafetensorSet parses synthetic safetensors & skips vision" {
    const allocator = std.testing.allocator;
    const tmp_path = "/tmp/qwen4max_test_synthetic.safetensors";

    const hdr_json =
        \\{"__metadata__":{"format":"mlx"},
        \\"w_f32":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
        \\"model.visual.patch":{"dtype":"BF16","shape":[4,2],"data_offsets":[24,40]},
        \\"codes_u32":{"dtype":"U32","shape":[2,2],"data_offsets":[40,56]}}
    ;

    var tmp_z_buf: [4096]u8 = undefined;
    const tmp_z = try toPosixPathBuf(tmp_path, &tmp_z_buf);
    const wfd = c.open(tmp_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
    try std.testing.expect(wfd >= 0);
    defer {
        _ = c.close(wfd);
        _ = c.unlink(tmp_z.ptr);
    }

    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_json.len, .little);
    try pwriteExact(wfd, &len_le, 0);
    try pwriteExact(wfd, hdr_json, 8);

    var payload: [56]u8 = @splat(0);
    const f_vals = [_]f32{ 1.5, -2.0, 3.25, 4.0, 5.5, -6.75 };
    @memcpy(payload[0..24], std.mem.sliceAsBytes(&f_vals));
    const u_vals = [_]u32{ 0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00 };
    @memcpy(payload[40..56], std.mem.sliceAsBytes(&u_vals));
    try pwriteExact(wfd, &payload, 8 + hdr_json.len);

    var st_skip = try SafetensorSet.openFile(allocator, tmp_path, true);
    defer st_skip.deinit();
    try std.testing.expectEqual(@as(usize, 2), st_skip.count());
    try std.testing.expectEqual(@as(usize, 1), st_skip.skipped_vision_count);
    try std.testing.expectEqual(@as(u64, 16), st_skip.skipped_vision_bytes);
    try std.testing.expect(st_skip.get("model.visual.patch") == null);

    const wf = try st_skip.require("w_f32", .F32, &.{ 2, 3 });
    var read_f: [6]f32 = undefined;
    try st_skip.readTensor(wf, std.mem.sliceAsBytes(&read_f));
    try std.testing.expectEqualSlices(f32, &f_vals, &read_f);
}
