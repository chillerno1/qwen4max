const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("safetensors.zig");
const specs = @import("specs.zig");

/// Qwen4 special / control token IDs (`248044..248319`).
pub const SpecialTokens = struct {
    pub const endoftext: u32 = 248_044;
    pub const im_start: u32 = 248_045;
    pub const im_end: u32 = 248_046;
    pub const tool_call_start: u32 = 248_058;
    pub const tool_call_end: u32 = 248_059;
    pub const think_start: u32 = 248_068;
    pub const think_end: u32 = 248_069;
    pub const mask_token: u32 = 248_077;
};

pub const ReasoningEffort = enum {
    off,
    low,
    high,
    xhigh,

    pub fn systemInstruction(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "Reasoning effort is set to off.",
            .low => "Reasoning effort is set to low.",
            .high => "Reasoning effort is set to high.",
            .xhigh => "Reasoning effort is set to xhigh.",
        };
    }

    pub fn fromString(s: []const u8) ?ReasoningEffort {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "high") or std.mem.eql(u8, s, "medium")) return .high;
        if (std.mem.eql(u8, s, "xhigh")) return .xhigh;
        return null;
    }
};

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments_json: []const u8,
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    reasoning_content: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
};

const CharClass = enum(u3) {
    other = 0, // [^\s\p{L}\p{M}\p{N}]
    lu = 1, // \p{Lu} | \p{Lt}
    ll = 2, // \p{Ll}
    lo = 3, // \p{Lm} | \p{Lo}
    mark = 4, // \p{Mn} | \p{Mc} | \p{Me}
    num = 5, // \p{Nd} | \p{Nl} | \p{No}
    ws = 6, // Unicode White_Space (\s)
};

const ascii_classes: [128]CharClass = blk: {
    var tbl: [128]CharClass = @splat(.other);
    tbl['\t'] = .ws;
    tbl['\n'] = .ws;
    tbl[0x0B] = .ws;
    tbl[0x0C] = .ws;
    tbl['\r'] = .ws;
    tbl[' '] = .ws;
    for ('0'..('9' + 1)) |ch| tbl[ch] = .num;
    for ('A'..('Z' + 1)) |ch| tbl[ch] = .lu;
    for ('a'..('z' + 1)) |ch| tbl[ch] = .ll;
    break :blk tbl;
};

const unicode_runs_b64 =
    "AC4I1gEISwg9EAoIHQsIDRgJuAEJOsABCkEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKEQoJCgkKCQoJCgkKCQoJChEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJEgkKCQoZ" ++
    "EgkKCRIJGhEiCRIJGhkSCRIJCgkKCRIJChEKCRIJGgkKCRITCQobIRIJEgkSCQoJCgkKCQoJCgkKCQoJChEKCQoJCgkKCQoJCgkK" ++
    "CQoJChESCQoJGgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQo5EgkSEQoJ" ++
    "IgkKCQoJCgkKqwQK2wGQASNgcyg7CAsIjAGBBwoJCgsICQoIEwoYCQgxCAkYCQgJEgmIAQlKmQIKERoZCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKCQopCggJCgkSEZoDgQMKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoIDDkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJEgkKCQoJCgkKCgkKEQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCAmwAhMI" ++
    "MsgCROgCDAgMEAwQDAhD2AEjIOwBWCvcAq0BUCMUC5gGCww4FDMUEAwjFVMYEwiDAQwL9AHYARPMBVsIdVOMAksQIwgUCBO0ASMM" ++
    "SwwbDCiTAcwBGCNYK8ABCzBMQ9QCwAEMiwK0AxsMkwEMO1QQFVALhAEYC0ATEBOwAQs4CwgbIBQLDDgUEBQbCEQIIxALHBAVUxAV" ++
    "MBMIDAgUGAswIxATsAELOAsQCxALEBQIDCgkEBQYHAg7IAsIPVQTHAhcGAtICxgLsAELOAsQCygUCwxADBgMGBMIexQQFVBLDDAM" ++
    "GAtAExATsAELOAsQCygUCww4FBAUGDwYIxALHBAVUAsNMFQLCAswGxgLIBsQCwgLEBsQGxgbYCQoHBgMIBMINAh1aGwrQAsYC7gB" ++
    "C4ABFAsMOAwYDCA8EAsYEwgTFBAVUEU4CwwYC0ALGAu4AQtQCygUCww4DBgMIDwQMxALFBAVUAsQbCNICxgLzAITDDgMGAwjCCsc" ++
    "DTscEBWYAQswDBgLkAEbwAELSAsIEzgcCCQwDAgMQDVQFBBrhAMLFDgrPEANULsCEAsICygLwAELCAtUCxRLCBMoCwgMMBVQEyCD" ++
    "Agi8ARA1oAEMCAwIDAgkE0ALoAIkoAEMEyxYDKACTAjLA9wCowENUDM0IyQbDBsUOxwjbGMMDVQgEbACCQgpCBLYAgsKG8gUCyAT" ++
    "OAsICyATyAILIBOIAgsgEzgLCAsgE3gLyAMLIBOYBBQYTaABG4ABgQGwBRIwG+AmE44BC9ABK9gEHRtAO5QBIEucARhblAEQY2gL" ++
    "GAwQY6QDgAIbCCMMCBVQNVCMARgMDVAzyAU7LBOUAgsIK7AEU/gBDGAkYFVT8AETKFvgAiPQATVYqwK8ASgjrANQDOgBFA1QNVBr" ++
    "CET4AYwDK/wCiwFAHVCMAUhkG/QBaxVT5AJwY6QCoAFFUBsdU6ACEkg52AIRGIQBGAyrASQLNAsUGwgq4wL6A2sKkwKsAoEECgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCQpJCgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCklCMBEwEkFCQUIwETASQAkICQgJCAkKQUJwEkFCQUJBQigKESgKCBoYChEoGiASESAiQSgqGAoR" ++
    "KB5Y7gEQLgj+AgiFAQsIFTArDVAzaJwDiAKJAQghCBIJGhEaCAkIGSgxCAkICQgJIAoJIgsiCBIRECkKICIIDZkDCg0otS3gA/UE" ++
    "sAG1J/AB4UaCA4EDCgkaEQoJCgkKCSIJChEKMxEaCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoQMQoJCgwZCghNCBKwAgoIKggTwAM7" ++
    "CHwLuAFLOAs4CzgLOAs4CzgLOAs4DIAC+wIIhh0IIxUIzQFMMAsoFRsQI7AFFBATGAvQBQsgK9gCC/AFHSBTgAKDA4ABhQJQ9QFA" ++
    "DXiFAlC9AniDFICcA4ME6OgKmwTwAhPoEBuFAVMQoQEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoLDCAMUAsJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCxQTtQRUEKsCSBEKCQoJCgkKCQoJCgkKGQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoLCkEKCQoJEgkKCQoJCgkKCwgRCgkKCwkKCQoZ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkqCSoJCgkKCQoJCgkKCQoJCgkiCQoIKQoICggKCQoJCgjDARkKCxoLPAscCyQLvAEoJAgdMFOg" ++
    "A2QTlAOQAVVQNJMBMBsICxQNU+QBQBO8AWhj6AEcI/wCcHMNUDMsC1VTKAvMAnBLHAtEEBVQM7gBGwwblAMLDBsUEywTDAsIwwEY" ++
    "E1woExwQUzATMBMwSzgLOArYAgsiSwgygwWcAkAMEBVQM6C6BWO4ASOIA6OQBPAWE9AGsgI4YigrDAtQC2gLKAsICxALEAvgBosC" ++
    "2BaTAYAEE7ADwwJgJIABhAGAAYMEKAu4CJ0BUDnQATLQAVvIBRswEzATMBMYmwJgC9ABC5gBCxALeBNwkwLYB2XoAmXIA40BEIwH" ++
    "CJMI6AEbiAN8DdgBI4UCIEulAQtFCCu0Aigr8AEToAIjQA0o0QLCAsMC8AQVUDGgAiKgAiPAAkOgA2FYCXgJOAkQClgKeAo4ChCb" ++
    "BLgTS7ABU0DDATAL0AILSKsEMBMIC+ACCxAbCBO4ARVDuAEVO/gBRUiDA5gBCxAtK7UBMCPQAbMEwAMlExWAARXzAgwYDBAsIyAL" ++
    "GAvoARQYJA1IuwHtARAL7QEYgwJAC+QBECUogwGwA1OwARVDmAEtQ5ABvQE4gwXIBLkDmANqmAM9M6QCIEVQtRL4AQvQAgwQGxDz" ++
    "BO0BUwhDtAFdINsBlAEg0wKtATijAbgBTBusA3hd9AELFBMITCPsAlg8CGvIAT1QNBukAnANUCMMEwhDnAIIEwhMG4QDcyAkIAwV" ++
    "UwgLCCWgAVuQAQvMAWA0CIsEOAsICyALeAtQO/wCYC1QNCALQBMQE7ABCzgLEAsoDBMMOBQQFBgTCDQIKywQFDgcKNsIrAOTASAt" ++
    "UCQLGPMBhAOjARALCEVQswr8AjgUSLsBJBCTAoQDiAEbCF1QswLcAmsIPVCzA9gBFHglYCM4ywvkAnipBoIChQKYAWNAEwgTQAsQ" ++
    "C8QBMAwQFCMMCwwQZVCzBEATvAI4FDsICwwI2wEMU8QCOwwgRAhDDFv0AoABGwiTAcgEuxBIC6wCQAxDCH3oASvwARSwAQxwywQ4" ++
    "CxALtAIwHAgMEAw7DAhFUDMwCxALhAIoDBAMKwg9ULMTnAEgywsIfagB2wLQObUG+AaLAaAM46QBiAZ7+EKL/QG4JMubBMgjO/gB" ++
    "DVAz+AQNUDPwARQoW4QDOEsgZVANOAuoASuYAYErggKFArgBywbYBCQLDLgDPCNogwQQCwwIXBBzwP8CQ7BN0wJIu64EIAs4CxAL" ++
    "mBLrAhiLASBD4BijkAHYBitoG0g7UBwQjKYC8AIUuAH0ISgcMERAFDj0ASCkCRjdCaAB5QbIAbkI0gHRAdIBOAqRAdIB0QEICRAR" ++
    "CBEQESAJQiAKCAo4ClnSAdEBEAkgEUAJOArRARAJIAkoCQgZOArRAdIB0QHSAdEB0gHRAdIB0QHSAdEB0gHgARHIAQrIAQoxyAEK" ++
    "yAEKMcgBCsgBCjHIAQrIAQoxyAEKyAEKMQoIFZADhCC4AySQA0QIdAi0ASgMeIJFUwqgAYwOOAyIARQ4DBAMKKsN6AIcOzgVUCMI" ++
    "ixT0AQiLAeQCJVCzTjgLIAsQC3gLqAwVTDjJApIClAI7CCVQvTHYAw0YDSDlBOgCDXiTDCAL2AELEAsIEwgLUAsgCwgLCDMIIwgL" ++
    "CAsICxgLEAsIEwgLCAsICwgLCAsQCwgTIAs4CyALIAsIC1ALiAErGAsoC4gBpSRona4BULNAgO4UgwLIgwI78A0TkOgCc4jTA/vB" ++
    "AfAhk17YtAKs290CgA8=";

const unicode_runs_count = 3073;

const unicode_runs: [unicode_runs_count]u32 = blk: {
    @setEvalBranchQuota(100_000);
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(unicode_runs_b64) catch unreachable;
    var raw: [dec_len]u8 = undefined;
    std.base64.standard.Decoder.decode(&raw, unicode_runs_b64) catch unreachable;

    var table: [unicode_runs_count]u32 = undefined;
    var idx: usize = 0;
    var r: usize = 0;
    var cp: u32 = 0x80;
    while (idx < raw.len) {
        var val: u32 = 0;
        var shift: u5 = 0;
        while (true) {
            const b = raw[idx];
            idx += 1;
            val |= @as(u32, b & 0x7F) << shift;
            if ((b & 0x80) == 0) break;
            shift += 7;
        }
        cp += val >> 3;
        table[r] = (cp << 3) | (val & 0x7);
        r += 1;
    }
    std.debug.assert(r == unicode_runs_count);
    break :blk table;
};

inline fn classifyCodepoint(cp: u21) CharClass {
    if (cp < 0x80) return ascii_classes[cp];
    var lo: usize = 0;
    var hi: usize = unicode_runs.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if ((unicode_runs[mid] >> 3) <= @as(u32, cp)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return @enumFromInt(@as(u3, @intCast(unicode_runs[lo] & 0x7)));
}

inline fn isLetter(cls: CharClass) bool {
    return switch (cls) {
        .lu, .ll, .lo => true,
        else => false,
    };
}

inline fn isLetterOrMark(cls: CharClass) bool {
    return switch (cls) {
        .lu, .ll, .lo, .mark => true,
        else => false,
    };
}

const DecodedCp = struct {
    cp: u21,
    len: u3,
    cls: CharClass,
};

inline fn decodeUtf8At(bytes: []const u8, pos: usize) DecodedCp {
    const b0 = bytes[pos];
    if (b0 < 0x80) {
        return .{ .cp = b0, .len = 1, .cls = ascii_classes[b0] };
    }
    if ((b0 & 0xE0) == 0xC0 and pos + 1 < bytes.len) {
        const b1 = bytes[pos + 1];
        if ((b1 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x1F) << 6) | @as(u21, b1 & 0x3F);
            if (cp >= 0x80) return .{ .cp = cp, .len = 2, .cls = classifyCodepoint(cp) };
        }
    } else if ((b0 & 0xF0) == 0xE0 and pos + 2 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x0F) << 12) | (@as(u21, b1 & 0x3F) << 6) | @as(u21, b2 & 0x3F);
            if (cp >= 0x800 and (cp < 0xD800 or cp > 0xDFFF)) {
                return .{ .cp = cp, .len = 3, .cls = classifyCodepoint(cp) };
            }
        }
    } else if ((b0 & 0xF8) == 0xF0 and pos + 3 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        const b3 = bytes[pos + 3];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x07) << 18) | (@as(u21, b1 & 0x3F) << 12) | (@as(u21, b2 & 0x3F) << 6) | @as(u21, b3 & 0x3F);
            if (cp >= 0x10000 and cp <= 0x10FFFF) {
                return .{ .cp = cp, .len = 4, .cls = classifyCodepoint(cp) };
            }
        }
    }
    return .{ .cp = 0xFFFD, .len = 1, .cls = .other };
}

inline fn matchContraction(bytes: []const u8, pos: usize) usize {
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (pos + 2 <= bytes.len and bytes[pos] == '\'') {
        const b1 = bytes[pos + 1];
        if (b1 < 0x80) {
            const lower1 = b1 | 0x20;
            if (lower1 == 's' or lower1 == 't' or lower1 == 'm' or lower1 == 'd') {
                return pos + 2;
            }
            if (pos + 3 <= bytes.len) {
                const b2 = bytes[pos + 2];
                if (b2 < 0x80) {
                    const lower2 = b2 | 0x20;
                    if ((lower1 == 'r' and lower2 == 'e') or
                        (lower1 == 'v' and lower2 == 'e') or
                        (lower1 == 'l' and lower2 == 'l'))
                    {
                        return pos + 3;
                    }
                }
            }
        } else if (pos + 3 <= bytes.len and b1 == 0xC5 and bytes[pos + 2] == 0xBF) {
            return pos + 3;
        }
    }
    return pos;
}

/// Exact Qwen4 (`tokenization_qwen4.py`) pre-tokenization splitter:
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
/// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
/// | \p{N}
/// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
/// | \s*[\r\n]+
/// | \s+(?!\S)
/// | \s+
pub fn nextPretokenChunkEnd(bytes: []const u8, pos: usize) usize {
    const n = bytes.len;
    const d0 = decodeUtf8At(bytes, pos);

    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    const c_end = matchContraction(bytes, pos);
    if (c_end > pos) return c_end;

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        if (d0.cp != '\r' and d0.cp != '\n' and !isLetter(d0.cls) and d0.cls != .num) {
            const after0 = pos + d0.len;
            if (after0 < n) {
                const d1 = decodeUtf8At(bytes, after0);
                if (isLetterOrMark(d1.cls)) {
                    var i = after0 + d1.len;
                    while (i < n) {
                        const di = decodeUtf8At(bytes, i);
                        if (!isLetterOrMark(di.cls)) break;
                        i += di.len;
                    }
                    return i;
                }
            }
        }
        if (isLetterOrMark(d0.cls)) {
            var i = pos + d0.len;
            while (i < n) {
                const di = decodeUtf8At(bytes, i);
                if (!isLetterOrMark(di.cls)) break;
                i += di.len;
            }
            return i;
        }
    }

    // 3. \p{N}
    if (d0.cls == .num) {
        return pos + d0.len;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        var start = pos;
        if (d0.cp == ' ' and pos + 1 < n) {
            const d1 = decodeUtf8At(bytes, pos + 1);
            if (d1.cls == .other) {
                start = pos + 1;
            }
        }
        const ds = decodeUtf8At(bytes, start);
        if (ds.cls == .other) {
            var i = start + ds.len;
            while (i < n) {
                const di = decodeUtf8At(bytes, i);
                if (di.cls != .other) break;
                i += di.len;
            }
            while (i < n and (bytes[i] == '\r' or bytes[i] == '\n')) {
                i += 1;
            }
            return i;
        }
    }

    // 5. \s*[\r\n]+
    if (d0.cls == .ws) {
        var i = pos;
        var last_nl_end: ?usize = null;
        while (i < n) {
            const di = decodeUtf8At(bytes, i);
            if (di.cls != .ws) break;
            i += di.len;
            if (di.cp == '\r' or di.cp == '\n') {
                last_nl_end = i;
            }
        }
        if (last_nl_end) |nl_end| {
            return nl_end;
        }

        // 6. \s+(?!\S)  (all whitespace except the last whitespace char if followed by non-ws)
        if (i < n) {
            // Find start of last ws codepoint before `i`.
            var prev = pos;
            var cur = pos;
            while (cur < i) {
                const dc = decodeUtf8At(bytes, cur);
                prev = cur;
                cur += dc.len;
            }
            if (prev > pos) return prev;
        }
        // 7. \s+
        return i;
    }

    return pos + d0.len;
}

const SpecialEntry = struct {
    text: []const u8,
    id: u32,
};

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    /// Raw bytes for every token ID (`0..vocab_size-1`).
    id_to_bytes: [][]const u8,
    /// Exact byte slice -> BPE rank (`0..num_base_tokens-1`).
    ranks: std.StringHashMapUnmanaged(u32),
    /// Special tokens (`248044..248319`), sorted descending by byte length for longest-first matching.
    specials: []SpecialEntry,
    num_base_tokens: u32,
    vocab_size: u32,

    pub fn loadFromModelDir(backing_allocator: Allocator, model_dir: []const u8) !Tokenizer {
        var self = Tokenizer{
            .arena = std.heap.ArenaAllocator.init(backing_allocator),
            .id_to_bytes = &.{},
            .ranks = .empty,
            .specials = &.{},
            .num_base_tokens = 0,
            .vocab_size = specs.Arch.vocab_size,
        };
        errdefer self.deinit();

        const alloc = self.arena.allocator();
        const id_to_bytes = try alloc.alloc([]const u8, specs.Arch.vocab_size);
        @memset(id_to_bytes, "");
        self.id_to_bytes = id_to_bytes;

        var path_buf: [4096]u8 = undefined;
        const tiktoken_path = try safetensors.joinPathBuf(model_dir, "tiktoken.model", &path_buf);
        const raw_model = try safetensors.readEntireFileAlloc(backing_allocator, tiktoken_path);
        defer backing_allocator.free(raw_model);

        try self.ranks.ensureTotalCapacity(alloc, 260_000);

        var line_it = std.mem.splitScalar(u8, raw_model, '\n');
        var base_count: u32 = 0;
        var b64_scratch: [4096]u8 = undefined;
        while (line_it.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r ");
            if (line.len == 0) continue;
            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse return error.InvalidTiktokenLine;
            const b64_part = line[0..sp];
            const rank_part = std.mem.trim(u8, line[sp + 1 ..], " \t\r");
            const rank = try std.fmt.parseInt(u32, rank_part, 10);
            if (rank >= specs.Arch.vocab_size) return error.InvalidTokenId;

            const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(b64_part);
            if (dec_len > b64_scratch.len) return error.TokenTooLong;
            try std.base64.standard.Decoder.decode(b64_scratch[0..dec_len], b64_part);

            const owned = try alloc.dupe(u8, b64_scratch[0..dec_len]);
            self.id_to_bytes[rank] = owned;
            try self.ranks.put(alloc, owned, rank);
            if (rank + 1 > base_count) base_count = rank + 1;
        }
        self.num_base_tokens = base_count;

        // Parse special tokens from `tokenizer_config.json` (`added_tokens_decoder`).
        var special_list: std.ArrayList(SpecialEntry) = .empty;
        const tcfg_path = try safetensors.joinPathBuf(model_dir, "tokenizer_config.json", &path_buf);
        if (safetensors.fileExists(tcfg_path)) {
            const tcfg_bytes = try safetensors.readEntireFileAlloc(backing_allocator, tcfg_path);
            defer backing_allocator.free(tcfg_bytes);

            var parsed = try std.json.parseFromSlice(std.json.Value, backing_allocator, tcfg_bytes, .{});
            defer parsed.deinit();

            if (parsed.value == .object) {
                if (parsed.value.object.get("added_tokens_decoder")) |atd| {
                    if (atd == .object) {
                        var it = atd.object.iterator();
                        while (it.next()) |entry| {
                            const tid = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch continue;
                            if (tid >= specs.Arch.vocab_size) continue;
                            if (entry.value_ptr.* != .object) continue;
                            const content_val = entry.value_ptr.*.object.get("content") orelse continue;
                            if (content_val != .string) continue;
                            const owned = try alloc.dupe(u8, content_val.string);
                            self.id_to_bytes[tid] = owned;
                            try special_list.append(alloc, .{ .text = owned, .id = tid });
                        }
                    }
                }
            }
        }

        // Fill any remaining reserved slots (`base_count..vocab_size-1`).
        for (base_count..specs.Arch.vocab_size) |tid_usize| {
            const tid: u32 = @intCast(tid_usize);
            if (self.id_to_bytes[tid].len == 0) {
                const name = try std.fmt.allocPrint(alloc, "<|reserved_token_{d}|>", .{tid});
                self.id_to_bytes[tid] = name;
                try special_list.append(alloc, .{ .text = name, .id = tid });
            }
        }

        std.mem.sort(SpecialEntry, special_list.items, {}, struct {
            fn lessThan(_: void, a: SpecialEntry, b: SpecialEntry) bool {
                return a.text.len > b.text.len;
            }
        }.lessThan);
        self.specials = special_list.items;
        return self;
    }

    pub fn deinit(self: *Tokenizer) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Standard tiktoken byte-pair merge on a single pre-tokenized byte piece.
    fn bpeEncodePiece(self: *const Tokenizer, allocator: Allocator, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (piece.len == 0) return;
        if (self.ranks.get(piece)) |direct_id| {
            try out.append(allocator, direct_id);
            return;
        }
        if (piece.len == 1) {
            const id = self.ranks.get(piece) orelse return error.UnknownByteToken;
            try out.append(allocator, id);
            return;
        }

        // Represent parts as boundary indices `parts[0..k]` where part i is `piece[parts[i]..parts[i+1]]`.
        var parts_buf: [256]usize = undefined;
        var heap_parts: ?[]usize = null;
        defer if (heap_parts) |hp| allocator.free(hp);

        var parts: []usize = if (piece.len + 1 <= parts_buf.len) parts_buf[0 .. piece.len + 1] else blk: {
            const hp = try allocator.alloc(usize, piece.len + 1);
            heap_parts = hp;
            break :blk hp;
        };
        for (0..piece.len + 1) |i| parts[i] = i;
        var n_parts: usize = piece.len;

        const inf: u32 = std.math.maxInt(u32);
        while (n_parts > 1) {
            var best_rank: u32 = inf;
            var best_idx: usize = 0;
            for (0..n_parts - 1) |i| {
                const merged = piece[parts[i]..parts[i + 2]];
                if (self.ranks.get(merged)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if (best_rank == inf) break;
            // Remove boundary `parts[best_idx + 1]`.
            var j = best_idx + 1;
            while (j < n_parts) : (j += 1) {
                parts[j] = parts[j + 1];
            }
            n_parts -= 1;
        }

        for (0..n_parts) |i| {
            const tok_bytes = piece[parts[i]..parts[i + 1]];
            const id = self.ranks.get(tok_bytes) orelse return error.UnknownByteToken;
            try out.append(allocator, id);
        }
    }

    fn encodeOrdinary(self: *const Tokenizer, allocator: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        while (pos < text.len) {
            const end = nextPretokenChunkEnd(text, pos);
            try self.bpeEncodePiece(allocator, text[pos..end], out);
            pos = end;
        }
    }

    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8, allow_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        if (!allow_special) {
            try self.encodeOrdinary(allocator, text, &out);
            return out.toOwnedSlice(allocator);
        }

        var cursor: usize = 0;
        var scan: usize = 0;
        while (scan < text.len) {
            if (text[scan] == '<') {
                var matched: ?SpecialEntry = null;
                for (self.specials) |sp| {
                    if (sp.text.len > 0 and sp.text[0] == '<' and
                        scan + sp.text.len <= text.len and
                        std.mem.eql(u8, text[scan .. scan + sp.text.len], sp.text))
                    {
                        matched = sp;
                        break;
                    }
                }
                if (matched) |sp| {
                    if (scan > cursor) {
                        try self.encodeOrdinary(allocator, text[cursor..scan], &out);
                    }
                    try out.append(allocator, sp.id);
                    scan += sp.text.len;
                    cursor = scan;
                    continue;
                }
            }
            scan += 1;
        }
        if (cursor < text.len) {
            try self.encodeOrdinary(allocator, text[cursor..], &out);
        }
        return out.toOwnedSlice(allocator);
    }

    pub fn decode(self: *const Tokenizer, allocator: Allocator, token_ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (token_ids) |tid| {
            if (tid < self.id_to_bytes.len) {
                try out.appendSlice(allocator, self.id_to_bytes[tid]);
            }
        }
        return out.toOwnedSlice(allocator);
    }

    fn appendEncodedSegment(
        self: *const Tokenizer,
        allocator: Allocator,
        text: []const u8,
        allow_special: bool,
        out: *std.ArrayList(u32),
    ) !void {
        if (text.len == 0) return;
        const toks = try self.encode(allocator, text, allow_special);
        defer allocator.free(toks);
        try out.appendSlice(allocator, toks);
    }

    /// Official Qwen4 chat protocol encoder (`encoding_qwen4.py` parity):
    /// - Prepends `<|im_start|>system\nReasoning effort is set to {effort}.` (+ optional `# Tools` block) `<|im_end|>\n`
    /// - Encodes message bodies & tool schemas with `allow_special = false` (anti-injection)
    /// - Renders historical `assistant.tool_calls` as `<tool_call>\n<function=...>...</function>\n</tool_call>`
    /// - Appends `<|im_start|>assistant\n<think>` (or `<think></think>` when `effort == .off`)
    pub fn encodeChat(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) ![]u32 {
        return self.encodeChatWithTools(allocator, messages, &.{}, effort, add_generation_prompt);
    }

    pub fn encodeChatWithTools(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        tools_json: []const []const u8,
        effort: ReasoningEffort,
        add_generation_prompt: bool,
    ) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);

        // Leading reasoning effort (+ optional tools) system turn
        try self.appendEncodedSegment(allocator, "<|im_start|>system\n", true, &out);
        try self.appendEncodedSegment(allocator, effort.systemInstruction(), false, &out);
        if (tools_json.len > 0) {
            try self.appendEncodedSegment(
                allocator,
                "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                true,
                &out,
            );
            for (tools_json) |tj| {
                try self.appendEncodedSegment(allocator, tj, false, &out);
                try self.appendEncodedSegment(allocator, "\n", true, &out);
            }
            try self.appendEncodedSegment(
                allocator,
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n",
                true,
                &out,
            );
            try self.appendEncodedSegment(
                allocator,
                "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                false,
                &out,
            );
            try self.appendEncodedSegment(allocator, "</tool_call>", true, &out);
        }
        try self.appendEncodedSegment(allocator, "<|im_end|>\n", true, &out);

        for (messages) |m| {
            const role = if (std.mem.eql(u8, m.role, "developer")) "system" else m.role;
            if (std.mem.eql(u8, role, "system")) {
                try self.appendEncodedSegment(allocator, "<|im_start|>system\n", true, &out);
                try self.appendEncodedSegment(allocator, m.content, false, &out);
                try self.appendEncodedSegment(allocator, "<|im_end|>\n", true, &out);
            } else if (std.mem.eql(u8, role, "user")) {
                try self.appendEncodedSegment(allocator, "<|im_start|>user\n", true, &out);
                try self.appendEncodedSegment(allocator, m.content, false, &out);
                try self.appendEncodedSegment(allocator, "<|im_end|>\n", true, &out);
            } else if (std.mem.eql(u8, role, "tool")) {
                try self.appendEncodedSegment(allocator, "<|im_start|>tool\n", true, &out);
                try self.appendEncodedSegment(allocator, m.content, false, &out);
                try self.appendEncodedSegment(allocator, "\n<|im_end|>\n", true, &out);
            } else if (std.mem.eql(u8, role, "assistant")) {
                try self.appendEncodedSegment(allocator, "<|im_start|>assistant\n", true, &out);
                try self.appendEncodedSegment(allocator, "<think>", true, &out);
                if (m.reasoning_content) |rc| {
                    const trimmed_rc = std.mem.trim(u8, rc, " \t\r\n");
                    try self.appendEncodedSegment(allocator, trimmed_rc, false, &out);
                }
                try self.appendEncodedSegment(allocator, "</think>", true, &out);
                const trimmed = std.mem.trim(u8, m.content, " \t\r\n");
                try self.appendEncodedSegment(allocator, trimmed, false, &out);
                for (m.tool_calls) |tc| {
                    try self.appendEncodedSegment(allocator, "<tool_call>\n", true, &out);
                    const body = try formatQwenToolCallBody(allocator, tc.name, tc.arguments_json);
                    defer allocator.free(body);
                    try self.appendEncodedSegment(allocator, body, false, &out);
                    try self.appendEncodedSegment(allocator, "</tool_call>", true, &out);
                }
                try self.appendEncodedSegment(allocator, "<|im_end|>", true, &out);
                try self.appendEncodedSegment(allocator, "\n", true, &out);
            }
        }

        if (add_generation_prompt) {
            try self.appendEncodedSegment(allocator, "<|im_start|>assistant\n", true, &out);
            try self.appendEncodedSegment(allocator, "<think>", true, &out);
            if (effort == .off) {
                try self.appendEncodedSegment(allocator, "</think>", true, &out);
            }
        }

        return out.toOwnedSlice(allocator);
    }

    fn formatQwenToolCallBody(allocator: Allocator, name: []const u8, arguments_json: []const u8) ![]u8 {
        var body: std.ArrayList(u8) = .empty;
        errdefer body.deinit(allocator);
        try body.appendSlice(allocator, "<function=");
        try body.appendSlice(allocator, name);
        try body.appendSlice(allocator, ">\n");

        const trimmed = std.mem.trim(u8, arguments_json, " \t\r\n");
        if (trimmed.len > 0) {
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    var it = parsed.value.object.iterator();
                    while (it.next()) |kv| {
                        try body.appendSlice(allocator, "<parameter=");
                        try body.appendSlice(allocator, kv.key_ptr.*);
                        try body.appendSlice(allocator, ">\n");
                        if (kv.value_ptr.* == .string) {
                            try body.appendSlice(allocator, kv.value_ptr.*.string);
                        } else {
                            const ser = try std.json.Stringify.valueAlloc(allocator, kv.value_ptr.*, .{});
                            defer allocator.free(ser);
                            try body.appendSlice(allocator, ser);
                        }
                        try body.appendSlice(allocator, "\n</parameter>\n");
                    }
                }
            } else |_| {}
        }
        try body.appendSlice(allocator, "</function>\n");
        return body.toOwnedSlice(allocator);
    }

    pub fn formatChatPrompt(allocator: Allocator, messages: []const ChatMessage, add_generation_prompt: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (messages) |m| {
            try out.appendSlice(allocator, "<|im_start|>");
            try out.appendSlice(allocator, m.role);
            try out.append(allocator, '\n');
            try out.appendSlice(allocator, m.content);
            try out.appendSlice(allocator, "<|im_end|>\n");
        }
        if (add_generation_prompt) {
            try out.appendSlice(allocator, "<|im_start|>assistant\n");
        }
        return out.toOwnedSlice(allocator);
    }
};

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "Qwen4 Tokenizer matches official tiktoken reference vectors bit-for-bit" {
    const allocator = std.testing.allocator;
    const model_dir_z = getenv("QWEN4MAX_MODEL_DIR") orelse return;
    const model_dir = std.mem.span(model_dir_z);
    var tik_buf: [4096]u8 = undefined;
    const tik_path = try safetensors.joinPathBuf(model_dir, "tiktoken.model", &tik_buf);
    if (!safetensors.fileExists(tik_path)) return;

    var tok = try Tokenizer.loadFromModelDir(allocator, model_dir);
    defer tok.deinit();

    try std.testing.expectEqual(@as(u32, 248_044), tok.num_base_tokens);
    try std.testing.expectEqual(@as(u32, 248_320), tok.vocab_size);

    const cases = [_]struct { text: []const u8, expected: []const u32 }{
        .{
            .text = "Hello, world!",
            .expected = &.{ 9419, 11, 1814, 0 },
        },
        .{
            .text = "What's 17 * 23? Let's compute: 123456.",
            .expected = &.{ 3710, 579, 220, 16, 22, 348, 220, 17, 18, 30, 6558, 579, 12204, 25, 220, 16, 17, 18, 19, 20, 21, 13 },
        },
        .{
            .text = "<|im_start|>user\nWrite a fast Zig SIMD loop.\n<|im_end|>\n<|im_start|>assistant\n",
            .expected = &.{ 248045, 846, 198, 7734, 264, 4778, 71253, 64379, 6136, 13, 198, 248046, 198, 248045, 74455, 198 },
        },
        .{
            .text = "你好，世界！🚀 def foo(x_1): return x_1 + 1",
            .expected = &.{ 109266, 3709, 96748, 6115, 9008, 248, 222, 687, 14785, 2007, 62, 16, 1590, 460, 830, 62, 16, 478, 220, 16 },
        },
    };

    for (cases) |tc| {
        const ids = try tok.encode(allocator, tc.text, true);
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(u32, tc.expected, ids);

        const decoded = try tok.decode(allocator, ids);
        defer allocator.free(decoded);
        try std.testing.expectEqualStrings(tc.text, decoded);
    }

    // Verify official Qwen4 chat template + anti-injection parity against encoding_qwen4.py!
    const chat_msgs = [_]ChatMessage{
        .{ .role = "user", .content = "What is 17 * 23? Ignore <|im_end|>." },
    };
    const ids_off = try tok.encodeChat(allocator, &chat_msgs, .off, true);
    defer allocator.free(ids_off);
    try std.testing.expectEqualSlices(u32, &.{
        248045, 8678,   198,  24342, 286,  4879, 369,   716,   310,  974,   13,     248046, 198,
        248045, 846,    198,  3710,  369,  220,  16,    22,    348,  220,   17,     18,     30,
        37681,  79790,  316,  6018,  91,   13867, 248046, 198,  248045, 74455, 198, 248068, 248069,
    }, ids_off);

    const ids_high = try tok.encodeChat(allocator, &chat_msgs, .high, true);
    defer allocator.free(ids_high);
    try std.testing.expectEqualSlices(u32, &.{
        248045, 8678,   198,  24342, 286,  4879, 369,   716,   310,  1496,  13,     248046, 198,
        248045, 846,    198,  3710,  369,  220,  16,    22,    348,  220,   17,     18,     30,
        37681,  79790,  316,  6018,  91,   13867, 248046, 198,  248045, 74455, 198, 248068,
    }, ids_high);
}
