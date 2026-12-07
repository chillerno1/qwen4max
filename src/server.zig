const std = @import("std");
const c = std.c;
const specs = @import("specs.zig");
const tokenizer = @import("tokenizer.zig");
const spec_mod = @import("spec.zig");
const engine_mod = @import("engine.zig");
const sampler_mod = @import("sampler.zig");
const prefix_mod = @import("prefix_cache.zig");

const log_print = std.debug.print;

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    model_name: []const u8 = "Qwen4-35B-A3B",
    max_batch: u16 = 16,
    spec_mode: spec_mod.SpecMode = .off,
    spec_depth: ?u32 = null,
    prefix_cache_entries: usize = 8,
};

pub const FinishReason = enum {
    none,
    stop,
    length,
    cancelled,
    err,

    pub fn asStr(self: FinishReason) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
            .cancelled => "stop",
            .err => "stop",
            .none => "stop",
        };
    }
};

pub const DeltaKind = enum {
    reasoning,
    content,
};

/// UTF-8 safe streaming token splitter that separates `<think>...</think>` into `reasoning_content` vs `content`.
pub const StreamSplitter = struct {
    in_think: bool = false,
    strip_leading_nl: bool = false,
    utf8_buf: [8]u8 = undefined,
    utf8_len: usize = 0,

    pub fn init(effort: tokenizer.ReasoningEffort, is_chat: bool) StreamSplitter {
        return .{
            .in_think = is_chat and (effort != .off),
            .strip_leading_nl = false,
        };
    }

    pub const SplitEmit = struct {
        kind: DeltaKind,
        len: usize,
        buf: [512]u8 = undefined,

        pub fn slice(self: *const SplitEmit) []const u8 {
            return self.buf[0..self.len];
        }
    };

    /// Push one generated token ID and return any complete UTF-8 text chunk (reasoning or content).
    pub fn pushToken(self: *StreamSplitter, tok: *const tokenizer.Tokenizer, tid: u32) ?SplitEmit {
        if (tid == tokenizer.SpecialTokens.think_start) {
            const flushed = self.flushPending();
            self.in_think = true;
            self.strip_leading_nl = false;
            return flushed;
        }
        if (tid == tokenizer.SpecialTokens.think_end) {
            const flushed = self.flushPending();
            self.in_think = false;
            self.strip_leading_nl = true;
            return flushed;
        }
        if (tid >= tok.num_base_tokens) return null; // skip control/special tokens

        const raw = tok.id_to_bytes[tid];
        if (raw.len == 0) return null;

        var emit = SplitEmit{
            .kind = if (self.in_think) .reasoning else .content,
            .len = 0,
        };

        // Prepend any buffered incomplete UTF-8 lead bytes
        var combined: [520]u8 = undefined;
        var comb_len: usize = 0;
        if (self.utf8_len > 0) {
            @memcpy(combined[0..self.utf8_len], self.utf8_buf[0..self.utf8_len]);
            comb_len += self.utf8_len;
            self.utf8_len = 0;
        }
        const copy_n = @min(raw.len, combined.len - comb_len);
        @memcpy(combined[comb_len .. comb_len + copy_n], raw[0..copy_n]);
        comb_len += copy_n;

        // Trim leading newlines right after `</think>`
        var start: usize = 0;
        if (self.strip_leading_nl) {
            while (start < comb_len and (combined[start] == '\n' or combined[start] == '\r')) : (start += 1) {}
            if (start < comb_len) self.strip_leading_nl = false;
        }
        const slice = combined[start..comb_len];
        if (slice.len == 0) return null;

        // Find longest complete UTF-8 prefix; hold back any trailing incomplete multi-byte sequence (1..3 bytes)
        const valid_end = utf8CompletePrefixLen(slice);
        const rem = slice.len - valid_end;
        if (rem > 0 and rem <= self.utf8_buf.len) {
            @memcpy(self.utf8_buf[0..rem], slice[valid_end..]);
            self.utf8_len = rem;
        }
        if (valid_end == 0) return null;

        const out_n = @min(valid_end, emit.buf.len);
        @memcpy(emit.buf[0..out_n], slice[0..out_n]);
        emit.len = out_n;
        return emit;
    }

    pub fn flushPending(self: *StreamSplitter) ?SplitEmit {
        if (self.utf8_len == 0) return null;
        var emit = SplitEmit{
            .kind = if (self.in_think) .reasoning else .content,
            .len = self.utf8_len,
        };
        @memcpy(emit.buf[0..self.utf8_len], self.utf8_buf[0..self.utf8_len]);
        self.utf8_len = 0;
        return emit;
    }
};

fn utf8CompletePrefixLen(bytes: []const u8) usize {
    const n = bytes.len;
    if (n == 0) return 0;
    // Inspect up to last 3 bytes for an incomplete UTF-8 sequence start
    const back_lim = @min(n, 3);
    var k: usize = 1;
    while (k <= back_lim) : (k += 1) {
        const b = bytes[n - k];
        if ((b & 0x80) == 0) return n; // ASCII ends cleanly
        if ((b & 0xC0) != 0x80) {
            // Found UTF-8 leading byte at `n - k`
            const expected: usize = if ((b & 0xE0) == 0xC0)
                2
            else if ((b & 0xF0) == 0xE0)
                3
            else if ((b & 0xF8) == 0xF0)
                4
            else
                1;
            return if (k < expected) n - k else n;
        }
    }
    return n;
}

/// Append a JSON-escaped string (including surrounding quotes) to `out`.
pub fn appendJsonString(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var esc: [6]u8 = undefined;
                    const txt = std.fmt.bufPrint(&esc, "\\u00{x:0>2}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, txt);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

const RequestState = struct {
    allocator: std.mem.Allocator,
    id: u64,
    is_chat: bool,
    stream: bool,
    include_usage: bool,
    model_name: []u8,
    prompt_ids: []u32,
    max_tokens: u32,
    effort: tokenizer.ReasoningEffort,
    params: sampler_mod.SamplingParams,
    stop_seqs: [4]?[]u8 = @splat(null),
    num_stops: usize = 0,

    // Synchronization between HTTP handler thread and GPU engine loop thread
    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,
    cv: c.pthread_cond_t = c.PTHREAD_COND_INITIALIZER,
    out_tokens: std.ArrayList(u32) = .empty,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    ttft_ms: f64 = 0.0,
    decode_gpu_ms: f64 = 0.0,
    finish_reason: FinishReason = .none,
    engine_done: bool = false,
    client_done: bool = false,
    cancelled: bool = false,
    err_msg: ?[]const u8 = null,

    // Engine-owned execution state (only touched by GPU engine thread while active!)
    slot_id: u16 = 0,
    cur_tok: u32 = 0,
    generated: u32 = 0,
    sampler: sampler_mod.Sampler = undefined,
    ctrl: spec_mod.DepthController = undefined,
    all_toks: std.ArrayList(u32) = .empty,

    fn destroy(self: *RequestState) void {
        const alloc = self.allocator;
        alloc.free(self.model_name);
        alloc.free(self.prompt_ids);
        for (self.stop_seqs) |ms| if (ms) |s| alloc.free(s);
        self.out_tokens.deinit(alloc);
        self.all_toks.deinit(alloc);
        _ = c.pthread_cond_destroy(&self.cv);
        _ = c.pthread_mutex_destroy(&self.mu);
        alloc.destroy(self);
    }

    /// Safe dual-owner release: frees `RequestState` only once BOTH engine and client have detached.
    fn releaseSide(self: *RequestState, is_engine: bool) void {
        _ = c.pthread_mutex_lock(&self.mu);
        if (is_engine) {
            self.engine_done = true;
            _ = c.pthread_cond_broadcast(&self.cv);
        } else {
            self.client_done = true;
            self.cancelled = true;
        }
        const can_free = self.engine_done and self.client_done;
        _ = c.pthread_mutex_unlock(&self.mu);
        if (can_free) self.destroy();
    }
};

pub const Server = struct {
    allocator: std.mem.Allocator,
    cfg: ServerConfig,
    eng: *engine_mod.Engine,
    tok: *const tokenizer.Tokenizer,
    prefix_cache: prefix_mod.PrefixStateCache,

    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,
    cv: c.pthread_cond_t = c.PTHREAD_COND_INITIALIZER,
    pending: std.ArrayList(*RequestState) = .empty,
    next_req_id: u64 = 1,
    active_slots_gauge: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    prefix_entries_gauge: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stopping: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: ServerConfig,
        eng: *engine_mod.Engine,
        tok: *const tokenizer.Tokenizer,
    ) Server {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .eng = eng,
            .tok = tok,
            .prefix_cache = prefix_mod.PrefixStateCache.init(allocator, cfg.prefix_cache_entries),
        };
    }

    pub fn deinit(self: *Server) void {
        self.prefix_cache.deinit();
        self.pending.deinit(self.allocator);
        _ = c.pthread_cond_destroy(&self.cv);
        _ = c.pthread_mutex_destroy(&self.mu);
    }

    fn enqueueRequest(self: *Server, req: *RequestState) !void {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        try self.pending.append(self.allocator, req);
        _ = c.pthread_cond_signal(&self.cv);
    }

    fn allocReqId(self: *Server) u64 {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const id = self.next_req_id;
        self.next_req_id += 1;
        return id;
    }

    fn monotonicNs() u64 {
        var ts: c.timespec = undefined;
        _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
        return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
    }

    fn unixSeconds() i64 {
        var ts: c.timespec = undefined;
        _ = c.clock_gettime(c.CLOCK.REALTIME, &ts);
        return ts.sec;
    }

    /// Dedicated GPU continuous-batching + speculative decode scheduler loop.
    fn engineLoop(self: *Server) void {
        var active: std.ArrayList(*RequestState) = .empty;
        defer active.deinit(self.allocator);

        var slot_ids: [256]u16 = undefined;
        var in_toks: [256]u32 = undefined;
        var next_toks: [256]u32 = undefined;

        while (!self.stopping.load(.acquire)) {
            // 1. Sleep if idle; otherwise drain pending requests up to `max_batch`
            _ = c.pthread_mutex_lock(&self.mu);
            while (active.items.len == 0 and self.pending.items.len == 0 and !self.stopping.load(.acquire)) {
                _ = c.pthread_cond_wait(&self.cv, &self.mu);
            }
            var newly_admitted: [16]*RequestState = undefined;
            var n_new: usize = 0;
            while (active.items.len + n_new < self.cfg.max_batch and self.pending.items.len > 0 and n_new < newly_admitted.len) {
                newly_admitted[n_new] = self.pending.orderedRemove(0);
                n_new += 1;
            }
            _ = c.pthread_mutex_unlock(&self.mu);

            if (self.stopping.load(.acquire)) break;

            // 2. Admit newly queued requests (check PrefixStateCache -> prefill only uncached suffix!)
            for (newly_admitted[0..n_new]) |req| {
                self.admitRequest(req, &active);
            }

            // 3. Reap cancelled requests immediately
            var idx: usize = 0;
            while (idx < active.items.len) {
                const req = active.items[idx];
                _ = c.pthread_mutex_lock(&req.mu);
                const is_cancel = req.cancelled;
                _ = c.pthread_mutex_unlock(&req.mu);
                if (is_cancel) {
                    self.finishActiveRequest(req, .cancelled, false);
                    _ = active.swapRemove(idx);
                } else {
                    idx += 1;
                }
            }
            self.active_slots_gauge.store(@intCast(active.items.len), .release);
            if (active.items.len == 0) continue;

            // 4. Decode step:
            //    - Single greedy active stream + spec enabled -> blazing DFlash2 / MTP single-CB spec cycle!
            //    - Multiple concurrent streams (or sampling) -> continuous-batching `decodeBatch` across all active slots!
            if (active.items.len == 1 and
                self.cfg.spec_mode != .off and
                active.items[0].params.temperature <= 1e-6 and
                active.items[0].params.repetition_penalty == 1.0)
            {
                const req = active.items[0];
                const rem = req.max_tokens - req.generated;
                const d_want: u32 = @min(req.ctrl.nextDepth(), if (rem > 1) rem - 1 else 0);
                var emitted: [engine_mod.max_spec_verify]u32 = undefined;
                const spec_res = (if (self.cfg.spec_mode == .dflash2)
                    self.eng.decodeSpecDFlash2Step(req.slot_id, req.cur_tok, d_want, &emitted)
                else
                    self.eng.decodeSpecMtpStep(req.slot_id, req.cur_tok, d_want, &emitted)) catch |err| {
                    log_print("[serve] spec step error on req {d}: {}\n", .{ req.id, err });
                    self.finishActiveRequest(req, .err, false);
                    _ = active.swapRemove(0);
                    continue;
                };
                req.ctrl.recordCycle(d_want, spec_res.accepted, @floatCast(spec_res.total_gpu_ms));

                var done_reason: FinishReason = .none;
                _ = c.pthread_mutex_lock(&req.mu);
                req.decode_gpu_ms += spec_res.total_gpu_ms;
                for (0..spec_res.emitted_count) |j| {
                    const t = emitted[j];
                    if (t == tokenizer.SpecialTokens.im_end or t == tokenizer.SpecialTokens.endoftext) {
                        done_reason = .stop;
                        break;
                    }
                    req.out_tokens.append(req.allocator, t) catch {
                        done_reason = .err;
                        break;
                    };
                    req.all_toks.append(req.allocator, t) catch {};
                    req.generated += 1;
                    req.cur_tok = t;
                    if (req.generated >= req.max_tokens) {
                        done_reason = .length;
                        break;
                    }
                }
                _ = c.pthread_cond_signal(&req.cv);
                _ = c.pthread_mutex_unlock(&req.mu);

                if (done_reason != .none) {
                    self.finishActiveRequest(req, done_reason, done_reason == .stop);
                    _ = active.swapRemove(0);
                }
            } else {
                const C = active.items.len;
                for (active.items, 0..) |req, i| {
                    slot_ids[i] = req.slot_id;
                    in_toks[i] = req.cur_tok;
                }
                const step_ms = self.eng.decodeBatch(slot_ids[0..C], in_toks[0..C], next_toks[0..C]) catch |err| {
                    log_print("[serve] decodeBatch error (C={d}): {}\n", .{ C, err });
                    for (active.items) |req| self.finishActiveRequest(req, .err, false);
                    active.clearRetainingCapacity();
                    continue;
                };

                var i: usize = 0;
                var row: usize = 0;
                while (i < active.items.len) : (row += 1) {
                    const req = active.items[i];
                    const use_sample = (req.params.temperature > 1e-6 or req.params.repetition_penalty != 1.0);
                    const t: u32 = if (use_sample) blk: {
                        const recent_start = if (req.all_toks.items.len > 64) req.all_toks.items.len - 64 else 0;
                        break :blk req.sampler.sample(self.eng.logitsRowBf16(row), req.params, req.all_toks.items[recent_start..]);
                    } else next_toks[row];

                    var done_reason: FinishReason = .none;
                    _ = c.pthread_mutex_lock(&req.mu);
                    req.decode_gpu_ms += step_ms;
                    if (t == tokenizer.SpecialTokens.im_end or t == tokenizer.SpecialTokens.endoftext) {
                        done_reason = .stop;
                    } else {
                        req.out_tokens.append(req.allocator, t) catch {
                            done_reason = .err;
                        };
                        req.all_toks.append(req.allocator, t) catch {};
                        req.generated += 1;
                        req.cur_tok = t;
                        if (req.generated >= req.max_tokens) done_reason = .length;
                    }
                    _ = c.pthread_cond_signal(&req.cv);
                    _ = c.pthread_mutex_unlock(&req.mu);

                    if (done_reason != .none) {
                        self.finishActiveRequest(req, done_reason, done_reason == .stop and !use_sample);
                        _ = active.swapRemove(i);
                    } else {
                        i += 1;
                    }
                }
            }
            self.active_slots_gauge.store(@intCast(active.items.len), .release);
        }

        // Shutdown cleanup
        for (active.items) |req| self.finishActiveRequest(req, .cancelled, false);
    }

    fn admitRequest(self: *Server, req: *RequestState, active: *std.ArrayList(*RequestState)) void {
        const t0 = monotonicNs();
        const prompt = req.prompt_ids;
        if (prompt.len == 0 or prompt.len >= self.eng.cfg.max_seq_len) {
            _ = c.pthread_mutex_lock(&req.mu);
            req.err_msg = "prompt length exceeds max_seq_len";
            req.finish_reason = .err;
            _ = c.pthread_mutex_unlock(&req.mu);
            req.releaseSide(true);
            return;
        }
        const avail_gen: u32 = self.eng.cfg.max_seq_len - @as(u32, @intCast(prompt.len)) - 1;
        req.max_tokens = @min(req.max_tokens, @max(avail_gen, 1));

        const slot_id = self.eng.scheduler.acquireSlot(req.max_tokens) catch {
            _ = c.pthread_mutex_lock(&req.mu);
            req.err_msg = "no free slots";
            req.finish_reason = .err;
            _ = c.pthread_mutex_unlock(&req.mu);
            req.releaseSide(true);
            return;
        };
        req.slot_id = slot_id;
        req.sampler = sampler_mod.Sampler.init(req.params.seed);
        const def_max_d: u32 = if (self.cfg.spec_mode == .mtp) 3 else spec_mod.max_spec_drafts;
        req.ctrl = spec_mod.DepthController.initForMode(
            self.cfg.spec_mode,
            self.cfg.spec_depth,
            if (self.cfg.spec_depth) |fd| @max(fd, def_max_d) else def_max_d,
        );
        req.all_toks.appendSlice(req.allocator, prompt) catch {};

        // Check PrefixStateCache first!
        const use_sample = (req.params.temperature > 1e-6 or req.params.repetition_penalty != 1.0);
        var rest = self.prefix_cache.restoreToSlot(self.eng, slot_id, prompt) catch prefix_mod.RestoreResult{};
        if (rest.exact_next_token != null and use_sample) {
            // Stochastic sampling needs live logits at the final prompt token; re-prefill only if cache had exact full match
            self.eng.resetSlot(slot_id);
            const s2 = self.eng.scheduler.acquireSlot(req.max_tokens) catch slot_id;
            req.slot_id = s2;
            rest = .{};
        }

        var first_tok: u32 = 0;
        var should_save_prefix = false;
        var save_next_tok: u32 = 0;
        var save_last_chunk_rows: usize = 0;
        if (rest.exact_next_token) |nt| {
            first_tok = nt;
        } else {
            const suffix = prompt[rest.matched_tokens..];
            const pf = self.eng.prefillSlot(slot_id, suffix) catch |err| {
                log_print("[serve] prefillSlot error on req {d}: {}\n", .{ req.id, err });
                self.eng.resetSlot(slot_id);
                _ = c.pthread_mutex_lock(&req.mu);
                req.err_msg = "prefill failed (context/KV capacity)";
                req.finish_reason = .err;
                _ = c.pthread_mutex_unlock(&req.mu);
                req.releaseSide(true);
                return;
            };
            first_tok = if (use_sample) blk: {
                const recent_start = if (prompt.len > 64) prompt.len - 64 else 0;
                break :blk req.sampler.sample(self.eng.logitsRowBf16(0), req.params, prompt[recent_start..]);
            } else pf.next_token;

            if (self.cfg.prefix_cache_entries > 0 and prompt.len >= 16) {
                const rem_chunk = suffix.len % self.eng.cfg.prefill_chunk;
                save_last_chunk_rows = if (rem_chunk == 0) self.eng.cfg.prefill_chunk else rem_chunk;
                save_next_tok = pf.next_token;
                should_save_prefix = true;
            }
        }

        const t1 = monotonicNs();
        const ttft = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;

        var done_reason: FinishReason = .none;
        _ = c.pthread_mutex_lock(&req.mu);
        req.prompt_tokens = @intCast(prompt.len);
        req.cached_tokens = @intCast(rest.matched_tokens);
        req.ttft_ms = ttft;
        if (first_tok == tokenizer.SpecialTokens.im_end or first_tok == tokenizer.SpecialTokens.endoftext) {
            done_reason = .stop;
        } else {
            req.out_tokens.append(req.allocator, first_tok) catch {
                done_reason = .err;
            };
            req.all_toks.append(req.allocator, first_tok) catch {};
            req.generated = 1;
            req.cur_tok = first_tok;
            if (req.generated >= req.max_tokens) done_reason = .length;
        }
        _ = c.pthread_cond_signal(&req.cv);
        _ = c.pthread_mutex_unlock(&req.mu);

        // Save prefix snapshot AFTER waking the client thread with token 0 so TTFT stays <50 ms!
        if (should_save_prefix) {
            const lhc = self.eng.lastCapturedMtpHcRow(save_last_chunk_rows);
            self.prefix_cache.saveFromSlot(self.eng, slot_id, prompt, save_next_tok, lhc) catch {};
            self.prefix_entries_gauge.store(@intCast(self.prefix_cache.count()), .release);
        }

        if (done_reason != .none) {
            self.finishActiveRequest(req, done_reason, false);
        } else {
            active.append(self.allocator, req) catch {
                self.finishActiveRequest(req, .err, false);
            };
        }
    }

    fn finishActiveRequest(self: *Server, req: *RequestState, reason: FinishReason, try_save_cache: bool) void {
        if (try_save_cache and self.cfg.prefix_cache_entries > 0 and req.all_toks.items.len >= 32 and self.eng.mtp == null) {
            // Note: `slot.seq_len` is `all_toks.len - 1` because `cur_tok` was generated but not yet fed forward.
            const slot_len = self.eng.scheduler.slots[req.slot_id].seq_len;
            if (slot_len >= 32 and slot_len <= req.all_toks.items.len) {
                self.prefix_cache.saveFromSlot(
                    self.eng,
                    req.slot_id,
                    req.all_toks.items[0..slot_len],
                    req.cur_tok,
                    null,
                ) catch {};
                self.prefix_entries_gauge.store(@intCast(self.prefix_cache.count()), .release);
            }
        }
        self.eng.resetSlot(req.slot_id);
        _ = c.pthread_mutex_lock(&req.mu);
        req.finish_reason = reason;
        _ = c.pthread_mutex_unlock(&req.mu);
        req.releaseSide(true);
    }

    /// Run HTTP/1.1 + SSE server loop on `cfg.host:cfg.port` (blocks until SIGINT/shutdown).
    pub fn serve(self: *Server) !void {
        const listen_fd = c.socket(c.AF.INET, c.SOCK.STREAM, 0);
        if (listen_fd < 0) return error.SocketCreateFailed;
        defer _ = c.close(listen_fd);

        var one: c_int = 1;
        _ = c.setsockopt(listen_fd, c.SOL.SOCKET, c.SO.REUSEADDR, &one, @sizeOf(c_int));

        const ip_be = try parseIpv4(self.cfg.host);
        var addr = c.sockaddr.in{
            .port = std.mem.nativeToBig(u16, self.cfg.port),
            .addr = ip_be,
        };
        if (c.bind(listen_fd, @ptrCast(&addr), @sizeOf(c.sockaddr.in)) < 0) {
            return error.SocketBindFailed;
        }
        if (c.listen(listen_fd, 128) < 0) {
            return error.SocketListenFailed;
        }

        const engine_thread = try std.Thread.spawn(.{}, engineLoop, .{self});
        defer {
            self.stopping.store(true, .release);
            _ = c.pthread_mutex_lock(&self.mu);
            _ = c.pthread_cond_broadcast(&self.cv);
            _ = c.pthread_mutex_unlock(&self.mu);
            engine_thread.join();
        }

        log_print("qwen4max OpenAI server listening on http://{s}:{d}\n", .{ self.cfg.host, self.cfg.port });
        log_print("  Model: {s} | KV: {s} | Spec: {s} | MaxBatch: {d} | PrefixCache: {d} entries\n", .{
            self.cfg.model_name,
            @tagName(self.eng.cfg.kv_mode),
            @tagName(self.cfg.spec_mode),
            self.cfg.max_batch,
            self.cfg.prefix_cache_entries,
        });
        log_print("  Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions\n", .{});

        while (!self.stopping.load(.acquire)) {
            const client_fd = c.accept(listen_fd, null, null);
            if (client_fd < 0) continue;

            // Prevent SIGPIPE on client disconnect + disable Nagle for ultra-low SSE latency
            var yes: c_int = 1;
            _ = c.setsockopt(client_fd, c.SOL.SOCKET, c.SO.NOSIGPIPE, &yes, @sizeOf(c_int));
            _ = c.setsockopt(client_fd, c.IPPROTO.TCP, c.TCP.NODELAY, &yes, @sizeOf(c_int));

            const t = std.Thread.spawn(.{}, handleClientThread, .{ self, client_fd }) catch {
                _ = c.close(client_fd);
                continue;
            };
            t.detach();
        }
    }

    fn handleClientThread(self: *Server, fd: c.fd_t) void {
        defer _ = c.close(fd);
        self.handleHttpConnection(fd) catch |err| {
            log_print("[serve] connection error: {}\n", .{err});
        };
    }

    fn handleHttpConnection(self: *Server, fd: c.fd_t) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();

        var raw: std.ArrayList(u8) = .empty;
        var tmp: [8192]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = c.recv(fd, &tmp, tmp.len, 0);
            if (n <= 0) return;
            try raw.appendSlice(alloc, tmp[0..@intCast(n)]);
            if (raw.items.len > 16 * 1024 * 1024) {
                try sendJsonError(fd, alloc, 413, "request body too large");
                return;
            }
            if (header_end == null) {
                if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(raw.items[0..pos]);
                }
            }
            if (header_end) |he| {
                if (raw.items.len >= he + content_len) break;
            }
        }

        const he = header_end orelse return;
        const head = raw.items[0 .. he - 4];
        const body = raw.items[he .. he + content_len];

        // Parse request line: `METHOD PATH HTTP/1.x`
        const first_line_end = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
        const req_line = head[0..first_line_end];
        var parts = std.mem.splitScalar(u8, req_line, ' ');
        const method = parts.next() orelse return;
        const full_path = parts.next() orelse return;
        const path = if (std.mem.indexOfScalar(u8, full_path, '?')) |q| full_path[0..q] else full_path;

        if (std.mem.eql(u8, method, "OPTIONS")) {
            const resp =
                "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            _ = sendAll(fd, resp);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            var out: std.ArrayList(u8) = .empty;
            try out.appendSlice(alloc, "{\"status\":\"ok\",\"model\":");
            try appendJsonString(alloc, &out, self.cfg.model_name);
            var buf: [256]u8 = undefined;
            const tail = try std.fmt.bufPrint(&buf, ",\"kv_mode\":\"{s}\",\"spec_mode\":\"{s}\",\"active_slots\":{d},\"max_slots\":{d},\"prefix_cache_entries\":{d}}}", .{
                @tagName(self.eng.cfg.kv_mode),
                @tagName(self.cfg.spec_mode),
                self.active_slots_gauge.load(.acquire),
                self.cfg.max_batch,
                self.prefix_entries_gauge.load(.acquire),
            });
            try out.appendSlice(alloc, tail);
            try sendJsonResponse(fd, alloc, 200, "OK", out.items);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            var out: std.ArrayList(u8) = .empty;
            try out.appendSlice(alloc, "{\"object\":\"list\",\"data\":[{\"id\":");
            try appendJsonString(alloc, &out, self.cfg.model_name);
            var buf: [128]u8 = undefined;
            const tail = try std.fmt.bufPrint(&buf, ",\"object\":\"model\",\"created\":{d},\"owned_by\":\"qwen4max\"}}]}}", .{unixSeconds()});
            try out.appendSlice(alloc, tail);
            try sendJsonResponse(fd, alloc, 200, "OK", out.items);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and
            (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/v1/completions")))
        {
            const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
            try self.handleGenerationRequest(fd, alloc, body, is_chat);
            return;
        }

        try sendJsonError(fd, alloc, 404, "not found");
    }

    fn handleGenerationRequest(self: *Server, fd: c.fd_t, alloc: std.mem.Allocator, body: []const u8, is_chat: bool) !void {
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch {
            try sendJsonError(fd, alloc, 400, "invalid JSON request body");
            return;
        };
        defer parsed.deinit();

        if (parsed.value != .object) {
            try sendJsonError(fd, alloc, 400, "JSON root must be an object");
            return;
        }
        const obj = parsed.value.object;

        const model_req = if (obj.get("model")) |mv| (if (mv == .string) mv.string else self.cfg.model_name) else self.cfg.model_name;
        const stream = if (obj.get("stream")) |sv| (if (sv == .bool) sv.bool else false) else false;
        var include_usage = false;
        if (obj.get("stream_options")) |so| {
            if (so == .object) {
                if (so.object.get("include_usage")) |iu| {
                    if (iu == .bool) include_usage = iu.bool;
                }
            }
        }

        var max_tokens: u32 = 512;
        if (obj.get("max_completion_tokens") orelse obj.get("max_tokens")) |mt| {
            if (mt == .integer and mt.integer > 0) max_tokens = @intCast(@min(mt.integer, 65536));
        }

        var params = sampler_mod.SamplingParams{};
        if (obj.get("temperature")) |tv| params.temperature = jsonAsFloat(tv, 0.0);
        if (obj.get("top_p")) |pv| params.top_p = jsonAsFloat(pv, 1.0);
        if (obj.get("top_k")) |kv| {
            if (kv == .integer and kv.integer > 0) params.top_k = @intCast(kv.integer);
        }
        if (obj.get("repetition_penalty")) |rv| params.repetition_penalty = jsonAsFloat(rv, 1.0);
        if (obj.get("seed")) |sv| {
            if (sv == .integer and sv.integer > 0) params.seed = @intCast(sv.integer);
        }

        // Reasoning effort (`reasoning_effort` or `chat_template_kwargs.enable_thinking`)
        var effort: tokenizer.ReasoningEffort = .off;
        if (obj.get("reasoning_effort")) |ev| {
            if (ev == .string) effort = tokenizer.ReasoningEffort.fromString(ev.string) orelse .off;
        } else if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) {
                if (ctk.object.get("enable_thinking")) |et| {
                    if (et == .bool and et.bool) effort = .high;
                }
            }
        }

        // Encode prompt tokens (chat messages or raw completion prompt)
        const prompt_ids: []u32 = if (is_chat) blk: {
            const mv = obj.get("messages") orelse {
                try sendJsonError(fd, alloc, 400, "missing 'messages' array");
                return;
            };
            if (mv != .array or mv.array.items.len == 0) {
                try sendJsonError(fd, alloc, 400, "'messages' must be a non-empty array");
                return;
            }
            var msgs: std.ArrayList(tokenizer.ChatMessage) = .empty;
            for (mv.array.items) |item| {
                if (item != .object) continue;
                const role = if (item.object.get("role")) |r| (if (r == .string) r.string else "user") else "user";
                const content_txt = try extractMessageContent(alloc, item.object.get("content"));
                const rc: ?[]const u8 = if (item.object.get("reasoning_content")) |rcv| (if (rcv == .string) rcv.string else null) else null;
                try msgs.append(alloc, .{
                    .role = role,
                    .content = content_txt,
                    .reasoning_content = rc,
                });
            }
            break :blk try self.tok.encodeChat(self.allocator, msgs.items, effort, true);
        } else blk: {
            const pv = obj.get("prompt") orelse {
                try sendJsonError(fd, alloc, 400, "missing 'prompt' field");
                return;
            };
            const pstr: []const u8 = switch (pv) {
                .string => |s| s,
                .array => |arr| if (arr.items.len > 0 and arr.items[0] == .string) arr.items[0].string else "",
                else => "",
            };
            break :blk try self.tok.encode(self.allocator, pstr, true);
        };

        // Heap-allocate dual-owned `RequestState` on `self.allocator`
        const req = try self.allocator.create(RequestState);
        req.* = .{
            .allocator = self.allocator,
            .id = self.allocReqId(),
            .is_chat = is_chat,
            .stream = stream,
            .include_usage = include_usage,
            .model_name = try self.allocator.dupe(u8, model_req),
            .prompt_ids = prompt_ids,
            .max_tokens = max_tokens,
            .effort = effort,
            .params = params,
        };

        // Optional stop sequences
        if (obj.get("stop")) |sv| {
            switch (sv) {
                .string => |s| {
                    if (s.len > 0) {
                        req.stop_seqs[0] = try self.allocator.dupe(u8, s);
                        req.num_stops = 1;
                    }
                },
                .array => |arr| {
                    for (arr.items) |item| {
                        if (req.num_stops >= 4) break;
                        if (item == .string and item.string.len > 0) {
                            req.stop_seqs[req.num_stops] = try self.allocator.dupe(u8, item.string);
                            req.num_stops += 1;
                        }
                    }
                },
                else => {},
            }
        }

        // Always detach client side on exit (engine frees `req` once both sides are done!)
        defer req.releaseSide(false);

        try self.enqueueRequest(req);

        const created = unixSeconds();
        var id_buf: [64]u8 = undefined;
        const req_id_str = try std.fmt.bufPrint(&id_buf, "{s}-{d}", .{ if (is_chat) "chatcmpl" else "cmpl", req.id });

        var splitter = StreamSplitter.init(effort, is_chat);
        var read_idx: usize = 0;

        if (stream) {
            const sse_hdr =
                "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/event-stream; charset=utf-8\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Connection: close\r\n\r\n";
            if (!sendAll(fd, sse_hdr)) return;

            var sent_role = false;
            var stop_hit = false;
            var content_tail: std.ArrayList(u8) = .empty;
            var chunk_buf: std.ArrayList(u8) = .empty;

            while (true) {
                var batch_toks: [16]u32 = undefined;
                var n_batch: usize = 0;
                var done = false;
                var fin_reason: FinishReason = .none;
                var p_toks: u32 = 0;
                var c_toks: u32 = 0;
                var cached_t: u32 = 0;

                _ = c.pthread_mutex_lock(&req.mu);
                while (read_idx == req.out_tokens.items.len and !req.engine_done) {
                    _ = c.pthread_cond_wait(&req.cv, &req.mu);
                }
                while (read_idx < req.out_tokens.items.len and n_batch < batch_toks.len) {
                    batch_toks[n_batch] = req.out_tokens.items[read_idx];
                    read_idx += 1;
                    n_batch += 1;
                }
                done = req.engine_done and (read_idx == req.out_tokens.items.len);
                fin_reason = req.finish_reason;
                p_toks = req.prompt_tokens;
                c_toks = @intCast(req.out_tokens.items.len);
                cached_t = req.cached_tokens;
                _ = c.pthread_mutex_unlock(&req.mu);

                for (batch_toks[0..n_batch]) |tid| {
                    if (splitter.pushToken(self.tok, tid)) |em| {
                        var txt = em.slice();
                        if (em.kind == .content and req.num_stops > 0) {
                            try content_tail.appendSlice(alloc, txt);
                            if (findStopMatch(content_tail.items, req.stop_seqs[0..req.num_stops])) |stop_pos| {
                                const already = content_tail.items.len - txt.len;
                                txt = if (stop_pos > already) txt[0 .. stop_pos - already] else "";
                                stop_hit = true;
                            }
                        }
                        if (txt.len > 0) {
                            chunk_buf.clearRetainingCapacity();
                            try formatSseDelta(alloc, &chunk_buf, is_chat, req_id_str, created, req.model_name, !sent_role, em.kind, txt);
                            sent_role = true;
                            if (!sendAll(fd, chunk_buf.items)) return;
                        }
                        if (stop_hit) break;
                    }
                }
                if (stop_hit) {
                    fin_reason = .stop;
                    break;
                }
                if (done) break;
            }

            if (splitter.flushPending()) |em| {
                chunk_buf.clearRetainingCapacity();
                try formatSseDelta(alloc, &chunk_buf, is_chat, req_id_str, created, req.model_name, !sent_role, em.kind, em.slice());
                sent_role = true;
                _ = sendAll(fd, chunk_buf.items);
            }

            // Final finish_reason chunk + optional usage + `[DONE]`
            _ = c.pthread_mutex_lock(&req.mu);
            const fin = if (stop_hit) FinishReason.stop else req.finish_reason;
            const p_toks = req.prompt_tokens;
            const c_toks: u32 = @intCast(req.out_tokens.items.len);
            const cached_t = req.cached_tokens;
            _ = c.pthread_mutex_unlock(&req.mu);

            chunk_buf.clearRetainingCapacity();
            try formatSseFinal(alloc, &chunk_buf, is_chat, req_id_str, created, req.model_name, fin, include_usage, p_toks, c_toks, cached_t);
            _ = sendAll(fd, chunk_buf.items);
            _ = sendAll(fd, "data: [DONE]\n\n");
        } else {
            // Non-streaming: wait for full completion
            _ = c.pthread_mutex_lock(&req.mu);
            while (!req.engine_done) {
                _ = c.pthread_cond_wait(&req.cv, &req.mu);
            }
            const err_msg = req.err_msg;
            const fin = req.finish_reason;
            const p_toks = req.prompt_tokens;
            const c_toks: u32 = @intCast(req.out_tokens.items.len);
            const cached_t = req.cached_tokens;
            const ttft_ms = req.ttft_ms;
            const dec_ms = req.decode_gpu_ms;
            const toks_copy = try alloc.dupe(u32, req.out_tokens.items);
            _ = c.pthread_mutex_unlock(&req.mu);

            if (err_msg) |em| {
                try sendJsonError(fd, alloc, 400, em);
                return;
            }

            var reasoning_out: std.ArrayList(u8) = .empty;
            var content_out: std.ArrayList(u8) = .empty;
            var eff_fin = fin;
            for (toks_copy) |tid| {
                if (splitter.pushToken(self.tok, tid)) |em| {
                    if (em.kind == .reasoning) {
                        try reasoning_out.appendSlice(alloc, em.slice());
                    } else {
                        try content_out.appendSlice(alloc, em.slice());
                        if (req.num_stops > 0) {
                            if (findStopMatch(content_out.items, req.stop_seqs[0..req.num_stops])) |sp| {
                                content_out.shrinkRetainingCapacity(sp);
                                eff_fin = .stop;
                                break;
                            }
                        }
                    }
                }
            }
            if (splitter.flushPending()) |em| {
                if (em.kind == .reasoning) {
                    try reasoning_out.appendSlice(alloc, em.slice());
                } else {
                    try content_out.appendSlice(alloc, em.slice());
                }
            }

            var out: std.ArrayList(u8) = .empty;
            if (is_chat) {
                try out.appendSlice(alloc, "{\"id\":");
                try appendJsonString(alloc, &out, req_id_str);
                var b0: [128]u8 = undefined;
                try out.appendSlice(alloc, try std.fmt.bufPrint(&b0, ",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}));
                try appendJsonString(alloc, &out, req.model_name);
                try out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
                try appendJsonString(alloc, &out, content_out.items);
                if (reasoning_out.items.len > 0) {
                    try out.appendSlice(alloc, ",\"reasoning_content\":");
                    try appendJsonString(alloc, &out, reasoning_out.items);
                }
                var b1: [384]u8 = undefined;
                const dec_tps = if (c_toks > 1 and dec_ms > 0.001) @as(f64, @floatFromInt(c_toks - 1)) / (dec_ms / 1000.0) else 0.0;
                try out.appendSlice(alloc, try std.fmt.bufPrint(&b1, "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_s\":{d:.1}}}}}", .{
                    eff_fin.asStr(), p_toks, c_toks, p_toks + c_toks, cached_t, ttft_ms, dec_ms, dec_tps,
                }));
            } else {
                try out.appendSlice(alloc, "{\"id\":");
                try appendJsonString(alloc, &out, req_id_str);
                var b0: [128]u8 = undefined;
                try out.appendSlice(alloc, try std.fmt.bufPrint(&b0, ",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}));
                try appendJsonString(alloc, &out, req.model_name);
                try out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"text\":");
                try appendJsonString(alloc, &out, content_out.items);
                var b1: [384]u8 = undefined;
                const dec_tps = if (c_toks > 1 and dec_ms > 0.001) @as(f64, @floatFromInt(c_toks - 1)) / (dec_ms / 1000.0) else 0.0;
                try out.appendSlice(alloc, try std.fmt.bufPrint(&b1, ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}},\"timings\":{{\"ttft_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_s\":{d:.1}}}}}", .{
                    eff_fin.asStr(), p_toks, c_toks, p_toks + c_toks, cached_t, ttft_ms, dec_ms, dec_tps,
                }));
            }
            try sendJsonResponse(fd, alloc, 200, "OK", out.items);
        }
    }
};

fn formatSseDelta(
    alloc: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: []const u8,
    created: i64,
    model_name: []const u8,
    include_role: bool,
    kind: DeltaKind,
    text: []const u8,
) !void {
    try out.appendSlice(alloc, "data: {\"id\":");
    try appendJsonString(alloc, out, req_id);
    var b0: [128]u8 = undefined;
    const obj_name = if (is_chat) "chat.completion.chunk" else "text_completion";
    try out.appendSlice(alloc, try std.fmt.bufPrint(&b0, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_name, created }));
    try appendJsonString(alloc, out, model_name);
    if (is_chat) {
        try out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (include_role) try out.appendSlice(alloc, "\"role\":\"assistant\",");
        try out.appendSlice(alloc, if (kind == .reasoning) "\"reasoning_content\":" else "\"content\":");
        try appendJsonString(alloc, out, text);
        try out.appendSlice(alloc, "},\"finish_reason\":null}]}\n\n");
    } else {
        try out.appendSlice(alloc, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonString(alloc, out, text);
        try out.appendSlice(alloc, ",\"finish_reason\":null}]}\n\n");
    }
}

fn formatSseFinal(
    alloc: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: []const u8,
    created: i64,
    model_name: []const u8,
    fin: FinishReason,
    include_usage: bool,
    p_toks: u32,
    c_toks: u32,
    cached_t: u32,
) !void {
    try out.appendSlice(alloc, "data: {\"id\":");
    try appendJsonString(alloc, out, req_id);
    var b0: [128]u8 = undefined;
    const obj_name = if (is_chat) "chat.completion.chunk" else "text_completion";
    try out.appendSlice(alloc, try std.fmt.bufPrint(&b0, ",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_name, created }));
    try appendJsonString(alloc, out, model_name);
    var b1: [256]u8 = undefined;
    if (is_chat) {
        try out.appendSlice(alloc, try std.fmt.bufPrint(&b1, ",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]", .{fin.asStr()}));
    } else {
        try out.appendSlice(alloc, try std.fmt.bufPrint(&b1, ",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]", .{fin.asStr()}));
    }
    if (include_usage) {
        var b2: [192]u8 = undefined;
        try out.appendSlice(alloc, try std.fmt.bufPrint(&b2, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}", .{
            p_toks, c_toks, p_toks + c_toks, cached_t,
        }));
    }
    try out.appendSlice(alloc, "}\n\n");
}

fn findStopMatch(haystack: []const u8, stops: []const ?[]u8) ?usize {
    var best: ?usize = null;
    for (stops) |ms| {
        const s = ms orelse continue;
        if (std.mem.indexOf(u8, haystack, s)) |pos| {
            if (best == null or pos < best.?) best = pos;
        }
    }
    return best;
}

fn extractMessageContent(alloc: std.mem.Allocator, val: ?std.json.Value) ![]const u8 {
    const v = val orelse return "";
    return switch (v) {
        .string => |s| s,
        .array => |arr| blk: {
            var out: std.ArrayList(u8) = .empty;
            for (arr.items) |part| {
                if (part == .object) {
                    if (part.object.get("text")) |tv| {
                        if (tv == .string) try out.appendSlice(alloc, tv.string);
                    }
                }
            }
            break :blk out.items;
        },
        else => "",
    };
}

fn jsonAsFloat(v: std.json.Value, default_val: f32) f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default_val,
    };
}

fn parseContentLength(headers: []const u8) usize {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next(); // request line
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn parseIpv4(host: []const u8) !u32 {
    if (std.mem.eql(u8, host, "localhost")) return std.mem.nativeToBig(u32, 0x7F000001);
    var octets: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, host, '.');
    for (0..4) |i| {
        const seg = it.next() orelse return error.InvalidHostIp;
        octets[i] = std.fmt.parseInt(u8, seg, 10) catch return error.InvalidHostIp;
    }
    if (it.next() != null) return error.InvalidHostIp;
    const host_u32: u32 = (@as(u32, octets[0]) << 24) | (@as(u32, octets[1]) << 16) | (@as(u32, octets[2]) << 8) | octets[3];
    return std.mem.nativeToBig(u32, host_u32);
}

fn sendAll(fd: c.fd_t, data: []const u8) bool {
    var sent: usize = 0;
    while (sent < data.len) {
        const n = c.send(fd, data.ptr + sent, data.len - sent, 0);
        if (n <= 0) return false;
        sent += @intCast(n);
    }
    return true;
}

fn sendJsonResponse(fd: c.fd_t, alloc: std.mem.Allocator, status: u16, reason: []const u8, json_body: []const u8) !void {
    var hdr: [512]u8 = undefined;
    const h = try std.fmt.bufPrint(
        &hdr,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, reason, json_body.len },
    );
    _ = alloc;
    if (!sendAll(fd, h)) return;
    _ = sendAll(fd, json_body);
}

fn sendJsonError(fd: c.fd_t, alloc: std.mem.Allocator, status: u16, msg: []const u8) !void {
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(alloc, "{\"error\":{\"message\":");
    try appendJsonString(alloc, &body, msg);
    try body.appendSlice(alloc, ",\"type\":\"invalid_request_error\"}}");
    const reason = switch (status) {
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        else => "Error",
    };
    try sendJsonResponse(fd, alloc, status, reason, body.items);
}

test "StreamSplitter UTF-8 buffering and JSON escaping" {
    const allocator = std.testing.allocator;
    // Complete prefix helper handles split 4-byte emoji (🚀 = F0 9F 9A 80)
    const emoji = "hi\xF0\x9F\x9A\x80";
    try std.testing.expectEqual(@as(usize, 2), utf8CompletePrefixLen(emoji[0..4]));
    try std.testing.expectEqual(@as(usize, 2), utf8CompletePrefixLen(emoji[0..5]));
    try std.testing.expectEqual(@as(usize, 6), utf8CompletePrefixLen(emoji));

    // JSON escaping
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try appendJsonString(allocator, &out, "a\"b\\c\nd\te");
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\\nd\\te\"", out.items);

    // Content-Length header parser (case-insensitive)
    try std.testing.expectEqual(@as(usize, 42), parseContentLength("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\ncontent-length: 42"));

    // IPv4 parsing
    try std.testing.expectEqual(std.mem.nativeToBig(u32, 0x7F000001), try parseIpv4("127.0.0.1"));
    try std.testing.expectEqual(std.mem.nativeToBig(u32, 0x00000000), try parseIpv4("0.0.0.0"));
}
