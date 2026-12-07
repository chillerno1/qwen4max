const std = @import("std");

/// Exact architecture constants for Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`).
pub const Arch = struct {
    pub const hidden_size: usize = 2048;
    pub const num_layers: usize = 40;
    pub const full_attention_interval: usize = 4;
    pub const num_gdn_layers: usize = 30;
    pub const num_qsa_layers: usize = 10;

    pub const vocab_size: usize = 248_320;
    pub const bos_token_id: u32 = 248_044;
    pub const eos_token_id: u32 = 248_044;
    pub const max_position_embeddings: usize = 1_048_576;

    // 4-stream GatedResidual Hyper-Connections (`hc_count=4, hc_lowrank=256`).
    pub const hc_count: usize = 4;
    pub const hc_lowrank: usize = 256;
    pub const hc_dim: usize = hc_count * hidden_size; // 8192

    // Gated DeltaNet (30 linear_attention layers).
    pub const gdn_num_k_heads: usize = 16;
    pub const gdn_num_v_heads: usize = 32;
    pub const gdn_k_head_dim: usize = 128;
    pub const gdn_v_head_dim: usize = 128;
    pub const gdn_key_dim: usize = gdn_num_k_heads * gdn_k_head_dim; // 2048
    pub const gdn_value_dim: usize = gdn_num_v_heads * gdn_v_head_dim; // 4096
    pub const gdn_conv_dim: usize = gdn_key_dim * 2 + gdn_value_dim; // 8192
    pub const gdn_conv_kernel: usize = 4;
    pub const gdn_conv_state_len: usize = gdn_conv_kernel - 1; // 3

    // Qwen Sparse Attention (10 full_attention layers: 3, 7, 11, ..., 39).
    pub const qsa_num_heads: usize = 16;
    pub const qsa_num_kv_heads: usize = 2;
    pub const qsa_head_dim: usize = 256;
    pub const qsa_q_dim: usize = qsa_num_heads * qsa_head_dim; // 4096 (q_proj emits 8192 = Q + sigmoid gate)
    pub const qsa_kv_dim: usize = qsa_num_kv_heads * qsa_head_dim; // 512
    pub const qsa_partial_rotary_factor: f32 = 0.25;
    pub const qsa_rotary_dim: usize = 64; // 256 * 0.25
    pub const rope_theta: f32 = 10_000_000.0;

    // QSA Indexer (`4:1` key block compression, 2,048-token active budget).
    pub const indexer_n_heads: usize = 4;
    pub const indexer_kv_heads: usize = 1;
    pub const indexer_head_dim: usize = 128;
    pub const indexer_proj_out: usize = (indexer_n_heads + indexer_kv_heads) * indexer_head_dim; // 640
    pub const indexer_compress_ratio: usize = 4;
    pub const indexer_budget: usize = 2048;
    pub const indexer_block_topk: usize = indexer_budget / indexer_compress_ratio; // 512

    // Mixture-of-Experts (`256` routed experts, `top-8` + `1` shared expert).
    pub const num_experts: usize = 256;
    pub const top_k: usize = 8;
    pub const moe_intermediate_size: usize = 512;
    pub const shared_expert_intermediate_size: usize = 512;
    pub const moe_gate_up_out: usize = 2 * moe_intermediate_size; // 1024

    // Per-Layer Embedding (PLE / Engram) at 1-indexed layer 2 (= 0-indexed layer 1).
    pub const ple_layer_idx: usize = 1;
    pub const ple_embed_dim: usize = 2048;
    pub const ple_ngram_size: usize = 3;
    pub const ple_heads_per_ngram: usize = 8;
    pub const ple_num_heads: usize = (ple_ngram_size - 1) * ple_heads_per_ngram; // 16
    pub const ple_head_dim: usize = ple_embed_dim / ple_num_heads; // 128
    pub const ple_vocab_base: u64 = 10_000_000;
    pub const ple_num_shards: usize = 128;
    pub const ple_conv_kernel: usize = 4;
    pub const ple_conv_dilation: usize = ple_ngram_size; // 3
    pub const ple_conv_state_len: usize = (ple_conv_kernel - 1) * ple_conv_dilation; // 9
    pub const ple_hash_seed: u64 = 1234;

    pub const rms_norm_eps: f32 = 1e-6;

    // Built-in MTP (1 full-attention QSA + MoE layer).
    pub const mtp_num_layers: usize = 1;

    // External DFlash2 block-diffusion drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
    pub const dflash2_num_layers: usize = 5;
    pub const dflash2_hidden_size: usize = 2048;
    pub const dflash2_intermediate_size: usize = 6144;
    pub const dflash2_num_heads: usize = 16;
    pub const dflash2_num_kv_heads: usize = 2;
    pub const dflash2_head_dim: usize = 128;
    pub const dflash2_sliding_window: usize = 2048;
    pub const dflash2_block_size: usize = 8;
    pub const dflash2_mask_token_id: u32 = 248_077;
    pub const dflash2_conv_kernel: usize = 2;
    pub const dflash2_conv_group_size: usize = 16;
    pub const dflash2_selector_rank: usize = 256;
    pub const dflash2_selector_top_k: usize = 16;
    pub const dflash2_target_layers = [5]usize{ 19, 23, 27, 31, 35 };

    pub fn isQsaLayer(layer_idx: usize) bool {
        return ((layer_idx + 1) % full_attention_interval) == 0;
    }

    pub fn hasPle(layer_idx: usize) bool {
        return layer_idx == ple_layer_idx;
    }

    pub const LayerKind = enum(u8) {
        gdn = 0,
        qsa = 1,
    };

    pub const LayerDesc = struct {
        layer_idx: u8,
        kind: LayerKind,
        gdn_idx: u8, // 0..29 if gdn, 0xFF otherwise
        qsa_idx: u8, // 0..9 if qsa, 0xFF otherwise
        has_ple: bool,
    };

    pub fn buildSchedule() [num_layers]LayerDesc {
        var sched: [num_layers]LayerDesc = undefined;
        var gdn_i: u8 = 0;
        var qsa_i: u8 = 0;
        for (0..num_layers) |l| {
            const qsa = isQsaLayer(l);
            sched[l] = .{
                .layer_idx = @intCast(l),
                .kind = if (qsa) .qsa else .gdn,
                .gdn_idx = if (qsa) 0xFF else blk: {
                    const id = gdn_i;
                    gdn_i += 1;
                    break :blk id;
                },
                .qsa_idx = if (qsa) blk: {
                    const id = qsa_i;
                    qsa_i += 1;
                    break :blk id;
                } else 0xFF,
                .has_ple = hasPle(l),
            };
        }
        return sched;
    }

    /// Per-sequence GDN FP32 recurrent state bytes across all 30 linear layers (`60 MiB`).
    pub fn gdnStateBytesPerSeq(fp32_state: bool) usize {
        const elem_bytes: usize = if (fp32_state) 4 else 2;
        return num_gdn_layers * gdn_num_v_heads * gdn_k_head_dim * gdn_v_head_dim * elem_bytes;
    }
};

pub const CheckpointFormat = enum(u8) {
    oq4e = 0,
    fitq = 1,
    bf16 = 2,
};

pub const QuantMode = enum(u8) {
    bf16 = 0,
    f32 = 1,
    affine_q8_gs64 = 2,
    affine_q8_gs128 = 3,
    affine_q6_gs64 = 4,
    affine_q4_gs64 = 5,
    affine_q4_gs32 = 6,
    fitq_t2 = 10,
    fitq_t2p5 = 11,
    fitq_t3 = 12,
    fitq_t3p5 = 13,
    fitq_t4 = 14,
    fitq_t5 = 15,
    fitq_t6 = 16,
    fitq_plain8 = 17,
};

pub const KvCacheMode = enum(u8) {
    bf16 = 0,
    q8 = 1,
    q4 = 2,

    pub fn fromString(s: []const u8) ?KvCacheMode {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "q8")) return .q8;
        if (std.mem.eql(u8, s, "q4")) return .q4;
        return null;
    }

    /// Bytes per single `(token, kv_head)` slot (`D = 256` dims) in `k_pool` or `v_pool`.
    /// - `bf16`: `256 * 2 = 512 B`
    /// - `q8`:   `256` int8 + `8` half scales (`gs=32`) = `272 B` (16B aligned)
    /// - `q4`:   `128` packed u4 + `8` half2 `(scale, bias)` (`gs=32`) = `160 B` (32B aligned)
    pub fn slotHeadBytes(self: KvCacheMode) usize {
        return switch (self) {
            .bf16 => Arch.qsa_head_dim * 2, // 512 B
            .q8 => Arch.qsa_head_dim + (Arch.qsa_head_dim / 32) * 2, // 272 B
            .q4 => (Arch.qsa_head_dim / 2) + (Arch.qsa_head_dim / 32) * 4, // 160 B
        };
    }

    /// QSA KV bytes per token across all 10 QSA layers (K + V, `2` KV heads × `256` dim).
    pub fn bytesPerTokenAllLayers(self: KvCacheMode) usize {
        return Arch.num_qsa_layers * 2 * Arch.qsa_num_kv_heads * self.slotHeadBytes();
    }
};

pub const ExecutionMode = enum(u8) {
    /// Fast Metal 4.0 NAX execution path.
    flash = 0,
    /// Deterministic reduction order matching CPU FP32 oracle with 0 bit diffs.
    bit_locked = 1,
};

pub const BufRef = struct {
    offset: usize = 0,
    len: usize = 0,
};

test "Qwen4-35B-A3B layer schedule has 30 GDN + 10 QSA and PLE on layer 1" {
    const sched = Arch.buildSchedule();
    var gdn_count: usize = 0;
    var qsa_count: usize = 0;
    var ple_count: usize = 0;
    for (sched) |d| {
        if (d.kind == .gdn) {
            try std.testing.expectEqual(@as(u8, @intCast(gdn_count)), d.gdn_idx);
            try std.testing.expectEqual(@as(u8, 0xFF), d.qsa_idx);
            gdn_count += 1;
        } else {
            try std.testing.expectEqual(@as(u8, @intCast(qsa_count)), d.qsa_idx);
            try std.testing.expectEqual(@as(u8, 0xFF), d.gdn_idx);
            qsa_count += 1;
        }
        if (d.has_ple) {
            try std.testing.expectEqual(@as(u8, 1), d.layer_idx);
            ple_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 30), gdn_count);
    try std.testing.expectEqual(@as(usize, 10), qsa_count);
    try std.testing.expectEqual(@as(usize, 1), ple_count);
    try std.testing.expectEqual(@as(usize, 60 * 1024 * 1024), Arch.gdnStateBytesPerSeq(true));
    try std.testing.expectEqual(@as(usize, 20 * 1024), KvCacheMode.bf16.bytesPerTokenAllLayers());
}
