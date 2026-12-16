//! Models: Mistral
//!
//! Mistral 7B (Mistral AI, 2023) keeps the LLaMA recipe (RMSNorm, SwiGLU, RoPE,
//! no bias terms) and adds two attention changes:
//! - **Grouped-query attention (GQA)**: 32 query heads share 8 key/value heads,
//!   cutting the KV cache to a quarter of its multi-head size
//! - **Sliding-window attention**: each position attends to at most the last
//!   4096 positions, so attention cost stays linear in sequence length while
//!   information still flows further through stacked layers
//!
//! Mixtral 8x7B replaces each MLP with a mixture of 8 experts (2 active per
//! token). Its configuration and parameter count are described here; the
//! routed MLP itself is implemented in `mixture_of_experts.zig`, so
//! `MistralModel` only instantiates the dense variant.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

/// Mistral model variants
pub const MistralVariant = enum {
    Mistral_7B, // 7.3B parameters
    Mixtral_8x7B, // 46.7B parameters (Mixture of Experts)
};

/// Mistral-specific configuration
pub const MistralConfig = struct {
    d_model: usize, // Model dimension (hidden size)
    n_heads: usize, // Number of attention heads
    n_kv_heads: usize, // Number of key-value heads (for GQA)
    n_layers: usize, // Number of transformer layers
    vocab_size: usize, // Vocabulary size
    max_seq_len: usize, // Maximum sequence length
    intermediate_size: usize, // MLP intermediate size
    rope_theta: f32 = 10000.0, // RoPE frequency base
    sliding_window: ?usize = null, // Sliding window attention size (null = full attention)
    num_experts: ?usize = null, // Number of experts (for MoE)
    num_experts_per_tok: ?usize = null, // Active experts per token

    pub const MISTRAL_7B_V0_1 = fromVariant(.Mistral_7B);
    pub const MIXTRAL_8X7B = fromVariant(.Mixtral_8x7B);

    /// Create configuration for specific Mistral variant
    pub fn fromVariant(variant: MistralVariant) MistralConfig {
        return switch (variant) {
            .Mistral_7B => .{
                .d_model = 4096,
                .n_heads = 32,
                .n_kv_heads = 8, // Grouped Query Attention
                .n_layers = 32,
                .vocab_size = 32000,
                .max_seq_len = 32768, // Extended context length
                .intermediate_size = 14336, // SwiGLU intermediate size
                .rope_theta = 10000.0,
                .sliding_window = 4096, // Sliding window attention
            },
            .Mixtral_8x7B => .{
                .d_model = 4096,
                .n_heads = 32,
                .n_kv_heads = 8,
                .n_layers = 32,
                .vocab_size = 32000,
                .max_seq_len = 32768,
                .intermediate_size = 14336,
                .rope_theta = 1000000.0, // Higher frequency base for MoE
                .sliding_window = null, // Full attention for MoE
                .num_experts = 8, // 8 experts
                .num_experts_per_tok = 2, // 2 active experts per token
            },
        };
    }

    /// The architectural choices of the dense Mistral model.
    pub fn toSpec(self: MistralConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.d_model,
            .n_heads = self.n_heads,
            .n_kv_heads = self.n_kv_heads,
            .n_layers = self.n_layers,
            .d_ff = self.intermediate_size,
            .max_seq_len = self.max_seq_len,
            .norm = .rms_norm,
            .norm_eps = 1e-5,
            .positional = .rope,
            .rope_theta = self.rope_theta,
            .sliding_window = self.sliding_window,
            .mlp = .swiglu,
            .residual = .sequential,
            .tie_embeddings = false,
        };
    }
};

/// Dense Mistral model (GQA + sliding-window attention + SwiGLU)
pub const MistralModel = struct {
    config: MistralConfig,
    inner: decoder.Model,

    const Self = @This();

    pub fn init(config: MistralConfig, allocator: Allocator) !Self {
        if (config.num_experts != null) return error.MixtureOfExpertsNotSupported;
        return .{ .config = config, .inner = try decoder.Model.init(allocator, config.toSpec(), 42) };
    }

    pub fn deinit(self: *Self) void {
        self.inner.deinit();
    }

    /// Logits of shape [seq_len, vocab_size].
    pub fn forward(self: *Self, input_ids: []const u32) !Tensor(f32) {
        return self.inner.forward(input_ids);
    }

    pub fn generate(self: *Self, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        return self.inner.generate(prompt, max_length, temperature);
    }

    pub fn parameterCount(self: *const Self) u64 {
        return MistralUtils.calculateParameters(self.config);
    }
};

pub const MistralUtils = struct {
    /// Total parameters. For Mixtral every layer holds `num_experts` copies of
    /// the SwiGLU MLP plus a router (d_model x num_experts).
    pub fn calculateParameters(config: MistralConfig) u64 {
        const dense = config.toSpec().parameterCount();
        const experts = config.num_experts orelse return dense;
        const mlp_per_layer = 3 * @as(u64, config.d_model) * config.intermediate_size;
        const router_per_layer = @as(u64, config.d_model) * experts;
        return dense + (experts - 1) * mlp_per_layer * config.n_layers + router_per_layer * config.n_layers;
    }
};

test "Mistral 7B and Mixtral 8x7B parameter counts" {
    // Published sizes: Mistral 7B ~7.24B, Mixtral 8x7B ~46.7B
    const m7 = MistralUtils.calculateParameters(MistralConfig.MISTRAL_7B_V0_1);
    try std.testing.expect(m7 > 7_200_000_000 and m7 < 7_300_000_000);
    const mx = MistralUtils.calculateParameters(MistralConfig.MIXTRAL_8X7B);
    try std.testing.expect(mx > 46_500_000_000 and mx < 46_800_000_000);
}
