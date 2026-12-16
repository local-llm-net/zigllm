//! Models: GPT-2
//!
//! GPT-2 (OpenAI, 2019) is the reference decoder-only transformer:
//! - **Learned position embeddings**: a trainable [max_seq_len, d_model] table
//!   added to the token embeddings (no RoPE, no ALiBi)
//! - **LayerNorm** with scale and shift, applied before each sub-layer (pre-norm)
//! - **GELU MLP** with a 4x expansion (d_model -> 4*d_model -> d_model)
//! - **Bias terms** on every projection
//! - **Tied embeddings**: the output projection reuses the token embedding matrix
//!
//! The forward pass itself lives in `decoder.zig`; this file records the GPT-2
//! choices and sizes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

/// GPT-2 model configuration variants
pub const GPT2Variant = enum {
    GPT2_124M, // 124M parameters (small)
    GPT2_355M, // 355M parameters (medium)
    GPT2_774M, // 774M parameters (large)
    GPT2_1558M, // 1.5B parameters (xl)
};

/// GPT-2 specific configuration
pub const GPT2Config = struct {
    d_model: usize, // Model dimension
    n_heads: usize, // Number of attention heads
    n_layers: usize, // Number of transformer layers
    vocab_size: usize, // Vocabulary size
    max_seq_len: usize, // Maximum sequence length
    dropout: f32 = 0.1, // Dropout rate (training only; unused at inference)

    pub const GPT2_SMALL = fromVariant(.GPT2_124M);
    pub const GPT2_MEDIUM = fromVariant(.GPT2_355M);
    pub const GPT2_LARGE = fromVariant(.GPT2_774M);
    pub const GPT2_XL = fromVariant(.GPT2_1558M);

    /// Create configuration for specific GPT-2 variant
    pub fn fromVariant(variant: GPT2Variant) GPT2Config {
        return switch (variant) {
            .GPT2_124M => .{ .d_model = 768, .n_heads = 12, .n_layers = 12, .vocab_size = 50257, .max_seq_len = 1024 },
            .GPT2_355M => .{ .d_model = 1024, .n_heads = 16, .n_layers = 24, .vocab_size = 50257, .max_seq_len = 1024 },
            .GPT2_774M => .{ .d_model = 1280, .n_heads = 20, .n_layers = 36, .vocab_size = 50257, .max_seq_len = 1024 },
            .GPT2_1558M => .{ .d_model = 1600, .n_heads = 25, .n_layers = 48, .vocab_size = 50257, .max_seq_len = 1024 },
        };
    }

    /// The architectural choices that make this a GPT-2 model.
    pub fn toSpec(self: GPT2Config) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.d_model,
            .n_heads = self.n_heads,
            .n_kv_heads = self.n_heads, // standard multi-head attention
            .n_layers = self.n_layers,
            .d_ff = 4 * self.d_model,
            .max_seq_len = self.max_seq_len,
            .norm = .layer_norm,
            .norm_eps = 1e-5,
            .positional = .learned,
            .mlp = .gelu,
            .residual = .sequential,
            .qkv_bias = true,
            .out_bias = true,
            .mlp_bias = true,
            .tie_embeddings = true,
        };
    }
};

/// Full GPT-2 model
pub const GPT2Model = struct {
    config: GPT2Config,
    inner: decoder.Model,

    const Self = @This();

    pub fn init(config: GPT2Config, allocator: Allocator) !Self {
        return .{ .config = config, .inner = try decoder.Model.init(allocator, config.toSpec(), 42) };
    }

    pub fn deinit(self: *Self) void {
        self.inner.deinit();
    }

    /// Logits of shape [seq_len, vocab_size].
    pub fn forward(self: *Self, input_ids: []const u32) !Tensor(f32) {
        return self.inner.forward(input_ids);
    }

    /// Returns max_length tokens (prompt included), owned by the caller and
    /// allocated with the model's allocator.
    pub fn generate(self: *Self, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        return self.inner.generate(prompt, max_length, temperature);
    }

    /// Calculate total number of parameters
    pub fn parameterCount(self: *const Self) u64 {
        return self.inner.parameterCount();
    }

    /// Get model info string
    pub fn getModelInfo(self: *const Self, allocator: Allocator) ![]u8 {
        const param_millions = @as(f64, @floatFromInt(self.parameterCount())) / 1_000_000.0;
        return std.fmt.allocPrint(allocator, "GPT-2 Model:\n" ++
            "  Parameters: {d:.1}M\n" ++
            "  Layers: {d}\n" ++
            "  Heads: {d}\n" ++
            "  Model dim: {d}\n" ++
            "  Vocab size: {d}\n" ++
            "  Max sequence length: {d}\n", .{ param_millions, self.config.n_layers, self.config.n_heads, self.config.d_model, self.config.vocab_size, self.config.max_seq_len });
    }
};

pub const GPT2Utils = struct {
    pub fn calculateParameters(config: GPT2Config) u64 {
        return config.toSpec().parameterCount();
    }
};

test "GPT-2 small has 124M parameters" {
    // Published size of GPT-2 small: 124,439,808 parameters
    try std.testing.expectEqual(@as(u64, 124_439_808), GPT2Utils.calculateParameters(GPT2Config.GPT2_SMALL));
}
