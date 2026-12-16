//! Models: GPT-NeoX
//!
//! GPT-NeoX (EleutherAI, 2022; also the Pythia suite). Key architectural features:
//! - **Parallel attention and MLP** like GPT-J, but each branch has its own
//!   LayerNorm: x = x + Attn(LN1(x)) + MLP(LN2(x))
//! - **Partial RoPE**: only the first `rotary_dim` dimensions of each head
//!   are rotated (25% in GPT-NeoX-20B)
//! - Bias terms on all projections, GELU MLP, untied input/output embeddings
//!
//! The forward pass itself lives in `decoder.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

// GPT-NeoX Model Configuration
pub const GPTNeoXConfig = struct {
    vocab_size: u32 = 50432,
    n_ctx: u32 = 2048, // context length
    n_embd: u32 = 6144, // embedding dimensions
    n_head: u32 = 48, // attention heads
    n_layer: u32 = 44, // transformer layers
    rotary_dim: u32 = 32, // rotary embedding dimensions (partial)
    intermediate_size: u32 = 24576, // MLP intermediate size
    use_parallel_residual: bool = true,
    rope_base: f32 = 10000.0,
    rope_scaling: ?RopeScaling = null,

    // Model variants
    pub const GPT_NEOX_20B = GPTNeoXConfig{
        .vocab_size = 50432,
        .n_ctx = 2048,
        .n_embd = 6144,
        .n_head = 48,
        .n_layer = 44,
        .rotary_dim = 32,
        .intermediate_size = 24576,
    };

    /// Same layout as Pythia-1.4B (24 layers, 2048 hidden).
    pub const GPT_NEOX_1_3B = GPTNeoXConfig{
        .vocab_size = 50432,
        .n_ctx = 2048,
        .n_embd = 2048,
        .n_head = 16,
        .n_layer = 24,
        .rotary_dim = 32,
        .intermediate_size = 8192,
    };

    pub const GPT_NEOX_410M = GPTNeoXConfig{
        .vocab_size = 50432,
        .n_ctx = 2048,
        .n_embd = 1024,
        .n_head = 16,
        .n_layer = 24,
        .rotary_dim = 32,
        .intermediate_size = 4096,
    };

    /// The architectural choices that make this a GPT-NeoX model.
    pub fn toSpec(self: GPTNeoXConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.n_embd,
            .n_heads = self.n_head,
            .n_kv_heads = self.n_head,
            .n_layers = self.n_layer,
            .d_ff = self.intermediate_size,
            .max_seq_len = self.n_ctx,
            .norm = .layer_norm,
            .positional = .rope,
            .rope_theta = self.rope_base,
            .rotary_dim = self.rotary_dim,
            // Linear scaling stretches positions; dynamic scaling only matters
            // beyond the training length and is not applied here.
            .rope_scale = if (self.rope_scaling) |s| (if (s.scaling_type == .linear) s.scaling_factor else 1.0) else 1.0,
            .mlp = .gelu,
            .residual = if (self.use_parallel_residual) .parallel else .sequential,
            .parallel_separate_norms = true,
            .qkv_bias = true,
            .out_bias = true,
            .mlp_bias = true,
            .tie_embeddings = false,
        };
    }
};

pub const RopeScaling = struct {
    scaling_type: ScalingType,
    scaling_factor: f32,

    pub const ScalingType = enum {
        linear,
        dynamic,
    };
};

/// GPT-NeoX model
pub const GPTNeoXModel = struct {
    config: GPTNeoXConfig,
    inner: decoder.Model,

    pub fn init(allocator: Allocator, config: GPTNeoXConfig) !GPTNeoXModel {
        return .{ .config = config, .inner = try decoder.Model.init(allocator, config.toSpec(), 42) };
    }

    pub fn deinit(self: *GPTNeoXModel) void {
        self.inner.deinit();
    }

    /// Logits of shape [seq_len, vocab_size].
    pub fn forward(self: *GPTNeoXModel, input_ids: []const u32) !Tensor(f32) {
        return self.inner.forward(input_ids);
    }

    pub fn generate(self: *GPTNeoXModel, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        return self.inner.generate(prompt, max_length, temperature);
    }

    pub fn parameterCount(self: *const GPTNeoXModel) u64 {
        return self.inner.parameterCount();
    }
};

// Educational utilities
pub const GPTNeoXUtils = struct {
    pub fn printModelInfo(config: GPTNeoXConfig) void {
        std.debug.print("=== GPT-NeoX Model Configuration ===\n", .{});
        std.debug.print("Vocabulary Size: {}\n", .{config.vocab_size});
        std.debug.print("Context Length: {}\n", .{config.n_ctx});
        std.debug.print("Hidden Dimensions: {}\n", .{config.n_embd});
        std.debug.print("Attention Heads: {}\n", .{config.n_head});
        std.debug.print("Transformer Layers: {}\n", .{config.n_layer});
        std.debug.print("Rotary Dimensions: {}\n", .{config.rotary_dim});
        std.debug.print("Intermediate Size: {}\n", .{config.intermediate_size});
        std.debug.print("RoPE Base: {d}\n", .{config.rope_base});
        std.debug.print("Parallel Residual: {}\n", .{config.use_parallel_residual});
        std.debug.print("Total Parameters: ~{d:.2}B\n", .{@as(f64, @floatFromInt(calculateParameters(config))) / 1_000_000_000.0});
        std.debug.print("====================================\n", .{});
    }

    pub fn calculateParameters(config: GPTNeoXConfig) u64 {
        return config.toSpec().parameterCount();
    }
};

test "GPT-NeoX 1.3B preset has the Pythia-1.4B parameter count" {
    // Pythia-1.4B has 1,414,647,808 parameters with a 50304-token vocabulary;
    // this preset pads the vocabulary to 50432 (+2 * 128 * 2048 parameters).
    try std.testing.expectEqual(@as(u64, 1_414_647_808 + 2 * 128 * 2048), GPTNeoXUtils.calculateParameters(GPTNeoXConfig.GPT_NEOX_1_3B));
}
