//! Models: BLOOM
//!
//! BLOOM (BigScience, 2022), a multilingual model family up to 176B
//! parameters. Key architectural features:
//! - **ALiBi** (Attention with Linear Biases) instead of position embeddings:
//!   each head adds -slope * distance to its attention scores, so nearer
//!   tokens are favoured and the model extrapolates to longer sequences
//! - An extra LayerNorm on the token embeddings before the first layer
//! - Sequential pre-norm layers with LayerNorm, GELU MLP and bias terms
//! - A 250,880-token multilingual vocabulary, tied input/output embeddings
//!
//! The forward pass itself lives in `decoder.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

// BLOOM Model Configuration
pub const BloomConfig = struct {
    vocab_size: u32 = 250880,
    n_ctx: u32 = 2048, // context length
    n_embd: u32 = 14336, // embedding dimensions
    n_head: u32 = 112, // attention heads
    n_layer: u32 = 70, // transformer layers
    use_cache: bool = true,
    layer_norm_epsilon: f32 = 1e-5,
    initializer_range: f32 = 0.02,
    use_alibi: bool = true, // Use ALiBi attention bias
    attention_dropout: f32 = 0.0,
    hidden_dropout: f32 = 0.0,

    // Model variants
    pub const BLOOM_176B = BloomConfig{
        .vocab_size = 250880,
        .n_ctx = 2048,
        .n_embd = 14336,
        .n_head = 112,
        .n_layer = 70,
    };

    pub const BLOOM_7B1 = BloomConfig{
        .vocab_size = 250880,
        .n_ctx = 2048,
        .n_embd = 4096,
        .n_head = 32,
        .n_layer = 30,
    };

    pub const BLOOM_3B = BloomConfig{
        .vocab_size = 250880,
        .n_ctx = 2048,
        .n_embd = 2560,
        .n_head = 32,
        .n_layer = 30,
    };

    pub const BLOOM_1B7 = BloomConfig{
        .vocab_size = 250880,
        .n_ctx = 2048,
        .n_embd = 2048,
        .n_head = 16,
        .n_layer = 24,
    };

    pub const BLOOM_560M = BloomConfig{
        .vocab_size = 250880,
        .n_ctx = 2048,
        .n_embd = 1024,
        .n_head = 16,
        .n_layer = 24,
    };

    /// The architectural choices that make this a BLOOM model.
    pub fn toSpec(self: BloomConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.n_embd,
            .n_heads = self.n_head,
            .n_kv_heads = self.n_head,
            .n_layers = self.n_layer,
            .d_ff = 4 * @as(usize, self.n_embd),
            .max_seq_len = self.n_ctx,
            .norm = .layer_norm,
            .norm_eps = self.layer_norm_epsilon,
            .embedding_norm = true,
            // Without ALiBi there would be no position information at all, so
            // fall back to RoPE rather than a position-blind model.
            .positional = if (self.use_alibi) .alibi else .rope,
            .mlp = .gelu,
            .residual = .sequential,
            .qkv_bias = true,
            .out_bias = true,
            .mlp_bias = true,
            .tie_embeddings = true,
        };
    }
};

/// ALiBi (Attention with Linear Biases)
///
/// Head h adds -slopes[h] * (i - j) to the score of query i attending to key
/// j. Future positions (j > i) are masked with -inf, so the same tensor is both
/// the position signal and the causal mask.
pub const ALiBi = struct {
    slopes: []f32,
    max_seq_len: usize,
    n_heads: usize,
    bias_cache: ?Tensor(f32),
    allocator: Allocator,

    pub fn init(allocator: Allocator, n_heads: usize, max_seq_len: usize) !ALiBi {
        return .{
            .slopes = try decoder.alibiSlopes(allocator, n_heads),
            .max_seq_len = max_seq_len,
            .n_heads = n_heads,
            .bias_cache = null,
            .allocator = allocator,
        };
    }

    /// Bias tensor of shape [n_heads, seq_len, seq_len], cached until a
    /// different seq_len is requested.
    pub fn getBias(self: *ALiBi, seq_len: usize) !*Tensor(f32) {
        if (seq_len == 0 or seq_len > self.max_seq_len) return error.SequenceTooLong;
        if (self.bias_cache == null or self.bias_cache.?.shape[2] != seq_len) {
            if (self.bias_cache) |*cache| cache.deinit();
            self.bias_cache = null;

            var bias = try Tensor(f32).init(self.allocator, &[_]usize{ self.n_heads, seq_len, seq_len });
            for (0..self.n_heads) |h| {
                for (0..seq_len) |i| {
                    for (0..seq_len) |j| {
                        const value: f32 = if (j > i)
                            -std.math.inf(f32) // causal mask: no attending to the future
                        else
                            -@as(f32, @floatFromInt(i - j)) * self.slopes[h];
                        bias.data[(h * seq_len + i) * seq_len + j] = value;
                    }
                }
            }
            self.bias_cache = bias;
        }
        return &self.bias_cache.?;
    }

    pub fn deinit(self: *ALiBi) void {
        self.allocator.free(self.slopes);
        if (self.bias_cache) |*cache| cache.deinit();
    }
};

/// BLOOM model
pub const BloomModel = struct {
    config: BloomConfig,
    inner: decoder.Model,

    pub fn init(allocator: Allocator, config: BloomConfig) !BloomModel {
        return .{ .config = config, .inner = try decoder.Model.init(allocator, config.toSpec(), 42) };
    }

    pub fn deinit(self: *BloomModel) void {
        self.inner.deinit();
    }

    /// Logits of shape [seq_len, vocab_size].
    pub fn forward(self: *BloomModel, input_ids: []const u32) !Tensor(f32) {
        return self.inner.forward(input_ids);
    }

    pub fn generate(self: *BloomModel, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        return self.inner.generate(prompt, max_length, temperature);
    }

    pub fn parameterCount(self: *const BloomModel) u64 {
        return self.inner.parameterCount();
    }
};

// Educational utilities
pub const BloomUtils = struct {
    pub fn printModelInfo(config: BloomConfig) void {
        std.debug.print("=== BLOOM Model Configuration ===\n", .{});
        std.debug.print("Vocabulary Size: {}\n", .{config.vocab_size});
        std.debug.print("Context Length: {}\n", .{config.n_ctx});
        std.debug.print("Hidden Dimensions: {}\n", .{config.n_embd});
        std.debug.print("Attention Heads: {}\n", .{config.n_head});
        std.debug.print("Transformer Layers: {}\n", .{config.n_layer});
        std.debug.print("Layer Norm Epsilon: {e}\n", .{config.layer_norm_epsilon});
        std.debug.print("Uses ALiBi: {}\n", .{config.use_alibi});
        std.debug.print("Total Parameters: ~{d:.2}B\n", .{@as(f64, @floatFromInt(calculateParameters(config))) / 1_000_000_000.0});
        std.debug.print("=================================\n", .{});
    }

    pub fn calculateParameters(config: BloomConfig) u64 {
        return config.toSpec().parameterCount();
    }

    pub fn printALiBiInfo(alibi: *const ALiBi) void {
        std.debug.print("=== ALiBi Configuration ===\n", .{});
        std.debug.print("Number of Heads: {}\n", .{alibi.n_heads});
        std.debug.print("Max Sequence Length: {}\n", .{alibi.max_seq_len});
        std.debug.print("Slopes: ", .{});
        for (alibi.slopes, 0..) |slope, i| {
            std.debug.print("{d:.4}", .{slope});
            if (i < alibi.slopes.len - 1) std.debug.print(", ", .{});
        }
        std.debug.print("\n===========================\n", .{});
    }
};

test "BLOOM-560m parameter count matches the published model" {
    // bigscience/bloom-560m: 559,214,592 parameters
    try std.testing.expectEqual(@as(u64, 559_214_592), BloomUtils.calculateParameters(BloomConfig.BLOOM_560M));
}
