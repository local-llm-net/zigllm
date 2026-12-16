//! Models: Falcon
//!
//! Falcon (TII, 2023) is a decoder-only transformer tuned for inference speed:
//! - **Multi-query attention (MQA)**: Falcon-7B has 71 query heads but a single
//!   key/value head, shrinking the KV cache 71x; larger models use a few KV
//!   heads (grouped-query attention)
//! - **Parallel attention and MLP**: both read the same normalised input and
//!   their outputs are added to the residual together (one LayerNorm in
//!   Falcon-7B; separate norms in the "new decoder architecture" models)
//! - **RoPE** positions (ALiBi in the small Falcon-1B), LayerNorm, GELU MLP,
//!   no bias terms, tied input/output embeddings
//!
//! The forward pass itself lives in `decoder.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

/// Falcon model configuration
pub const FalconConfig = struct {
    /// Model variant
    variant: FalconVariant,

    /// Vocabulary size
    vocab_size: u32,

    /// Hidden dimension size
    hidden_size: u32,

    /// Number of attention heads
    num_attention_heads: u32,

    /// Number of key-value heads (for multi-query attention)
    num_kv_heads: u32,

    /// Number of transformer layers
    num_hidden_layers: u32,

    /// Intermediate size in feed-forward network
    intermediate_size: u32,

    /// Maximum sequence length
    max_sequence_length: u32,

    /// Layer norm epsilon
    layer_norm_eps: f32,

    /// RoPE theta parameter
    rope_theta: f32,

    /// Whether to use parallel attention and MLP
    parallel_attn: bool,

    /// Whether to use bias in linear layers
    use_bias: bool,

    /// Attention dropout rate
    attention_dropout: f32,

    /// Whether to use multi-query attention
    multi_query: bool,

    /// Whether to use alibi positional bias
    alibi: bool,

    /// Whether to use new multi-head attention format
    new_decoder_architecture: bool,

    pub const FALCON_1B = create(.Falcon_1B);
    pub const FALCON_7B = create(.Falcon_7B);
    pub const FALCON_40B = create(.Falcon_40B);
    pub const FALCON_180B = create(.Falcon_180B);

    /// The architectural choices that make this a Falcon model.
    pub fn toSpec(self: FalconConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.hidden_size,
            .n_heads = self.num_attention_heads,
            .n_kv_heads = self.num_kv_heads,
            .n_layers = self.num_hidden_layers,
            .d_ff = self.intermediate_size,
            .max_seq_len = self.max_sequence_length,
            .norm = .layer_norm,
            .norm_eps = self.layer_norm_eps,
            .positional = if (self.alibi) .alibi else .rope,
            .rope_theta = self.rope_theta,
            .mlp = .gelu,
            .residual = if (self.parallel_attn) .parallel else .sequential,
            .parallel_separate_norms = self.new_decoder_architecture and self.num_kv_heads > 1,
            .qkv_bias = self.use_bias,
            .out_bias = self.use_bias,
            .mlp_bias = self.use_bias,
            .tie_embeddings = true,
        };
    }

    pub fn create(variant: FalconVariant) FalconConfig {
        return switch (variant) {
            .Falcon_7B => FalconConfig{
                .variant = .Falcon_7B,
                .vocab_size = 65024,
                .hidden_size = 4544,
                .num_attention_heads = 71,
                .num_kv_heads = 1, // Multi-query attention
                .num_hidden_layers = 32,
                .intermediate_size = 18176,
                .max_sequence_length = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .parallel_attn = true,
                .use_bias = false,
                .attention_dropout = 0.0,
                .multi_query = true,
                .alibi = false,
                .new_decoder_architecture = true,
            },
            .Falcon_40B => FalconConfig{
                .variant = .Falcon_40B,
                .vocab_size = 65024,
                .hidden_size = 8192,
                .num_attention_heads = 128,
                .num_kv_heads = 8, // Grouped-query attention
                .num_hidden_layers = 60,
                .intermediate_size = 32768,
                .max_sequence_length = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .parallel_attn = true,
                .use_bias = false,
                .attention_dropout = 0.0,
                .multi_query = false,
                .alibi = false,
                .new_decoder_architecture = true,
            },
            .Falcon_180B => FalconConfig{
                .variant = .Falcon_180B,
                .vocab_size = 65024,
                .hidden_size = 14848,
                .num_attention_heads = 232,
                .num_kv_heads = 8,
                .num_hidden_layers = 80,
                .intermediate_size = 59392,
                .max_sequence_length = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .parallel_attn = true,
                .use_bias = false,
                .attention_dropout = 0.0,
                .multi_query = false,
                .alibi = false,
                .new_decoder_architecture = true,
            },
            .Falcon_1B => FalconConfig{
                .variant = .Falcon_1B,
                .vocab_size = 65024,
                .hidden_size = 2048,
                .num_attention_heads = 32,
                .num_kv_heads = 1,
                .num_hidden_layers = 24,
                .intermediate_size = 8192,
                .max_sequence_length = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .parallel_attn = false,
                .use_bias = false,
                .attention_dropout = 0.0,
                .multi_query = true,
                .alibi = true, // Uses ALiBi instead of positional embeddings
                .new_decoder_architecture = false,
            },
        };
    }
};

/// Falcon model variants
pub const FalconVariant = enum {
    Falcon_1B,
    Falcon_7B,
    Falcon_40B,
    Falcon_180B,

    pub fn toString(self: FalconVariant) []const u8 {
        return switch (self) {
            .Falcon_1B => "falcon-1b",
            .Falcon_7B => "falcon-7b",
            .Falcon_40B => "falcon-40b",
            .Falcon_180B => "falcon-180b",
        };
    }
};

/// Falcon model
pub const FalconModel = struct {
    config: FalconConfig,
    inner: decoder.Model,

    const Self = @This();

    pub fn init(config: FalconConfig, allocator: Allocator) !Self {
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
        return self.inner.parameterCount();
    }
};

test "Falcon-7B parameter count" {
    // Published size: ~7.2B parameters
    const params = FalconConfig.FALCON_7B.toSpec().parameterCount();
    try std.testing.expect(params > 6_800_000_000 and params < 7_400_000_000);
}
