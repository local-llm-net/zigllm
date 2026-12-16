//! Models: Phi
//!
//! Microsoft's Phi models are small decoder-only transformers trained on
//! curated "textbook quality" data. Architecturally:
//! - **Partial RoPE**: only a fraction of each head is rotated
//!   (`partial_rotary_factor`, 0.4 for Phi-2: 32 of 80 dimensions); the rest
//!   carries position-independent content
//! - LayerNorm with bias terms and a GELU MLP (Phi-1/1.5/2); Phi-3 switches to
//!   a gated SiLU MLP and grouped-query attention
//!
//! Phi-2's QK LayerNorm (`qk_layernorm`) is recorded in the configuration but
//! not applied by the reference forward pass in `decoder.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

/// Phi model configuration
pub const PhiConfig = struct {
    /// Model variant
    variant: PhiVariant,

    /// Vocabulary size
    vocab_size: u32,

    /// Hidden dimension size
    hidden_size: u32,

    /// Number of attention heads
    num_attention_heads: u32,

    /// Number of key-value heads (for grouped-query attention in Phi-3)
    num_key_value_heads: u32,

    /// Number of transformer layers
    num_hidden_layers: u32,

    /// Intermediate size in feed-forward network
    intermediate_size: u32,

    /// Maximum sequence length
    max_position_embeddings: u32,

    /// Layer normalization epsilon
    layer_norm_eps: f32,

    /// RoPE theta parameter
    rope_theta: f32,

    /// RoPE scaling (for Phi-3)
    rope_scaling: ?RopeScaling,

    /// Attention bias
    use_bias: bool,

    /// Activation function
    hidden_act: ActivationType,

    /// Attention dropout
    attention_dropout: f32,

    /// Residual dropout
    resid_dropout: f32,

    /// Embedding dropout
    embd_dropout: f32,

    /// Partial rotary factor (unique to Phi models)
    partial_rotary_factor: f32,

    /// QK layer normalization (Phi-2 feature)
    qk_layernorm: bool,

    /// Use sliding window attention (Phi-3)
    sliding_window: ?u32,

    /// Original sequence length for scaling (Phi-3)
    original_max_position_embeddings: u32,

    /// Use parallel blocks (Phi-1/1.5 vs Phi-2/3 difference)
    use_parallel_residual: bool,

    pub const PHI_1_5 = create(.Phi_1_5);
    pub const PHI_2 = create(.Phi_2);
    pub const PHI_3_MINI = create(.Phi_3_Mini);

    /// Number of dimensions per head that RoPE rotates.
    pub fn rotaryDim(self: PhiConfig) usize {
        const head_dim: f32 = @floatFromInt(self.hidden_size / self.num_attention_heads);
        const rotary: usize = @intFromFloat(head_dim * self.partial_rotary_factor);
        return rotary - rotary % 2; // RoPE rotates pairs of dimensions
    }

    /// The architectural choices that make this a Phi model.
    pub fn toSpec(self: PhiConfig) decoder.Spec {
        const gated = self.hidden_act == .silu; // Phi-3: gated SiLU MLP
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.hidden_size,
            .n_heads = self.num_attention_heads,
            .n_kv_heads = self.num_key_value_heads,
            .n_layers = self.num_hidden_layers,
            .d_ff = self.intermediate_size,
            .max_seq_len = self.max_position_embeddings,
            .norm = if (gated) .rms_norm else .layer_norm,
            .norm_eps = self.layer_norm_eps,
            .positional = .rope,
            .rope_theta = self.rope_theta,
            .rotary_dim = self.rotaryDim(),
            .rope_scale = if (self.rope_scaling) |s| (if (s.type == .linear) s.factor else 1.0) else 1.0,
            .sliding_window = if (self.sliding_window) |w| w else null,
            .mlp = switch (self.hidden_act) {
                .gelu_new => .gelu,
                .silu => .swiglu,
                .relu => .relu,
            },
            .residual = if (self.use_parallel_residual) .parallel else .sequential,
            .qkv_bias = self.use_bias,
            .out_bias = self.use_bias,
            .mlp_bias = self.use_bias,
            .tie_embeddings = false,
        };
    }

    pub fn create(variant: PhiVariant) PhiConfig {
        return switch (variant) {
            .Phi_1 => PhiConfig{
                .variant = .Phi_1,
                .vocab_size = 51200,
                .hidden_size = 2048,
                .num_attention_heads = 32,
                .num_key_value_heads = 32,
                .num_hidden_layers = 24,
                .intermediate_size = 8192,
                .max_position_embeddings = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = null,
                .use_bias = true,
                .hidden_act = .gelu_new,
                .attention_dropout = 0.0,
                .resid_dropout = 0.1,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.5, // Only rotate half the dimensions
                .qk_layernorm = false,
                .sliding_window = null,
                .original_max_position_embeddings = 2048,
                .use_parallel_residual = true,
            },
            .Phi_1_5 => PhiConfig{
                .variant = .Phi_1_5,
                .vocab_size = 51200,
                .hidden_size = 2048,
                .num_attention_heads = 32,
                .num_key_value_heads = 32,
                .num_hidden_layers = 24,
                .intermediate_size = 8192,
                .max_position_embeddings = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = null,
                .use_bias = true,
                .hidden_act = .gelu_new,
                .attention_dropout = 0.0,
                .resid_dropout = 0.1,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.5,
                .qk_layernorm = false,
                .sliding_window = null,
                .original_max_position_embeddings = 2048,
                .use_parallel_residual = true,
            },
            .Phi_2 => PhiConfig{
                .variant = .Phi_2,
                .vocab_size = 51200,
                .hidden_size = 2560,
                .num_attention_heads = 32,
                .num_key_value_heads = 32,
                .num_hidden_layers = 32,
                .intermediate_size = 10240,
                .max_position_embeddings = 2048,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = null,
                .use_bias = true,
                .hidden_act = .gelu_new,
                .attention_dropout = 0.0,
                .resid_dropout = 0.1,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.4,
                .qk_layernorm = true, // Phi-2 uses QK layernorm
                .sliding_window = null,
                .original_max_position_embeddings = 2048,
                .use_parallel_residual = false, // Phi-2 uses sequential
            },
            .Phi_3_Mini => PhiConfig{
                .variant = .Phi_3_Mini,
                .vocab_size = 32064,
                .hidden_size = 3072,
                .num_attention_heads = 32,
                .num_key_value_heads = 32,
                .num_hidden_layers = 32,
                .intermediate_size = 8192,
                .max_position_embeddings = 131072, // 128k context
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = RopeScaling{ .type = .longrope, .factor = 1.0 },
                .use_bias = false,
                .hidden_act = .silu,
                .attention_dropout = 0.0,
                .resid_dropout = 0.0,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.5,
                .qk_layernorm = false,
                .sliding_window = null,
                .original_max_position_embeddings = 4096,
                .use_parallel_residual = false,
            },
            .Phi_3_Small => PhiConfig{
                .variant = .Phi_3_Small,
                .vocab_size = 100352,
                .hidden_size = 4096,
                .num_attention_heads = 32,
                .num_key_value_heads = 8, // Grouped-query attention
                .num_hidden_layers = 32,
                .intermediate_size = 14336,
                .max_position_embeddings = 131072,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = RopeScaling{ .type = .longrope, .factor = 1.0 },
                .use_bias = false,
                .hidden_act = .silu,
                .attention_dropout = 0.0,
                .resid_dropout = 0.0,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.5,
                .qk_layernorm = false,
                .sliding_window = 262144, // 256k sliding window
                .original_max_position_embeddings = 8192,
                .use_parallel_residual = false,
            },
            .Phi_3_Medium => PhiConfig{
                .variant = .Phi_3_Medium,
                .vocab_size = 32064,
                .hidden_size = 5120,
                .num_attention_heads = 40,
                .num_key_value_heads = 10,
                .num_hidden_layers = 40,
                .intermediate_size = 17920,
                .max_position_embeddings = 131072,
                .layer_norm_eps = 1e-5,
                .rope_theta = 10000.0,
                .rope_scaling = RopeScaling{ .type = .longrope, .factor = 1.0 },
                .use_bias = false,
                .hidden_act = .silu,
                .attention_dropout = 0.0,
                .resid_dropout = 0.0,
                .embd_dropout = 0.0,
                .partial_rotary_factor = 0.5,
                .qk_layernorm = false,
                .sliding_window = null,
                .original_max_position_embeddings = 4096,
                .use_parallel_residual = false,
            },
        };
    }
};

/// Phi model variants
pub const PhiVariant = enum {
    Phi_1, // 1.3B parameters
    Phi_1_5, // 1.3B parameters (improved training)
    Phi_2, // 2.7B parameters
    Phi_3_Mini, // 3.8B parameters
    Phi_3_Small, // 7B parameters
    Phi_3_Medium, // 14B parameters

    pub fn toString(self: PhiVariant) []const u8 {
        return switch (self) {
            .Phi_1 => "phi-1",
            .Phi_1_5 => "phi-1_5",
            .Phi_2 => "phi-2",
            .Phi_3_Mini => "phi-3-mini",
            .Phi_3_Small => "phi-3-small",
            .Phi_3_Medium => "phi-3-medium",
        };
    }

    pub fn isPhiMixed(self: PhiVariant) bool {
        return switch (self) {
            .Phi_3_Small, .Phi_3_Medium => true, // Use MLA (Multi-head Latent Attention)
            else => false,
        };
    }
};

/// RoPE scaling for Phi-3 long context models
pub const RopeScaling = struct {
    type: RopeScalingType,
    factor: f32,

    pub const RopeScalingType = enum {
        linear,
        dynamic,
        longrope, // Phi-3 specific scaling
    };
};

/// Activation function types
pub const ActivationType = enum {
    gelu_new,
    silu,
    relu,
};

/// Phi model
pub const PhiModel = struct {
    config: PhiConfig,
    inner: decoder.Model,

    const Self = @This();

    pub fn init(config: PhiConfig, allocator: Allocator) !Self {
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

test "Phi-2 rotates 32 of its 80 head dimensions" {
    try std.testing.expectEqual(@as(usize, 32), PhiConfig.PHI_2.rotaryDim());
    // Published size: ~2.7B parameters
    const params = PhiConfig.PHI_2.toSpec().parameterCount();
    try std.testing.expect(params > 2_600_000_000 and params < 2_900_000_000);
}
