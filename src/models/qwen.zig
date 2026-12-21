//! Models: Qwen
//!
//! Qwen (Alibaba, 2023) follows the LLaMA recipe (RMSNorm, SwiGLU, RoPE,
//! untied embeddings) with a very large 151k-token vocabulary, a high RoPE
//! base (theta = 1e6) for long contexts, bias terms on the Q/K/V projections
//! in most sizes, and grouped-query attention in Qwen2.
//!
//! Qwen's long-context tricks (`use_dynamic_ntk`, `use_logn_attn`) are recorded
//! in the configuration; they only change attention beyond the training
//! length, and the reference forward pass in `decoder.zig` does not apply them.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

/// Qwen model configuration
pub const QwenConfig = struct {
    /// Model variant
    variant: QwenVariant,

    /// Vocabulary size
    vocab_size: u32,

    /// Hidden dimension size
    hidden_size: u32,

    /// Number of attention heads
    num_attention_heads: u32,

    /// Number of key-value heads (for grouped-query attention)
    num_key_value_heads: u32,

    /// Number of transformer layers
    num_hidden_layers: u32,

    /// Intermediate size in feed-forward network
    intermediate_size: u32,

    /// Maximum sequence length
    max_position_embeddings: u32,

    /// RMS normalization epsilon
    rms_norm_eps: f32,

    /// RoPE theta parameter
    rope_theta: f32,

    /// RoPE scaling factor
    rope_scaling: ?RopeScaling,

    /// Attention bias
    use_bias: bool,

    /// Use sliding window attention
    use_sliding_window: bool,

    /// Sliding window size
    sliding_window: u32,

    /// Use flash attention optimization
    use_flash_attn: bool,

    /// Attention dropout rate
    attention_dropout: f32,

    /// Use cache optimization
    use_cache: bool,

    /// Qwen-specific: use dynamic NTK scaling
    use_dynamic_ntk: bool,

    /// Qwen-specific: use logn attention scaling
    use_logn_attn: bool,

    pub const QWEN_7B = create(.Qwen_7B);
    pub const QWEN2_7B = create(.Qwen2_7B);

    /// The architectural choices that make this a Qwen model.
    pub fn toSpec(self: QwenConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.hidden_size,
            .n_heads = self.num_attention_heads,
            .n_kv_heads = self.num_key_value_heads,
            .n_layers = self.num_hidden_layers,
            .d_ff = self.intermediate_size,
            .max_seq_len = self.max_position_embeddings,
            .norm = .rms_norm,
            .norm_eps = self.rms_norm_eps,
            .positional = .rope,
            .rope_theta = self.rope_theta,
            .rope_scale = if (self.rope_scaling) |s| (if (s.type == .linear) s.factor else 1.0) else 1.0,
            .sliding_window = if (self.use_sliding_window) self.sliding_window else null,
            .mlp = .swiglu,
            .residual = .sequential,
            .qkv_bias = self.use_bias, // Qwen puts bias terms on Q, K and V only
            .tie_embeddings = false,
        };
    }

    pub fn create(variant: QwenVariant) QwenConfig {
        return switch (variant) {
            .Qwen_0_5B => QwenConfig{
                .variant = .Qwen_0_5B,
                .vocab_size = 151936,
                .hidden_size = 1024,
                .num_attention_heads = 16,
                .num_key_value_heads = 16,
                .num_hidden_layers = 24,
                .intermediate_size = 2816,
                .max_position_embeddings = 32768,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = null,
                .use_bias = true,
                .use_sliding_window = false,
                .sliding_window = 0,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = true,
                .use_logn_attn = true,
            },
            .Qwen_1_8B => QwenConfig{
                .variant = .Qwen_1_8B,
                .vocab_size = 151936,
                .hidden_size = 2048,
                .num_attention_heads = 16,
                .num_key_value_heads = 16,
                .num_hidden_layers = 24,
                .intermediate_size = 5504,
                .max_position_embeddings = 32768,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = null,
                .use_bias = true,
                .use_sliding_window = false,
                .sliding_window = 0,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = true,
                .use_logn_attn = true,
            },
            .Qwen_7B => QwenConfig{
                .variant = .Qwen_7B,
                .vocab_size = 151936,
                .hidden_size = 4096,
                .num_attention_heads = 32,
                .num_key_value_heads = 32,
                .num_hidden_layers = 32,
                .intermediate_size = 11008,
                .max_position_embeddings = 32768,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = null,
                .use_bias = false,
                .use_sliding_window = false,
                .sliding_window = 0,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = true,
                .use_logn_attn = true,
            },
            .Qwen_14B => QwenConfig{
                .variant = .Qwen_14B,
                .vocab_size = 152064,
                .hidden_size = 5120,
                .num_attention_heads = 40,
                .num_key_value_heads = 40,
                .num_hidden_layers = 40,
                .intermediate_size = 13696,
                .max_position_embeddings = 32768,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = null,
                .use_bias = false,
                .use_sliding_window = false,
                .sliding_window = 0,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = true,
                .use_logn_attn = true,
            },
            .Qwen_72B => QwenConfig{
                .variant = .Qwen_72B,
                .vocab_size = 152064,
                .hidden_size = 8192,
                .num_attention_heads = 64,
                .num_key_value_heads = 64,
                .num_hidden_layers = 80,
                .intermediate_size = 24576,
                .max_position_embeddings = 32768,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = null,
                .use_bias = false,
                .use_sliding_window = false,
                .sliding_window = 0,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = true,
                .use_logn_attn = true,
            },
            .Qwen2_0_5B => QwenConfig{
                .variant = .Qwen2_0_5B,
                .vocab_size = 151936,
                .hidden_size = 896,
                .num_attention_heads = 14,
                .num_key_value_heads = 2, // Grouped-query attention
                .num_hidden_layers = 24,
                .intermediate_size = 4864,
                .max_position_embeddings = 131072, // Much longer context
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = RopeScaling{ .type = .yarn, .factor = 4.0 },
                .use_bias = false,
                .use_sliding_window = true,
                .sliding_window = 4096,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = false, // Qwen2 uses different approach
                .use_logn_attn = false,
            },
            .Qwen2_7B => QwenConfig{
                .variant = .Qwen2_7B,
                .vocab_size = 152064,
                .hidden_size = 3584,
                .num_attention_heads = 28,
                .num_key_value_heads = 4,
                .num_hidden_layers = 28,
                .intermediate_size = 18944,
                .max_position_embeddings = 131072,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = RopeScaling{ .type = .yarn, .factor = 4.0 },
                .use_bias = false,
                .use_sliding_window = true,
                .sliding_window = 4096,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = false,
                .use_logn_attn = false,
            },
            .Qwen2_72B => QwenConfig{
                .variant = .Qwen2_72B,
                .vocab_size = 152064,
                .hidden_size = 8192,
                .num_attention_heads = 64,
                .num_key_value_heads = 8,
                .num_hidden_layers = 80,
                .intermediate_size = 29568,
                .max_position_embeddings = 131072,
                .rms_norm_eps = 1e-6,
                .rope_theta = 1000000.0,
                .rope_scaling = RopeScaling{ .type = .yarn, .factor = 4.0 },
                .use_bias = false,
                .use_sliding_window = true,
                .sliding_window = 4096,
                .use_flash_attn = true,
                .attention_dropout = 0.0,
                .use_cache = true,
                .use_dynamic_ntk = false,
                .use_logn_attn = false,
            },
        };
    }
};

/// Qwen model variants
pub const QwenVariant = enum {
    // Qwen 1.0 series
    Qwen_0_5B,
    Qwen_1_8B,
    Qwen_7B,
    Qwen_14B,
    Qwen_72B,

    // Qwen 2.0 series (improved architecture)
    Qwen2_0_5B,
    Qwen2_7B,
    Qwen2_72B,

    pub fn toString(self: QwenVariant) []const u8 {
        return switch (self) {
            .Qwen_0_5B => "qwen-0.5b",
            .Qwen_1_8B => "qwen-1.8b",
            .Qwen_7B => "qwen-7b",
            .Qwen_14B => "qwen-14b",
            .Qwen_72B => "qwen-72b",
            .Qwen2_0_5B => "qwen2-0.5b",
            .Qwen2_7B => "qwen2-7b",
            .Qwen2_72B => "qwen2-72b",
        };
    }

    pub fn isQwen2(self: QwenVariant) bool {
        return switch (self) {
            .Qwen2_0_5B, .Qwen2_7B, .Qwen2_72B => true,
            else => false,
        };
    }
};

/// RoPE scaling configuration for Qwen models
pub const RopeScaling = struct {
    type: RopeScalingType,
    factor: f32,

    pub const RopeScalingType = enum {
        linear,
        dynamic,
        yarn,
        ntk,
    };
};

/// Qwen model
pub const QwenModel = struct {
    config: QwenConfig,
    inner: decoder.Model,

    const Self = @This();

    pub fn init(config: QwenConfig, allocator: Allocator) !Self {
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

test "Qwen-7B parameter count" {
    // Published size: ~7.7B parameters (the 151k vocabulary is ~1.2B of them)
    const params = QwenConfig.QWEN_7B.toSpec().parameterCount();
    try std.testing.expect(params > 7_500_000_000 and params < 7_800_000_000);
}
