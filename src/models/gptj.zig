//! Models: GPT-J
//!
//! GPT-J 6B (EleutherAI, 2021). Key architectural features:
//! - **Parallel attention and MLP**: both sub-layers read the same LayerNorm
//!   output and are added to the residual together:
//!   x = x + Attn(LN(x)) + MLP(LN(x)). One fewer sequential step per layer
//!   than GPT-2, which helps throughput
//! - **Rotary position embeddings (RoPE)** on the first 64 dimensions of each
//!   256-dimensional head (partial RoPE); no learned position table
//! - No bias terms in the attention projections (the MLP keeps its biases)
//! - Separate (untied) input embedding and output projection
//! - 4096 hidden dimensions, 16 attention heads, 28 layers
//!
//! The forward pass itself lives in `decoder.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;
const decoder = @import("decoder.zig");

// GPT-J Model Configuration
pub const GPTJConfig = struct {
    vocab_size: u32 = 50400,
    n_ctx: u32 = 2048, // context length
    n_embd: u32 = 4096, // embedding dimensions
    n_head: u32 = 16, // attention heads
    n_layer: u32 = 28, // transformer layers
    rotary_dim: u32 = 64, // rotary embedding dimensions
    use_parallel_residual: bool = true, // parallel vs sequential residual

    // Model variants
    pub const GPT_J_6B = GPTJConfig{
        .vocab_size = 50400,
        .n_ctx = 2048,
        .n_embd = 4096,
        .n_head = 16,
        .n_layer = 28,
        .rotary_dim = 64,
    };

    /// The architectural choices that make this a GPT-J model.
    pub fn toSpec(self: GPTJConfig) decoder.Spec {
        return .{
            .vocab_size = self.vocab_size,
            .d_model = self.n_embd,
            .n_heads = self.n_head,
            .n_kv_heads = self.n_head,
            .n_layers = self.n_layer,
            .d_ff = 4 * @as(usize, self.n_embd), // GPT-J uses 4x expansion
            .max_seq_len = self.n_ctx,
            .norm = .layer_norm,
            .positional = .rope,
            .rotary_dim = self.rotary_dim,
            .mlp = .gelu,
            .residual = if (self.use_parallel_residual) .parallel else .sequential,
            .parallel_separate_norms = false, // one LayerNorm feeds both branches
            .qkv_bias = false,
            .out_bias = false,
            .mlp_bias = true,
            .tie_embeddings = false,
        };
    }
};

/// Rotary Positional Embedding (RoPE) with precomputed cos/sin tables.
///
/// For each position p and pair index i < dim/2, the pair of dimensions
/// (2i, 2i+1) of every head is rotated by the angle p * 10000^(-2i/dim):
///   [x0, x1] -> [x0*cos - x1*sin, x0*sin + x1*cos]
/// Dimensions beyond `dim` are left unchanged (partial RoPE). Because the
/// rotation angle grows with position, the dot product of a rotated query and
/// key depends only on their relative distance.
pub const RotaryEmbedding = struct {
    dim: usize,
    max_seq_len: usize,
    cos_cache: Tensor(f32), // [max_seq_len, dim/2]
    sin_cache: Tensor(f32), // [max_seq_len, dim/2]

    pub fn init(allocator: Allocator, dim: usize, max_seq_len: usize) !RotaryEmbedding {
        var cos_cache = try Tensor(f32).init(allocator, &[_]usize{ max_seq_len, dim / 2 });
        errdefer cos_cache.deinit();
        var sin_cache = try Tensor(f32).init(allocator, &[_]usize{ max_seq_len, dim / 2 });
        errdefer sin_cache.deinit();

        // Precompute cos and sin values once; apply() only looks them up.
        const base: f32 = 10000.0;
        for (0..max_seq_len) |pos| {
            for (0..dim / 2) |i| {
                const freq = 1.0 / std.math.pow(f32, base, @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim)));
                const angle = @as(f32, @floatFromInt(pos)) * freq;
                cos_cache.data[pos * (dim / 2) + i] = @cos(angle);
                sin_cache.data[pos * (dim / 2) + i] = @sin(angle);
            }
        }
        return .{ .dim = dim, .max_seq_len = max_seq_len, .cos_cache = cos_cache, .sin_cache = sin_cache };
    }

    pub fn deinit(self: *RotaryEmbedding) void {
        self.cos_cache.deinit();
        self.sin_cache.deinit();
    }

    /// Rotate x in place. x has shape [batch, seq_len, n_heads, head_dim];
    /// token t sits at absolute position `pos + t`.
    pub fn apply(self: *const RotaryEmbedding, x: *Tensor(f32), pos: usize) !void {
        if (x.shape.len != 4) return error.InvalidShape;
        const batch = x.shape[0];
        const seq_len = x.shape[1];
        const n_heads = x.shape[2];
        const head_dim = x.shape[3];
        const rotary_dim = @min(self.dim, head_dim);
        const half = self.dim / 2;

        for (0..seq_len) |t| {
            const actual_pos = pos + t;
            if (actual_pos >= self.max_seq_len) return error.SequenceTooLong;
            for (0..rotary_dim / 2) |i| {
                const c = self.cos_cache.data[actual_pos * half + i];
                const s = self.sin_cache.data[actual_pos * half + i];
                for (0..batch) |b| {
                    for (0..n_heads) |h| {
                        const base_idx = ((b * seq_len + t) * n_heads + h) * head_dim + 2 * i;
                        const x0 = x.data[base_idx];
                        const x1 = x.data[base_idx + 1];
                        x.data[base_idx] = x0 * c - x1 * s;
                        x.data[base_idx + 1] = x0 * s + x1 * c;
                    }
                }
            }
        }
    }
};

/// GPT-J model
pub const GPTJModel = struct {
    config: GPTJConfig,
    inner: decoder.Model,

    pub fn init(allocator: Allocator, config: GPTJConfig) !GPTJModel {
        return .{ .config = config, .inner = try decoder.Model.init(allocator, config.toSpec(), 42) };
    }

    pub fn deinit(self: *GPTJModel) void {
        self.inner.deinit();
    }

    /// Logits of shape [seq_len, vocab_size].
    pub fn forward(self: *GPTJModel, input_ids: []const u32) !Tensor(f32) {
        return self.inner.forward(input_ids);
    }

    pub fn generate(self: *GPTJModel, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        return self.inner.generate(prompt, max_length, temperature);
    }

    pub fn parameterCount(self: *const GPTJModel) u64 {
        return self.inner.parameterCount();
    }
};

// Educational utilities
pub const GPTJUtils = struct {
    pub fn printModelInfo(config: GPTJConfig) void {
        std.debug.print("=== GPT-J Model Configuration ===\n", .{});
        std.debug.print("Vocabulary Size: {}\n", .{config.vocab_size});
        std.debug.print("Context Length: {}\n", .{config.n_ctx});
        std.debug.print("Hidden Dimensions: {}\n", .{config.n_embd});
        std.debug.print("Attention Heads: {}\n", .{config.n_head});
        std.debug.print("Transformer Layers: {}\n", .{config.n_layer});
        std.debug.print("Rotary Dimensions: {}\n", .{config.rotary_dim});
        std.debug.print("Parallel Residual: {}\n", .{config.use_parallel_residual});
        std.debug.print("Total Parameters: ~{d:.1}M\n", .{@as(f64, @floatFromInt(calculateParameters(config))) / 1_000_000.0});
        std.debug.print("================================\n", .{});
    }

    pub fn calculateParameters(config: GPTJConfig) u64 {
        return config.toSpec().parameterCount();
    }
};
