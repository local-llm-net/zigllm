//! Models: a configurable decoder-only transformer
//!
//! GPT-2, GPT-J, GPT-NeoX, BLOOM, Falcon, Mistral, Qwen and Phi are all
//! decoder-only transformers. They differ in a handful of design choices, not
//! in their overall shape:
//!
//! | Choice                | Options used in this repository                    |
//! |-----------------------|----------------------------------------------------|
//! | Normalisation         | LayerNorm (GPT-2, BLOOM, Falcon) or RMSNorm (Qwen) |
//! | Position information  | learned table (GPT-2), RoPE, partial RoPE, ALiBi   |
//! | Key/value heads       | one per query head (MHA), groups (GQA), one (MQA)  |
//! | Attention span        | full causal, or a sliding window (Mistral)         |
//! | Feed-forward network  | GELU MLP, ReLU MLP, or gated SwiGLU                |
//! | Residual layout       | sequential (attn then MLP) or parallel (GPT-J)     |
//! | Bias terms, tying     | per architecture                                   |
//!
//! This file implements the shared forward pass once, driven by a `Spec`. Each
//! architecture file translates its own configuration into a `Spec`, so the
//! interesting part of every architecture is visible as a short list of choices.
//!
//! The implementation favours clarity over speed: one sequence at a time, plain
//! loops, no KV cache, and weights initialised from a seeded PRNG (no
//! checkpoint loading). It is a reference for *how* the pieces fit together.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Tensor = @import("../foundation/tensor.zig").Tensor;

pub const Norm = enum { layer_norm, rms_norm };
pub const Positional = enum { learned, rope, alibi };
pub const Mlp = enum { gelu, relu, swiglu };
pub const Residual = enum { sequential, parallel };

pub const Error = error{
    InvalidSpec,
    EmptyInput,
    SequenceTooLong,
    TokenOutOfRange,
} || Allocator.Error;

/// The architectural choices that define a decoder-only transformer.
pub const Spec = struct {
    vocab_size: usize,
    d_model: usize,
    n_heads: usize,
    /// Key/value heads: equal to n_heads for multi-head attention, 1 for
    /// multi-query attention, anything in between for grouped-query attention.
    n_kv_heads: usize,
    n_layers: usize,
    d_ff: usize,
    max_seq_len: usize,

    norm: Norm = .layer_norm,
    norm_eps: f32 = 1e-5,
    /// BLOOM normalises the token embeddings before the first layer.
    embedding_norm: bool = false,

    positional: Positional = .rope,
    rope_theta: f32 = 10000.0,
    /// Number of dimensions per head that RoPE rotates. null means the whole
    /// head (LLaMA, Mistral); GPT-J, GPT-NeoX and Phi rotate only a part.
    rotary_dim: ?usize = null,
    /// Linear RoPE scaling: positions are divided by this factor.
    rope_scale: f32 = 1.0,

    /// Each query attends to at most this many most recent positions.
    sliding_window: ?usize = null,

    mlp: Mlp = .gelu,
    residual: Residual = .sequential,
    /// For parallel residuals: GPT-NeoX and Falcon-40B normalise the input
    /// separately for attention and MLP; GPT-J and Falcon-7B share one norm.
    parallel_separate_norms: bool = false,

    qkv_bias: bool = false,
    out_bias: bool = false,
    mlp_bias: bool = false,
    /// Reuse the token embedding matrix as the output projection.
    tie_embeddings: bool = false,

    pub fn headDim(self: Spec) usize {
        return self.d_model / self.n_heads;
    }

    pub fn kvDim(self: Spec) usize {
        return self.n_kv_heads * self.headDim();
    }

    pub fn rotaryDim(self: Spec) usize {
        return @min(self.rotary_dim orelse self.headDim(), self.headDim());
    }

    fn normsPerLayer(self: Spec) usize {
        return switch (self.residual) {
            .sequential => 2,
            .parallel => if (self.parallel_separate_norms) 2 else 1,
        };
    }

    fn normParams(self: Spec) usize {
        return switch (self.norm) {
            .layer_norm => 2 * self.d_model, // scale and shift
            .rms_norm => self.d_model, // scale only
        };
    }

    pub fn validate(self: Spec) Error!void {
        if (self.vocab_size == 0 or self.d_model == 0 or self.n_layers == 0 or self.d_ff == 0 or self.max_seq_len == 0) return error.InvalidSpec;
        if (self.n_heads == 0 or self.d_model % self.n_heads != 0) return error.InvalidSpec;
        if (self.n_kv_heads == 0 or self.n_heads % self.n_kv_heads != 0) return error.InvalidSpec;
        if (self.positional == .rope and self.rotaryDim() % 2 != 0) return error.InvalidSpec;
    }

    /// Exact number of trainable parameters for this specification.
    pub fn parameterCount(self: Spec) u64 {
        const d: u64 = self.d_model;
        const kv: u64 = self.kvDim();
        const ff: u64 = self.d_ff;

        var per_layer: u64 = 0;
        per_layer += d * d + 2 * d * kv + d * d; // Q, K, V, O projections
        if (self.qkv_bias) per_layer += d + 2 * kv;
        if (self.out_bias) per_layer += d;
        per_layer += switch (self.mlp) {
            .gelu, .relu => 2 * d * ff,
            .swiglu => 3 * d * ff, // gate, up and down projections
        };
        if (self.mlp_bias) per_layer += switch (self.mlp) {
            .gelu, .relu => ff + d,
            .swiglu => 2 * ff + d,
        };
        per_layer += self.normsPerLayer() * self.normParams();

        var total: u64 = @as(u64, self.vocab_size) * d; // token embeddings
        if (self.positional == .learned) total += @as(u64, self.max_seq_len) * d;
        if (self.embedding_norm) total += self.normParams();
        total += per_layer * self.n_layers;
        total += self.normParams(); // final norm
        if (!self.tie_embeddings) total += @as(u64, self.vocab_size) * d; // output projection
        return total;
    }
};

/// ALiBi head slopes, as defined in "Train Short, Test Long" (Press et al.).
///
/// For n heads (n a power of two) the slopes form the geometric sequence
/// 2^(-8/n), 2^(-16/n), ..., 2^(-8). Other head counts take the slopes of the
/// nearest lower power of two and fill the rest from the next power of two.
pub fn alibiSlopes(allocator: Allocator, n_heads: usize) Allocator.Error![]f32 {
    const slopes = try allocator.alloc(f32, n_heads);
    if (n_heads == 0) return slopes;
    const closest = std.math.floorPowerOfTwo(usize, n_heads);
    for (0..closest) |i| {
        slopes[i] = geometricSlope(closest, i);
    }
    var extra: usize = 0;
    while (closest + extra < n_heads) : (extra += 1) {
        slopes[closest + extra] = geometricSlope(2 * closest, 2 * extra);
    }
    return slopes;
}

fn geometricSlope(n: usize, i: usize) f32 {
    const exponent = -8.0 * @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(n));
    return std.math.pow(f32, 2.0, exponent);
}

/// Rotate one head vector in place with rotary position embeddings.
///
/// Dimensions are rotated in adjacent pairs (x[2i], x[2i+1]) by the angle
/// pos * theta^(-2i/rotary_dim). Only the first `rotary_dim` dimensions are
/// rotated; the rest pass through unchanged (partial RoPE). At position 0 the
/// angle is 0, so RoPE leaves the vector unchanged.
pub fn applyRope(x: []f32, pos: f32, rotary_dim: usize, theta: f32) void {
    var i: usize = 0;
    while (i + 1 < rotary_dim and i + 1 < x.len) : (i += 2) {
        const freq = std.math.pow(f32, theta, -@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(rotary_dim)));
        const angle = pos * freq;
        const c = @cos(angle);
        const s = @sin(angle);
        const x0 = x[i];
        const x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

fn gelu(x: f32) f32 {
    // tanh approximation used by GPT-2 ("gelu_new")
    const k: f32 = 0.7978845608; // sqrt(2 / pi)
    return 0.5 * x * (1.0 + std.math.tanh(k * (x + 0.044715 * x * x * x)));
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

const NormWeights = struct {
    scale: []f32,
    shift: ?[]f32,

    fn init(allocator: Allocator, spec: Spec) Allocator.Error!NormWeights {
        const scale = try allocator.alloc(f32, spec.d_model);
        @memset(scale, 1.0);
        var shift: ?[]f32 = null;
        if (spec.norm == .layer_norm) {
            shift = try allocator.alloc(f32, spec.d_model);
            @memset(shift.?, 0.0);
        }
        return .{ .scale = scale, .shift = shift };
    }

    fn deinit(self: NormWeights, allocator: Allocator) void {
        allocator.free(self.scale);
        if (self.shift) |s| allocator.free(s);
    }

    /// Normalise every row of `x` ([rows, d]) into `out`.
    fn apply(self: NormWeights, spec: Spec, x: []const f32, out: []f32) void {
        const d = spec.d_model;
        var r: usize = 0;
        while (r * d < x.len) : (r += 1) {
            const row = x[r * d .. (r + 1) * d];
            const dst = out[r * d .. (r + 1) * d];
            switch (spec.norm) {
                .layer_norm => {
                    var mean: f32 = 0;
                    for (row) |v| mean += v;
                    mean /= @floatFromInt(d);
                    var variance: f32 = 0;
                    for (row) |v| variance += (v - mean) * (v - mean);
                    variance /= @floatFromInt(d);
                    const inv = 1.0 / @sqrt(variance + spec.norm_eps);
                    for (dst, row, 0..) |*o, v, i| o.* = (v - mean) * inv * self.scale[i] + self.shift.?[i];
                },
                .rms_norm => {
                    var mean_sq: f32 = 0;
                    for (row) |v| mean_sq += v * v;
                    mean_sq /= @floatFromInt(d);
                    const inv = 1.0 / @sqrt(mean_sq + spec.norm_eps);
                    for (dst, row, 0..) |*o, v, i| o.* = v * inv * self.scale[i];
                },
            }
        }
    }
};

/// A dense projection y = x W (+ b), with W stored row-major as [in, out].
const Linear = struct {
    weight: []f32,
    bias: ?[]f32,
    in: usize,
    out: usize,

    fn init(allocator: Allocator, rng: std.Random, in: usize, out: usize, with_bias: bool) Allocator.Error!Linear {
        const weight = try allocator.alloc(f32, in * out);
        for (weight) |*w| w.* = rng.floatNorm(f32) * 0.02; // GPT-2 style init
        var bias: ?[]f32 = null;
        if (with_bias) {
            bias = try allocator.alloc(f32, out);
            @memset(bias.?, 0.0);
        }
        return .{ .weight = weight, .bias = bias, .in = in, .out = out };
    }

    fn deinit(self: Linear, allocator: Allocator) void {
        allocator.free(self.weight);
        if (self.bias) |b| allocator.free(b);
    }

    /// x: [rows, in] -> y: [rows, out]
    fn forward(self: Linear, x: []const f32, y: []f32) void {
        const rows = x.len / self.in;
        for (0..rows) |r| {
            const dst = y[r * self.out .. (r + 1) * self.out];
            if (self.bias) |b| @memcpy(dst, b) else @memset(dst, 0.0);
            for (0..self.in) |k| {
                const a = x[r * self.in + k];
                const w_row = self.weight[k * self.out .. (k + 1) * self.out];
                for (dst, w_row) |*o, w| o.* += a * w;
            }
        }
    }
};

const Layer = struct {
    norm1: NormWeights,
    norm2: ?NormWeights,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    up: Linear,
    gate: ?Linear,
    down: Linear,

    fn init(allocator: Allocator, rng: std.Random, spec: Spec) Allocator.Error!Layer {
        const d = spec.d_model;
        return .{
            .norm1 = try NormWeights.init(allocator, spec),
            .norm2 = if (spec.normsPerLayer() == 2) try NormWeights.init(allocator, spec) else null,
            .q = try Linear.init(allocator, rng, d, d, spec.qkv_bias),
            .k = try Linear.init(allocator, rng, d, spec.kvDim(), spec.qkv_bias),
            .v = try Linear.init(allocator, rng, d, spec.kvDim(), spec.qkv_bias),
            .o = try Linear.init(allocator, rng, d, d, spec.out_bias),
            .up = try Linear.init(allocator, rng, d, spec.d_ff, spec.mlp_bias),
            .gate = if (spec.mlp == .swiglu) try Linear.init(allocator, rng, d, spec.d_ff, spec.mlp_bias) else null,
            .down = try Linear.init(allocator, rng, spec.d_ff, d, spec.mlp_bias),
        };
    }

    fn deinit(self: Layer, allocator: Allocator) void {
        self.norm1.deinit(allocator);
        if (self.norm2) |n| n.deinit(allocator);
        self.q.deinit(allocator);
        self.k.deinit(allocator);
        self.v.deinit(allocator);
        self.o.deinit(allocator);
        self.up.deinit(allocator);
        if (self.gate) |g| g.deinit(allocator);
        self.down.deinit(allocator);
    }
};

/// A decoder-only transformer with randomly initialised weights.
pub const Model = struct {
    allocator: Allocator,
    spec: Spec,
    token_embedding: []f32, // [vocab_size, d_model]
    position_embedding: ?[]f32, // [max_seq_len, d_model], learned positions only
    embedding_norm: ?NormWeights,
    layers: []Layer,
    final_norm: NormWeights,
    lm_head: ?Linear, // null when tied to token_embedding
    alibi_slopes: ?[]f32,
    prng: std.Random.DefaultPrng,

    pub fn init(allocator: Allocator, spec: Spec, seed: u64) Error!Model {
        try spec.validate();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const d = spec.d_model;

        const token_embedding = try allocator.alloc(f32, spec.vocab_size * d);
        errdefer allocator.free(token_embedding);
        for (token_embedding) |*w| w.* = rng.floatNorm(f32) * 0.02;

        var position_embedding: ?[]f32 = null;
        if (spec.positional == .learned) {
            position_embedding = try allocator.alloc(f32, spec.max_seq_len * d);
            for (position_embedding.?) |*w| w.* = rng.floatNorm(f32) * 0.01;
        }
        errdefer if (position_embedding) |p| allocator.free(p);

        const embedding_norm: ?NormWeights = if (spec.embedding_norm) try NormWeights.init(allocator, spec) else null;
        errdefer if (embedding_norm) |n| n.deinit(allocator);

        const layers = try allocator.alloc(Layer, spec.n_layers);
        errdefer allocator.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |l| l.deinit(allocator);
        for (layers) |*layer| {
            layer.* = try Layer.init(allocator, rng, spec);
            built += 1;
        }

        const final_norm = try NormWeights.init(allocator, spec);
        errdefer final_norm.deinit(allocator);

        const lm_head: ?Linear = if (spec.tie_embeddings) null else try Linear.init(allocator, rng, d, spec.vocab_size, false);
        errdefer if (lm_head) |h| h.deinit(allocator);

        const alibi_slopes: ?[]f32 = if (spec.positional == .alibi) try alibiSlopes(allocator, spec.n_heads) else null;

        return .{
            .allocator = allocator,
            .spec = spec,
            .token_embedding = token_embedding,
            .position_embedding = position_embedding,
            .embedding_norm = embedding_norm,
            .layers = layers,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .alibi_slopes = alibi_slopes,
            .prng = prng,
        };
    }

    pub fn deinit(self: *Model) void {
        const a = self.allocator;
        a.free(self.token_embedding);
        if (self.position_embedding) |p| a.free(p);
        if (self.embedding_norm) |n| n.deinit(a);
        for (self.layers) |l| l.deinit(a);
        a.free(self.layers);
        self.final_norm.deinit(a);
        if (self.lm_head) |h| h.deinit(a);
        if (self.alibi_slopes) |s| a.free(s);
    }

    pub fn parameterCount(self: *const Model) u64 {
        return self.spec.parameterCount();
    }

    /// Run the model over one sequence of token IDs.
    ///
    /// Returns logits of shape [seq_len, vocab_size]: row t scores every
    /// possible next token after reading tokens 0..t.
    pub fn forward(self: *Model, tokens: []const u32) !Tensor(f32) {
        const spec = self.spec;
        const seq = tokens.len;
        if (seq == 0) return error.EmptyInput;
        if (seq > spec.max_seq_len) return error.SequenceTooLong;
        const d = spec.d_model;
        const a = self.allocator;

        // 1. Embeddings: look up each token's row (plus a learned position row).
        const h = try a.alloc(f32, seq * d);
        defer a.free(h);
        for (tokens, 0..) |tok, t| {
            if (tok >= spec.vocab_size) return error.TokenOutOfRange;
            @memcpy(h[t * d .. (t + 1) * d], self.token_embedding[tok * d .. (tok + 1) * d]);
            if (self.position_embedding) |pe| {
                for (h[t * d .. (t + 1) * d], pe[t * d .. (t + 1) * d]) |*x, p| x.* += p;
            }
        }
        if (self.embedding_norm) |n| n.apply(spec, h, h);

        // Scratch buffers reused by every layer.
        const normed = try a.alloc(f32, seq * d);
        defer a.free(normed);
        const normed2 = try a.alloc(f32, seq * d);
        defer a.free(normed2);
        const attn_out = try a.alloc(f32, seq * d);
        defer a.free(attn_out);
        const mlp_out = try a.alloc(f32, seq * d);
        defer a.free(mlp_out);

        // 2. Transformer layers.
        for (self.layers) |layer| {
            switch (spec.residual) {
                .sequential => {
                    // h = h + Attn(Norm1(h)); h = h + MLP(Norm2(h))
                    layer.norm1.apply(spec, h, normed);
                    try self.attention(layer, normed, attn_out);
                    for (h, attn_out) |*x, y| x.* += y;
                    layer.norm2.?.apply(spec, h, normed);
                    try self.feedForward(layer, normed, mlp_out);
                    for (h, mlp_out) |*x, y| x.* += y;
                },
                .parallel => {
                    // h = h + Attn(Norm1(h)) + MLP(Norm2(h)); both read the same input
                    layer.norm1.apply(spec, h, normed);
                    const mlp_in = if (layer.norm2) |n2| blk: {
                        n2.apply(spec, h, normed2);
                        break :blk normed2;
                    } else normed;
                    try self.attention(layer, normed, attn_out);
                    try self.feedForward(layer, mlp_in, mlp_out);
                    for (h, attn_out, mlp_out) |*x, y, z| x.* += y + z;
                },
            }
        }

        // 3. Final norm and projection to vocabulary logits.
        self.final_norm.apply(spec, h, normed);
        var logits = try Tensor(f32).init(a, &[_]usize{ seq, spec.vocab_size });
        errdefer logits.deinit();
        if (self.lm_head) |head| {
            head.forward(normed, logits.data);
        } else {
            // Tied embeddings: logit[v] = dot(hidden, embedding[v])
            for (0..seq) |t| {
                const hid = normed[t * d .. (t + 1) * d];
                for (0..spec.vocab_size) |v| {
                    var sum: f32 = 0;
                    for (hid, self.token_embedding[v * d .. (v + 1) * d]) |x, e| sum += x * e;
                    logits.data[t * spec.vocab_size + v] = sum;
                }
            }
        }
        return logits;
    }

    /// Causal self-attention for one layer. x and out are [seq, d_model].
    fn attention(self: *Model, layer: Layer, x: []const f32, out: []f32) Allocator.Error!void {
        const spec = self.spec;
        const a = self.allocator;
        const d = spec.d_model;
        const seq = x.len / d;
        const hd = spec.headDim();
        const kv_dim = spec.kvDim();
        const group = spec.n_heads / spec.n_kv_heads; // query heads per key/value head

        const q = try a.alloc(f32, seq * d);
        defer a.free(q);
        const k = try a.alloc(f32, seq * kv_dim);
        defer a.free(k);
        const v = try a.alloc(f32, seq * kv_dim);
        defer a.free(v);
        const ctx = try a.alloc(f32, seq * d);
        defer a.free(ctx);
        const scores = try a.alloc(f32, seq);
        defer a.free(scores);

        layer.q.forward(x, q);
        layer.k.forward(x, k);
        layer.v.forward(x, v);

        if (spec.positional == .rope) {
            const rd = spec.rotaryDim();
            for (0..seq) |t| {
                const pos = @as(f32, @floatFromInt(t)) / spec.rope_scale;
                for (0..spec.n_heads) |hh| applyRope(q[t * d + hh * hd ..][0..hd], pos, rd, spec.rope_theta);
                for (0..spec.n_kv_heads) |hh| applyRope(k[t * kv_dim + hh * hd ..][0..hd], pos, rd, spec.rope_theta);
            }
        }

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        for (0..spec.n_heads) |head| {
            const kv_head = head / group;
            for (0..seq) |i| {
                // Causal: position i sees positions 0..i, or only the last
                // `sliding_window` of them.
                const first = if (spec.sliding_window) |w| (if (i + 1 > w) i + 1 - w else 0) else 0;
                const qi = q[i * d + head * hd ..][0..hd];
                var max_score = -std.math.inf(f32);
                for (first..i + 1) |j| {
                    const kj = k[j * kv_dim + kv_head * hd ..][0..hd];
                    var s: f32 = 0;
                    for (qi, kj) |qa, kb| s += qa * kb;
                    s *= scale;
                    if (self.alibi_slopes) |slopes| s -= slopes[head] * @as(f32, @floatFromInt(i - j));
                    scores[j] = s;
                    max_score = @max(max_score, s);
                }
                var denom: f32 = 0;
                for (first..i + 1) |j| {
                    scores[j] = @exp(scores[j] - max_score);
                    denom += scores[j];
                }
                const ci = ctx[i * d + head * hd ..][0..hd];
                @memset(ci, 0.0);
                for (first..i + 1) |j| {
                    const w = scores[j] / denom;
                    const vj = v[j * kv_dim + kv_head * hd ..][0..hd];
                    for (ci, vj) |*c, val| c.* += w * val;
                }
            }
        }
        layer.o.forward(ctx, out);
    }

    /// Position-wise feed-forward network. x and out are [seq, d_model].
    fn feedForward(self: *Model, layer: Layer, x: []const f32, out: []f32) Allocator.Error!void {
        const a = self.allocator;
        const seq = x.len / self.spec.d_model;
        const hidden = try a.alloc(f32, seq * self.spec.d_ff);
        defer a.free(hidden);
        layer.up.forward(x, hidden);
        switch (self.spec.mlp) {
            .gelu => for (hidden) |*hv| {
                hv.* = gelu(hv.*);
            },
            .relu => for (hidden) |*hv| {
                hv.* = @max(hv.*, 0.0);
            },
            .swiglu => {
                // SwiGLU: down(silu(gate(x)) * up(x))
                const gate = try a.alloc(f32, hidden.len);
                defer a.free(gate);
                layer.gate.?.forward(x, gate);
                for (hidden, gate) |*hv, g| hv.* *= silu(g);
            },
        }
        layer.down.forward(hidden, out);
    }

    /// Autoregressive generation.
    ///
    /// Returns `max_length` tokens: the prompt followed by generated tokens,
    /// allocated with the model's allocator. temperature <= 0 picks the most
    /// likely token (greedy); otherwise tokens are sampled from
    /// softmax(logits / temperature) using the model's seeded PRNG.
    pub fn generate(self: *Model, prompt: []const u32, max_length: usize, temperature: f32) ![]u32 {
        if (prompt.len == 0) return error.EmptyInput;
        if (max_length > self.spec.max_seq_len) return error.SequenceTooLong;
        const out = try self.allocator.alloc(u32, @max(max_length, prompt.len));
        errdefer self.allocator.free(out);
        @memcpy(out[0..prompt.len], prompt);

        var len = prompt.len;
        while (len < max_length) : (len += 1) {
            var logits = try self.forward(out[0..len]);
            defer logits.deinit();
            const vocab = self.spec.vocab_size;
            const last = logits.data[(len - 1) * vocab ..][0..vocab];
            out[len] = self.pick(last, temperature);
        }
        return out[0..@max(max_length, prompt.len)];
    }

    fn pick(self: *Model, logits: []f32, temperature: f32) u32 {
        const best = std.mem.indexOfMax(f32, logits);
        if (temperature <= 0) return @intCast(best);
        const max_logit = logits[best];
        var total: f32 = 0;
        for (logits) |*l| {
            l.* = @exp((l.* - max_logit) / temperature);
            total += l.*;
        }
        var r = self.prng.random().float(f32) * total;
        for (logits, 0..) |p, i| {
            if (r < p) return @intCast(i);
            r -= p;
        }
        return @intCast(logits.len - 1);
    }
};

// ---------------------------------------------------------------- tests

const testing = std.testing;

fn tinySpec() Spec {
    return .{ .vocab_size = 32, .d_model = 16, .n_heads = 4, .n_kv_heads = 4, .n_layers = 2, .d_ff = 32, .max_seq_len = 16 };
}

test "decoder: forward returns [seq_len, vocab_size] finite logits" {
    var model = try Model.init(testing.allocator, tinySpec(), 1);
    defer model.deinit();
    var logits = try model.forward(&[_]u32{ 1, 2, 3 });
    defer logits.deinit();
    try testing.expectEqualSlices(usize, &[_]usize{ 3, 32 }, logits.shape);
    for (logits.data) |v| try testing.expect(std.math.isFinite(v));
}

test "decoder: causal masking means later tokens do not change earlier logits" {
    const variants = [_]Spec{
        tinySpec(),
        blk: {
            var s = tinySpec();
            s.positional = .alibi;
            s.residual = .parallel;
            break :blk s;
        },
        blk: {
            var s = tinySpec();
            s.n_kv_heads = 2;
            s.norm = .rms_norm;
            s.mlp = .swiglu;
            s.sliding_window = 2;
            break :blk s;
        },
    };
    for (variants) |spec| {
        var model = try Model.init(testing.allocator, spec, 7);
        defer model.deinit();
        var short = try model.forward(&[_]u32{ 5, 6 });
        defer short.deinit();
        var long = try model.forward(&[_]u32{ 5, 6, 7, 8 });
        defer long.deinit();
        for (short.data, long.data[0..short.data.len]) |x, y| try testing.expectApproxEqAbs(x, y, 1e-5);
    }
}

test "decoder: parameter count matches allocated weights" {
    var spec = tinySpec();
    spec.qkv_bias = true;
    spec.out_bias = true;
    spec.mlp_bias = true;
    spec.positional = .learned;
    var model = try Model.init(testing.allocator, spec, 3);
    defer model.deinit();
    var counted: u64 = model.token_embedding.len + model.position_embedding.?.len;
    for (model.layers) |l| {
        counted += l.norm1.scale.len + l.norm1.shift.?.len + l.norm2.?.scale.len + l.norm2.?.shift.?.len;
        for ([_]Linear{ l.q, l.k, l.v, l.o, l.up, l.down }) |lin| counted += lin.weight.len + lin.bias.?.len;
    }
    counted += model.final_norm.scale.len + model.final_norm.shift.?.len + model.lm_head.?.weight.len;
    try testing.expectEqual(counted, spec.parameterCount());
}

test "decoder: ALiBi slopes follow the paper" {
    const slopes = try alibiSlopes(testing.allocator, 8);
    defer testing.allocator.free(slopes);
    // n = 8: 2^-1, 2^-2, ..., 2^-8
    for (slopes, 0..) |s, i| try testing.expectApproxEqAbs(std.math.pow(f32, 2.0, -@as(f32, @floatFromInt(i + 1))), s, 1e-6);
}

test "decoder: RoPE is the identity at position 0 and preserves length" {
    var x = [_]f32{ 1, 2, 3, 4 };
    applyRope(&x, 0, 4, 10000.0);
    try testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &x);
    applyRope(&x, 5, 4, 10000.0);
    var norm: f32 = 0;
    for (x) |v| norm += v * v;
    try testing.expectApproxEqAbs(@as(f32, 30.0), norm, 1e-4);
}

test "decoder: greedy generation is deterministic and keeps the prompt" {
    var model = try Model.init(testing.allocator, tinySpec(), 11);
    defer model.deinit();
    const a = try model.generate(&[_]u32{ 1, 2 }, 6, 0);
    defer testing.allocator.free(a);
    const b = try model.generate(&[_]u32{ 1, 2 }, 6, 0);
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(u32, a, b);
    try testing.expectEqual(@as(usize, 6), a.len);
    try testing.expectEqualSlices(u32, &[_]u32{ 1, 2 }, a[0..2]);
}
