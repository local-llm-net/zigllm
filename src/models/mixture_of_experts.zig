// Mixture of Experts (MoE) Model Implementation
// Advanced sparse neural network architecture for efficient scaling
//
// MoE enables models to scale to trillions of parameters while keeping computational
// cost manageable by routing tokens to specialized expert networks.
//
// Key features:
// 1. Sparse activation - only a subset of experts process each token
// 2. Expert routing with learned gating networks
// 3. Load balancing to prevent expert collapse
// 4. Support for different expert types (FFN, Attention, Hybrid)
// 5. Efficient batching and parallelization strategies
// 6. Advanced routing algorithms (Top-K, Switch, GLaM, PaLM)

const std = @import("std");
const Tensor = @import("../foundation/tensor.zig").Tensor;
const activations = @import("../neural_primitives/activations.zig");
const normalization = @import("../neural_primitives/normalization.zig");

// Expert Types
pub const ExpertType = enum {
    feed_forward, // Standard FFN expert
    attention, // Attention-based expert
    hybrid, // Combined attention + FFN expert
    custom, // User-defined expert

    pub fn toString(self: ExpertType) []const u8 {
        return switch (self) {
            .feed_forward => "Feed-Forward",
            .attention => "Attention",
            .hybrid => "Hybrid",
            .custom => "Custom",
        };
    }
};

// Routing Algorithm Types
pub const RoutingAlgorithm = enum {
    top_k, // Standard Top-K routing (original MoE)
    switch_routing, // Switch Transformer routing
    expert_choice, // Expert Choice routing (GLaM)
    hash_routing, // Hash-based routing (BASE layers)
    learned_routing, // Fully learned routing

    pub fn getDescription(self: RoutingAlgorithm) []const u8 {
        return switch (self) {
            .top_k => "Routes each token to top-K experts based on gating scores",
            .switch_routing => "Routes each token to exactly one expert (Switch Transformer)",
            .expert_choice => "Experts choose which tokens to process (GLaM style)",
            .hash_routing => "Deterministic hash-based routing for consistency",
            .learned_routing => "Fully learned routing with gradient-based optimization",
        };
    }
};

// MoE Configuration
pub const MoEConfig = struct {
    num_experts: u32,
    expert_capacity: u32, // Maximum tokens per expert
    top_k: u32 = 2, // Number of experts per token
    expert_type: ExpertType = .feed_forward,
    routing_algorithm: RoutingAlgorithm = .top_k,

    // Architecture parameters
    hidden_size: u32,
    expert_hidden_size: u32, // Hidden size within each expert

    // Load balancing
    load_balancing_weight: f32 = 0.01,
    z_loss_weight: f32 = 0.001,

    // Dropout and regularization
    expert_dropout: f32 = 0.0,
    router_dropout: f32 = 0.0,

    // Performance optimizations
    use_sparse_gradients: bool = true,
    use_expert_parallelism: bool = true,

    pub fn switchTransformer(hidden_size: u32, num_experts: u32) MoEConfig {
        return MoEConfig{
            .num_experts = num_experts,
            .expert_capacity = 0, // Dynamic capacity
            .top_k = 1, // Switch routing
            .expert_type = .feed_forward,
            .routing_algorithm = .switch_routing,
            .hidden_size = hidden_size,
            .expert_hidden_size = hidden_size * 4, // Standard 4x expansion
            .load_balancing_weight = 0.01,
        };
    }

    pub fn glam(hidden_size: u32, num_experts: u32) MoEConfig {
        return MoEConfig{
            .num_experts = num_experts,
            .expert_capacity = 0,
            .top_k = 2,
            .expert_type = .feed_forward,
            .routing_algorithm = .expert_choice,
            .hidden_size = hidden_size,
            .expert_hidden_size = hidden_size * 4,
            .load_balancing_weight = 0.001,
        };
    }
};

const Tensor2 = Tensor(f32);

// ---------------------------------------------------------------------------
// Small tensor helpers used by the experts and the router. All tensors here
// are 2-D [rows, cols] f32 tensors in row-major order.
// ---------------------------------------------------------------------------

/// Random [rows, cols] weight matrix with Xavier/Glorot-uniform scaling,
/// drawn from a seeded PRNG so models are reproducible.
fn randomMatrix(allocator: std.mem.Allocator, rng: std.Random, rows: usize, cols: usize) !Tensor2 {
    const t = try Tensor2.init(allocator, &[_]usize{ rows, cols });
    const limit = @sqrt(6.0 / @as(f32, @floatFromInt(rows + cols)));
    for (t.data) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * limit;
    return t;
}

/// Transpose of a 2-D tensor.
fn transpose(allocator: std.mem.Allocator, t: Tensor2) !Tensor2 {
    const rows = t.shape[0];
    const cols = t.shape[1];
    const out = try Tensor2.init(allocator, &[_]usize{ cols, rows });
    for (0..rows) |i| {
        for (0..cols) |j| out.data[j * rows + i] = t.data[i * cols + j];
    }
    return out;
}

/// Numerically stable softmax over each row of a 2-D tensor.
fn softmaxRows(allocator: std.mem.Allocator, t: Tensor2) !Tensor2 {
    const rows = t.shape[0];
    const cols = t.shape[1];
    const out = try Tensor2.init(allocator, t.shape);
    for (0..rows) |i| {
        const row = t.data[i * cols ..][0..cols];
        const dst = out.data[i * cols ..][0..cols];
        var max_val: f32 = -std.math.inf(f32);
        for (row) |v| max_val = @max(max_val, v);
        var sum: f32 = 0.0;
        for (row, dst) |v, *d| {
            d.* = @exp(v - max_val);
            sum += d.*;
        }
        for (dst) |*d| d.* /= sum;
    }
    return out;
}

/// LayerNorm with learnable scale (gamma = 1) and shift (beta = 0) over the
/// hidden dimension, built on `normalization.layerNorm`.
pub const LayerNorm = struct {
    scale: Tensor2,
    shift: Tensor2,

    pub fn init(allocator: std.mem.Allocator, dim: usize) !LayerNorm {
        var scale = try Tensor2.init(allocator, &[_]usize{dim});
        errdefer scale.deinit();
        scale.fill(1.0);
        const shift = try Tensor2.init(allocator, &[_]usize{dim});
        return .{ .scale = scale, .shift = shift };
    }

    pub fn forward(self: *const LayerNorm, input: Tensor2, allocator: std.mem.Allocator) !Tensor2 {
        return normalization.layerNorm(f32, input, self.scale, self.shift, allocator);
    }

    pub fn deinit(self: *LayerNorm) void {
        self.scale.deinit();
        self.shift.deinit();
    }
};

// Expert Implementation
pub const Expert = struct {
    expert_type: ExpertType,
    expert_id: u32,

    // Feed-forward components
    w1: ?Tensor2 = null, // Gate projection [hidden, expert_hidden]
    w2: ?Tensor2 = null, // Output projection [expert_hidden, hidden]
    w3: ?Tensor2 = null, // Up projection [hidden, expert_hidden] (for SwiGLU)

    // Attention components (for attention experts)
    q_proj: ?Tensor2 = null,
    k_proj: ?Tensor2 = null,
    v_proj: ?Tensor2 = null,
    o_proj: ?Tensor2 = null,

    // Normalization
    layer_norm: ?LayerNorm = null,

    allocator: std.mem.Allocator,

    /// Create an expert with random weights. `expert_id` seeds the PRNG, so
    /// each expert starts different but the model is reproducible.
    pub fn init(allocator: std.mem.Allocator, config: MoEConfig, expert_id: u32) !Expert {
        var expert = Expert{
            .expert_type = config.expert_type,
            .expert_id = expert_id,
            .allocator = allocator,
        };
        errdefer expert.deinit();

        var prng = std.Random.DefaultPrng.init(0x5eed_0000 + @as(u64, expert_id));
        const rng = prng.random();
        const h: usize = config.hidden_size;
        const eh: usize = config.expert_hidden_size;

        switch (config.expert_type) {
            .feed_forward => {
                expert.w1 = try randomMatrix(allocator, rng, h, eh);
                expert.w2 = try randomMatrix(allocator, rng, eh, h);
                expert.w3 = try randomMatrix(allocator, rng, h, eh);
            },
            .attention => {
                expert.q_proj = try randomMatrix(allocator, rng, h, h);
                expert.k_proj = try randomMatrix(allocator, rng, h, h);
                expert.v_proj = try randomMatrix(allocator, rng, h, h);
                expert.o_proj = try randomMatrix(allocator, rng, h, h);
            },
            .hybrid => {
                // Combination of both (the FFN part uses SwiGLU, so it needs w3 too)
                expert.w1 = try randomMatrix(allocator, rng, h, eh);
                expert.w2 = try randomMatrix(allocator, rng, eh, h);
                expert.w3 = try randomMatrix(allocator, rng, h, eh);
                expert.q_proj = try randomMatrix(allocator, rng, h, h);
                expert.k_proj = try randomMatrix(allocator, rng, h, h);
                expert.v_proj = try randomMatrix(allocator, rng, h, h);
                expert.o_proj = try randomMatrix(allocator, rng, h, h);
            },
            .custom => {
                // User-defined expert - minimal setup: a single linear map back to hidden size
                expert.w1 = try randomMatrix(allocator, rng, h, h);
            },
        }

        expert.layer_norm = try LayerNorm.init(allocator, h);

        return expert;
    }

    /// Run the expert on `input` [tokens, hidden]; returns [tokens, hidden].
    pub fn forward(self: *Expert, input: Tensor2) !Tensor2 {
        switch (self.expert_type) {
            .feed_forward => return try self.forwardFFN(input),
            .attention => return try self.forwardAttention(input),
            .hybrid => return try self.forwardHybrid(input),
            .custom => return try self.forwardCustom(input),
        }
    }

    fn forwardFFN(self: *Expert, input: Tensor2) !Tensor2 {
        // SwiGLU: SwiGLU(x) = (Swish(xW1) ⊙ xW3) W2

        // Compute gate and input projections
        var gate_proj = try input.matmul(self.w1.?, self.allocator);
        defer gate_proj.deinit();

        var input_proj = try input.matmul(self.w3.?, self.allocator);
        defer input_proj.deinit();

        // Apply SiLU (Swish) activation to gate
        var gate_act = try activations.silu(f32, gate_proj, self.allocator);
        defer gate_act.deinit();

        // Element-wise multiplication
        var gated = try gate_act.elementWiseMultiply(input_proj, self.allocator);
        defer gated.deinit();

        // Output projection
        return try gated.matmul(self.w2.?, self.allocator);
    }

    fn forwardAttention(self: *Expert, input: Tensor2) !Tensor2 {
        // Simplified single-head attention for expert: softmax(QK^T / sqrt(d)) V
        var q = try input.matmul(self.q_proj.?, self.allocator);
        defer q.deinit();
        var k = try input.matmul(self.k_proj.?, self.allocator);
        defer k.deinit();
        var v = try input.matmul(self.v_proj.?, self.allocator);
        defer v.deinit();

        var k_t = try transpose(self.allocator, k);
        defer k_t.deinit();

        // Compute scaled attention scores Q @ K^T
        var scores = try q.matmul(k_t, self.allocator);
        defer scores.deinit();
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(q.shape[1])));
        for (scores.data) |*s_val| s_val.* *= scale;

        // Apply softmax over the key dimension
        var attn_weights = try softmaxRows(self.allocator, scores);
        defer attn_weights.deinit();

        // Apply attention to values
        var attn_output = try attn_weights.matmul(v, self.allocator);
        defer attn_output.deinit();

        // Output projection
        return try attn_output.matmul(self.o_proj.?, self.allocator);
    }

    fn forwardHybrid(self: *Expert, input: Tensor2) !Tensor2 {
        // Combine attention and FFN
        var attn_output = try self.forwardAttention(input);
        defer attn_output.deinit();

        // Add residual connection
        var attn_with_residual = try input.add(attn_output, self.allocator);
        defer attn_with_residual.deinit();

        // Apply layer norm
        var normed = try self.layer_norm.?.forward(attn_with_residual, self.allocator);
        defer normed.deinit();

        // Apply FFN
        var ffn_output = try self.forwardFFN(normed);
        defer ffn_output.deinit();

        // Final residual connection
        return try attn_with_residual.add(ffn_output, self.allocator);
    }

    fn forwardCustom(self: *Expert, input: Tensor2) !Tensor2 {
        // Simple custom expert - just a linear transformation
        return try input.matmul(self.w1.?, self.allocator);
    }

    pub fn deinit(self: *Expert) void {
        if (self.w1) |*w1| w1.deinit();
        if (self.w2) |*w2| w2.deinit();
        if (self.w3) |*w3| w3.deinit();
        if (self.q_proj) |*q| q.deinit();
        if (self.k_proj) |*k| k.deinit();
        if (self.v_proj) |*v| v.deinit();
        if (self.o_proj) |*o| o.deinit();
        if (self.layer_norm) |*ln| ln.deinit();
        self.* = .{ .expert_type = self.expert_type, .expert_id = self.expert_id, .allocator = self.allocator };
    }
};

// Gating Network
pub const GatingNetwork = struct {
    router_weights: Tensor2, // [hidden_size, num_experts]
    config: MoEConfig,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, config: MoEConfig) !GatingNetwork {
        var prng = std.Random.DefaultPrng.init(0x7011_7e2);
        return GatingNetwork{
            .router_weights = try randomMatrix(allocator, prng.random(), config.hidden_size, config.num_experts),
            .config = config,
            .allocator = allocator,
        };
    }

    /// Route each row (token) of `input` [tokens, hidden] to experts.
    pub fn forward(self: *GatingNetwork, input: Tensor2) !RoutingOutput {
        // Compute gating logits [tokens, num_experts]
        var logits = try input.matmul(self.router_weights, self.allocator);
        defer logits.deinit();

        return switch (self.config.routing_algorithm) {
            .top_k => try self.topKRouting(logits),
            .switch_routing => try self.switchRouting(logits),
            .expert_choice => try self.expertChoiceRouting(logits),
            .hash_routing => try self.hashRouting(input),
            .learned_routing => try self.learnedRouting(logits),
        };
    }

    fn topKRouting(self: *GatingNetwork, logits: Tensor2) !RoutingOutput {
        const batch_size = logits.shape[0];
        const num_experts = logits.shape[1];

        var routing_output = try RoutingOutput.initEmpty(self.allocator, batch_size, try softmaxRows(self.allocator, logits));
        errdefer routing_output.deinit();

        var expert_scores = try self.allocator.alloc(ExpertScore, num_experts);
        defer self.allocator.free(expert_scores);

        // For each token, find top-k experts
        for (0..batch_size) |i| {
            // Get scores for this token
            for (0..num_experts) |j| {
                expert_scores[j] = .{ .expert_id = @intCast(j), .score = logits.data[i * num_experts + j] };
            }

            // Sort by score (descending)
            std.mem.sort(ExpertScore, expert_scores, {}, ExpertScore.lessThan);

            // Take top-k; their weights are a softmax over the selected logits
            const k = @min(@as(usize, self.config.top_k), num_experts);
            routing_output.expert_indices[i] = try self.allocator.alloc(u32, k);
            routing_output.expert_weights[i] = try self.allocator.alloc(f32, k);

            const max_score = expert_scores[0].score;
            var weight_sum: f32 = 0.0;
            for (0..k) |j| {
                routing_output.expert_indices[i][j] = expert_scores[j].expert_id;
                const weight = @exp(expert_scores[j].score - max_score);
                routing_output.expert_weights[i][j] = weight;
                weight_sum += weight;
            }

            // Normalize weights
            for (routing_output.expert_weights[i]) |*weight| {
                weight.* /= weight_sum;
            }
        }

        // Compute load balancing loss
        routing_output.load_balancing_loss = try self.computeLoadBalancingLoss(&routing_output);

        return routing_output;
    }

    fn switchRouting(self: *GatingNetwork, logits: Tensor2) !RoutingOutput {
        const batch_size = logits.shape[0];
        const num_experts = logits.shape[1];

        var routing_output = try RoutingOutput.initEmpty(self.allocator, batch_size, try softmaxRows(self.allocator, logits));
        errdefer routing_output.deinit();

        // For Switch routing, each token goes to exactly one expert
        for (0..batch_size) |i| {
            routing_output.expert_indices[i] = try self.allocator.alloc(u32, 1);
            routing_output.expert_weights[i] = try self.allocator.alloc(f32, 1);

            // Find expert with highest probability
            var max_prob: f32 = -std.math.inf(f32);
            var best_expert: u32 = 0;

            for (0..num_experts) |j| {
                const prob = routing_output.routing_probs.data[i * num_experts + j];
                if (prob > max_prob) {
                    max_prob = prob;
                    best_expert = @intCast(j);
                }
            }

            routing_output.expert_indices[i][0] = best_expert;
            routing_output.expert_weights[i][0] = max_prob;
        }

        routing_output.load_balancing_loss = try self.computeLoadBalancingLoss(&routing_output);
        return routing_output;
    }

    fn expertChoiceRouting(self: *GatingNetwork, logits: Tensor2) !RoutingOutput {
        // Expert Choice routing - experts choose tokens instead of tokens choosing experts
        const batch_size = logits.shape[0];
        const num_experts = logits.shape[1];

        var routing_output = try RoutingOutput.initEmpty(self.allocator, batch_size, try softmaxRows(self.allocator, logits));
        errdefer routing_output.deinit();

        // For each expert, choose top tokens
        const tokens_per_expert: usize = if (self.config.expert_capacity > 0)
            self.config.expert_capacity
        else
            @max(1, batch_size / num_experts);

        var token_scores = try self.allocator.alloc(TokenScore, batch_size);
        defer self.allocator.free(token_scores);

        for (0..num_experts) |expert_id| {
            // Get scores for this expert across all tokens
            for (0..batch_size) |token_id| {
                token_scores[token_id] = .{ .token_id = @intCast(token_id), .score = logits.data[token_id * num_experts + expert_id] };
            }

            // Sort by score (descending)
            std.mem.sort(TokenScore, token_scores, {}, TokenScore.lessThan);

            // Assign this expert to top tokens
            const num_tokens = @min(tokens_per_expert, batch_size);
            for (token_scores[0..num_tokens]) |ts| {
                const token_id = ts.token_id;

                // Add this expert to the token's routing
                const old_len = routing_output.expert_indices[token_id].len;
                routing_output.expert_indices[token_id] = try self.allocator.realloc(routing_output.expert_indices[token_id], old_len + 1);
                routing_output.expert_weights[token_id] = try self.allocator.realloc(routing_output.expert_weights[token_id], old_len + 1);

                routing_output.expert_indices[token_id][old_len] = @intCast(expert_id);
                routing_output.expert_weights[token_id][old_len] = routing_output.routing_probs.data[token_id * num_experts + expert_id];
            }
        }

        // Normalize weights for each token
        for (0..batch_size) |i| {
            var weight_sum: f32 = 0.0;
            for (routing_output.expert_weights[i]) |weight| {
                weight_sum += weight;
            }
            if (weight_sum > 0) {
                for (routing_output.expert_weights[i]) |*weight| {
                    weight.* /= weight_sum;
                }
            }
        }

        routing_output.load_balancing_loss = try self.computeLoadBalancingLoss(&routing_output);
        return routing_output;
    }

    fn hashRouting(self: *GatingNetwork, input: Tensor2) !RoutingOutput {
        // Hash-based routing for deterministic expert assignment
        const batch_size = input.shape[0];
        const hidden = input.shape[1];
        const num_experts: usize = self.config.num_experts;

        var routing_output = try RoutingOutput.initEmpty(
            self.allocator,
            batch_size,
            try Tensor2.init(self.allocator, &[_]usize{ batch_size, num_experts }),
        );
        errdefer routing_output.deinit();

        for (0..batch_size) |i| {
            // Simple hash based on the bit patterns of the first 8 input features
            var hash: u64 = 0;
            for (0..@min(hidden, 8)) |j| {
                const val = input.data[i * hidden + j];
                hash = hash *% 31 +% @as(u64, @as(u32, @bitCast(val)));
            }

            const expert_id: u32 = @intCast(hash % num_experts);

            routing_output.expert_indices[i] = try self.allocator.alloc(u32, 1);
            routing_output.expert_weights[i] = try self.allocator.alloc(f32, 1);

            routing_output.expert_indices[i][0] = expert_id;
            routing_output.expert_weights[i][0] = 1.0; // Equal weight for hash routing

            // Set routing probability
            routing_output.routing_probs.data[i * num_experts + expert_id] = 1.0;
        }

        routing_output.load_balancing_loss = try self.computeLoadBalancingLoss(&routing_output);
        return routing_output;
    }

    fn learnedRouting(self: *GatingNetwork, logits: Tensor2) !RoutingOutput {
        // Fully learned routing (e.g. Gumbel-Softmax) needs training; at
        // inference it reduces to top-k over the router logits.
        return try self.topKRouting(logits);
    }

    fn computeLoadBalancingLoss(self: *GatingNetwork, routing_output: *const RoutingOutput) !f32 {
        // Compute load balancing loss to encourage uniform expert usage
        var expert_usage = try self.allocator.alloc(f32, self.config.num_experts);
        defer self.allocator.free(expert_usage);
        @memset(expert_usage, 0.0);

        // Count how many tokens are routed to each expert
        for (routing_output.expert_indices) |indices| {
            for (indices) |expert_id| {
                expert_usage[expert_id] += 1.0;
            }
        }

        // Normalize by total number of tokens
        const total_tokens = @as(f32, @floatFromInt(routing_output.expert_indices.len));
        if (total_tokens == 0) return 0.0;
        for (expert_usage) |*usage| {
            usage.* /= total_tokens;
        }

        // Compute coefficient of variation as load balancing loss
        var mean: f32 = 0.0;
        var variance: f32 = 0.0;

        for (expert_usage) |usage| {
            mean += usage;
        }
        mean /= @as(f32, @floatFromInt(expert_usage.len));

        for (expert_usage) |usage| {
            const diff = usage - mean;
            variance += diff * diff;
        }
        variance /= @as(f32, @floatFromInt(expert_usage.len));

        return if (mean > 0) @sqrt(variance) / mean else 0.0;
    }

    pub fn deinit(self: *GatingNetwork) void {
        self.router_weights.deinit();
    }
};

// Routing Output Structure
pub const RoutingOutput = struct {
    expert_indices: [][]u32, // [batch_size][k] - expert indices for each token
    expert_weights: [][]f32, // [batch_size][k] - expert weights for each token
    routing_probs: Tensor2, // [batch_size, num_experts] - full routing probabilities
    load_balancing_loss: f32, // Load balancing loss for training
    allocator: std.mem.Allocator,

    /// Allocate per-token slots that start out empty, so `deinit` is safe at
    /// any point while routing fills them in. Takes ownership of `routing_probs`.
    pub fn initEmpty(allocator: std.mem.Allocator, batch_size: usize, routing_probs: Tensor2) !RoutingOutput {
        var probs = routing_probs;
        errdefer probs.deinit();
        const indices = try allocator.alloc([]u32, batch_size);
        errdefer allocator.free(indices);
        const weights = try allocator.alloc([]f32, batch_size);
        for (indices) |*x| x.* = &.{};
        for (weights) |*x| x.* = &.{};
        return .{
            .expert_indices = indices,
            .expert_weights = weights,
            .routing_probs = probs,
            .load_balancing_loss = 0.0,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *RoutingOutput) void {
        for (self.expert_indices) |indices| {
            self.allocator.free(indices);
        }
        self.allocator.free(self.expert_indices);

        for (self.expert_weights) |weights| {
            self.allocator.free(weights);
        }
        self.allocator.free(self.expert_weights);

        self.routing_probs.deinit();
    }
};

// Helper structures for sorting
const ExpertScore = struct {
    expert_id: u32,
    score: f32,

    fn lessThan(context: void, a: ExpertScore, b: ExpertScore) bool {
        _ = context;
        return a.score > b.score; // Descending order
    }
};

const TokenScore = struct {
    token_id: u32,
    score: f32,

    fn lessThan(context: void, a: TokenScore, b: TokenScore) bool {
        _ = context;
        return a.score > b.score; // Descending order
    }
};

// Complete MoE Layer
pub const MoELayer = struct {
    config: MoEConfig,
    experts: []Expert,
    gating_network: GatingNetwork,
    layer_norm: ?LayerNorm = null,
    stats: MoEStats,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, config: MoEConfig) !MoELayer {
        if (config.num_experts == 0 or config.top_k == 0 or config.hidden_size == 0) return error.InvalidConfig;

        var experts = try allocator.alloc(Expert, config.num_experts);
        var created: usize = 0;
        errdefer {
            for (experts[0..created]) |*e| e.deinit();
            allocator.free(experts);
        }
        for (0..config.num_experts) |i| {
            experts[i] = try Expert.init(allocator, config, @intCast(i));
            created += 1;
        }

        var gating_network = try GatingNetwork.init(allocator, config);
        errdefer gating_network.deinit();

        var layer_norm: ?LayerNorm = if (config.expert_type == .hybrid) try LayerNorm.init(allocator, config.hidden_size) else null;
        errdefer if (layer_norm) |*ln| ln.deinit();

        return MoELayer{
            .config = config,
            .experts = experts,
            .gating_network = gating_network,
            .layer_norm = layer_norm,
            .stats = try MoEStats.initWithExperts(allocator, config.num_experts),
            .allocator = allocator,
        };
    }

    /// Route each token of `input` [tokens, hidden] to its experts and return the
    /// routing-weighted sum of the expert outputs, [tokens, hidden].
    pub fn forward(self: *MoELayer, input: Tensor2) !Tensor2 {
        if (input.ndim() != 2 or input.shape[1] != self.config.hidden_size) return error.IncompatibleShapes;

        var timer = std.time.Timer.start() catch return error.TimerUnsupported;
        const start_time = timer.read();

        // Get routing decisions
        var routing_output = try self.gating_network.forward(input);
        defer routing_output.deinit();

        const batch_size = input.shape[0];
        const hidden_size = input.shape[1];

        // Initialize output tensor (zeros)
        var output = try Tensor2.init(self.allocator, input.shape);
        errdefer output.deinit();

        // Single-token tensor reused for expert processing
        var token_input = try Tensor2.init(self.allocator, &[_]usize{ 1, hidden_size });
        defer token_input.deinit();

        // Process each token
        for (0..batch_size) |i| {
            const token_experts = routing_output.expert_indices[i];
            const token_weights = routing_output.expert_weights[i];
            const out_row = output.data[i * hidden_size ..][0..hidden_size];
            const in_row = input.data[i * hidden_size ..][0..hidden_size];

            if (token_experts.len == 0) {
                // No expert picked this token (possible with expert-choice
                // routing): pass it through unchanged.
                @memcpy(out_row, in_row);
                continue;
            }

            @memcpy(token_input.data, in_row);

            // Accumulate weighted expert outputs
            for (token_experts, token_weights) |expert_id, weight| {
                var expert_output = try self.experts[expert_id].forward(token_input);
                defer expert_output.deinit();

                for (out_row, expert_output.data) |*o, e| o.* += weight * e;

                self.stats.recordExpertUsage(expert_id, weight);
            }
        }

        const end_time = timer.read();
        self.stats.recordForwardPass(end_time - start_time, batch_size, routing_output.load_balancing_loss);

        return output;
    }

    pub fn getStats(self: *const MoELayer) MoEStats {
        return self.stats;
    }

    pub fn deinit(self: *MoELayer) void {
        for (self.experts) |*expert| {
            expert.deinit();
        }
        self.allocator.free(self.experts);
        self.gating_network.deinit();
        if (self.layer_norm) |*ln| {
            ln.deinit();
        }
        self.stats.deinit();
    }
};

// MoE Performance Statistics
pub const MoEStats = struct {
    total_forward_passes: u64 = 0,
    total_forward_time_ns: u64 = 0,
    expert_usage_count: []u64,
    expert_total_weight: []f64,
    average_load_balancing_loss: f64 = 0.0,
    allocator: ?std.mem.Allocator = null,

    pub fn init() MoEStats {
        return MoEStats{
            .expert_usage_count = &[_]u64{},
            .expert_total_weight = &[_]f64{},
        };
    }

    pub fn initWithExperts(allocator: std.mem.Allocator, num_experts: u32) !MoEStats {
        const counts = try allocator.alloc(u64, num_experts);
        errdefer allocator.free(counts);
        const weights = try allocator.alloc(f64, num_experts);
        @memset(counts, 0);
        @memset(weights, 0.0);
        return MoEStats{
            .expert_usage_count = counts,
            .expert_total_weight = weights,
            .allocator = allocator,
        };
    }

    pub fn recordExpertUsage(self: *MoEStats, expert_id: u32, weight: f32) void {
        if (expert_id < self.expert_usage_count.len) {
            self.expert_usage_count[expert_id] += 1;
            self.expert_total_weight[expert_id] += weight;
        }
    }

    pub fn recordForwardPass(self: *MoEStats, time_ns: u64, batch_size: usize, load_balancing_loss: f32) void {
        self.total_forward_passes += 1;
        self.total_forward_time_ns += time_ns;

        // Update rolling average of load balancing loss
        const alpha = 0.01; // Exponential moving average factor
        self.average_load_balancing_loss = (1.0 - alpha) * self.average_load_balancing_loss + alpha * load_balancing_loss;

        _ = batch_size;
    }

    pub fn getAverageForwardTime(self: MoEStats) f64 {
        if (self.total_forward_passes == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_forward_time_ns)) / @as(f64, @floatFromInt(self.total_forward_passes));
    }

    /// Fraction of all expert assignments that went to each expert.
    /// Caller owns the returned slice (free it with `allocator`).
    pub fn getExpertUtilization(self: MoEStats, allocator: std.mem.Allocator) ![]f64 {
        var utilization = try allocator.alloc(f64, self.expert_usage_count.len);

        var total_usage: u64 = 0;
        for (self.expert_usage_count) |count| {
            total_usage += count;
        }

        if (total_usage == 0) {
            for (utilization) |*util| {
                util.* = 0.0;
            }
        } else {
            for (self.expert_usage_count, 0..) |count, i| {
                utilization[i] = @as(f64, @floatFromInt(count)) / @as(f64, @floatFromInt(total_usage));
            }
        }

        return utilization;
    }

    pub fn print(self: MoEStats, writer: anytype) !void {
        try writer.print("=== MoE Layer Statistics ===\n", .{});
        try writer.print("Forward Passes: {}\n", .{self.total_forward_passes});
        try writer.print("Average Time: {d:.2} ms\n", .{self.getAverageForwardTime() / 1_000_000.0});
        try writer.print("Load Balancing Loss: {d:.6}\n", .{self.average_load_balancing_loss});

        if (self.expert_usage_count.len > 0) {
            try writer.print("Expert Usage:\n", .{});
            for (self.expert_usage_count, 0..) |count, i| {
                const avg_weight = if (count > 0) self.expert_total_weight[i] / @as(f64, @floatFromInt(count)) else 0.0;
                try writer.print("  Expert {}: {} uses, {d:.3} avg weight\n", .{ i, count, avg_weight });
            }
        }
        try writer.print("=============================\n", .{});
    }

    pub fn deinit(self: *MoEStats) void {
        if (self.allocator) |allocator| {
            if (self.expert_usage_count.len > 0) {
                allocator.free(self.expert_usage_count);
                allocator.free(self.expert_total_weight);
            }
        }
    }
};

// Utility Functions
pub const MoEUtils = struct {
    pub fn calculateSparsity(routing_output: *const RoutingOutput) f32 {
        var total_expert_assignments: usize = 0;
        var total_possible_assignments: usize = 0;

        for (routing_output.expert_indices) |indices| {
            total_expert_assignments += indices.len;
            total_possible_assignments += routing_output.routing_probs.shape[1]; // num_experts
        }

        if (total_possible_assignments == 0) return 0.0;
        return 1.0 - @as(f32, @floatFromInt(total_expert_assignments)) / @as(f32, @floatFromInt(total_possible_assignments));
    }

    pub fn analyzeExpertDistribution(allocator: std.mem.Allocator, config: MoEConfig, routing_output: *const RoutingOutput) !void {
        std.debug.print("=== Expert Distribution Analysis ===\n", .{});
        std.debug.print("Routing Algorithm: {s}\n", .{@tagName(config.routing_algorithm)});
        std.debug.print("Number of Experts: {}\n", .{config.num_experts});
        std.debug.print("Top-K: {}\n", .{config.top_k});

        const sparsity = calculateSparsity(routing_output);
        std.debug.print("Sparsity: {d:.1}%\n", .{sparsity * 100.0});
        std.debug.print("Load Balancing Loss: {d:.6}\n", .{routing_output.load_balancing_loss});

        // Count expert usage
        const expert_counts = try allocator.alloc(u32, config.num_experts);
        defer allocator.free(expert_counts);
        @memset(expert_counts, 0);

        for (routing_output.expert_indices) |indices| {
            for (indices) |expert_id| {
                expert_counts[expert_id] += 1;
            }
        }

        std.debug.print("Expert Usage Distribution:\n", .{});
        for (expert_counts, 0..) |count, i| {
            const percentage = @as(f32, @floatFromInt(count)) / @as(f32, @floatFromInt(routing_output.expert_indices.len)) * 100.0;
            std.debug.print("  Expert {}: {} tokens ({d:.1}%)\n", .{ i, count, percentage });
        }
        std.debug.print("=====================================\n", .{});
    }
};

// Tests

fn testInput(allocator: std.mem.Allocator, tokens: usize, hidden: usize) !Tensor2 {
    const t = try Tensor2.init(allocator, &[_]usize{ tokens, hidden });
    for (t.data, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    return t;
}

test "top-k routing picks k distinct experts with normalized weights" {
    const allocator = std.testing.allocator;
    const config = MoEConfig{ .num_experts = 8, .expert_capacity = 0, .top_k = 2, .hidden_size = 16, .expert_hidden_size = 32 };
    var gate = try GatingNetwork.init(allocator, config);
    defer gate.deinit();

    var input = try testInput(allocator, 5, 16);
    defer input.deinit();
    var routing = try gate.forward(input);
    defer routing.deinit();

    for (routing.expert_indices, routing.expert_weights, 0..) |indices, weights, token| {
        try std.testing.expectEqual(@as(usize, 2), indices.len);
        try std.testing.expect(indices[0] != indices[1]);
        // Selected experts are the two highest router probabilities, best first.
        const probs = routing.routing_probs.data[token * 8 ..][0..8];
        for (probs, 0..) |p, e| {
            if (e != indices[0] and e != indices[1]) try std.testing.expect(p <= probs[indices[1]]);
        }
        try std.testing.expect(weights[0] >= weights[1]);
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), weights[0] + weights[1], 1e-5);
    }
}

test "switch and expert-choice routing respect their constraints" {
    const allocator = std.testing.allocator;
    var input = try testInput(allocator, 6, 16);
    defer input.deinit();

    // Switch: exactly one expert per token, the router's argmax.
    var switch_gate = try GatingNetwork.init(allocator, MoEConfig.switchTransformer(16, 4));
    defer switch_gate.deinit();
    var sw = try switch_gate.forward(input);
    defer sw.deinit();
    for (sw.expert_indices, 0..) |indices, token| {
        try std.testing.expectEqual(@as(usize, 1), indices.len);
        const probs = sw.routing_probs.data[token * 4 ..][0..4];
        try std.testing.expectEqual(std.mem.indexOfMax(f32, probs), indices[0]);
    }

    // Expert choice: each expert takes exactly `expert_capacity` tokens.
    var ec_config = MoEConfig.glam(16, 3);
    ec_config.expert_capacity = 2;
    var ec_gate = try GatingNetwork.init(allocator, ec_config);
    defer ec_gate.deinit();
    var ec = try ec_gate.forward(input);
    defer ec.deinit();
    var per_expert = [_]usize{0} ** 3;
    for (ec.expert_indices) |indices| {
        for (indices) |e| per_expert[e] += 1;
    }
    for (per_expert) |count| try std.testing.expectEqual(@as(usize, 2), count);
}

test "MoE layer output is the routing-weighted sum of expert outputs" {
    const allocator = std.testing.allocator;
    const config = MoEConfig{ .num_experts = 4, .expert_capacity = 0, .top_k = 2, .hidden_size = 8, .expert_hidden_size = 16 };
    var layer = try MoELayer.init(allocator, config);
    defer layer.deinit();

    var input = try testInput(allocator, 3, 8);
    defer input.deinit();
    var output = try layer.forward(input);
    defer output.deinit();
    try std.testing.expectEqualSlices(usize, &[_]usize{ 3, 8 }, output.shape);

    // Recompute token 1 by hand from the router decision and the experts.
    var routing = try layer.gating_network.forward(input);
    defer routing.deinit();
    var token = try Tensor2.init(allocator, &[_]usize{ 1, 8 });
    defer token.deinit();
    @memcpy(token.data, input.data[8..16]);
    var expected = [_]f32{0} ** 8;
    for (routing.expert_indices[1], routing.expert_weights[1]) |e, w| {
        var out = try layer.experts[e].forward(token);
        defer out.deinit();
        for (&expected, out.data) |*x, y| x.* += w * y;
    }
    for (expected, output.data[8..16]) |want, got| {
        try std.testing.expect(std.math.isFinite(got));
        try std.testing.expectApproxEqAbs(want, got, 1e-5);
    }

    // Stats saw 3 tokens x top-2 = 6 expert assignments in one pass.
    var used: u64 = 0;
    for (layer.stats.expert_usage_count) |c| used += c;
    try std.testing.expectEqual(@as(u64, 6), used);
    try std.testing.expectEqual(@as(u64, 1), layer.stats.total_forward_passes);
}
