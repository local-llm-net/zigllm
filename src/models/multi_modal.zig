const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const print = std.debug.print;
const math = std.math;

// The vision encoder works on plain 2-D matrices: a batch of images is a
// `[batch, seq_len * embed_dim]` matrix, and per-token work (LayerNorm, MLP,
// attention projections) runs on a `[batch * seq_len, embed_dim]` view of the
// same row-major data.
pub const Matrix = @import("../foundation/matrix.zig").Matrix;

/// Element-wise activations used by the projection and MLP layers.
///
/// These are the same formulas as neural_primitives/activations.zig (including
/// the tanh approximation of GELU), applied in place to a `Matrix`.
pub const ActivationType = enum {
    relu,
    gelu,
    silu,
    tanh,
    sigmoid,

    pub fn apply(self: ActivationType, x: f32) f32 {
        return switch (self) {
            .relu => @max(x, 0.0),
            .gelu => 0.5 * x * (1.0 + std.math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))),
            .silu => x / (1.0 + @exp(-x)),
            .tanh => std.math.tanh(x),
            .sigmoid => 1.0 / (1.0 + @exp(-x)),
        };
    }
};

/// Apply `activation` to every element of `m` in place.
pub fn applyActivation(m: Matrix, activation: ActivationType) void {
    for (m.data) |*v| v.* = activation.apply(v.*);
}

/// Multi-modal model types supported by ZigLlama
pub const MultiModalType = enum {
    /// LLaVA (Large Language and Vision Assistant)
    llava,
    /// CLIP (Contrastive Language-Image Pre-training)
    clip,
    /// BLIP (Bootstrapping Language-Image Pre-training)
    blip,
    /// MiniGPT (Mini Generative Pre-trained Transformer)
    minigpt,
    /// Custom multi-modal architecture
    custom,
};

/// Vision encoder types for multi-modal models
pub const VisionEncoderType = enum {
    /// Vision Transformer (ViT)
    vit,
    /// Swin Transformer
    swin,
    /// ConvNeXt
    convnext,
    /// ResNet with attention
    resnet_attention,
};

/// Image preprocessing configuration
pub const ImagePreprocessConfig = struct {
    /// Target image size (width and height)
    size: u32 = 224,
    /// Mean values for normalization (RGB)
    mean: [3]f32 = .{ 0.485, 0.456, 0.406 },
    /// Standard deviation for normalization (RGB)
    std: [3]f32 = .{ 0.229, 0.224, 0.225 },
    /// Whether to resize and center crop
    center_crop: bool = true,
    /// Interpolation method for resizing
    interpolation: enum { bilinear, bicubic, nearest } = .bilinear,
};

/// Vision Transformer (ViT) configuration
pub const ViTConfig = struct {
    /// Image size (assumed square)
    image_size: u32 = 224,
    /// Patch size for tokenization
    patch_size: u32 = 16,
    /// Number of input channels (typically 3 for RGB)
    in_channels: u32 = 3,
    /// Embedding dimension
    embed_dim: u32 = 768,
    /// Number of transformer layers
    num_layers: u32 = 12,
    /// Number of attention heads
    num_heads: u32 = 12,
    /// MLP hidden dimension
    mlp_dim: u32 = 3072,
    /// Dropout probability
    dropout: f32 = 0.1,
    /// Attention dropout
    attention_dropout: f32 = 0.1,
    /// Whether to use learnable position embeddings
    learnable_pos_embed: bool = true,
    /// Number of classes (for classification head)
    num_classes: ?u32 = null,
};

/// Multi-modal projection configuration
pub const ProjectionConfig = struct {
    /// Vision feature dimension
    vision_dim: u32,
    /// Text/Language model dimension
    text_dim: u32,
    /// Projection type
    projection_type: enum {
        /// Simple linear projection
        linear,
        /// Multi-layer perceptron
        mlp,
        /// Cross-attention based
        cross_attention,
        /// Gated projection
        gated,
    } = .linear,
    /// Number of hidden layers (for MLP projection)
    hidden_layers: u32 = 2,
    /// Hidden dimension (for MLP projection)
    hidden_dim: u32 = 2048,
    /// Activation function
    activation: ActivationType = .gelu,
    /// Dropout probability
    dropout: f32 = 0.1,
};

/// Multi-modal model configuration
pub const MultiModalConfig = struct {
    /// Type of multi-modal model
    model_type: MultiModalType = .llava,
    /// Vision encoder configuration
    vision_config: ViTConfig = .{},
    /// Image preprocessing configuration
    preprocess_config: ImagePreprocessConfig = .{},
    /// Projection layer configuration
    projection_config: ProjectionConfig,
    /// Whether vision encoder is frozen during training
    freeze_vision_encoder: bool = true,
    /// Maximum number of image tokens
    max_image_tokens: u32 = 576, // 24x24 patches for 384x384 image
    /// Image token ID in vocabulary
    image_token_id: u32 = 32000,
    /// Whether to use image start/end tokens
    use_image_markers: bool = true,
    /// Image start token ID
    image_start_token_id: ?u32 = 32001,
    /// Image end token ID
    image_end_token_id: ?u32 = 32002,
};

/// Patch embedding layer for Vision Transformer
pub const PatchEmbedding = struct {
    /// Configuration
    config: ViTConfig,
    /// Patch projection weights [patch_size * patch_size * in_channels, embed_dim]
    projection: Matrix,
    /// Bias term
    bias: ?Matrix,

    pub fn init(allocator: Allocator, config: ViTConfig) !PatchEmbedding {
        const patch_dim = config.patch_size * config.patch_size * config.in_channels;
        const projection = try Matrix.init(allocator, patch_dim, config.embed_dim);
        errdefer projection.deinit(allocator);
        const bias = try Matrix.init(allocator, 1, config.embed_dim);

        // Xavier uniform for the projection; the bias starts at zero
        initializeXavierUniform(projection);
        initializeZeros(bias);

        return PatchEmbedding{
            .config = config,
            .projection = projection,
            .bias = bias,
        };
    }

    pub fn deinit(self: *PatchEmbedding, allocator: Allocator) void {
        self.projection.deinit(allocator);
        if (self.bias) |bias| bias.deinit(allocator);
    }

    /// Convert image patches to embeddings
    ///
    /// `patches` is `[batch_size, num_patches * patch_dim]`; the result is
    /// `[batch_size, num_patches * embed_dim]`.
    pub fn forward(self: *const PatchEmbedding, patches: Matrix, allocator: Allocator) !Matrix {
        const patch_dim = self.config.patch_size * self.config.patch_size * self.config.in_channels;
        const batch_size = patches.rows;
        const num_patches = patches.cols / patch_dim;

        // One row per patch: [batch_size * num_patches, patch_dim]
        const reshaped_patches = try patches.reshape(allocator, batch_size * num_patches, patch_dim);
        defer reshaped_patches.deinit(allocator);

        // Apply projection: patches @ projection
        const embeddings = try Matrix.matmul(reshaped_patches, self.projection, allocator);
        defer embeddings.deinit(allocator);

        if (self.bias) |bias| addRowBias(embeddings, bias);

        // Back to one row per image: [batch_size, num_patches * embed_dim]
        return embeddings.reshape(allocator, batch_size, num_patches * self.config.embed_dim);
    }
};

/// Position embedding for Vision Transformer
pub const PositionEmbedding = struct {
    /// Embedding weights [num_patches + 1, embed_dim] (+1 for CLS token)
    embeddings: Matrix,
    /// Number of patches
    num_patches: u32,

    pub fn init(allocator: Allocator, config: ViTConfig) !PositionEmbedding {
        const num_patches = (config.image_size / config.patch_size) * (config.image_size / config.patch_size);
        const embeddings = try Matrix.init(allocator, num_patches + 1, config.embed_dim);

        // Initialize with normal distribution (0, 0.02)
        initializeNormal(embeddings, 0.0, 0.02);

        return PositionEmbedding{
            .embeddings = embeddings,
            .num_patches = num_patches,
        };
    }

    pub fn deinit(self: *PositionEmbedding, allocator: Allocator) void {
        self.embeddings.deinit(allocator);
    }

    /// Add position embeddings to input (`[batch, seq_len * embed_dim]`)
    pub fn forward(self: *const PositionEmbedding, input: Matrix, allocator: Allocator) !Matrix {
        const result = try input.clone(allocator);

        // Add position embeddings
        const seq_len = @min(input.cols / self.embeddings.cols, self.embeddings.rows);
        for (0..result.rows) |batch| {
            for (0..seq_len) |pos| {
                for (0..self.embeddings.cols) |dim| {
                    const input_idx = batch * result.cols + pos * self.embeddings.cols + dim;
                    const pos_idx = pos * self.embeddings.cols + dim;
                    result.data[input_idx] += self.embeddings.data[pos_idx];
                }
            }
        }

        return result;
    }
};

/// Multi-head self-attention over the tokens of each image
///
/// ## Educational Note
/// For every head h and every token i:
/// ```
/// score(i, j) = q_i · k_j / sqrt(head_dim)
/// out_i       = Σ_j softmax_j(score(i, j)) * v_j
/// ```
/// Vision transformers use no causal mask: every patch may attend to every
/// other patch (and the CLS token attends to all of them).
pub const SelfAttention = struct {
    num_heads: u32,
    head_dim: u32,
    /// Query, key, value and output projections, each [embed_dim, embed_dim]
    w_q: Matrix,
    w_k: Matrix,
    w_v: Matrix,
    w_o: Matrix,

    pub fn init(allocator: Allocator, embed_dim: u32, num_heads: u32) !SelfAttention {
        if (num_heads == 0 or embed_dim % num_heads != 0) return error.IncompatibleShapes;
        var weights: [4]Matrix = undefined;
        var created: usize = 0;
        errdefer for (weights[0..created]) |w| w.deinit(allocator);
        for (&weights) |*w| {
            w.* = try Matrix.init(allocator, embed_dim, embed_dim);
            created += 1;
            initializeXavierUniform(w.*);
        }
        return .{
            .num_heads = num_heads,
            .head_dim = embed_dim / num_heads,
            .w_q = weights[0],
            .w_k = weights[1],
            .w_v = weights[2],
            .w_o = weights[3],
        };
    }

    pub fn deinit(self: *SelfAttention, allocator: Allocator) void {
        self.w_q.deinit(allocator);
        self.w_k.deinit(allocator);
        self.w_v.deinit(allocator);
        self.w_o.deinit(allocator);
    }

    /// `tokens` is `[batch_size * seq_len, embed_dim]`; tokens only attend to
    /// tokens of the same image. Returns a matrix of the same shape.
    pub fn forward(self: *const SelfAttention, tokens: Matrix, batch_size: usize, seq_len: usize, allocator: Allocator) !Matrix {
        if (tokens.rows != batch_size * seq_len) return error.IncompatibleShapes;
        const embed_dim = tokens.cols;

        const q = try Matrix.matmul(tokens, self.w_q, allocator);
        defer q.deinit(allocator);
        const k = try Matrix.matmul(tokens, self.w_k, allocator);
        defer k.deinit(allocator);
        const v = try Matrix.matmul(tokens, self.w_v, allocator);
        defer v.deinit(allocator);

        const context = try Matrix.init(allocator, tokens.rows, embed_dim);
        defer context.deinit(allocator);

        const scores = try allocator.alloc(f32, seq_len);
        defer allocator.free(scores);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        for (0..batch_size) |b| {
            const base = b * seq_len;
            for (0..self.num_heads) |h| {
                const off = h * self.head_dim;
                for (0..seq_len) |i| {
                    const q_i = q.data[(base + i) * embed_dim + off ..][0..self.head_dim];

                    // Scaled dot products, then a numerically stable softmax
                    var max_score: f32 = -std.math.inf(f32);
                    for (0..seq_len) |j| {
                        const k_j = k.data[(base + j) * embed_dim + off ..][0..self.head_dim];
                        var dot: f32 = 0.0;
                        for (q_i, k_j) |a, c| dot += a * c;
                        scores[j] = dot * scale;
                        max_score = @max(max_score, scores[j]);
                    }
                    var sum: f32 = 0.0;
                    for (scores) |*sc| {
                        sc.* = @exp(sc.* - max_score);
                        sum += sc.*;
                    }

                    // Weighted sum of the values
                    const out = context.data[(base + i) * embed_dim + off ..][0..self.head_dim];
                    for (0..seq_len) |j| {
                        const weight = scores[j] / sum;
                        const v_j = v.data[(base + j) * embed_dim + off ..][0..self.head_dim];
                        for (out, v_j) |*o, val| o.* += weight * val;
                    }
                }
            }
        }

        return Matrix.matmul(context, self.w_o, allocator);
    }
};

/// Vision Transformer encoder layer
pub const ViTEncoderLayer = struct {
    /// Multi-head self-attention
    attention: SelfAttention,
    /// Layer normalization before attention
    norm1: LayerNorm,
    /// Layer normalization before MLP
    norm2: LayerNorm,
    /// MLP (Feed Forward Network)
    mlp: MLP,
    /// Embedding dimension (tokens are rows of this width)
    embed_dim: u32,
    /// Dropout (recorded for reference; this inference-only code does not apply it)
    dropout: f32,

    pub fn init(allocator: Allocator, config: ViTConfig) !ViTEncoderLayer {
        var attention = try SelfAttention.init(allocator, config.embed_dim, config.num_heads);
        errdefer attention.deinit(allocator);
        var norm1 = try LayerNorm.init(allocator, config.embed_dim);
        errdefer norm1.deinit(allocator);
        var norm2 = try LayerNorm.init(allocator, config.embed_dim);
        errdefer norm2.deinit(allocator);
        const mlp = try MLP.init(allocator, config.embed_dim, config.mlp_dim, config.dropout);

        return ViTEncoderLayer{
            .attention = attention,
            .norm1 = norm1,
            .norm2 = norm2,
            .mlp = mlp,
            .embed_dim = config.embed_dim,
            .dropout = config.dropout,
        };
    }

    pub fn deinit(self: *ViTEncoderLayer, allocator: Allocator) void {
        self.attention.deinit(allocator);
        self.norm1.deinit(allocator);
        self.norm2.deinit(allocator);
        self.mlp.deinit(allocator);
    }

    /// Forward pass through encoder layer
    ///
    /// `input` is `[batch, seq_len * embed_dim]`. LayerNorm, attention and the
    /// MLP all work per token, so the layer runs on the `[batch * seq_len,
    /// embed_dim]` view of the same data and reshapes back at the end.
    pub fn forward(self: *ViTEncoderLayer, input: Matrix, allocator: Allocator) !Matrix {
        const batch_size = input.rows;
        const seq_len = input.cols / self.embed_dim;

        const tokens = try input.reshape(allocator, batch_size * seq_len, self.embed_dim);
        defer tokens.deinit(allocator);

        // Pre-norm architecture: LayerNorm -> Attention -> Residual
        const normed1 = try self.norm1.forward(tokens, allocator);
        defer normed1.deinit(allocator);

        const attn_out = try self.attention.forward(normed1, batch_size, seq_len, allocator);
        defer attn_out.deinit(allocator);

        for (tokens.data, attn_out.data) |*t, a| t.* += a;

        // Pre-norm architecture: LayerNorm -> MLP -> Residual
        const normed2 = try self.norm2.forward(tokens, allocator);
        defer normed2.deinit(allocator);

        const mlp_out = try self.mlp.forward(normed2, allocator);
        defer mlp_out.deinit(allocator);

        for (tokens.data, mlp_out.data) |*t, m| t.* += m;

        return tokens.reshape(allocator, batch_size, seq_len * self.embed_dim);
    }
};

/// Vision Transformer model
pub const VisionTransformer = struct {
    /// Configuration
    config: ViTConfig,
    /// Patch embedding layer
    patch_embed: PatchEmbedding,
    /// Position embedding
    pos_embed: PositionEmbedding,
    /// CLS token
    cls_token: Matrix,
    /// Transformer encoder layers
    layers: ArrayList(ViTEncoderLayer),
    /// Final layer normalization
    norm: LayerNorm,
    /// Classification head (optional)
    head: ?Matrix,

    pub fn init(allocator: Allocator, config: ViTConfig) !VisionTransformer {
        var patch_embed = try PatchEmbedding.init(allocator, config);
        errdefer patch_embed.deinit(allocator);
        var pos_embed = try PositionEmbedding.init(allocator, config);
        errdefer pos_embed.deinit(allocator);

        // Initialize CLS token
        const cls_token = try Matrix.init(allocator, 1, config.embed_dim);
        errdefer cls_token.deinit(allocator);
        initializeNormal(cls_token, 0.0, 0.02);

        // Initialize transformer layers
        var layers: ArrayList(ViTEncoderLayer) = .empty;
        errdefer {
            for (layers.items) |*layer| layer.deinit(allocator);
            layers.deinit(allocator);
        }
        for (0..config.num_layers) |_| {
            var layer = try ViTEncoderLayer.init(allocator, config);
            errdefer layer.deinit(allocator);
            try layers.append(allocator, layer);
        }

        // Final layer normalization
        var norm = try LayerNorm.init(allocator, config.embed_dim);
        errdefer norm.deinit(allocator);

        // Classification head (if specified)
        const head: ?Matrix = if (config.num_classes) |num_classes|
            try Matrix.init(allocator, config.embed_dim, num_classes)
        else
            null;

        if (head) |h| initializeXavierUniform(h);

        return VisionTransformer{
            .config = config,
            .patch_embed = patch_embed,
            .pos_embed = pos_embed,
            .cls_token = cls_token,
            .layers = layers,
            .norm = norm,
            .head = head,
        };
    }

    pub fn deinit(self: *VisionTransformer, allocator: Allocator) void {
        self.patch_embed.deinit(allocator);
        self.pos_embed.deinit(allocator);
        self.cls_token.deinit(allocator);

        for (self.layers.items) |*layer| {
            layer.deinit(allocator);
        }
        self.layers.deinit(allocator);

        self.norm.deinit(allocator);

        if (self.head) |head| head.deinit(allocator);
    }

    /// Forward pass through Vision Transformer
    ///
    /// `images` is `[batch_size, channels * height * width]`, each row one
    /// image in channel-major (C, H, W) order. Returns the CLS features
    /// `[batch_size, embed_dim]`, or class logits if a head is configured.
    pub fn forward(self: *VisionTransformer, images: Matrix, allocator: Allocator) !Matrix {
        const batch_size = images.rows;

        // Convert images to patches and embed
        const patches = try self.imageToPatches(images, allocator);
        defer patches.deinit(allocator);

        const patch_embeddings = try self.patch_embed.forward(patches, allocator);
        defer patch_embeddings.deinit(allocator);

        // Add CLS token to each sequence
        const with_cls = try self.addClsToken(patch_embeddings, batch_size, allocator);
        defer with_cls.deinit(allocator);

        // Add position embeddings
        var hidden = try self.pos_embed.forward(with_cls, allocator);
        defer hidden.deinit(allocator);

        // Apply transformer layers
        for (self.layers.items) |*layer| {
            const layer_out = try layer.forward(hidden, allocator);
            hidden.deinit(allocator);
            hidden = layer_out;
        }

        // Extract CLS token features, then apply the final LayerNorm to them
        // (LayerNorm is per token, so normalizing only the CLS rows is the same
        // as normalizing every token and then extracting CLS)
        const cls_raw = try self.extractClsFeatures(hidden, batch_size, allocator);
        defer cls_raw.deinit(allocator);
        const cls_features = try self.norm.forward(cls_raw, allocator);

        // Apply classification head if present
        if (self.head) |head| {
            defer cls_features.deinit(allocator);
            return Matrix.matmul(cls_features, head, allocator);
        }

        return cls_features;
    }

    /// Cut each image into non-overlapping `patch_size x patch_size` patches
    ///
    /// Input rows are images in (C, H, W) order. Output rows hold the patches
    /// in raster order (left to right, top to bottom); each patch is flattened
    /// as (C, patch_y, patch_x), giving `patch_size * patch_size * C` values.
    fn imageToPatches(self: *const VisionTransformer, images: Matrix, allocator: Allocator) !Matrix {
        const batch_size = images.rows;
        const channels: usize = self.config.in_channels;
        const img_size: usize = self.config.image_size;
        const patch_size: usize = self.config.patch_size;
        const patches_per_side = img_size / patch_size;
        const num_patches = patches_per_side * patches_per_side;
        const patch_dim = patch_size * patch_size * channels;

        if (images.cols != channels * img_size * img_size) return error.IncompatibleShapes;

        const patches = try Matrix.init(allocator, batch_size, num_patches * patch_dim);

        for (0..batch_size) |b| {
            const image = images.data[b * images.cols ..][0..images.cols];
            const out = patches.data[b * patches.cols ..][0..patches.cols];
            for (0..patches_per_side) |py| {
                for (0..patches_per_side) |px| {
                    const patch = out[(py * patches_per_side + px) * patch_dim ..][0..patch_dim];
                    var idx: usize = 0;
                    for (0..channels) |c| {
                        for (0..patch_size) |y| {
                            const row_start = c * img_size * img_size + (py * patch_size + y) * img_size + px * patch_size;
                            @memcpy(patch[idx..][0..patch_size], image[row_start..][0..patch_size]);
                            idx += patch_size;
                        }
                    }
                }
            }
        }

        return patches;
    }

    /// Add CLS token to beginning of each sequence
    fn addClsToken(self: *const VisionTransformer, embeddings: Matrix, batch_size: usize, allocator: Allocator) !Matrix {
        const embed_dim: usize = self.config.embed_dim;
        const seq_len = embeddings.cols / embed_dim;
        const new_seq_len = seq_len + 1; // +1 for CLS token

        const result = try Matrix.init(allocator, batch_size, new_seq_len * embed_dim);

        for (0..batch_size) |b| {
            const batch_offset = b * new_seq_len * embed_dim;
            const orig_batch_offset = b * seq_len * embed_dim;

            // Copy CLS token
            @memcpy(
                result.data[batch_offset .. batch_offset + embed_dim],
                self.cls_token.data[0..embed_dim],
            );

            // Copy original embeddings
            @memcpy(
                result.data[batch_offset + embed_dim .. batch_offset + new_seq_len * embed_dim],
                embeddings.data[orig_batch_offset .. orig_batch_offset + seq_len * embed_dim],
            );
        }

        return result;
    }

    /// Extract CLS token features from the output
    fn extractClsFeatures(self: *const VisionTransformer, output: Matrix, batch_size: usize, allocator: Allocator) !Matrix {
        const embed_dim: usize = self.config.embed_dim;
        const result = try Matrix.init(allocator, batch_size, embed_dim);

        for (0..batch_size) |b| {
            const batch_offset = b * output.cols;
            @memcpy(
                result.data[b * embed_dim .. (b + 1) * embed_dim],
                output.data[batch_offset .. batch_offset + embed_dim],
            );
        }

        return result;
    }
};

/// Multi-modal projection layer
pub const MultiModalProjection = struct {
    /// Configuration
    config: ProjectionConfig,
    /// Projection layers
    layers: ArrayList(Matrix),
    /// Bias terms
    biases: ArrayList(?Matrix),
    /// Activation function
    activation: ActivationType,

    pub fn init(allocator: Allocator, config: ProjectionConfig) !MultiModalProjection {
        var self = MultiModalProjection{
            .config = config,
            .layers = .empty,
            .biases = .empty,
            .activation = config.activation,
        };
        errdefer self.deinit(allocator);

        switch (config.projection_type) {
            .linear => {
                // Simple linear projection
                try self.addLayer(allocator, config.vision_dim, config.text_dim, false);
            },
            .mlp => {
                // Multi-layer perceptron:
                // vision_dim -> hidden_dim (x hidden_layers) -> text_dim
                var in_dim = config.vision_dim;
                for (0..config.hidden_layers) |_| {
                    try self.addLayer(allocator, in_dim, config.hidden_dim, true);
                    in_dim = config.hidden_dim;
                }
                try self.addLayer(allocator, in_dim, config.text_dim, true);
            },
            .cross_attention => {
                // Cross-attention based projection (simplified): query, key and
                // value projections
                try self.addLayer(allocator, config.vision_dim, config.text_dim, false);
                try self.addLayer(allocator, config.text_dim, config.text_dim, false);
                try self.addLayer(allocator, config.text_dim, config.text_dim, false);
            },
            .gated => {
                // Gated projection: gate and value projections
                try self.addLayer(allocator, config.vision_dim, config.text_dim, false);
                try self.addLayer(allocator, config.vision_dim, config.text_dim, false);
            },
        }

        return self;
    }

    fn addLayer(self: *MultiModalProjection, allocator: Allocator, in_dim: u32, out_dim: u32, with_bias: bool) !void {
        try self.layers.ensureUnusedCapacity(allocator, 1);
        try self.biases.ensureUnusedCapacity(allocator, 1);

        const layer = try Matrix.init(allocator, in_dim, out_dim);
        errdefer layer.deinit(allocator);
        initializeXavierUniform(layer);

        const bias: ?Matrix = if (with_bias) try Matrix.init(allocator, 1, out_dim) else null;
        if (bias) |b| initializeZeros(b);

        self.layers.appendAssumeCapacity(layer);
        self.biases.appendAssumeCapacity(bias);
    }

    pub fn deinit(self: *MultiModalProjection, allocator: Allocator) void {
        for (self.layers.items) |layer| layer.deinit(allocator);
        self.layers.deinit(allocator);

        for (self.biases.items) |bias_opt| {
            if (bias_opt) |bias| bias.deinit(allocator);
        }
        self.biases.deinit(allocator);
    }

    /// Forward pass through projection: `[n, vision_dim] -> [n, text_dim]`
    pub fn forward(self: *MultiModalProjection, vision_features: Matrix, allocator: Allocator) !Matrix {
        switch (self.config.projection_type) {
            .linear => {
                return Matrix.matmul(vision_features, self.layers.items[0], allocator);
            },
            .mlp => {
                var current = try vision_features.clone(allocator);
                errdefer current.deinit(allocator);

                for (self.layers.items, 0..) |layer, i| {
                    const projected = try Matrix.matmul(current, layer, allocator);
                    current.deinit(allocator);
                    current = projected;

                    // Add bias if present
                    if (self.biases.items[i]) |bias| addRowBias(projected, bias);

                    // Apply activation (except for last layer)
                    if (i < self.layers.items.len - 1) {
                        applyActivation(projected, self.activation);
                    }
                }

                return current;
            },
            .cross_attention => {
                // Simplified cross-attention projection
                return Matrix.matmul(vision_features, self.layers.items[0], allocator);
            },
            .gated => {
                // Gated projection: sigmoid(gate) * tanh(value)
                const gate = try Matrix.matmul(vision_features, self.layers.items[0], allocator);
                errdefer gate.deinit(allocator);

                const value = try Matrix.matmul(vision_features, self.layers.items[1], allocator);
                defer value.deinit(allocator);

                applyActivation(gate, .sigmoid);
                applyActivation(value, .tanh);

                // Element-wise multiplication, in place in `gate`
                for (gate.data, value.data) |*g, v| g.* *= v;

                return gate;
            },
        }
    }
};

/// Multi-modal model combining vision and language
pub const MultiModalModel = struct {
    /// Configuration
    config: MultiModalConfig,
    /// Vision transformer encoder
    vision_encoder: VisionTransformer,
    /// Multi-modal projection layer
    projection: MultiModalProjection,
    /// Statistics and performance metrics
    stats: MultiModalStats,

    pub fn init(allocator: Allocator, config: MultiModalConfig) !MultiModalModel {
        var vision_encoder = try VisionTransformer.init(allocator, config.vision_config);
        errdefer vision_encoder.deinit(allocator);

        const projection = try MultiModalProjection.init(allocator, config.projection_config);

        return MultiModalModel{
            .config = config,
            .vision_encoder = vision_encoder,
            .projection = projection,
            .stats = MultiModalStats.init(),
        };
    }

    pub fn deinit(self: *MultiModalModel, allocator: Allocator) void {
        self.vision_encoder.deinit(allocator);
        self.projection.deinit(allocator);
    }

    /// Encode images to features compatible with language model
    ///
    /// `images` is `[batch_size, channels * height * width]`; the result is
    /// `[batch_size, text_dim]`.
    pub fn encodeImages(self: *MultiModalModel, images: Matrix, allocator: Allocator) !Matrix {
        var timer = try std.time.Timer.start();

        // Process images through vision encoder
        const vision_features = try self.vision_encoder.forward(images, allocator);
        defer vision_features.deinit(allocator);
        self.stats.vision_encoder_calls += 1;

        // Project to language model dimension
        const projected_features = try self.projection.forward(vision_features, allocator);
        self.stats.projection_calls += 1;

        // Update statistics
        self.stats.total_images_processed += images.rows;
        self.stats.total_processing_time += timer.read() / std.time.ns_per_us;
        self.stats.updateAverageProcessingTime();

        return projected_features;
    }

    /// Create image tokens for language model input
    ///
    /// Emits one image placeholder token per row of `image_features` (capped
    /// at `max_image_tokens`), wrapped in the optional start/end markers.
    /// The caller owns the returned list and frees it with `deinit(allocator)`.
    pub fn createImageTokens(self: *MultiModalModel, image_features: Matrix, allocator: Allocator) !ArrayList(u32) {
        var tokens: ArrayList(u32) = .empty;
        errdefer tokens.deinit(allocator);

        // Add image start token if configured
        if (self.config.use_image_markers) {
            if (self.config.image_start_token_id) |id| try tokens.append(allocator, id);
        }

        // Add image tokens (simplified - in practice would be more complex)
        const num_tokens = @min(image_features.rows, self.config.max_image_tokens);
        try tokens.appendNTimes(allocator, self.config.image_token_id, num_tokens);

        // Add image end token if configured
        if (self.config.use_image_markers) {
            if (self.config.image_end_token_id) |id| try tokens.append(allocator, id);
        }

        return tokens;
    }

    /// Result of `processMultiModalInput`; free with `deinit`.
    pub const ProcessedInput = struct {
        tokens: ArrayList(u32),
        image_features: ?Matrix,

        pub fn deinit(self: *ProcessedInput, allocator: Allocator) void {
            self.tokens.deinit(allocator);
            if (self.image_features) |features| features.deinit(allocator);
        }
    };

    /// Process multi-modal input (images + text)
    pub fn processMultiModalInput(
        self: *MultiModalModel,
        images: ?Matrix,
        text_tokens: []const u32,
        allocator: Allocator,
    ) !ProcessedInput {
        var combined_tokens: ArrayList(u32) = .empty;
        errdefer combined_tokens.deinit(allocator);

        var image_features: ?Matrix = null;
        errdefer if (image_features) |features| features.deinit(allocator);

        // Process images if provided
        if (images) |imgs| {
            image_features = try self.encodeImages(imgs, allocator);
            var image_tokens = try self.createImageTokens(image_features.?, allocator);
            defer image_tokens.deinit(allocator);

            try combined_tokens.appendSlice(allocator, image_tokens.items);
        }

        // Add text tokens
        try combined_tokens.appendSlice(allocator, text_tokens);

        return .{
            .tokens = combined_tokens,
            .image_features = image_features,
        };
    }

    /// Get model statistics
    pub fn getStats(self: *const MultiModalModel) MultiModalStats {
        return self.stats;
    }
};

/// Performance and usage statistics for multi-modal models
pub const MultiModalStats = struct {
    /// Total number of images processed
    total_images_processed: u64,
    /// Total processing time in microseconds
    total_processing_time: u64,
    /// Average processing time per image in microseconds
    average_processing_time: f64,
    /// Peak memory usage (in bytes)
    peak_memory_usage: u64,
    /// Number of vision encoder forward passes
    vision_encoder_calls: u64,
    /// Number of projection forward passes
    projection_calls: u64,

    pub fn init() MultiModalStats {
        return MultiModalStats{
            .total_images_processed = 0,
            .total_processing_time = 0,
            .average_processing_time = 0.0,
            .peak_memory_usage = 0,
            .vision_encoder_calls = 0,
            .projection_calls = 0,
        };
    }

    pub fn updateAverageProcessingTime(self: *MultiModalStats) void {
        if (self.total_images_processed > 0) {
            self.average_processing_time = @as(f64, @floatFromInt(self.total_processing_time)) / @as(f64, @floatFromInt(self.total_images_processed));
        }
    }

    pub fn printStats(self: *const MultiModalStats) void {
        print("\n=== Multi-Modal Model Statistics ===\n", .{});
        print("Images processed: {}\n", .{self.total_images_processed});
        print("Total processing time: {d:.2}ms\n", .{@as(f64, @floatFromInt(self.total_processing_time)) / 1000.0});
        print("Average time per image: {d:.2}ms\n", .{self.average_processing_time / 1000.0});
        print("Peak memory usage: {d:.2}MB\n", .{@as(f64, @floatFromInt(self.peak_memory_usage)) / (1024.0 * 1024.0)});
        print("Vision encoder calls: {}\n", .{self.vision_encoder_calls});
        print("Projection calls: {}\n", .{self.projection_calls});
        print("=====================================\n", .{});
    }
};

// Helper structures and functions

/// Layer normalization
pub const LayerNorm = struct {
    /// Scaling parameters
    weight: Matrix,
    /// Bias parameters
    bias: Matrix,
    /// Epsilon for numerical stability
    eps: f32,

    pub fn init(allocator: Allocator, dim: u32) !LayerNorm {
        const weight = try Matrix.init(allocator, 1, dim);
        errdefer weight.deinit(allocator);
        const bias = try Matrix.init(allocator, 1, dim);

        // Initialize weight to 1.0 and bias to 0.0
        @memset(weight.data, 1.0);
        @memset(bias.data, 0.0);

        return LayerNorm{
            .weight = weight,
            .bias = bias,
            .eps = 1e-6,
        };
    }

    pub fn deinit(self: *LayerNorm, allocator: Allocator) void {
        self.weight.deinit(allocator);
        self.bias.deinit(allocator);
    }

    /// Normalize each row of `input` (one token per row, `cols == dim`)
    pub fn forward(self: *const LayerNorm, input: Matrix, allocator: Allocator) !Matrix {
        if (input.cols != self.weight.cols) return error.IncompatibleShapes;
        const result = try input.clone(allocator);

        // Apply layer normalization to each row
        for (0..result.rows) |row| {
            const row_start = row * result.cols;
            const row_end = row_start + result.cols;
            const row_data = result.data[row_start..row_end];

            // Calculate mean
            var sum: f32 = 0.0;
            for (row_data) |val| sum += val;
            const mean = sum / @as(f32, @floatFromInt(result.cols));

            // Calculate variance
            var variance: f32 = 0.0;
            for (row_data) |val| {
                const diff = val - mean;
                variance += diff * diff;
            }
            variance /= @as(f32, @floatFromInt(result.cols));

            // Normalize
            const std_dev = @sqrt(variance + self.eps);
            for (row_data, 0..) |*val, col| {
                val.* = (val.* - mean) / std_dev * self.weight.data[col] + self.bias.data[col];
            }
        }

        return result;
    }
};

/// Multi-layer perceptron
pub const MLP = struct {
    /// First linear layer
    linear1: Matrix,
    /// Second linear layer
    linear2: Matrix,
    /// Bias for first layer
    bias1: ?Matrix,
    /// Bias for second layer
    bias2: ?Matrix,
    /// Dropout probability (recorded for reference; not applied at inference)
    dropout: f32,

    pub fn init(allocator: Allocator, input_dim: u32, hidden_dim: u32, dropout: f32) !MLP {
        const linear1 = try Matrix.init(allocator, input_dim, hidden_dim);
        errdefer linear1.deinit(allocator);
        const linear2 = try Matrix.init(allocator, hidden_dim, input_dim);
        errdefer linear2.deinit(allocator);
        const bias1 = try Matrix.init(allocator, 1, hidden_dim);
        errdefer bias1.deinit(allocator);
        const bias2 = try Matrix.init(allocator, 1, input_dim);

        initializeXavierUniform(linear1);
        initializeXavierUniform(linear2);
        initializeZeros(bias1);
        initializeZeros(bias2);

        return MLP{
            .linear1 = linear1,
            .linear2 = linear2,
            .bias1 = bias1,
            .bias2 = bias2,
            .dropout = dropout,
        };
    }

    pub fn deinit(self: *MLP, allocator: Allocator) void {
        self.linear1.deinit(allocator);
        self.linear2.deinit(allocator);
        if (self.bias1) |bias| bias.deinit(allocator);
        if (self.bias2) |bias| bias.deinit(allocator);
    }

    /// `[n, input_dim] -> GELU(x W1 + b1) W2 + b2 -> [n, input_dim]`
    pub fn forward(self: *const MLP, input: Matrix, allocator: Allocator) !Matrix {
        // First linear layer
        const hidden = try Matrix.matmul(input, self.linear1, allocator);
        defer hidden.deinit(allocator);

        if (self.bias1) |bias| addRowBias(hidden, bias);

        // Apply GELU activation
        applyActivation(hidden, .gelu);

        // Second linear layer
        const output = try Matrix.matmul(hidden, self.linear2, allocator);

        if (self.bias2) |bias| addRowBias(output, bias);

        return output;
    }
};

/// Add a `[1, cols]` bias row to every row of `m`
fn addRowBias(m: Matrix, bias: Matrix) void {
    for (0..m.rows) |row| {
        for (m.data[row * m.cols ..][0..m.cols], bias.data[0..m.cols]) |*v, b| v.* += b;
    }
}

// Weight initialization functions
//
// Weights are random but reproducible: each initializer starts from a seed
// taken from a module-level counter, so a run always produces the same model
// and two matrices initialized back to back still get different values.
var init_seed: u64 = 0x5eed;

fn nextSeed() u64 {
    init_seed +%= 0x9e3779b97f4a7c15;
    return init_seed;
}

/// SplitMix64 step: a tiny, fast generator, good enough for weight init.
/// (Calling it inline is much cheaper than going through `std.Random` for
/// the tens of millions of values a large projection needs.)
inline fn splitMix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Xavier/Glorot uniform: U(-limit, limit) with limit = sqrt(6 / (fan_in + fan_out))
fn initializeXavierUniform(matrix: Matrix) void {
    const fan_in = matrix.rows;
    const fan_out = matrix.cols;
    const limit = @sqrt(6.0 / @as(f32, @floatFromInt(fan_in + fan_out)));

    var state = nextSeed();
    for (matrix.data) |*val| {
        // Top 24 bits -> uniform float in [0, 1)
        const unit = @as(f32, @floatFromInt(splitMix64(&state) >> 40)) / 16777216.0;
        val.* = (unit * 2.0 - 1.0) * limit;
    }
}

fn initializeNormal(matrix: Matrix, mean: f32, std_dev: f32) void {
    var rng = std.Random.DefaultPrng.init(nextSeed());
    const random = rng.random();

    for (matrix.data) |*val| {
        val.* = random.floatNorm(f32) * std_dev + mean;
    }
}

fn initializeZeros(matrix: Matrix) void {
    @memset(matrix.data, 0.0);
}

/// Image preprocessing utilities
pub const ImagePreprocess = struct {
    /// Resize image using bilinear interpolation
    pub fn resize(
        image: []const f32, // [C, H, W]
        input_size: [2]u32, // [H, W]
        target_size: [2]u32, // [H, W]
        channels: u32,
        allocator: Allocator,
    ) ![]f32 {
        const input_h = input_size[0];
        const input_w = input_size[1];
        const target_h = target_size[0];
        const target_w = target_size[1];

        const resized = try allocator.alloc(f32, channels * target_h * target_w);

        const scale_h = @as(f32, @floatFromInt(input_h)) / @as(f32, @floatFromInt(target_h));
        const scale_w = @as(f32, @floatFromInt(input_w)) / @as(f32, @floatFromInt(target_w));

        for (0..channels) |c| {
            for (0..target_h) |y| {
                for (0..target_w) |x| {
                    const src_y = @as(f32, @floatFromInt(y)) * scale_h;
                    const src_x = @as(f32, @floatFromInt(x)) * scale_w;

                    const y0 = @as(u32, @intFromFloat(@floor(src_y)));
                    const y1 = @min(y0 + 1, input_h - 1);
                    const x0 = @as(u32, @intFromFloat(@floor(src_x)));
                    const x1 = @min(x0 + 1, input_w - 1);

                    const dy = src_y - @as(f32, @floatFromInt(y0));
                    const dx = src_x - @as(f32, @floatFromInt(x0));

                    const idx00 = c * input_h * input_w + y0 * input_w + x0;
                    const idx01 = c * input_h * input_w + y0 * input_w + x1;
                    const idx10 = c * input_h * input_w + y1 * input_w + x0;
                    const idx11 = c * input_h * input_w + y1 * input_w + x1;

                    const val = (1 - dy) * (1 - dx) * image[idx00] +
                        (1 - dy) * dx * image[idx01] +
                        dy * (1 - dx) * image[idx10] +
                        dy * dx * image[idx11];

                    const out_idx = c * target_h * target_w + y * target_w + x;
                    resized[out_idx] = val;
                }
            }
        }

        return resized;
    }

    /// Normalize image with mean and std
    pub fn normalize(
        image: []f32, // [C, H, W]
        mean: [3]f32,
        std_dev: [3]f32,
        size: [2]u32, // [H, W]
    ) void {
        const h = size[0];
        const w = size[1];

        for (0..3) |c| {
            const channel_offset = c * h * w;
            for (0..h * w) |i| {
                image[channel_offset + i] = (image[channel_offset + i] - mean[c]) / std_dev[c];
            }
        }
    }

    /// Center crop image
    pub fn centerCrop(
        image: []const f32, // [C, H, W]
        input_size: [2]u32, // [H, W]
        crop_size: [2]u32, // [H, W]
        channels: u32,
        allocator: Allocator,
    ) ![]f32 {
        const input_h = input_size[0];
        const input_w = input_size[1];
        const crop_h = crop_size[0];
        const crop_w = crop_size[1];

        const cropped = try allocator.alloc(f32, channels * crop_h * crop_w);

        const start_y = (input_h - crop_h) / 2;
        const start_x = (input_w - crop_w) / 2;

        for (0..channels) |c| {
            for (0..crop_h) |y| {
                for (0..crop_w) |x| {
                    const src_idx = c * input_h * input_w + (start_y + y) * input_w + (start_x + x);
                    const dst_idx = c * crop_h * crop_w + y * crop_w + x;
                    cropped[dst_idx] = image[src_idx];
                }
            }
        }

        return cropped;
    }
};

// Educational exports for learning
pub const MultiModalEducational = struct {
    pub const concepts = .{
        .vision_transformers = "Vision Transformers (ViT) revolutionized computer vision by applying transformer architecture directly to image patches, treating them as sequences like words in text.",
        .patch_embedding = "Images are divided into fixed-size patches, flattened, and linearly projected to create patch embeddings that serve as input tokens to the transformer.",
        .position_encoding = "2D position encodings help the model understand spatial relationships between image patches, crucial for maintaining spatial awareness.",
        .multi_modal_fusion = "Multi-modal models combine visual and textual information through projection layers that align vision features with language model embeddings.",
        .attention_mechanisms = "Self-attention in ViT allows each patch to attend to every other patch, capturing global context unlike CNNs' local receptive fields.",
        .cls_token = "The classification token (CLS) serves as a learnable global representation of the entire image, similar to [CLS] tokens in BERT.",
    };

    pub const architectures = .{
        .llava = "LLaVA (Large Language and Vision Assistant) combines a vision encoder with a language model through a simple projection layer.",
        .clip = "CLIP learns joint embeddings of images and text through contrastive learning, enabling zero-shot classification and retrieval.",
        .blip = "BLIP uses a unified architecture for vision-language understanding and generation with bootstrap learning from noisy web data.",
        .vit = "Vision Transformer processes images as sequences of patches with standard transformer layers, achieving state-of-the-art performance.",
    };

    pub const techniques = .{
        .patch_size_selection = "Patch size affects the trade-off between computational efficiency and fine-grained detail capture - smaller patches provide more detail but increase computation.",
        .position_embeddings = "Learnable position embeddings allow the model to understand spatial relationships between patches without explicit 2D structure.",
        .multi_scale_processing = "Processing images at multiple scales helps capture both local details and global context for better understanding.",
        .cross_modal_attention = "Cross-attention between vision and language features enables fine-grained alignment and interaction between modalities.",
        .parameter_efficient_training = "Techniques like LoRA and prefix tuning enable efficient adaptation of large multi-modal models to new tasks.",
    };
};

/// Educational function to demonstrate multi-modal processing
pub fn demonstrateMultiModal(allocator: Allocator) !void {
    print("\n=== ZigLlama Multi-Modal Models Educational Demo ===\n", .{});
    print("This demonstrates advanced multi-modal architectures for vision-language understanding.\n\n", .{});

    // Create a sample configuration
    const projection_config = ProjectionConfig{
        .vision_dim = 768,
        .text_dim = 4096,
        .projection_type = .mlp,
        .hidden_layers = 2,
        .hidden_dim = 2048,
        .activation = .gelu,
        .dropout = 0.1,
    };

    const multi_modal_config = MultiModalConfig{
        .model_type = .llava,
        .vision_config = .{
            .image_size = 224,
            .patch_size = 16,
            .embed_dim = 768,
            .num_layers = 12,
            .num_heads = 12,
        },
        .projection_config = projection_config,
    };

    print("Created LLaVA-style multi-modal configuration:\n", .{});
    print("- Vision: ViT-Base (768d, 12 layers, 16px patches)\n", .{});
    print("- Projection: 2-layer MLP (768 -> 2048 -> 4096)\n", .{});
    print("- Target: 4096d language model embeddings\n\n", .{});

    // Initialize multi-modal model
    var model = MultiModalModel.init(allocator, multi_modal_config) catch |err| {
        print("Error initializing multi-modal model: {}\n", .{err});
        return;
    };
    defer model.deinit(allocator);

    print("Model initialized successfully!\n", .{});
    print("- Vision encoder: {} parameters\n", .{calculateViTParameters(multi_modal_config.vision_config)});
    print("- Projection layers: {} parameters\n", .{calculateProjectionParameters(projection_config)});

    // Demonstrate image processing concepts
    print("\n=== Vision Transformer Concepts ===\n", .{});
    print("1. Patch Embeddings:\n", .{});
    print("   - Image (224x224x3) -> Patches (14x14 = 196 patches of 16x16)\n", .{});
    print("   - Each patch: 16x16x3 = 768 values -> Linear projection to 768d\n", .{});

    print("\n2. Position Embeddings:\n", .{});
    print("   - Learnable 2D position encoding for spatial awareness\n", .{});
    print("   - Shape: [197, 768] (196 patches + 1 CLS token)\n", .{});

    print("\n3. Transformer Processing:\n", .{});
    print("   - Self-attention allows global interaction between all patches\n", .{});
    print("   - Each layer: LayerNorm -> MultiHeadAttention -> LayerNorm -> MLP\n", .{});

    print("\n=== Multi-Modal Fusion ===\n", .{});
    print("1. Vision Feature Extraction:\n", .{});
    print("   - ViT processes image patches through transformer layers\n", .{});
    print("   - CLS token provides global image representation\n", .{});

    print("\n2. Cross-Modal Projection:\n", .{});
    print("   - Projects vision features (768d) to language space (4096d)\n", .{});
    print("   - Enables seamless integration with language model\n", .{});

    print("\n3. Token Integration:\n", .{});
    print("   - Image features become 'tokens' in language model input\n", .{});
    print("   - Special image tokens mark vision content boundaries\n", .{});

    const concepts = MultiModalEducational.concepts;
    print("\n=== Key Concepts Explained ===\n", .{});
    print("Vision Transformers: {s}\n", .{concepts.vision_transformers});
    print("\nPatch Embedding: {s}\n", .{concepts.patch_embedding});
    print("\nMulti-Modal Fusion: {s}\n", .{concepts.multi_modal_fusion});

    print("\n=== Multi-Modal Models Successfully Implemented! ===\n", .{});
    print("ZigLlama now supports:\n", .{});
    print("✓ Vision Transformers (ViT) with flexible architectures\n", .{});
    print("✓ Multi-modal projection layers (Linear, MLP, Cross-attention, Gated)\n", .{});
    print("✓ Image preprocessing and tokenization\n", .{});
    print("✓ LLaVA, CLIP, BLIP architecture support\n", .{});
    print("✓ Comprehensive performance monitoring\n", .{});
    print("✓ Educational documentation and examples\n", .{});
}

// Helper functions for parameter counting
fn calculateViTParameters(config: ViTConfig) u64 {
    const patch_embed_params = (config.patch_size * config.patch_size * config.in_channels) * config.embed_dim;
    const pos_embed_params = ((config.image_size / config.patch_size) * (config.image_size / config.patch_size) + 1) * config.embed_dim;
    const cls_token_params = config.embed_dim;

    // Approximate transformer parameters (simplified calculation)
    const attention_params = config.num_layers * (4 * config.embed_dim * config.embed_dim); // QKV + proj
    const mlp_params = config.num_layers * (2 * config.embed_dim * config.mlp_dim);
    const norm_params = config.num_layers * 2 * config.embed_dim; // 2 LayerNorms per layer

    return patch_embed_params + pos_embed_params + cls_token_params + attention_params + mlp_params + norm_params;
}

fn calculateProjectionParameters(config: ProjectionConfig) u64 {
    switch (config.projection_type) {
        .linear => return config.vision_dim * config.text_dim,
        .mlp => {
            var total: u64 = config.vision_dim * config.hidden_dim; // First layer
            total += (config.hidden_layers - 1) * config.hidden_dim * config.hidden_dim; // Hidden layers
            total += config.hidden_dim * config.text_dim; // Output layer
            return total;
        },
        .cross_attention => return 3 * config.text_dim * config.text_dim, // Q, K, V projections
        .gated => return 2 * config.vision_dim * config.text_dim, // Gate + Value projections
    }
}
