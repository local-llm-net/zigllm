const std = @import("std");
const print = std.debug.print;
const Allocator = std.mem.Allocator;

// Import all layers of our progressive architecture
const zigllm = @import("zigllm");
const foundation = zigllm.foundation.tensor;
const linear_algebra = zigllm.linear_algebra.matrix_ops;
const activations = zigllm.neural_primitives.activations;
const normalization = zigllm.neural_primitives.normalization;
const attention = zigllm.transformers.attention;
const llama = zigllm.models.llama;
const tokenizer_mod = zigllm.models.tokenizer;
const generation = zigllm.inference.generation;

const Tensor = foundation.Tensor;

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    print("🦙 ZigLlama Educational Demo: Progressive Transformer Architecture\n", .{});
    print("================================================================\n\n", .{});

    // Layer 1: Foundation - Tensor Operations
    try demonstrateFoundationLayer(allocator);

    // Layer 2: Linear Algebra - SIMD Optimization
    try demonstrateLinearAlgebraLayer(allocator);

    // Layer 3: Neural Primitives - Activations & Normalization
    try demonstrateNeuralPrimitivesLayer(allocator);

    // Layer 4: Transformers - Attention Mechanisms
    try demonstrateTransformersLayer(allocator);

    // Layer 5: Models - LLaMA Architecture
    try demonstrateModelsLayer(allocator);

    // Layer 6: Inference - Text Generation
    try demonstrateInferenceLayer(allocator);

    print("\n🎓 Educational Journey Complete!\n", .{});
    print("=====================================\n", .{});
    print("✅ Foundation: Tensor operations and memory management\n", .{});
    print("✅ Linear Algebra: SIMD optimization and quantization\n", .{});
    print("✅ Neural Primitives: Modern activations and normalization\n", .{});
    print("✅ Transformers: Multi-head attention and feed-forward networks\n", .{});
    print("✅ Models: Complete LLaMA architecture\n", .{});
    print("✅ Inference: Autoregressive text generation\n", .{});
    print("\n🚀 Ready for advanced transformer research and optimization!\n", .{});
}

fn demonstrateFoundationLayer(allocator: Allocator) !void {
    print("1️⃣ Foundation Layer: Tensor Operations\n", .{});
    print("=====================================\n", .{});

    // Create example tensors (Tensor.init owns its data, shape and strides)
    var tensor_a = try Tensor(f32).init(allocator, &[_]usize{ 2, 3 });
    defer tensor_a.deinit();
    var tensor_b = try Tensor(f32).init(allocator, &[_]usize{ 3, 2 });
    defer tensor_b.deinit();

    // Initialize with sample data
    for (0..6) |i| {
        tensor_a.data[i] = @as(f32, @floatFromInt(i + 1));
        tensor_b.data[i] = @as(f32, @floatFromInt(i + 1)) * 0.5;
    }

    print("📊 Matrix A (2x3): ", .{});
    for (0..2) |i| {
        print("[ ", .{});
        for (0..3) |j| {
            print("{d:.1} ", .{tensor_a.get(&[_]usize{ i, j }) catch 0.0});
        }
        print("] ", .{});
    }
    print("\n", .{});

    print("📊 Matrix B (3x2): ", .{});
    for (0..3) |i| {
        print("[ ", .{});
        for (0..2) |j| {
            print("{d:.1} ", .{tensor_b.get(&[_]usize{ i, j }) catch 0.0});
        }
        print("] ", .{});
    }
    print("\n", .{});

    // Demonstrate matrix multiplication
    var result = try tensor_a.matmul(tensor_b, allocator);
    defer result.deinit();

    print("🔄 Result A × B (2x2): ", .{});
    for (0..2) |i| {
        print("[ ", .{});
        for (0..2) |j| {
            print("{d:.1} ", .{result.get(&[_]usize{ i, j }) catch 0.0});
        }
        print("] ", .{});
    }
    print("\n", .{});

    print("✅ Foundation layer demonstrates core tensor operations\n\n", .{});
}

fn demonstrateLinearAlgebraLayer(allocator: Allocator) !void {
    print("2️⃣ Linear Algebra Layer: SIMD Optimization\n", .{});
    print("==========================================\n", .{});

    // Create larger matrices for SIMD demonstration
    const size = 64;
    var tensor_a = try Tensor(f32).init(allocator, &[_]usize{ size, size });
    defer tensor_a.deinit();
    var tensor_b = try Tensor(f32).init(allocator, &[_]usize{ size, size });
    defer tensor_b.deinit();

    // Initialize with sample data
    for (0..size * size) |i| {
        tensor_a.data[i] = @as(f32, @floatFromInt(i % 100)) / 100.0;
        tensor_b.data[i] = @as(f32, @floatFromInt((i * 7) % 100)) / 100.0;
    }

    print("⚡ Performing SIMD-optimized matrix multiplication ({d}x{d})\n", .{ size, size });
    print("🔧 Auto-detecting SIMD capabilities (AVX, AVX2, NEON)\n", .{});

    const simd = comptime linear_algebra.SimdConfig.detect();
    print("   Detected f32 vector width: {d}\n", .{simd.f32_width});

    const start_time = std.time.nanoTimestamp();
    var result = try linear_algebra.matmulSIMD(f32, tensor_a, tensor_b, allocator);
    defer result.deinit();
    const end_time = std.time.nanoTimestamp();

    // Check against the naive implementation in the foundation layer
    var reference = try tensor_a.matmul(tensor_b, allocator);
    defer reference.deinit();
    var max_diff: f32 = 0;
    for (result.data, reference.data) |x, y| max_diff = @max(max_diff, @abs(x - y));

    const duration_ms = @as(f64, @floatFromInt(end_time - start_time)) / 1e6;
    print("⏱️  SIMD multiplication completed in {d:.2}ms\n", .{duration_ms});
    print("🔍 Max difference vs naive matmul: {e:.2}\n", .{max_diff});
    print("📈 See examples/benchmark_demo.zig for timed naive vs SIMD comparisons\n", .{});
    print("✅ Linear algebra layer demonstrates production optimizations\n\n", .{});
}

fn demonstrateNeuralPrimitivesLayer(allocator: Allocator) !void {
    print("3️⃣ Neural Primitives Layer: Modern Components\n", .{});
    print("=============================================\n", .{});

    // Demonstrate modern activation functions
    const size = 1024;
    var tensor = try Tensor(f32).init(allocator, &[_]usize{size});
    defer tensor.deinit();

    // Initialize with sample input range
    for (0..size) |i| {
        tensor.data[i] = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(size)) * 4.0 - 2.0; // Range: -2 to 2
    }

    print("🧠 Testing modern activation functions:\n", .{});

    // SwiGLU activation (used in LLaMA). It splits the last dimension in two
    // halves (content and gate), so the output has half as many elements.
    var swiglu_result = try activations.swiglu(f32, tensor, allocator);
    defer swiglu_result.deinit();

    // Calculate some statistics
    var sum: f32 = 0;
    var max_val: f32 = -std.math.inf(f32);
    for (swiglu_result.data) |val| {
        sum += val;
        max_val = @max(max_val, val);
    }
    const mean = sum / @as(f32, @floatFromInt(swiglu_result.data.len));

    print("📊 SwiGLU(x) statistics - Mean: {d:.4}, Max: {d:.4}\n", .{ mean, max_val });

    // RMSNorm demonstration
    print("🔄 Applying RMSNorm (Root Mean Square Layer Normalization)\n", .{});
    var normalized = try normalization.rmsNorm(f32, tensor, null, allocator);
    defer normalized.deinit();

    // Calculate normalized statistics
    var norm_sum: f32 = 0;
    var norm_sq_sum: f32 = 0;
    for (normalized.data) |val| {
        norm_sum += val;
        norm_sq_sum += val * val;
    }
    const norm_mean = norm_sum / @as(f32, @floatFromInt(size));
    const norm_mean_square = norm_sq_sum / @as(f32, @floatFromInt(size));

    // RMSNorm rescales to unit root-mean-square; unlike LayerNorm it does not re-center.
    print("📈 Post-normalization - Mean: {d:.6}, Mean square: {d:.6} (RMSNorm targets 1.0)\n", .{ norm_mean, norm_mean_square });
    print("✅ Neural primitives layer implements modern transformer components\n\n", .{});
}

fn demonstrateTransformersLayer(allocator: Allocator) !void {
    print("4️⃣ Transformers Layer: Attention Mechanisms\n", .{});
    print("===========================================\n", .{});

    const seq_len = 32;
    const d_model = 64;
    const num_heads = 8;
    const head_dim = d_model / num_heads;

    print("🎯 Multi-Head Attention Configuration:\n", .{});
    print("   • Sequence Length: {d}\n", .{seq_len});
    print("   • Model Dimension: {d}\n", .{d_model});
    print("   • Number of Heads: {d}\n", .{num_heads});
    print("   • Head Dimension: {d}\n", .{head_dim});

    // Sample input: [batch=1, seq_len, d_model] (simulating word embeddings).
    // Self-attention projects the same input into Q, K and V.
    var x = try Tensor(f32).init(allocator, &[_]usize{ 1, seq_len, d_model });
    defer x.deinit();

    var rng = std.Random.DefaultPrng.init(42);
    const random = rng.random();
    for (x.data) |*v| v.* = random.floatNorm(f32) * 0.1;

    var mha = try attention.MultiHeadAttention.init(allocator, d_model, num_heads);
    defer mha.deinit();

    print("🔄 Computing scaled dot-product attention: Attention(Q,K,V) = softmax(QK^T/√d_k)V\n", .{});

    const start_time = std.time.nanoTimestamp();
    var attention_output = try mha.forward(x, x, x, null);
    defer attention_output.deinit();
    const end_time = std.time.nanoTimestamp();

    const duration_ms = @as(f64, @floatFromInt(end_time - start_time)) / 1e6;
    print("⏱️  Attention computation completed in {d:.2}ms\n", .{duration_ms});

    // Analyze attention output
    var output_sum: f32 = 0;
    var output_max: f32 = -std.math.inf(f32);
    for (attention_output.data) |val| {
        output_sum += val;
        output_max = @max(output_max, @abs(val));
    }
    const output_mean = output_sum / @as(f32, @floatFromInt(seq_len * d_model));

    print("📊 Attention output - Mean: {d:.6}, Max magnitude: {d:.6}\n", .{ output_mean, output_max });
    print("✅ Transformers layer implements core attention mechanism\n\n", .{});
}

fn demonstrateModelsLayer(allocator: Allocator) !void {
    print("5️⃣ Models Layer: LLaMA Architecture\n", .{});
    print("===================================\n", .{});

    // Initialize a small LLaMA configuration for demonstration
    const config = llama.LLaMAConfig{
        .d_model = 128,
        .num_heads = 8,
        .num_layers = 4,
        .vocab_size = 1000,
        .max_seq_len = 512,
        .d_ff = 256,
        .norm_eps = 1e-6,
        .use_rope = true,
        .rope_theta = 10000.0,
    };

    print("🦙 LLaMA Model Configuration:\n", .{});
    print("   • Model Dimension: {d}\n", .{config.d_model});
    print("   • Attention Heads: {d}\n", .{config.num_heads});
    print("   • Transformer Layers: {d}\n", .{config.num_layers});
    print("   • Vocabulary Size: {d}\n", .{config.vocab_size});
    print("   • Max Sequence Length: {d}\n", .{config.max_seq_len});

    // Create model instance
    var model = try llama.LLaMAModel.init(allocator, config);
    defer model.deinit();

    print("✅ LLaMA model initialized successfully (random weights)\n", .{});
    print("📏 Model parameters: ~{d}K (educational size)\n", .{config.getParameterCount() / 1000});

    // Demonstrate forward pass with dummy input
    const seq_len = 16;
    const input_ids = try allocator.alloc(u32, seq_len);
    defer allocator.free(input_ids);

    // Sample input sequence
    for (0..seq_len) |i| {
        input_ids[i] = @as(u32, @intCast((i * 7 + 13) % config.vocab_size));
    }

    print("🔄 Processing input sequence of length {d}\n", .{seq_len});
    print("🧮 Forward pass through {d} transformer layers\n", .{config.num_layers});

    const start_time = std.time.nanoTimestamp();
    var logits = try model.forward(input_ids);
    defer logits.deinit();
    const end_time = std.time.nanoTimestamp();

    const duration_ms = @as(f64, @floatFromInt(end_time - start_time)) / 1e6;
    print("⏱️  Forward pass completed in {d:.2}ms\n", .{duration_ms});

    // Analyze output logits
    const vocab_size = config.vocab_size;
    var max_logit: f32 = -std.math.inf(f32);
    var max_token: u32 = 0;

    for (0..vocab_size) |i| {
        const logit = logits.data[logits.data.len - vocab_size + i];
        if (logit > max_logit) {
            max_logit = logit;
            max_token = @as(u32, @intCast(i));
        }
    }

    print("📊 Next token prediction - Token {d} with logit {d:.4}\n", .{ max_token, max_logit });
    print("✅ Models layer implements complete LLaMA architecture\n\n", .{});
}

fn demonstrateInferenceLayer(allocator: Allocator) !void {
    print("6️⃣ Inference Layer: Text Generation\n", .{});
    print("===================================\n", .{});

    // Create a simple model configuration for text generation
    const config = llama.LLaMAConfig{
        .d_model = 128,
        .num_heads = 8,
        .num_layers = 2,
        .vocab_size = 100,
        .max_seq_len = 256,
        .d_ff = 256,
        .norm_eps = 1e-6,
        .use_rope = true,
        .rope_theta = 10000.0,
    };

    // Initialize model and tokenizer
    var model = try llama.LLaMAModel.init(allocator, config);
    defer model.deinit();

    var tokenizer = try tokenizer_mod.SimpleTokenizer.init(allocator, config.vocab_size);
    defer tokenizer.deinit();

    print("🚀 Sampling strategies available in the inference layer:\n", .{});
    inline for (@typeInfo(generation.SamplingStrategy).@"enum".fields) |field| {
        const strategy: generation.SamplingStrategy = @enumFromInt(field.value);
        print("   • {s}\n", .{strategy.name()});
    }

    // Greedy decoding with LLaMAModel.generate: run the model on the
    // sequence so far, take the most likely next token, append, repeat.
    const prompt = "the future of ai";
    print("\n📝 Greedy generation from prompt: \"{s}\"\n", .{prompt});
    print("   (random weights and a toy vocabulary, so expect gibberish)\n", .{});

    const prompt_tokens = try tokenizer.encode(prompt);
    defer allocator.free(prompt_tokens);

    const start_time = std.time.nanoTimestamp();
    const max_new_tokens = 8;
    const tokens = try model.generate(prompt_tokens, max_new_tokens, allocator);
    defer allocator.free(tokens);
    const end_time = std.time.nanoTimestamp();

    const duration_ms = @as(f64, @floatFromInt(end_time - start_time)) / 1e6;
    print("⏱️  Generation completed in {d:.2}ms\n", .{duration_ms});

    const new_tokens = tokens[prompt_tokens.len..];
    print("📊 Prompt tokens: {d}, generated tokens: {d}\n", .{ prompt_tokens.len, new_tokens.len });
    const text = try tokenizer.decode(new_tokens);
    defer allocator.free(text);
    print("📄 Generated token ids: {any}\n", .{new_tokens});
    print("📄 Decoded: \"{s}\"\n", .{text});

    print("💡 Without a KV cache each step re-runs the whole sequence; see\n", .{});
    print("   src/inference/kv_cache.zig for how caching avoids that.\n", .{});

    print("✅ Inference layer turns logits into text, one token at a time\n\n", .{});
}
