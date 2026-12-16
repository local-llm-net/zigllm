// Comprehensive Model Architecture Tests
// Tests for all implemented model architectures
//
// Forward passes run on scaled-down configurations: a real 7B model in f32
// needs ~28 GB of weights. Each small configuration starts from the real
// preset and only shrinks the sizes, so every architectural choice (GQA,
// sliding window, parallel residual, ALiBi, partial RoPE, ...) is still
// exercised. Parameter counts are checked on the full-size presets.
//
// Every model returns logits of shape [seq_len, vocab_size] for one sequence.

const std = @import("std");
const testing = std.testing;
const Tensor = @import("zigllm").foundation.tensor.Tensor;

// Import all model architectures
const llama = @import("zigllm").models.llama;
const gpt2 = @import("zigllm").models.gpt2;
const mistral = @import("zigllm").models.mistral;
const falcon = @import("zigllm").models.falcon;
const qwen = @import("zigllm").models.qwen;
const phi = @import("zigllm").models.phi;
const gptj = @import("zigllm").models.gptj;
const gpt_neox = @import("zigllm").models.gpt_neox;
const bloom = @import("zigllm").models.bloom;

/// Check the [seq_len, vocab_size] logits contract shared by all models.
fn expectLogitsShape(output: Tensor(f32), seq_len: usize, vocab_size: usize) !void {
    try testing.expect(output.shape.len == 2);
    try testing.expect(output.shape[0] == seq_len);
    try testing.expect(output.shape[1] == vocab_size);
    for (output.data) |v| try testing.expect(std.math.isFinite(v));
}

test "LLaMA model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // Small LLaMA with the 7B architecture (RMSNorm, SwiGLU, RoPE)
    var config = llama.LLaMAConfig.init(.LLaMA_7B);
    config.d_model = 64;
    config.num_layers = 2;
    config.num_heads = 4;
    config.d_ff = 172;
    config.vocab_size = 256;
    config.max_seq_len = 32;
    var model = try llama.LLaMAModel.init(allocator, config);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3, 4, 5 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 5, config.vocab_size);

    // Test parameter calculation
    const params = llama.LLaMAConfig.init(.LLaMA_7B).getParameterCount();
    try testing.expect(params > 6_500_000_000); // Should be ~7B parameters
    try testing.expect(params < 7_500_000_000);
}

test "GPT-2 model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var config = gpt2.GPT2Config.GPT2_SMALL;
    config.d_model = 64;
    config.n_heads = 4;
    config.n_layers = 2;
    config.vocab_size = 512;
    config.max_seq_len = 32;
    var model = try gpt2.GPT2Model.init(config, allocator);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3, 4 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 4, config.vocab_size);

    // Test parameter calculation
    const params = gpt2.GPT2Utils.calculateParameters(gpt2.GPT2Config.GPT2_SMALL);
    try testing.expect(params > 120_000_000); // Should be ~124M parameters
    try testing.expect(params < 130_000_000);
}

test "Mistral model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var small = mistral.MistralConfig.MISTRAL_7B_V0_1;
    small.d_model = 64;
    small.n_heads = 8;
    small.n_kv_heads = 2; // keep grouped-query attention
    small.n_layers = 2;
    small.vocab_size = 256;
    small.max_seq_len = 32;
    small.intermediate_size = 128;
    small.sliding_window = 2; // window shorter than the input below
    var model = try mistral.MistralModel.init(small, allocator);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 3, small.vocab_size);

    // Test sliding window attention configuration
    const config = mistral.MistralConfig.MISTRAL_7B_V0_1;
    try testing.expect(config.sliding_window.? == 4096);
    try testing.expect(config.n_kv_heads == 8); // Grouped query attention
}

test "Falcon model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var small = falcon.FalconConfig.FALCON_7B;
    small.hidden_size = 64;
    small.num_attention_heads = 4;
    small.num_hidden_layers = 2;
    small.intermediate_size = 256;
    small.vocab_size = 256;
    small.max_sequence_length = 32;
    var model = try falcon.FalconModel.init(small, allocator);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 2, small.vocab_size);

    // Test multi-query attention configuration
    const config = falcon.FalconConfig.FALCON_7B;
    try testing.expect(config.num_kv_heads == 1); // Multi-query attention
    try testing.expect(config.parallel_attn); // Parallel attention and MLP
}

test "Qwen model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var small = qwen.QwenConfig.QWEN_7B;
    small.hidden_size = 64;
    small.num_attention_heads = 4;
    small.num_key_value_heads = 4;
    small.num_hidden_layers = 2;
    small.intermediate_size = 172;
    small.vocab_size = 256;
    small.max_position_embeddings = 32;
    var model = try qwen.QwenModel.init(small, allocator);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 3, small.vocab_size);

    // Test Qwen-specific features
    const config = qwen.QwenConfig.QWEN_7B;
    try testing.expect(config.use_dynamic_ntk); // Dynamic NTK scaling
    try testing.expect(config.use_logn_attn); // LogN attention scaling
}

test "Phi model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var small = phi.PhiConfig.PHI_2;
    small.hidden_size = 80; // head_dim 20: partial RoPE rotates 8 of them
    small.num_attention_heads = 4;
    small.num_key_value_heads = 4;
    small.num_hidden_layers = 2;
    small.intermediate_size = 320;
    small.vocab_size = 256;
    small.max_position_embeddings = 32;
    var model = try phi.PhiModel.init(small, allocator);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 2, small.vocab_size);

    // Test partial rotary embeddings. Phi-2 rotates 40% of each head
    // (rotary_dim 32 of head_dim 80, as in microsoft/phi-2's config.json).
    const config = phi.PhiConfig.PHI_2;
    try testing.expect(config.partial_rotary_factor == 0.4); // 40% partial RoPE
}

test "GPT-J model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const small = gptj.GPTJConfig{ .vocab_size = 256, .n_ctx = 32, .n_embd = 64, .n_head = 4, .n_layer = 2, .rotary_dim = 8 };
    var model = try gptj.GPTJModel.init(allocator, small);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 3, small.vocab_size);

    // Test parameter calculation
    const config = gptj.GPTJConfig.GPT_J_6B;
    const params = gptj.GPTJUtils.calculateParameters(config);
    try testing.expect(params > 5_500_000_000); // Should be ~6B parameters
    try testing.expect(params < 6_500_000_000);

    // Test parallel residual connections
    try testing.expect(config.use_parallel_residual);
}

test "GPT-NeoX model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const small = gpt_neox.GPTNeoXConfig{ .vocab_size = 256, .n_ctx = 32, .n_embd = 64, .n_head = 4, .n_layer = 2, .rotary_dim = 4, .intermediate_size = 256 };
    var model = try gpt_neox.GPTNeoXModel.init(allocator, small);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 2, small.vocab_size);

    // Test parameter calculation. This preset has the Pythia-1.4B layout;
    // with its untied output projection and bias terms it has ~1.42B
    // parameters (the old upper bound of 1.4B assumed tied embeddings).
    const config = gpt_neox.GPTNeoXConfig.GPT_NEOX_1_3B;
    const params = gpt_neox.GPTNeoXUtils.calculateParameters(config);
    try testing.expect(params > 1_200_000_000);
    try testing.expect(params < 1_450_000_000);

    // Test RoPE scaling
    try testing.expect(config.rope_base == 10000.0);
}

test "BLOOM model architecture" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    const small = bloom.BloomConfig{ .vocab_size = 256, .n_ctx = 32, .n_embd = 64, .n_head = 4, .n_layer = 2 };
    var model = try bloom.BloomModel.init(allocator, small);
    defer model.deinit();

    // Test forward pass
    const input_ids = [_]u32{ 1, 2, 3 };
    var output = try model.forward(&input_ids);
    defer output.deinit();
    try expectLogitsShape(output, 3, small.vocab_size);

    // Test ALiBi attention
    const config = bloom.BloomConfig.BLOOM_560M;
    try testing.expect(config.use_alibi);

    // Test parameter calculation
    const params = bloom.BloomUtils.calculateParameters(config);
    try testing.expect(params > 500_000_000); // Should be ~560M parameters
    try testing.expect(params < 620_000_000);
}

test "ALiBi attention bias computation" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    var alibi = try bloom.ALiBi.init(allocator, 8, 16);
    defer alibi.deinit();

    // Test bias tensor shape
    const bias = try alibi.getBias(4);
    try testing.expect(bias.shape.len == 3);
    try testing.expect(bias.shape[0] == 8); // n_heads
    try testing.expect(bias.shape[1] == 4); // seq_len
    try testing.expect(bias.shape[2] == 4); // seq_len

    // Test causal masking (future tokens should be -inf)
    const future_bias = try bias.get(&[_]usize{ 0, 0, 3 }); // position 0 looking at future position 3
    try testing.expect(future_bias == -std.math.inf(f32));

    // Test that slopes are negative powers of 2
    try testing.expect(alibi.slopes.len == 8);
    for (alibi.slopes) |slope| {
        try testing.expect(slope > 0.0);
        try testing.expect(slope <= 1.0);
    }
}

test "RoPE (Rotary Positional Embedding) functionality" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // Test GPT-J RoPE
    var rope = try gptj.RotaryEmbedding.init(allocator, 64, 2048);
    defer rope.deinit();

    // Create test tensor: [batch=1, seq=4, heads=2, head_dim=32]
    var x = try Tensor(f32).init(allocator, &[_]usize{ 1, 4, 2, 32 });
    defer x.deinit();
    x.fill(1.0);

    // Apply RoPE - should not error
    try rope.apply(&x, 0);

    // Position 0 has rotation angle 0, so RoPE leaves the first token as is
    // (the original test checked this element and expected a change, which
    // cannot happen at position 0).
    try testing.expect((try x.get(&[_]usize{ 0, 0, 0, 0 })) == 1.0);

    // Test that values changed (RoPE rotation applied) at position 1
    const val = try x.get(&[_]usize{ 0, 1, 0, 0 });
    try testing.expect(val != 1.0); // Should be rotated
}

test "Model generation functionality" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();

    // Test with smaller GPT-2 model for efficiency
    const config = gpt2.GPT2Config{
        .vocab_size = 1000,
        .max_seq_len = 16,
        .d_model = 64,
        .n_heads = 4,
        .n_layers = 2,
    };

    var model = try gpt2.GPT2Model.init(config, allocator);
    defer model.deinit();

    // Test generation
    const prompt = [_]u32{ 1, 2, 3 };
    const generated = try model.generate(&prompt, 8, 1.0);
    defer allocator.free(generated);

    // Verify generation properties
    try testing.expect(generated.len == 8);
    try testing.expect(generated[0] == 1); // Should preserve prompt
    try testing.expect(generated[1] == 2);
    try testing.expect(generated[2] == 3);

    // Check that new tokens were generated
    for (generated[3..]) |token| {
        try testing.expect(token < config.vocab_size);
    }
}

test "Cross-architecture consistency" {
    // Test that similar configurations produce similar parameter counts
    var llama_config = llama.LLaMAConfig.init(.LLaMA_7B);
    llama_config.vocab_size = 32000;
    llama_config.max_seq_len = 2048;
    llama_config.d_model = 4096;
    llama_config.num_heads = 32;
    llama_config.num_layers = 32;
    llama_config.d_ff = 11008;

    const mistral_config = mistral.MistralConfig{
        .vocab_size = 32000,
        .max_seq_len = 2048,
        .d_model = 4096,
        .n_heads = 32,
        .n_layers = 32,
        .intermediate_size = 14336, // Mistral uses larger intermediate size
        .n_kv_heads = 8,
        .sliding_window = 4096,
    };

    const llama_params = llama_config.getParameterCount();
    const mistral_params = mistral.MistralUtils.calculateParameters(mistral_config);

    // Both should be in similar parameter ranges for 7B-class models
    try testing.expect(llama_params > 6_000_000_000);
    try testing.expect(llama_params < 8_000_000_000);
    try testing.expect(mistral_params > 6_000_000_000);
    try testing.expect(mistral_params < 8_000_000_000);
}

test "Model configuration variants" {
    // Test that all model families have multiple size variants

    // LLaMA variants
    const llama_7b = llama.LLaMAConfig.init(.LLaMA_7B);
    const llama_13b = llama.LLaMAConfig.init(.LLaMA_13B);
    try testing.expect(llama_13b.d_model > llama_7b.d_model);
    try testing.expect(llama_13b.num_layers > llama_7b.num_layers);

    // GPT-2 variants
    const gpt2_small = gpt2.GPT2Config.GPT2_SMALL;
    const gpt2_large = gpt2.GPT2Config.GPT2_LARGE;
    try testing.expect(gpt2_large.d_model > gpt2_small.d_model);
    try testing.expect(gpt2_large.n_layers > gpt2_small.n_layers);

    // GPT-NeoX variants
    const neox_410m = gpt_neox.GPTNeoXConfig.GPT_NEOX_410M;
    const neox_20b = gpt_neox.GPTNeoXConfig.GPT_NEOX_20B;
    try testing.expect(neox_20b.n_embd > neox_410m.n_embd);
    try testing.expect(neox_20b.n_layer > neox_410m.n_layer);

    // BLOOM variants
    const bloom_560m = bloom.BloomConfig.BLOOM_560M;
    const bloom_176b = bloom.BloomConfig.BLOOM_176B;
    try testing.expect(bloom_176b.n_embd > bloom_560m.n_embd);
    try testing.expect(bloom_176b.n_layer > bloom_560m.n_layer);
}

test "Architecture-specific features" {
    // Test Mistral's grouped query attention
    const mistral_config = mistral.MistralConfig.MISTRAL_7B_V0_1;
    try testing.expect(mistral_config.n_kv_heads < mistral_config.n_heads);
    try testing.expect(mistral_config.sliding_window.? > 0);

    // Test Falcon's multi-query attention
    const falcon_config = falcon.FalconConfig.FALCON_7B;
    try testing.expect(falcon_config.num_kv_heads == 1); // Multi-query attention
    try testing.expect(falcon_config.parallel_attn); // Parallel attention and MLP

    // Test Qwen's dynamic features
    const qwen_config = qwen.QwenConfig.QWEN_7B;
    try testing.expect(qwen_config.use_dynamic_ntk);
    try testing.expect(qwen_config.use_logn_attn);

    // Test Phi's partial RoPE
    const phi_config = phi.PhiConfig.PHI_2;
    try testing.expect(phi_config.partial_rotary_factor > 0.0);
    try testing.expect(phi_config.partial_rotary_factor < 1.0);

    // Test BLOOM's ALiBi
    const bloom_config = bloom.BloomConfig.BLOOM_560M;
    try testing.expect(bloom_config.use_alibi);
    try testing.expect(bloom_config.vocab_size > 200000); // Large multilingual vocab
}
