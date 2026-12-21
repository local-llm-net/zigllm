//! A tiny, deterministic language model for lesson 6.
//!
//! It is a real `LLaMAModel` from src/models/llama.zig (embeddings, one
//! transformer layer with attention and a SwiGLU feed-forward network, a final
//! RMSNorm and an output projection), with weights set by hand instead of
//! trained:
//!
//! - every token's embedding is a one-hot vector (d_model == vocab_size),
//! - the attention output projection W_o and the feed-forward down projection
//!   W2 are zero, so the layer adds nothing to the residual stream,
//! - the output projection maps each word to the word that follows it in
//!   `sentence`.
//!
//! So it is a bigram lookup table wearing a LLaMA costume: given the last
//! token, it predicts the next word of "hello world from a tiny model in zig".
//! That is enough to check a decoding loop end to end, and the output is the
//! same on every machine.

const std = @import("std");
const zigllm = @import("zigllm");

const LLaMAModel = zigllm.models.llama.LLaMAModel;
const LLaMAConfig = zigllm.models.llama.LLaMAConfig;
const SimpleTokenizer = zigllm.models.tokenizer.SimpleTokenizer;
const SpecialTokens = zigllm.models.tokenizer.SpecialTokens;

/// The words the model knows, in order. Token ids 0-3 are the special tokens
/// (<unk>, <s>, </s>, <pad>), so `sentence[i]` has token id `first_word_id + i`.
pub const sentence = [_][]const u8{ "hello", "world", "from", "a", "tiny", "model", "in", "zig" };
pub const first_word_id: u32 = 4;
pub const vocab_size: usize = first_word_id + sentence.len;

/// What greedy decoding should produce from the prompt "hello".
pub const expected_text = "hello world from a tiny model in zig";

pub const ToyModel = struct {
    model: LLaMAModel,
    tokenizer: SimpleTokenizer,

    pub fn deinit(self: *ToyModel) void {
        self.model.deinit();
        self.tokenizer.deinit();
    }

    /// Token id of a word in `sentence`.
    pub fn tokenId(word: []const u8) u32 {
        for (sentence, 0..) |w, i| {
            if (std.mem.eql(u8, w, word)) return first_word_id + @as(u32, @intCast(i));
        }
        unreachable;
    }
};

pub fn init(allocator: std.mem.Allocator) !ToyModel {
    const config = LLaMAConfig{
        .d_model = vocab_size,
        .num_layers = 1,
        .num_heads = 2,
        .d_ff = 8,
        .vocab_size = vocab_size,
        .max_seq_len = 32,
        .norm_eps = 1e-6,
        .use_rope = false,
        .rope_theta = 10000.0,
    };

    var model = try LLaMAModel.init(allocator, config);
    errdefer model.deinit();

    // One-hot embeddings: token t is the unit vector e_t.
    const emb = &model.token_embeddings.weights;
    emb.fill(0);
    for (0..vocab_size) |t| try emb.set(&.{ t, t }, 1.0);

    // Switch off attention and the feed-forward network. Their other weights
    // keep the library's pseudo-random initialisation; zeroing the last
    // projection of each is enough to make their contribution exactly zero.
    for (model.transformer_layers) |*layer| {
        layer.attention.w_o.fill(0);
        layer.ffn.w2.fill(0);
    }

    // Output projection [d_model, vocab]: word i points at word i + 1, and
    // the last word points at </s>.
    const out = &model.output_projection;
    out.fill(0);
    for (0..sentence.len) |i| {
        const from = first_word_id + i;
        const to = if (i + 1 < sentence.len) from + 1 else SpecialTokens.EOS;
        try out.set(&.{ from, to }, 1.0);
    }

    var tokenizer = try SimpleTokenizer.init(allocator, vocab_size);
    errdefer tokenizer.deinit();
    for (sentence, 0..) |word, i| {
        try tokenizer.vocabulary.addToken(word, 0.0, first_word_id + @as(u32, @intCast(i)), false);
    }

    return .{ .model = model, .tokenizer = tokenizer };
}
