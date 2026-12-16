//! Lesson 6 exercises: inference and sampling. Read
//! course/lesson-06-inference-sampling.md first.
//!
//! Fill in each function, then run `zig build course-lesson-6`, and finally
//! `zig build course-generate` to watch your code generate text.
//! Delete the `_ = name;` lines as you use each parameter.

const std = @import("std");
const zigllm = @import("zigllm");
const LLaMAModel = zigllm.models.llama.LLaMAModel;
const SpecialTokens = zigllm.models.tokenizer.SpecialTokens;

/// Exercise 6.1: greedy choice. Return the index of the largest logit (the
/// first one if several are equal). Return error.Empty for no logits.
pub fn argmax(logits: []const f32) !u32 {
    _ = logits;
    return error.NotImplemented;
}

/// Exercise 6.2: top-k sampling with temperature.
///
/// 1. Find the k largest logits (if k >= logits.len, keep them all).
/// 2. Divide those k logits by `temperature` and softmax them.
/// 3. Draw r = random.float(f32) in [0, 1) and walk the k candidates,
///    adding up their probabilities, until the running total passes r.
///    Return that candidate's token id (its index in `logits`).
///
/// Return error.InvalidTemperature if temperature <= 0, error.InvalidK if
/// k == 0, error.Empty for no logits. You'll need `allocator` for scratch
/// space (or sort a copy of the indices).
pub fn sampleTopK(allocator: std.mem.Allocator, logits: []const f32, k: usize, temperature: f32, random: std.Random) !u32 {
    _ = allocator;
    _ = logits;
    _ = k;
    _ = temperature;
    _ = random;
    return error.NotImplemented;
}

/// Exercise 6.3: the generation loop.
///
/// Start with the prompt's tokens. Up to `max_new_tokens` times:
///   - run `model.forward(tokens)`; it returns logits [tokens.len, vocab_size]
///     (free them with `.deinit()` when you are done with them),
///   - take the last row (the prediction for the next token) and pick a token
///     with your `argmax`,
///   - stop if it is SpecialTokens.EOS (don't include it); otherwise append it.
///
/// Return only the newly generated tokens, allocated with `allocator`.
pub fn generateGreedy(allocator: std.mem.Allocator, model: *const LLaMAModel, prompt: []const u32, max_new_tokens: usize) ![]u32 {
    _ = allocator;
    _ = model;
    _ = prompt;
    _ = max_new_tokens;
    return error.NotImplemented;
}
