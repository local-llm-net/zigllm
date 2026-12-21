//! Tests for lesson 6. Run with `zig build course-lesson-6`.
//! You don't need to edit this file: your code goes in lesson06.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const toy_model = @import("toy_model");
const generation = zigllm.inference.generation;

test "6.1 argmax" {
    try testing.expectEqual(@as(u32, 2), try lesson.argmax(&.{ 0.1, -3, 7.5, 2 }));
    try testing.expectEqual(@as(u32, 0), try lesson.argmax(&.{ -1, -1, -1 }));
    try testing.expectError(error.Empty, lesson.argmax(&.{}));
}

test "6.2 sampleTopK with k = 1 is greedy" {
    var prng = std.Random.DefaultPrng.init(42);
    const logits = [_]f32{ 0.3, 2.0, -1.0, 1.9 };
    for (0..50) |_| {
        try testing.expectEqual(@as(u32, 1), try lesson.sampleTopK(testing.allocator, &logits, 1, 1.0, prng.random()));
    }
}

test "6.2 sampleTopK only ever returns one of the top k" {
    var prng = std.Random.DefaultPrng.init(7);
    const logits = [_]f32{ 0.0, 5.0, 1.0, 4.0, -2.0, 4.5 };
    var seen = [_]bool{false} ** logits.len;
    for (0..2000) |_| {
        const t = try lesson.sampleTopK(testing.allocator, &logits, 3, 1.0, prng.random());
        seen[t] = true;
    }
    // The top three are tokens 1, 5 and 3, and with 2000 draws each turns up.
    try testing.expectEqualSlices(bool, &.{ false, true, false, true, false, true }, &seen);
}

test "6.2 sampleTopK draws in proportion to the probabilities" {
    var prng = std.Random.DefaultPrng.init(1234);
    // Logits whose softmax is exactly 0.5, 0.3, 0.2.
    const logits = [_]f32{ @log(0.5), @log(0.3), @log(0.2) };
    var counts = [_]usize{ 0, 0, 0 };
    const n = 20000;
    for (0..n) |_| counts[try lesson.sampleTopK(testing.allocator, &logits, 3, 1.0, prng.random())] += 1;
    const want = [_]f32{ 0.5, 0.3, 0.2 };
    for (counts, want) |c, w| {
        try testing.expectApproxEqAbs(w, @as(f32, @floatFromInt(c)) / n, 0.02);
    }
}

test "6.2 lower temperature sharpens the distribution" {
    var prng = std.Random.DefaultPrng.init(99);
    const logits = [_]f32{ 1.0, 0.5, 0.0 };
    var hot: usize = 0;
    var cold: usize = 0;
    for (0..4000) |_| {
        if (try lesson.sampleTopK(testing.allocator, &logits, 3, 2.0, prng.random()) == 0) hot += 1;
        if (try lesson.sampleTopK(testing.allocator, &logits, 3, 0.1, prng.random()) == 0) cold += 1;
    }
    try testing.expect(cold > hot);
    try testing.expect(cold > 3900); // at T = 0.1 token 0 wins over 99% of the time
}

test "6.2 sampleTopK rejects bad arguments" {
    var prng = std.Random.DefaultPrng.init(0);
    const a = testing.allocator;
    try testing.expectError(error.InvalidTemperature, lesson.sampleTopK(a, &.{ 1, 2 }, 2, 0, prng.random()));
    try testing.expectError(error.InvalidK, lesson.sampleTopK(a, &.{ 1, 2 }, 0, 1, prng.random()));
    try testing.expectError(error.Empty, lesson.sampleTopK(a, &.{}, 1, 1, prng.random()));
    // k larger than the vocabulary is fine: keep everything.
    _ = try lesson.sampleTopK(a, &.{ 1, 2 }, 10, 1, prng.random());
}

test "6.3 generateGreedy drives the toy LLaMA model to the expected sentence" {
    const alloc = testing.allocator;
    var toy = try toy_model.init(alloc);
    defer toy.deinit();

    const prompt = [_]u32{toy_model.ToyModel.tokenId("hello")};
    const new_tokens = try lesson.generateGreedy(alloc, &toy.model, &prompt, 20);
    defer alloc.free(new_tokens);

    // world from a tiny model in zig, then </s> (which is not returned).
    try testing.expectEqual(@as(usize, toy_model.sentence.len - 1), new_tokens.len);
    for (new_tokens, toy_model.sentence[1..]) |id, word| {
        try testing.expectEqual(toy_model.ToyModel.tokenId(word), id);
    }

    // And it respects max_new_tokens.
    const three = try lesson.generateGreedy(alloc, &toy.model, &prompt, 3);
    defer alloc.free(three);
    try testing.expectEqual(@as(usize, 3), three.len);
}

test "6.3 the library's TextGenerator produces the same text" {
    // This one checks the toy model itself, against the library's own
    // generation loop (src/inference/generation.zig). It passes before you
    // start; it's here so you can compare your loop with TextGenerator.generate.
    const alloc = testing.allocator;
    var toy = try toy_model.init(alloc);
    defer toy.deinit();

    var generator = generation.TextGenerator.init(&toy.model, &toy.tokenizer, alloc, 0);
    try generator.setConfig(generation.GenerationConfig.deterministic());
    const result = try generator.generate("hello");
    defer result.deinit(alloc);
    try testing.expectEqualStrings(toy_model.expected_text, result.text.?);
    try testing.expectEqual(generation.StopReason.EndOfSequence, result.stop_reason);
}
