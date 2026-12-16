//! Tests for lesson 4. Run with `zig build course-lesson-4`.
//! You don't need to edit this file: your code goes in lesson04.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const Tensor = zigllm.foundation.tensor.Tensor;
const attn = zigllm.transformers.attention;
const FeedForward = zigllm.transformers.feed_forward.FeedForward;

fn fillPattern(data: []f32, seed: f32) void {
    for (data, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.61 + seed);
}

/// View a [n, d] tensor as [1, 1, n, d] (one batch, one head), the shape the
/// library's scaledDotProductAttention expects.
fn as4d(alloc: std.mem.Allocator, t: Tensor(f32)) !Tensor(f32) {
    const r = try Tensor(f32).init(alloc, &.{ 1, 1, t.shape[0], t.shape[1] });
    @memcpy(r.data, t.data);
    return r;
}

test "4.1 causalMask matches attention.createCausalMask" {
    const alloc = testing.allocator;
    for ([_]usize{ 1, 2, 5 }) |n| {
        var want = try attn.createCausalMask(alloc, n);
        defer want.deinit();
        var got = try lesson.causalMask(alloc, n);
        defer got.deinit();
        try testing.expectEqualSlices(usize, want.shape, got.shape);
        try testing.expectEqualSlices(f32, want.data, got.data);
    }
}

test "4.2 attention matches scaledDotProductAttention, with and without the mask" {
    const alloc = testing.allocator;
    const n = 5;
    const d = 4;
    var q = try Tensor(f32).init(alloc, &.{ n, d });
    defer q.deinit();
    var k = try Tensor(f32).init(alloc, &.{ n, d });
    defer k.deinit();
    var v = try Tensor(f32).init(alloc, &.{ n, d });
    defer v.deinit();
    fillPattern(q.data, 0.0);
    fillPattern(k.data, 1.3);
    fillPattern(v.data, 2.9);

    var q4 = try as4d(alloc, q);
    defer q4.deinit();
    var k4 = try as4d(alloc, k);
    defer k4.deinit();
    var v4 = try as4d(alloc, v);
    defer v4.deinit();
    var mask = try attn.createCausalMask(alloc, n);
    defer mask.deinit();

    for ([_]bool{ false, true }) |causal| {
        var want = try attn.scaledDotProductAttention(q4, k4, v4, if (causal) mask else null, alloc);
        defer want.deinit();
        var got = try lesson.attention(alloc, q, k, v, causal);
        defer got.deinit();
        try testing.expectEqualSlices(usize, &.{ n, d }, got.shape);
        for (want.data, got.data) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
    }
}

test "4.2 with the causal mask, the first token can only see itself" {
    const alloc = testing.allocator;
    var q = try Tensor(f32).init(alloc, &.{ 3, 2 });
    defer q.deinit();
    var k = try Tensor(f32).init(alloc, &.{ 3, 2 });
    defer k.deinit();
    var v = try Tensor(f32).init(alloc, &.{ 3, 2 });
    defer v.deinit();
    fillPattern(q.data, 0.5);
    fillPattern(k.data, 0.9);
    @memcpy(v.data, &[_]f32{ 10, 20, 30, 40, 50, 60 });

    var out = try lesson.attention(alloc, q, k, v, true);
    defer out.deinit();
    try testing.expectApproxEqAbs(@as(f32, 10), out.data[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 20), out.data[1], 1e-5);

    var bad = try Tensor(f32).init(alloc, &.{ 2, 2 });
    defer bad.deinit();
    try testing.expectError(error.IncompatibleShapes, lesson.attention(alloc, q, bad, v, false));
}

test "4.3 swigluFfn matches the library's SwiGLU FeedForward" {
    const alloc = testing.allocator;
    const n = 3;
    const d_model = 4;
    const d_ff = 6;
    var ffn = try FeedForward.init(alloc, d_model, d_ff, .SwiGLU);
    defer ffn.deinit();

    var x = try Tensor(f32).init(alloc, &.{ n, d_model });
    defer x.deinit();
    fillPattern(x.data, 0.2);

    // FeedForward.forwardSwiGLU computes (x·w1) * silu(x·w3), then ·w2.
    // So the library's w3 is the gate (the one that goes through SiLU) and
    // w1 is the up projection.
    var out = try ffn.forward(x);
    defer out.deinit();
    var got = try lesson.swigluFfn(alloc, x, ffn.w3.?, ffn.w1, ffn.w2);
    defer got.deinit();

    try testing.expectEqualSlices(usize, &.{ n, d_model }, got.shape);
    for (out.data, got.data) |w, g| try testing.expectApproxEqAbs(w, g, 1e-5);
}
