//! Tests for lesson 3. Run with `zig build course-lesson-3`.
//! You don't need to edit this file: your code goes in lesson03.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const Tensor = zigllm.foundation.tensor.Tensor;
const normalization = zigllm.neural_primitives.normalization;
const embeddings = zigllm.neural_primitives.embeddings;

test "3.1 softmax: known values, sums to one" {
    var out: [3]f32 = undefined;
    try lesson.softmax(&.{ 1, 2, 3 }, &out);
    try testing.expectApproxEqAbs(@as(f32, 0.09003057), out[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.24472847), out[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.66524096), out[2], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1), out[0] + out[1] + out[2], 1e-6);
}

test "3.1 softmax is stable for large inputs" {
    // exp(1000) overflows f32. A stable softmax never computes it.
    var out: [3]f32 = undefined;
    try lesson.softmax(&.{ 1000, 1001, 1002 }, &out);
    for (out) |p| try testing.expect(std.math.isFinite(p));
    try testing.expectApproxEqAbs(@as(f32, 0.66524096), out[2], 1e-6);
}

test "3.1 softmax handles -inf (a masked position) and rejects bad input" {
    var out: [3]f32 = undefined;
    try lesson.softmax(&.{ 0, -std.math.inf(f32), 0 }, &out);
    try testing.expectEqualSlices(f32, &.{ 0.5, 0, 0.5 }, &out);
    try testing.expectError(error.LengthMismatch, lesson.softmax(&.{ 1, 2 }, &out));
    try testing.expectError(error.Empty, lesson.softmax(&.{}, out[0..0]));
}

test "3.2 rmsNorm matches the library's rmsNorm, row by row" {
    const alloc = testing.allocator;
    const rows = 3;
    const dim = 8;
    var x = try Tensor(f32).init(alloc, &.{ rows, dim });
    defer x.deinit();
    var w = try Tensor(f32).init(alloc, &.{dim});
    defer w.deinit();
    for (x.data, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3.0;
    for (w.data, 0..) |*v, i| v.* = 0.5 + @as(f32, @floatFromInt(i)) * 0.25;

    var expected = try normalization.rmsNorm(f32, x, w, alloc);
    defer expected.deinit();

    var row_out: [dim]f32 = undefined;
    for (0..rows) |r| {
        // The library uses eps = 1e-6 (NORM_EPSILON in normalization.zig).
        try lesson.rmsNorm(x.data[r * dim ..][0..dim], w.data, 1e-6, &row_out);
        for (expected.data[r * dim ..][0..dim], row_out) |e, y| try testing.expectApproxEqAbs(e, y, 1e-5);
    }
    try testing.expectError(error.LengthMismatch, lesson.rmsNorm(x.data[0..4], w.data, 1e-6, &row_out));
}

test "3.3 rope at position 0 changes nothing" {
    var x = [_]f32{ 1, 2, 3, 4 };
    try lesson.rope(&x, 0);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &x);
}

test "3.3 rope matches embeddings.rotaryPositionalEmbedding" {
    const alloc = testing.allocator;
    const seq = 6;
    const dim = 8;
    var e = try Tensor(f32).init(alloc, &.{ seq, dim });
    defer e.deinit();
    for (e.data, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.7);

    var expected = try embeddings.rotaryPositionalEmbedding(alloc, seq, dim, e);
    defer expected.deinit();

    for (0..seq) |pos| {
        var row: [dim]f32 = e.data[pos * dim ..][0..dim].*;
        try lesson.rope(&row, pos);
        for (expected.data[pos * dim ..][0..dim], row) |want, got| try testing.expectApproxEqAbs(want, got, 1e-5);
    }
}

test "3.3 rope is a rotation: it keeps each pair's length" {
    var x = [_]f32{ 3, 4, -1, 2, 0.5, -0.5 };
    const before = x;
    try lesson.rope(&x, 17);
    var i: usize = 0;
    while (i < x.len) : (i += 2) {
        const len_before = @sqrt(before[i] * before[i] + before[i + 1] * before[i + 1]);
        const len_after = @sqrt(x[i] * x[i] + x[i + 1] * x[i + 1]);
        try testing.expectApproxEqAbs(len_before, len_after, 1e-5);
    }
    var odd = [_]f32{ 1, 2, 3 };
    try testing.expectError(error.OddLength, lesson.rope(&odd, 1));
}
