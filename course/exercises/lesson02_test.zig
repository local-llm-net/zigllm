//! Tests for lesson 2. Run with `zig build course-lesson-2`.
//! You don't need to edit this file: your code goes in lesson02.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const Tensor = zigllm.foundation.tensor.Tensor;
const matrix_ops = zigllm.linear_algebra.matrix_ops;

fn fillPattern(data: []f32, seed: f32) void {
    for (data, 0..) |*x, i| {
        const f: f32 = @floatFromInt(i);
        x.* = @sin(f * 0.37 + seed) * 2.0;
    }
}

test "2.1 dot: small example" {
    try testing.expectEqual(@as(f32, 32), try lesson.dot(&.{ 1, 2, 3 }, &.{ 4, 5, 6 }));
    try testing.expectEqual(@as(f32, 0), try lesson.dot(&.{}, &.{}));
    try testing.expectError(error.LengthMismatch, lesson.dot(&.{ 1, 2 }, &.{1}));
}

test "2.2 dotSimd matches dot for every length from 0 to 40" {
    var a: [40]f32 = undefined;
    var b: [40]f32 = undefined;
    fillPattern(&a, 0.1);
    fillPattern(&b, 1.7);
    for (0..a.len + 1) |len| {
        const expected = try lesson.dot(a[0..len], b[0..len]);
        const got = try lesson.dotSimd(a[0..len], b[0..len]);
        // Adding in a different order rounds differently, so allow a little slack.
        try testing.expectApproxEqAbs(expected, got, 1e-4);
    }
    try testing.expectError(error.LengthMismatch, lesson.dotSimd(a[0..9], b[0..8]));
}

test "2.3 matmulSimd matches Tensor.matmul and matrix_ops.matmulSIMD" {
    const alloc = testing.allocator;
    // 13 columns: one full 8-lane block plus a 5-column scalar tail.
    const cases = [_][3]usize{ .{ 1, 1, 1 }, .{ 2, 3, 4 }, .{ 5, 7, 13 }, .{ 4, 16, 24 } };
    for (cases) |c| {
        var a = try Tensor(f32).init(alloc, &.{ c[0], c[1] });
        defer a.deinit();
        var b = try Tensor(f32).init(alloc, &.{ c[1], c[2] });
        defer b.deinit();
        fillPattern(a.data, 0.3);
        fillPattern(b.data, 2.1);

        var naive = try a.matmul(b, alloc);
        defer naive.deinit();
        var library_simd = try matrix_ops.matmulSIMD(f32, a, b, alloc);
        defer library_simd.deinit();
        var yours = try lesson.matmulSimd(alloc, a, b);
        defer yours.deinit();

        try testing.expectEqualSlices(usize, naive.shape, yours.shape);
        for (naive.data, library_simd.data, yours.data) |n, s, y| {
            try testing.expectApproxEqAbs(n, y, 1e-4);
            try testing.expectApproxEqAbs(s, y, 1e-4);
        }
    }
}

test "2.3 matmulSimd rejects incompatible shapes" {
    const alloc = testing.allocator;
    var a = try Tensor(f32).init(alloc, &.{ 2, 3 });
    defer a.deinit();
    var b = try Tensor(f32).init(alloc, &.{ 4, 2 });
    defer b.deinit();
    try testing.expectError(error.IncompatibleShapes, lesson.matmulSimd(alloc, a, b));
}
