//! Tests for lesson 1. Run with `zig build course-lesson-1`.
//! You don't need to edit this file: your code goes in lesson01.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const Tensor = zigllm.foundation.tensor.Tensor;

test "1.1 computeStrides: the example from the lesson" {
    var strides: [3]usize = undefined;
    try lesson.computeStrides(&.{ 2, 3, 4 }, &strides);
    try testing.expectEqualSlices(usize, &.{ 12, 4, 1 }, &strides);
}

test "1.1 computeStrides matches Tensor.init for several shapes" {
    const shapes = [_][]const usize{ &.{7}, &.{ 3, 5 }, &.{ 2, 1, 4 }, &.{ 2, 3, 4, 5 } };
    for (shapes) |shape| {
        var t = try Tensor(f32).init(testing.allocator, shape);
        defer t.deinit();
        var strides: [4]usize = undefined;
        try lesson.computeStrides(shape, strides[0..shape.len]);
        try testing.expectEqualSlices(usize, t.strides, strides[0..shape.len]);
    }
}

test "1.1 computeStrides rejects a wrong-sized output" {
    var strides: [2]usize = undefined;
    try testing.expectError(error.LengthMismatch, lesson.computeStrides(&.{ 2, 3, 4 }, &strides));
}

test "1.2 flatIndex agrees with Tensor.get on every element" {
    var t = try Tensor(f32).init(testing.allocator, &.{ 2, 3, 4 });
    defer t.deinit();
    // Store each element's own memory position in it.
    for (t.data, 0..) |*x, i| x.* = @floatFromInt(i);

    for (0..2) |a| for (0..3) |b| for (0..4) |c| {
        const idx = [_]usize{ a, b, c };
        const offset = try lesson.flatIndex(t.strides, &idx);
        try testing.expectEqual(try t.get(&idx), @as(f32, @floatFromInt(offset)));
    };
}

test "1.2 flatIndex rejects mismatched lengths" {
    try testing.expectError(error.LengthMismatch, lesson.flatIndex(&.{ 4, 1 }, &.{ 1, 2, 3 }));
}

test "1.3 transpose a 2x3 matrix" {
    var a = try Tensor(f32).init(testing.allocator, &.{ 2, 3 });
    defer a.deinit();
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });

    var at = try lesson.transpose(testing.allocator, a);
    defer at.deinit();
    try testing.expectEqualSlices(usize, &.{ 3, 2 }, at.shape);
    try testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, at.data);
}

test "1.3 (A B)^T == B^T A^T, using the library's matmul" {
    const alloc = testing.allocator;
    var a = try Tensor(f32).init(alloc, &.{ 2, 3 });
    defer a.deinit();
    var b = try Tensor(f32).init(alloc, &.{ 3, 4 });
    defer b.deinit();
    for (a.data, 0..) |*x, i| x.* = @floatFromInt(i + 1);
    for (b.data, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i)) * 0.5 - 2;

    var ab = try a.matmul(b, alloc);
    defer ab.deinit();
    var ab_t = try lesson.transpose(alloc, ab);
    defer ab_t.deinit();

    var a_t = try lesson.transpose(alloc, a);
    defer a_t.deinit();
    var b_t = try lesson.transpose(alloc, b);
    defer b_t.deinit();
    var bt_at = try b_t.matmul(a_t, alloc);
    defer bt_at.deinit();

    try testing.expectEqualSlices(usize, ab_t.shape, bt_at.shape);
    try testing.expectEqualSlices(f32, ab_t.data, bt_at.data);
}

test "1.3 transpose rejects a 3-D tensor" {
    var t = try Tensor(f32).init(testing.allocator, &.{ 2, 2, 2 });
    defer t.deinit();
    try testing.expectError(error.NotAMatrix, lesson.transpose(testing.allocator, t));
}
