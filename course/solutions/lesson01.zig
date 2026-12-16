//! Lesson 1 reference solutions. Try the exercises first!

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

pub fn computeStrides(shape: []const usize, strides: []usize) !void {
    if (strides.len != shape.len) return error.LengthMismatch;
    var stride: usize = 1;
    var i = shape.len;
    while (i > 0) {
        i -= 1;
        strides[i] = stride;
        stride *= shape[i];
    }
}

pub fn flatIndex(strides: []const usize, indices: []const usize) !usize {
    if (strides.len != indices.len) return error.LengthMismatch;
    var offset: usize = 0;
    for (strides, indices) |s, i| offset += s * i;
    return offset;
}

pub fn transpose(allocator: std.mem.Allocator, t: Tensor(f32)) !Tensor(f32) {
    if (t.ndim() != 2) return error.NotAMatrix;
    const rows = t.shape[0];
    const cols = t.shape[1];
    var result = try Tensor(f32).init(allocator, &.{ cols, rows });
    for (0..rows) |i| {
        for (0..cols) |j| {
            result.data[j * rows + i] = t.data[i * cols + j];
        }
    }
    return result;
}
