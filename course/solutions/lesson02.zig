//! Lesson 2 reference solutions. Try the exercises first!

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

pub const lanes = 8;
pub const Vec = @Vector(lanes, f32);

pub fn dot(a: []const f32, b: []const f32) !f32 {
    if (a.len != b.len) return error.LengthMismatch;
    var sum: f32 = 0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

pub fn dotSimd(a: []const f32, b: []const f32) !f32 {
    if (a.len != b.len) return error.LengthMismatch;
    var acc: Vec = @splat(0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const va: Vec = a[i..][0..lanes].*;
        const vb: Vec = b[i..][0..lanes].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

pub fn matmulSimd(allocator: std.mem.Allocator, a: Tensor(f32), b: Tensor(f32)) !Tensor(f32) {
    if (a.ndim() != 2 or b.ndim() != 2 or a.shape[1] != b.shape[0]) return error.IncompatibleShapes;
    const m = a.shape[0];
    const k = a.shape[1];
    const n = b.shape[1];
    var result = try Tensor(f32).init(allocator, &.{ m, n });

    for (0..m) |i| {
        var j: usize = 0;
        while (j + lanes <= n) : (j += lanes) {
            var acc: Vec = @splat(0);
            for (0..k) |l| {
                const a_il: Vec = @splat(a.data[i * k + l]);
                const b_row: Vec = b.data[l * n + j ..][0..lanes].*;
                acc += a_il * b_row;
            }
            result.data[i * n + j ..][0..lanes].* = acc;
        }
        while (j < n) : (j += 1) {
            var sum: f32 = 0;
            for (0..k) |l| sum += a.data[i * k + l] * b.data[l * n + j];
            result.data[i * n + j] = sum;
        }
    }
    return result;
}
