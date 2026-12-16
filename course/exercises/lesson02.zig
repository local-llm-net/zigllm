//! Lesson 2 exercises: linear algebra and SIMD. Read
//! course/lesson-02-linear-algebra-simd.md first.
//!
//! Fill in each function, then run `zig build course-lesson-2`.
//! Delete the `_ = name;` lines as you use each parameter.

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

/// The SIMD width used in this lesson: 8 lanes of f32 (256 bits).
pub const lanes = 8;
pub const Vec = @Vector(lanes, f32);

/// Exercise 2.1: dot product, one element at a time.
///
/// Return a[0]*b[0] + a[1]*b[1] + ... Return error.LengthMismatch if the
/// slices have different lengths. The dot product of two empty slices is 0.
pub fn dot(a: []const f32, b: []const f32) !f32 {
    _ = a;
    _ = b;
    return error.NotImplemented;
}

/// Exercise 2.2: the same dot product, eight elements at a time.
///
/// Walk the slices in chunks of `lanes`. Load each chunk into a `Vec`
/// (`const va: Vec = a[i..][0..lanes].*;`), multiply, and add into a `Vec`
/// accumulator. Then add up the accumulator's lanes with `@reduce(.Add, acc)`
/// and finish the leftover tail (fewer than 8 elements) with a scalar loop.
///
/// Return error.LengthMismatch if the slices have different lengths.
pub fn dotSimd(a: []const f32, b: []const f32) !f32 {
    _ = a;
    _ = b;
    return error.NotImplemented;
}

/// Exercise 2.3: matrix multiplication with SIMD, the way
/// src/linear_algebra/matrix_ops.zig does it.
///
/// For each row i of `a` (m x k) and each block of 8 columns j..j+8 of `b`
/// (k x n): start a `Vec` accumulator at zero, then for every l in 0..k add
/// `@as(Vec, @splat(a[i, l])) * b[l, j..j+8]`. Store the accumulator into
/// result[i, j..j+8]. Columns left over at the end (n not a multiple of 8) are
/// done with a scalar loop.
///
/// Return error.IncompatibleShapes unless both are 2-D and a's columns equal
/// b's rows. Allocate the m x n result with `Tensor(f32).init`.
pub fn matmulSimd(allocator: std.mem.Allocator, a: Tensor(f32), b: Tensor(f32)) !Tensor(f32) {
    _ = allocator;
    _ = a;
    _ = b;
    return error.NotImplemented;
}
