//! Lesson 1 exercises: tensors. Read course/lesson-01-tensors.md first.
//!
//! Fill in each function, then run `zig build course-lesson-1`.
//! Each stub ignores its arguments with `_ = name;` lines and returns
//! error.NotImplemented. Delete those lines when you write your code (Zig
//! rejects a discard of a parameter you also use).

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

/// Exercise 1.1: row-major strides.
///
/// Write into `strides` how many elements you skip in memory when you move one
/// step along each dimension. The last dimension has stride 1; each earlier
/// stride is the next stride times the next dimension's size.
/// Example: shape {2, 3, 4} gives strides {12, 4, 1}.
///
/// Return error.LengthMismatch if `strides.len != shape.len`.
pub fn computeStrides(shape: []const usize, strides: []usize) !void {
    _ = shape;
    _ = strides;
    return error.NotImplemented;
}

/// Exercise 1.2: from coordinates to a position in memory.
///
/// Return sum(indices[i] * strides[i]).
/// Example: strides {12, 4, 1} and indices {1, 2, 3} give 12 + 8 + 3 = 23.
///
/// Return error.LengthMismatch if the slices have different lengths.
pub fn flatIndex(strides: []const usize, indices: []const usize) !usize {
    _ = strides;
    _ = indices;
    return error.NotImplemented;
}

/// Exercise 1.3: transpose a 2-D tensor.
///
/// Return a new [cols, rows] tensor whose element [j, i] is t's element [i, j].
/// Allocate it with `Tensor(f32).init(allocator, ...)`; the caller frees it.
///
/// Return error.NotAMatrix if `t` is not 2-D.
pub fn transpose(allocator: std.mem.Allocator, t: Tensor(f32)) !Tensor(f32) {
    _ = allocator;
    _ = t;
    return error.NotImplemented;
}
