//! Lesson 3 exercises: neural primitives. Read
//! course/lesson-03-neural-primitives.md first.
//!
//! Fill in each function, then run `zig build course-lesson-3`.
//! Delete the `_ = name;` lines as you use each parameter.

const std = @import("std");

/// Exercise 3.1: numerically stable softmax.
///
/// output[i] = exp(input[i] - max) / sum_j exp(input[j] - max)
///
/// Subtracting the maximum first changes nothing mathematically but keeps
/// exp() from overflowing to infinity on large inputs.
/// Return error.LengthMismatch if the slices differ in length and
/// error.Empty if they are empty.
pub fn softmax(input: []const f32, output: []f32) !void {
    _ = input;
    _ = output;
    return error.NotImplemented;
}

/// Exercise 3.2: RMSNorm, the normalisation LLaMA uses.
///
/// rms = sqrt(mean(x^2) + eps)
/// output[i] = input[i] / rms * weight[i]
///
/// Return error.LengthMismatch unless all three slices have the same length.
pub fn rmsNorm(input: []const f32, weight: []const f32, eps: f32, output: []f32) !void {
    _ = input;
    _ = weight;
    _ = eps;
    _ = output;
    return error.NotImplemented;
}

/// Exercise 3.3: rotary position embedding (RoPE), in place.
///
/// `x` is one vector of even length d at position `pos`. For each pair
/// (x[2i], x[2i+1]) with i in 0..d/2, rotate by the angle
///     theta = pos / 10000^(2i / d)
/// that is
///     x[2i]   = x[2i] * cos(theta) - x[2i+1] * sin(theta)
///     x[2i+1] = x[2i] * sin(theta) + x[2i+1] * cos(theta)
/// (use the old values of both on the right-hand side).
///
/// Return error.OddLength if x.len is odd.
pub fn rope(x: []f32, pos: usize) !void {
    _ = x;
    _ = pos;
    return error.NotImplemented;
}
