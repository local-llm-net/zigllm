//! Lesson 4 exercises: attention and the transformer block. Read
//! course/lesson-04-attention-transformer.md first.
//!
//! Fill in each function, then run `zig build course-lesson-4`.
//! Delete the `_ = name;` lines as you use each parameter.
//!
//! All tensors here are 2-D: one row per token. You may use anything from
//! the library (`Tensor.matmul`, ...) and from your earlier lessons' ideas.

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

/// Exercise 4.1: the causal mask.
///
/// Return a [seq_len, seq_len] tensor with 0 where column j <= row i (token i
/// may look at token j) and -inf where j > i (the future).
pub fn causalMask(allocator: std.mem.Allocator, seq_len: usize) !Tensor(f32) {
    _ = allocator;
    _ = seq_len;
    return error.NotImplemented;
}

/// Exercise 4.2: single-head scaled dot-product attention.
///
/// q, k, v are [seq_len, d]. Compute
///     scores  = q k^T / sqrt(d)          [seq_len, seq_len]
///     scores += mask                     (only if `causal`)
///     weights = softmax of each row
///     output  = weights v                [seq_len, d]
///
/// Return error.IncompatibleShapes unless q, k and v are all 2-D with the
/// same shape.
pub fn attention(allocator: std.mem.Allocator, q: Tensor(f32), k: Tensor(f32), v: Tensor(f32), causal: bool) !Tensor(f32) {
    _ = allocator;
    _ = q;
    _ = k;
    _ = v;
    _ = causal;
    return error.NotImplemented;
}

/// Exercise 4.3: the SwiGLU feed-forward network used by LLaMA.
///
/// x is [seq_len, d_model]; w_gate and w_up are [d_model, d_ff]; w_down is
/// [d_ff, d_model].
///     gate = silu(x w_gate)        silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
///     up   = x w_up
///     out  = (gate * up) w_down    (* is element-wise)
///
/// Return a [seq_len, d_model] tensor. Shape errors from Tensor.matmul may
/// simply be passed on with `try`.
pub fn swigluFfn(allocator: std.mem.Allocator, x: Tensor(f32), w_gate: Tensor(f32), w_up: Tensor(f32), w_down: Tensor(f32)) !Tensor(f32) {
    _ = allocator;
    _ = x;
    _ = w_gate;
    _ = w_up;
    _ = w_down;
    return error.NotImplemented;
}
