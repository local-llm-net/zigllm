//! Lesson 4 reference solutions. Try the exercises first!

const std = @import("std");
const zigllm = @import("zigllm");
const Tensor = zigllm.foundation.tensor.Tensor;

pub fn causalMask(allocator: std.mem.Allocator, seq_len: usize) !Tensor(f32) {
    var mask = try Tensor(f32).init(allocator, &.{ seq_len, seq_len });
    for (0..seq_len) |i| {
        for (0..seq_len) |j| {
            mask.data[i * seq_len + j] = if (j <= i) 0 else -std.math.inf(f32);
        }
    }
    return mask;
}

pub fn attention(allocator: std.mem.Allocator, q: Tensor(f32), k: Tensor(f32), v: Tensor(f32), causal: bool) !Tensor(f32) {
    if (q.ndim() != 2 or !std.mem.eql(usize, q.shape, k.shape) or !std.mem.eql(usize, q.shape, v.shape)) {
        return error.IncompatibleShapes;
    }
    const n = q.shape[0];
    const d = q.shape[1];
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    const weights = try allocator.alloc(f32, n);
    defer allocator.free(weights);

    var out = try Tensor(f32).init(allocator, &.{ n, d });
    errdefer out.deinit();

    for (0..n) |i| {
        // Scores for query i against every key, then softmax.
        var max: f32 = -std.math.inf(f32);
        for (0..n) |j| {
            var s: f32 = 0;
            for (0..d) |c| s += q.data[i * d + c] * k.data[j * d + c];
            s *= scale;
            if (causal and j > i) s = -std.math.inf(f32);
            weights[j] = s;
            max = @max(max, s);
        }
        var sum: f32 = 0;
        for (weights) |*w| {
            w.* = @exp(w.* - max);
            sum += w.*;
        }
        // Weighted sum of the value rows.
        for (0..n) |j| {
            const w = weights[j] / sum;
            for (0..d) |c| out.data[i * d + c] += w * v.data[j * d + c];
        }
    }
    return out;
}

pub fn swigluFfn(allocator: std.mem.Allocator, x: Tensor(f32), w_gate: Tensor(f32), w_up: Tensor(f32), w_down: Tensor(f32)) !Tensor(f32) {
    var gate = try x.matmul(w_gate, allocator);
    defer gate.deinit();
    var up = try x.matmul(w_up, allocator);
    defer up.deinit();
    for (gate.data, up.data) |*g, u| {
        const silu = g.* / (1.0 + @exp(-g.*));
        g.* = silu * u;
    }
    return gate.matmul(w_down, allocator);
}
