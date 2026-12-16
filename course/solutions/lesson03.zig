//! Lesson 3 reference solutions. Try the exercises first!

const std = @import("std");

pub fn softmax(input: []const f32, output: []f32) !void {
    if (input.len != output.len) return error.LengthMismatch;
    if (input.len == 0) return error.Empty;
    var max: f32 = -std.math.inf(f32);
    for (input) |x| max = @max(max, x);
    var sum: f32 = 0;
    for (input, output) |x, *y| {
        y.* = @exp(x - max);
        sum += y.*;
    }
    for (output) |*y| y.* /= sum;
}

pub fn rmsNorm(input: []const f32, weight: []const f32, eps: f32, output: []f32) !void {
    if (input.len != weight.len or input.len != output.len) return error.LengthMismatch;
    var sum_sq: f32 = 0;
    for (input) |x| sum_sq += x * x;
    const rms = @sqrt(sum_sq / @as(f32, @floatFromInt(input.len)) + eps);
    for (input, weight, output) |x, w, *y| y.* = x / rms * w;
}

pub fn rope(x: []f32, pos: usize) !void {
    if (x.len % 2 != 0) return error.OddLength;
    const d: f32 = @floatFromInt(x.len);
    const p: f32 = @floatFromInt(pos);
    for (0..x.len / 2) |i| {
        const fi: f32 = @floatFromInt(i);
        const theta = p / std.math.pow(f32, 10000.0, 2.0 * fi / d);
        const c = @cos(theta);
        const s = @sin(theta);
        const a = x[2 * i];
        const b = x[2 * i + 1];
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}
