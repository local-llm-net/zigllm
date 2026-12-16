//! Lesson 6 reference solutions. Try the exercises first!

const std = @import("std");
const zigllm = @import("zigllm");
const LLaMAModel = zigllm.models.llama.LLaMAModel;
const SpecialTokens = zigllm.models.tokenizer.SpecialTokens;

pub fn argmax(logits: []const f32) !u32 {
    if (logits.len == 0) return error.Empty;
    var best: usize = 0;
    for (logits, 0..) |x, i| {
        if (x > logits[best]) best = i;
    }
    return @intCast(best);
}

pub fn sampleTopK(allocator: std.mem.Allocator, logits: []const f32, k: usize, temperature: f32, random: std.Random) !u32 {
    if (logits.len == 0) return error.Empty;
    if (k == 0) return error.InvalidK;
    if (!(temperature > 0)) return error.InvalidTemperature;

    // Sort token ids by logit, largest first, and keep the first k.
    const ids = try allocator.alloc(u32, logits.len);
    defer allocator.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    std.mem.sort(u32, ids, logits, struct {
        fn greater(l: []const f32, a: u32, b: u32) bool {
            return l[a] > l[b];
        }
    }.greater);
    const top = ids[0..@min(k, ids.len)];

    // Softmax over the survivors, with temperature.
    const probs = try allocator.alloc(f32, top.len);
    defer allocator.free(probs);
    const max = logits[top[0]] / temperature;
    var sum: f32 = 0;
    for (top, probs) |id, *p| {
        p.* = @exp(logits[id] / temperature - max);
        sum += p.*;
    }

    // Walk the cumulative distribution.
    const r = random.float(f32) * sum;
    var acc: f32 = 0;
    for (top, probs) |id, p| {
        acc += p;
        if (r < acc) return id;
    }
    return top[top.len - 1]; // only reached through rounding
}

pub fn generateGreedy(allocator: std.mem.Allocator, model: *const LLaMAModel, prompt: []const u32, max_new_tokens: usize) ![]u32 {
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(allocator);
    try tokens.appendSlice(allocator, prompt);

    for (0..max_new_tokens) |_| {
        var logits = try model.forward(tokens.items);
        defer logits.deinit();
        const vocab = logits.shape[1];
        const last = logits.data[(tokens.items.len - 1) * vocab ..][0..vocab];
        const next = try argmax(last);
        if (next == SpecialTokens.EOS) break;
        try tokens.append(allocator, next);
    }
    return allocator.dupe(u32, tokens.items[prompt.len..]);
}
