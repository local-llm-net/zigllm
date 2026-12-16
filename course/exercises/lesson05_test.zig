//! Tests for lesson 5. Run with `zig build course-lesson-5`.
//! You don't need to edit this file: your code goes in lesson05.zig.

const std = @import("std");
const testing = std.testing;
const zigllm = @import("zigllm");
const lesson = @import("lesson");
const Tensor = zigllm.foundation.tensor.Tensor;
const quantization = zigllm.linear_algebra.quantization;
const tokenizer = zigllm.models.tokenizer;
const gguf = zigllm.models.gguf;

fn sampleWeights() [32]f32 {
    var v: [32]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 1.3) * 0.8;
    v[5] = -1.27; // the largest magnitude, so scale = 0.01
    return v;
}

test "5.1 quantizeQ8_0 matches the library's Q8_0 bytes" {
    const alloc = testing.allocator;
    const values = sampleWeights();
    const block = try lesson.quantizeQ8_0(&values);
    try testing.expectApproxEqAbs(@as(f32, 0.01), block.scale, 1e-7);
    try testing.expectEqual(@as(i8, -127), block.qs[5]);

    // The library stores each block as 4 bytes of f32 scale then 32 int8s.
    var t = try Tensor(f32).init(alloc, &.{32});
    defer t.deinit();
    @memcpy(t.data, &values);
    var q = try quantization.quantizeTensor(.Q8_0, t, alloc);
    defer q.deinit();
    try testing.expectEqual(q.params[0].Q8_0.scale, block.scale);
    try testing.expectEqualSlices(u8, q.data[4..36], std.mem.asBytes(&block.qs));
}

test "5.1 dequantizeQ8_0: the round trip is close, and zeros stay zero" {
    const values = sampleWeights();
    const block = try lesson.quantizeQ8_0(&values);
    var back: [32]f32 = undefined;
    try lesson.dequantizeQ8_0(block, &back);
    // Rounding to the nearest step loses at most half a step.
    for (values, back) |v, b| try testing.expect(@abs(v - b) <= block.scale / 2 + 1e-6);

    const zeros = [_]f32{0} ** 32;
    const zblock = try lesson.quantizeQ8_0(&zeros);
    try testing.expectEqual(@as(f32, 0), zblock.scale);
    try lesson.dequantizeQ8_0(zblock, &back);
    try testing.expectEqualSlices(f32, &zeros, &back);
}

test "5.2 bpeMerge: the classic 'lower' example" {
    const alloc = testing.allocator;
    const merges = [_]lesson.Merge{
        .{ .left = "l", .right = "o" },
        .{ .left = "lo", .right = "w" },
        .{ .left = "e", .right = "r" },
    };
    const out = try lesson.bpeMerge(alloc, &.{ "l", "o", "w", "e", "r" }, &merges);
    defer lesson.freeSymbols(alloc, out);
    try testing.expectEqual(@as(usize, 2), out.len);
    try testing.expectEqualStrings("low", out[0]);
    try testing.expectEqualStrings("er", out[1]);
}

test "5.2 bpeMerge: lowest rank first, leftmost on ties" {
    const alloc = testing.allocator;
    // "a a a": both pairs are "a a". The leftmost merges first, giving
    // "aa a", and there's no "aa a" merge, so we stop there.
    const merges = [_]lesson.Merge{.{ .left = "a", .right = "a" }};
    const out = try lesson.bpeMerge(alloc, &.{ "a", "a", "a" }, &merges);
    defer lesson.freeSymbols(alloc, out);
    try testing.expectEqual(@as(usize, 2), out.len);
    try testing.expectEqualStrings("aa", out[0]);
    try testing.expectEqualStrings("a", out[1]);
}

test "5.2 bpeMerge agrees with BPETokenizer.encode" {
    const alloc = testing.allocator;
    const sp = "\xe2\x96\x81"; // the SentencePiece word marker, shown as ▁
    const merges = [_]lesson.Merge{
        .{ .left = sp, .right = "h" },
        .{ .left = "l", .right = "l" },
        .{ .left = "ll", .right = "o" },
        .{ .left = sp ++ "h", .right = "e" },
        .{ .left = "w", .right = "o" },
    };

    var bpe = try tokenizer.BPETokenizer.init(alloc, 64);
    defer bpe.deinit();
    const pieces = [_][]const u8{ sp, "h", "e", "l", "o", "w", "r", "d", sp ++ "h", "ll", "llo", sp ++ "he", "wo" };
    for (pieces, 4..) |p, id| try bpe.vocabulary.addToken(p, 0, @intCast(id), false);
    for (merges, 0..) |m, rank| try bpe.addMerge(m.left, m.right, @intCast(rank));

    // The library turns "hello world" into ▁hello▁world and splits it into
    // characters before merging. Do the same by hand.
    const chars = [_][]const u8{ sp, "h", "e", "l", "l", "o", sp, "w", "o", "r", "l", "d" };
    const out = try lesson.bpeMerge(alloc, &chars, &merges);
    defer lesson.freeSymbols(alloc, out);

    const ids = try bpe.encode("hello world");
    defer alloc.free(ids);
    // ids = <s>, the pieces..., </s>
    try testing.expectEqual(out.len + 2, ids.len);
    for (out, ids[1 .. ids.len - 1]) |sym, id| {
        try testing.expectEqualStrings(bpe.vocabulary.getTokenPiece(id).?.piece, sym);
    }
}

/// A minimal GGUF v3 file: header, one metadata entry, no tensors.
fn writeTinyGguf(buf: *std.ArrayList(u8), alloc: std.mem.Allocator) !void {
    var tmp: [8]u8 = undefined;
    try buf.appendSlice(alloc, "GGUF");
    std.mem.writeInt(u32, tmp[0..4], 3, .little);
    try buf.appendSlice(alloc, tmp[0..4]); // version
    std.mem.writeInt(u64, &tmp, 0, .little);
    try buf.appendSlice(alloc, &tmp); // tensor count
    std.mem.writeInt(u64, &tmp, 1, .little);
    try buf.appendSlice(alloc, &tmp); // metadata count
    // key: u64 length, bytes
    const key = "general.name";
    std.mem.writeInt(u64, &tmp, key.len, .little);
    try buf.appendSlice(alloc, &tmp);
    try buf.appendSlice(alloc, key);
    // value type 8 = STRING, then u64 length, bytes
    std.mem.writeInt(u32, tmp[0..4], 8, .little);
    try buf.appendSlice(alloc, tmp[0..4]);
    const value = "toy";
    std.mem.writeInt(u64, &tmp, value.len, .little);
    try buf.appendSlice(alloc, &tmp);
    try buf.appendSlice(alloc, value);
}

test "5.3 parseGgufHeader agrees with the library's GGUFReader" {
    const alloc = testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(alloc);
    try writeTinyGguf(&buf, alloc);

    const header = try lesson.parseGgufHeader(buf.items);
    try testing.expectEqual(@as(u32, 3), header.version);
    try testing.expectEqual(@as(u64, 0), header.tensor_count);
    try testing.expectEqual(@as(u64, 1), header.metadata_kv_count);

    // Write the same bytes to a file and open it with the real reader.
    var dir = testing.tmpDir(.{});
    defer dir.cleanup();
    try dir.dir.writeFile(.{ .sub_path = "tiny.gguf", .data = buf.items });
    const path = try dir.dir.realpathAlloc(alloc, "tiny.gguf");
    defer alloc.free(path);

    var reader = try gguf.GGUFReader.open(path, alloc);
    defer reader.close();
    try testing.expectEqual(reader.header.version, header.version);
    try testing.expectEqual(reader.header.tensor_count, header.tensor_count);
    try testing.expectEqual(reader.header.metadata_kv_count, header.metadata_kv_count);
    try testing.expectEqualStrings("toy", reader.getMetadata("general.name").?.STRING);
}

test "5.3 parseGgufHeader rejects short and non-GGUF input" {
    try testing.expectError(error.TooShort, lesson.parseGgufHeader("GGUF"));
    try testing.expectError(error.BadMagic, lesson.parseGgufHeader("GGML" ++ "\x00" ** 20));
}
