//! Lesson 5 exercises: tokenisation, quantisation and GGUF. Read
//! course/lesson-05-tokens-quantisation-gguf.md first.
//!
//! Fill in each function, then run `zig build course-lesson-5`.
//! Delete the `_ = name;` lines as you use each parameter.

const std = @import("std");

/// One Q8_0 block: 32 weights stored as one f32 scale plus 32 signed bytes.
pub const Q8Block = struct {
    scale: f32,
    qs: [32]i8,
};

/// Exercise 5.1a: quantise 32 floats to Q8_0.
///
///     scale = max(|v|) / 127
///     qs[i] = round(v[i] / scale), clamped to -127..127
///
/// If every value is zero, use scale = 0 and all-zero qs.
pub fn quantizeQ8_0(values: *const [32]f32) !Q8Block {
    _ = values;
    return error.NotImplemented;
}

/// Exercise 5.1b: turn a Q8_0 block back into floats: out[i] = qs[i] * scale.
pub fn dequantizeQ8_0(block: Q8Block, out: *[32]f32) !void {
    _ = block;
    _ = out;
    return error.NotImplemented;
}

/// A BPE merge rule: the adjacent symbols `left` and `right` may be joined.
/// A merge's rank is its position in the merge list; lower ranks go first.
pub const Merge = struct { left: []const u8, right: []const u8 };

/// Exercise 5.2: the BPE merge loop.
///
/// Start from `symbols` (for example the characters of a word). Repeat:
///   - find the adjacent pair (symbols[i], symbols[i+1]) whose merge has the
///     lowest rank (the leftmost one if several pairs share it),
///   - replace the pair with one symbol, their concatenation,
/// until no adjacent pair has a merge. Return the final symbols.
///
/// The returned slice and every string in it must be allocated with
/// `allocator`; the caller frees them with `freeSymbols`.
pub fn bpeMerge(allocator: std.mem.Allocator, symbols: []const []const u8, merges: []const Merge) ![][]u8 {
    _ = allocator;
    _ = symbols;
    _ = merges;
    return error.NotImplemented;
}

/// Frees what `bpeMerge` returns. (Provided; no need to change it.)
pub fn freeSymbols(allocator: std.mem.Allocator, symbols: [][]u8) void {
    for (symbols) |s| allocator.free(s);
    allocator.free(symbols);
}

pub const GgufHeader = struct {
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
};

/// Exercise 5.3: read the fixed 24-byte header at the start of a GGUF file.
///
///     bytes 0..4    magic, the ASCII letters "GGUF"
///     bytes 4..8    version            u32, little-endian
///     bytes 8..16   tensor count       u64, little-endian
///     bytes 16..24  metadata KV count  u64, little-endian
///
/// `std.mem.readInt(u32, bytes[4..8], .little)` reads one field.
/// Return error.TooShort for fewer than 24 bytes and error.BadMagic if the
/// file doesn't start with "GGUF".
pub fn parseGgufHeader(bytes: []const u8) !GgufHeader {
    _ = bytes;
    return error.NotImplemented;
}
