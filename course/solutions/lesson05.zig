//! Lesson 5 reference solutions. Try the exercises first!

const std = @import("std");

pub const Q8Block = struct {
    scale: f32,
    qs: [32]i8,
};

pub fn quantizeQ8_0(values: *const [32]f32) !Q8Block {
    var abs_max: f32 = 0;
    for (values) |v| abs_max = @max(abs_max, @abs(v));
    const scale = abs_max / 127.0;
    const inv: f32 = if (scale > 0) 1.0 / scale else 0;
    var block = Q8Block{ .scale = scale, .qs = undefined };
    for (values, &block.qs) |v, *q| {
        q.* = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
    }
    return block;
}

pub fn dequantizeQ8_0(block: Q8Block, out: *[32]f32) !void {
    for (block.qs, out) |q, *o| o.* = @as(f32, @floatFromInt(q)) * block.scale;
}

pub const Merge = struct { left: []const u8, right: []const u8 };

pub fn bpeMerge(allocator: std.mem.Allocator, symbols: []const []const u8, merges: []const Merge) ![][]u8 {
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |s| allocator.free(s);
        list.deinit(allocator);
    }
    for (symbols) |s| try list.append(allocator, try allocator.dupe(u8, s));

    while (list.items.len > 1) {
        var best_rank: usize = std.math.maxInt(usize);
        var best_i: ?usize = null;
        for (0..list.items.len - 1) |i| {
            for (merges, 0..) |m, rank| {
                if (rank >= best_rank) break;
                if (std.mem.eql(u8, m.left, list.items[i]) and std.mem.eql(u8, m.right, list.items[i + 1])) {
                    best_rank = rank;
                    best_i = i;
                    break;
                }
            }
        }
        const i = best_i orelse break;
        const joined = try std.mem.concat(allocator, u8, &.{ list.items[i], list.items[i + 1] });
        allocator.free(list.items[i]);
        allocator.free(list.items[i + 1]);
        list.items[i] = joined;
        _ = list.orderedRemove(i + 1);
    }
    return list.toOwnedSlice(allocator);
}

pub fn freeSymbols(allocator: std.mem.Allocator, symbols: [][]u8) void {
    for (symbols) |s| allocator.free(s);
    allocator.free(symbols);
}

pub const GgufHeader = struct {
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,
};

pub fn parseGgufHeader(bytes: []const u8) !GgufHeader {
    if (bytes.len < 24) return error.TooShort;
    if (!std.mem.eql(u8, bytes[0..4], "GGUF")) return error.BadMagic;
    return .{
        .version = std.mem.readInt(u32, bytes[4..8], .little),
        .tensor_count = std.mem.readInt(u64, bytes[8..16], .little),
        .metadata_kv_count = std.mem.readInt(u64, bytes[16..24], .little),
    };
}
