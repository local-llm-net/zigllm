const std = @import("std");
const Allocator = std.mem.Allocator;
const foundation = @import("../foundation/tensor.zig");
const Tensor = foundation.Tensor;

/// K-quantization formats for improved compression with minimal quality loss
/// Based on llama.cpp's k-quants implementation for better performance
pub const KQuantType = enum {
    Q4_K, // 4-bit K-quantization
    Q5_K, // 5-bit K-quantization
    Q6_K, // 6-bit K-quantization
};

/// Block size for K-quantization - matches llama.cpp standard
pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;

/// K-quantization block structures following llama.cpp format
pub const BlockQ4K = struct {
    d: f16, // Delta (scale factor)
    dmin: f16, // Minimum delta for better precision
    scales: [K_SCALE_SIZE]u8, // Scale values for sub-blocks
    qs: [QK_K / 2]u8, // Quantized values (4-bit packed)

    const Self = @This();

    pub fn size() usize {
        return @sizeOf(Self);
    }
};

pub const BlockQ5K = struct {
    d: f16, // Delta (scale factor)
    dmin: f16, // Minimum delta
    scales: [K_SCALE_SIZE]u8, // Scale values
    qh: [QK_K / 8]u8, // High bits for 5-bit quantization
    qs: [QK_K / 2]u8, // Low 4 bits of quantized values

    const Self = @This();

    pub fn size() usize {
        return @sizeOf(Self);
    }
};

pub const BlockQ6K = struct {
    ql: [QK_K / 2]u8, // Lower 4 bits of 6-bit values
    qh: [QK_K / 4]u8, // Upper 2 bits of 6-bit values
    scales: [QK_K / 16]i8, // Scale factors (signed)
    d: f16, // Global scale factor

    const Self = @This();

    pub fn size() usize {
        return @sizeOf(Self);
    }
};

/// K-quantization implementation with educational clarity
pub const KQuantizer = struct {
    allocator: Allocator,
    quant_type: KQuantType,

    const Self = @This();

    pub fn init(allocator: Allocator, quant_type: KQuantType) Self {
        return Self{
            .allocator = allocator,
            .quant_type = quant_type,
        };
    }

    /// Quantize tensor using K-quantization with improved precision
    pub fn quantize(self: Self, tensor: Tensor(f32)) ![]u8 {
        switch (self.quant_type) {
            .Q4_K => return try self.quantizeQ4K(tensor),
            .Q5_K => return try self.quantizeQ5K(tensor),
            .Q6_K => return try self.quantizeQ6K(tensor),
        }
    }

    /// Dequantize K-quantized data back to f32 tensor
    pub fn dequantize(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        switch (self.quant_type) {
            .Q4_K => return try self.dequantizeQ4K(data, shape),
            .Q5_K => return try self.dequantizeQ5K(data, shape),
            .Q6_K => return try self.dequantizeQ6K(data, shape),
        }
    }

    // ------------------------------------------------------------------
    // Shared helpers
    // ------------------------------------------------------------------

    /// Number of f32 elements described by `shape`.
    fn elementCount(shape: []const usize) usize {
        var total: usize = 1;
        for (shape) |dim| total *= dim;
        return total;
    }

    /// Reinterpret block `index` of a quantized byte buffer as a block struct.
    fn blockAt(comptime Block: type, data: anytype, index: usize) if (@typeInfo(@TypeOf(data)).pointer.is_const) *const Block else *Block {
        const ptr = data.ptr + index * @sizeOf(Block);
        return @ptrCast(@alignCast(ptr));
    }

    /// Sub-blocks per Q4_K/Q5_K super-block (8 x 32 weights).
    const SUB_BLOCKS: usize = 8;
    const SUB_SIZE: usize = QK_K / SUB_BLOCKS;

    /// Pack eight 6-bit scales and eight 6-bit mins into 12 bytes, using the
    /// same layout as llama.cpp's `get_scale_min_k4`:
    ///   bytes 0-3:  scale[0..4] (low 6 bits), high 2 bits of scale[4..8]
    ///   bytes 4-7:  min[0..4]   (low 6 bits), high 2 bits of min[4..8]
    ///   bytes 8-11: low 4 bits of scale[4..8] | low 4 bits of min[4..8] << 4
    fn packScalesMins(out: *[K_SCALE_SIZE]u8, scales: [SUB_BLOCKS]u8, mins: [SUB_BLOCKS]u8) void {
        @memset(out, 0);
        for (0..4) |j| {
            out[j] = scales[j] & 63;
            out[j + 4] = mins[j] & 63;
        }
        for (4..8) |j| {
            out[j + 4] = (scales[j] & 0x0F) | ((mins[j] & 0x0F) << 4);
            out[j - 4] |= (scales[j] >> 4) << 6;
            out[j] |= (mins[j] >> 4) << 6;
        }
    }

    /// Inverse of `packScalesMins` for sub-block `j`.
    fn scaleMin(packed_scales: *const [K_SCALE_SIZE]u8, j: usize) struct { scale: u8, min: u8 } {
        if (j < 4) {
            return .{ .scale = packed_scales[j] & 63, .min = packed_scales[j + 4] & 63 };
        }
        return .{
            .scale = (packed_scales[j + 4] & 0x0F) | ((packed_scales[j - 4] >> 6) << 4),
            .min = (packed_scales[j + 4] >> 4) | ((packed_scales[j] >> 6) << 4),
        };
    }

    /// Shared "scale + min" encoder for Q4_K and Q5_K.
    ///
    /// Each 32-weight sub-block j is approximated as
    ///     x ≈ d * scale_j * q - dmin * min_j,      q in [0, max_q]
    /// where scale_j and min_j are 6-bit integers and d, dmin are f16 super-block
    /// factors. This two-level scheme (a few bits per sub-block, one float per
    /// super-block) is what makes K-quants cheap: 12 bytes of scales cover 256
    /// weights.
    fn quantizeScaleMin(
        weights: []const f32,
        comptime max_q: u8,
        d_out: *f16,
        dmin_out: *f16,
        scales_out: *[K_SCALE_SIZE]u8,
        q_out: *[QK_K]u8,
    ) void {
        var sub_scale = [_]f32{0} ** SUB_BLOCKS;
        var sub_min = [_]f32{0} ** SUB_BLOCKS; // stored as a positive offset
        for (0..SUB_BLOCKS) |j| {
            const start = j * SUB_SIZE;
            if (start >= weights.len) break;
            const sub = weights[start..@min(start + SUB_SIZE, weights.len)];
            var lo: f32 = 0; // the offset is never positive, as in llama.cpp
            var hi: f32 = -std.math.inf(f32);
            for (sub) |w| {
                lo = @min(lo, w);
                hi = @max(hi, w);
            }
            sub_scale[j] = (hi - lo) / @as(f32, @floatFromInt(max_q));
            sub_min[j] = -lo;
        }

        var max_scale: f32 = 0;
        var max_min: f32 = 0;
        for (0..SUB_BLOCKS) |j| {
            max_scale = @max(max_scale, sub_scale[j]);
            max_min = @max(max_min, sub_min[j]);
        }
        d_out.* = @floatCast(max_scale / 63.0);
        dmin_out.* = @floatCast(max_min / 63.0);
        const d: f32 = @floatCast(d_out.*);
        const dmin: f32 = @floatCast(dmin_out.*);

        var q_scales: [SUB_BLOCKS]u8 = undefined;
        var q_mins: [SUB_BLOCKS]u8 = undefined;
        for (0..SUB_BLOCKS) |j| {
            q_scales[j] = if (d > 0) @intFromFloat(@min(63.0, @ceil(sub_scale[j] / d))) else 0;
            q_mins[j] = if (dmin > 0) @intFromFloat(@min(63.0, @round(sub_min[j] / dmin))) else 0;
        }
        packScalesMins(scales_out, q_scales, q_mins);

        @memset(q_out, 0);
        for (weights, 0..) |w, i| {
            const j = i / SUB_SIZE;
            const step = d * @as(f32, @floatFromInt(q_scales[j]));
            const offset = dmin * @as(f32, @floatFromInt(q_mins[j]));
            if (step <= 0) continue;
            const q = @round((w + offset) / step);
            q_out[i] = @intFromFloat(std.math.clamp(q, 0.0, @as(f32, @floatFromInt(max_q))));
        }
    }

    /// Q4_K quantization - 4.5 bits per weight with sub-block scaling
    fn quantizeQ4K(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_K - 1) / QK_K;
        const result = try self.allocator.alloc(u8, num_blocks * BlockQ4K.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var q: [QK_K]u8 = undefined;
        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ4K, result, block_idx);
            const start = block_idx * QK_K;
            const weights = tensor.data[start..@min(start + QK_K, tensor.data.len)];
            quantizeScaleMin(weights, 15, &block.d, &block.dmin, &block.scales, &q);

            // Two 4-bit values per byte.
            for (0..weights.len) |i| {
                block.qs[i / 2] |= q[i] << @as(u3, if (i % 2 == 0) 0 else 4);
            }
        }

        return result;
    }

    /// Q5_K quantization - 5.5 bits per weight with high bit separation
    fn quantizeQ5K(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_K - 1) / QK_K;
        const result = try self.allocator.alloc(u8, num_blocks * BlockQ5K.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var q: [QK_K]u8 = undefined;
        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ5K, result, block_idx);
            const start = block_idx * QK_K;
            const weights = tensor.data[start..@min(start + QK_K, tensor.data.len)];
            quantizeScaleMin(weights, 31, &block.d, &block.dmin, &block.scales, &q);

            // Low 4 bits in `qs` (two per byte), the 5th bit in the `qh` bitmap.
            for (0..weights.len) |i| {
                block.qs[i / 2] |= (q[i] & 0x0F) << @as(u3, if (i % 2 == 0) 0 else 4);
                block.qh[i / 8] |= (q[i] >> 4) << @as(u3, @intCast(i % 8));
            }
        }

        return result;
    }

    /// Q6_K quantization - 6.5 bits per weight for higher precision
    ///
    /// Q6_K is symmetric: each 16-weight sub-block j has a signed 8-bit scale
    /// and every weight is stored as q in [0, 63] with
    ///     x ≈ d * scale_j * (q - 32)
    /// q - 32 spans [-32, 31], one more step on the negative side. As in
    /// llama.cpp, the scale takes the opposite sign of the sub-block's
    /// largest-magnitude weight, so that weight lands exactly on -32 and the
    /// extra step is never wasted.
    fn quantizeQ6K(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_K - 1) / QK_K;
        const result = try self.allocator.alloc(u8, num_blocks * BlockQ6K.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        const n_sub = QK_K / 16;
        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ6K, result, block_idx);
            const start = block_idx * QK_K;
            const weights = tensor.data[start..@min(start + QK_K, tensor.data.len)];

            // Signed per-sub-block scale: the largest-magnitude weight maps to -32.
            var sub_scale = [_]f32{0} ** n_sub;
            var max_scale: f32 = 0;
            for (0..n_sub) |j| {
                const s = j * 16;
                if (s >= weights.len) break;
                var extreme: f32 = 0;
                for (weights[s..@min(s + 16, weights.len)]) |w| {
                    if (@abs(w) > @abs(extreme)) extreme = w;
                }
                sub_scale[j] = -extreme / 32.0;
                max_scale = @max(max_scale, @abs(sub_scale[j]));
            }
            block.d = @floatCast(max_scale / 127.0);
            const d: f32 = @floatCast(block.d);

            for (0..n_sub) |j| {
                const magnitude = if (d > 0) @min(127.0, @round(@abs(sub_scale[j]) / d)) else 0.0;
                const signed = if (sub_scale[j] < 0) -magnitude else magnitude;
                block.scales[j] = @intFromFloat(signed);
            }

            for (weights, 0..) |w, i| {
                const step = d * @as(f32, @floatFromInt(block.scales[i / 16]));
                const q: u8 = if (step != 0)
                    @intFromFloat(std.math.clamp(@round(w / step) + 32.0, 0.0, 63.0))
                else
                    32;
                block.ql[i / 2] |= (q & 0x0F) << @as(u3, if (i % 2 == 0) 0 else 4);
                block.qh[i / 4] |= (q >> 4) << @as(u3, @intCast((i % 4) * 2));
            }
        }

        return result;
    }

    /// Dequantize Q4_K format back to f32
    fn dequantizeQ4K(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockQ4K.size(), (total + QK_K - 1) / QK_K);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ4K, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const dmin: f32 = @floatCast(block.dmin);
            const start = block_idx * QK_K;

            for (0..@min(QK_K, total - start)) |i| {
                const sm = scaleMin(&block.scales, i / SUB_SIZE);
                const q = (block.qs[i / 2] >> @as(u3, if (i % 2 == 0) 0 else 4)) & 0x0F;
                result.data[start + i] = d * @as(f32, @floatFromInt(sm.scale)) * @as(f32, @floatFromInt(q)) -
                    dmin * @as(f32, @floatFromInt(sm.min));
            }
        }

        return result;
    }

    /// Dequantize Q5_K format back to f32
    fn dequantizeQ5K(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockQ5K.size(), (total + QK_K - 1) / QK_K);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ5K, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const dmin: f32 = @floatCast(block.dmin);
            const start = block_idx * QK_K;

            for (0..@min(QK_K, total - start)) |i| {
                const sm = scaleMin(&block.scales, i / SUB_SIZE);
                const low = (block.qs[i / 2] >> @as(u3, if (i % 2 == 0) 0 else 4)) & 0x0F;
                const high = (block.qh[i / 8] >> @as(u3, @intCast(i % 8))) & 1;
                const q = low | (high << 4);
                result.data[start + i] = d * @as(f32, @floatFromInt(sm.scale)) * @as(f32, @floatFromInt(q)) -
                    dmin * @as(f32, @floatFromInt(sm.min));
            }
        }

        return result;
    }

    /// Dequantize Q6_K format back to f32
    fn dequantizeQ6K(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockQ6K.size(), (total + QK_K - 1) / QK_K);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockQ6K, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const start = block_idx * QK_K;

            for (0..@min(QK_K, total - start)) |i| {
                const low = (block.ql[i / 2] >> @as(u3, if (i % 2 == 0) 0 else 4)) & 0x0F;
                const high = (block.qh[i / 4] >> @as(u3, @intCast((i % 4) * 2))) & 0x03;
                const q: i32 = @as(i32, low | (high << 4)) - 32;
                result.data[start + i] = d * @as(f32, @floatFromInt(block.scales[i / 16])) * @as(f32, @floatFromInt(q));
            }
        }

        return result;
    }

    /// Get compression ratio for the quantization type
    pub fn getCompressionRatio(quant_type: KQuantType) f32 {
        switch (quant_type) {
            .Q4_K => return 32.0 / 4.5, // ~7.1x compression
            .Q5_K => return 32.0 / 5.5, // ~5.8x compression
            .Q6_K => return 32.0 / 6.5, // ~4.9x compression
        }
    }

    /// Get quality retention estimate
    pub fn getQualityRetention(quant_type: KQuantType) f32 {
        switch (quant_type) {
            .Q4_K => return 0.95, // 95% quality retention
            .Q5_K => return 0.97, // 97% quality retention
            .Q6_K => return 0.99, // 99% quality retention
        }
    }
};
