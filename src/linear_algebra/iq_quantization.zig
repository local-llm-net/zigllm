const std = @import("std");
const Allocator = std.mem.Allocator;
const foundation = @import("../foundation/tensor.zig");
const Tensor = foundation.Tensor;

/// Importance Quantization (IQ) - Advanced quantization focusing on important weights
/// IQ quantization preserves the most important weights with higher precision
pub const IQType = enum {
    IQ1_S, // 1-bit importance quantization (Small)
    IQ1_M, // 1-bit importance quantization (Medium)
    IQ2_XXS, // 2-bit importance quantization (Extra Extra Small)
    IQ2_XS, // 2-bit importance quantization (Extra Small)
    IQ2_S, // 2-bit importance quantization (Small)
    IQ2_M, // 2-bit importance quantization (Medium)
    IQ3_XXS, // 3-bit importance quantization (Extra Extra Small)
    IQ3_XS, // 3-bit importance quantization (Extra Small)
    IQ3_S, // 3-bit importance quantization (Small)
    IQ3_M, // 3-bit importance quantization (Medium)
    IQ4_XS, // 4-bit importance quantization (Extra Small)
    IQ4_NL, // 4-bit importance quantization (Non-Linear)
};

/// Block size for importance quantization
pub const QK_IQ: usize = 256;

/// IQ1 block structure - 1-bit with importance weighting
pub const BlockIQ1S = struct {
    d: f16, // Scale factor
    qs: [QK_IQ / 8]u8, // Quantized values (1 bit each)
    importance: [QK_IQ / 16]u8, // Importance weights
    qh: [QK_IQ / 16]u8, // High precision subset

    const Self = @This();
    pub fn size() usize {
        return @sizeOf(Self);
    }
};

/// IQ2 block structure - 2-bit with adaptive precision
pub const BlockIQ2XS = struct {
    d: f16, // Global scale
    qs: [QK_IQ / 4]u8, // 2-bit quantized values
    scales: [QK_IQ / 32]u8, // Local scale factors
    importance_map: [QK_IQ / 8]u8, // Importance bitmap

    const Self = @This();
    pub fn size() usize {
        return @sizeOf(Self);
    }
};

/// IQ3 block structure - 3-bit with importance clustering
pub const BlockIQ3S = struct {
    d: f16, // Global scale
    qs: [3 * QK_IQ / 8]u8, // 3-bit packed values
    qh: [QK_IQ / 32]u8, // High importance indicators
    signs: [QK_IQ / 8]u8, // Sign bits
    importance_levels: [QK_IQ / 16]u8, // Multi-level importance

    const Self = @This();
    pub fn size() usize {
        return @sizeOf(Self);
    }
};

/// IQ4 block structure - 4-bit with non-linear importance
pub const BlockIQ4NL = struct {
    d: f16, // Scale factor
    qs: [QK_IQ / 2]u8, // 4-bit quantized values
    importance_curve: [32]f16, // Non-linear importance curve
    cluster_centers: [16]f16, // Cluster centers for important weights
    cluster_assignments: [QK_IQ / 4]u8, // Weight-to-cluster assignments

    const Self = @This();
    pub fn size() usize {
        return @sizeOf(Self);
    }
};

/// Importance Quantization Engine
pub const IQuantizer = struct {
    allocator: Allocator,
    iq_type: IQType,

    const Self = @This();

    pub fn init(allocator: Allocator, iq_type: IQType) Self {
        return Self{
            .allocator = allocator,
            .iq_type = iq_type,
        };
    }

    /// Calculate importance scores for weights using multiple metrics
    fn calculateImportance(self: Self, weights: []const f32, importance_scores: []f32) void {
        _ = self;

        // Magnitude-based importance
        for (weights, 0..) |weight, i| {
            importance_scores[i] = @abs(weight);
        }

        // Add gradient-based importance (simplified for educational purposes)
        // In practice, this would use actual gradient information
        for (weights, 0..) |weight, i| {
            const gradient_approx = if (i > 0) @abs(weight - weights[i - 1]) else @abs(weight);
            importance_scores[i] += gradient_approx * 0.5;
        }

        // Add second-order importance (Hessian approximation)
        for (weights, 0..) |_, i| {
            if (i > 1) {
                const second_derivative = @abs(weights[i] - 2 * weights[i - 1] + weights[i - 2]);
                importance_scores[i] += second_derivative * 0.3;
            }
        }

        // Normalize importance scores
        var max_importance: f32 = 0;
        for (importance_scores) |score| {
            max_importance = @max(max_importance, score);
        }

        if (max_importance > 0) {
            for (importance_scores) |*score| {
                score.* /= max_importance;
            }
        }
    }

    /// Quantize tensor using importance-based quantization
    pub fn quantize(self: Self, tensor: Tensor(f32)) ![]u8 {
        switch (self.iq_type) {
            .IQ1_S, .IQ1_M => return try self.quantizeIQ1(tensor),
            .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ2_M => return try self.quantizeIQ2(tensor),
            .IQ3_XXS, .IQ3_XS, .IQ3_S, .IQ3_M => return try self.quantizeIQ3(tensor),
            .IQ4_XS, .IQ4_NL => return try self.quantizeIQ4(tensor),
        }
    }

    /// Dequantize importance-quantized data
    pub fn dequantize(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        switch (self.iq_type) {
            .IQ1_S, .IQ1_M => return try self.dequantizeIQ1(data, shape),
            .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ2_M => return try self.dequantizeIQ2(data, shape),
            .IQ3_XXS, .IQ3_XS, .IQ3_S, .IQ3_M => return try self.dequantizeIQ3(data, shape),
            .IQ4_XS, .IQ4_NL => return try self.dequantizeIQ4(data, shape),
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

    /// Write the low `nbits` of `value` into `buf` starting at bit `bit_offset`
    /// (little-endian bit order). Used to pack 3-bit codes that straddle bytes.
    fn putBits(buf: []u8, bit_offset: usize, nbits: u4, value: u8) void {
        for (0..nbits) |b| {
            const bit = (value >> @as(u3, @intCast(b))) & 1;
            const pos = bit_offset + b;
            buf[pos / 8] |= bit << @as(u3, @intCast(pos % 8));
        }
    }

    /// Read `nbits` starting at bit `bit_offset` (inverse of `putBits`).
    fn getBits(buf: []const u8, bit_offset: usize, nbits: u4) u8 {
        var value: u8 = 0;
        for (0..nbits) |b| {
            const pos = bit_offset + b;
            const bit = (buf[pos / 8] >> @as(u3, @intCast(pos % 8))) & 1;
            value |= bit << @as(u3, @intCast(b));
        }
        return value;
    }

    /// Largest absolute value in `values` (0 for an empty slice).
    fn maxAbs(values: []const f32) f32 {
        var m: f32 = 0;
        for (values) |v| m = @max(m, @abs(v));
        return m;
    }

    /// Reinterpret block `index` of a quantized byte buffer as a block struct.
    fn blockAt(comptime Block: type, data: anytype, index: usize) if (@typeInfo(@TypeOf(data)).pointer.is_const) *const Block else *Block {
        const ptr = data.ptr + index * @sizeOf(Block);
        return @ptrCast(@alignCast(ptr));
    }

    // ------------------------------------------------------------------
    // IQ1: 1 sign bit per weight + per-group magnitude + one outlier per group
    // ------------------------------------------------------------------
    //
    // A 1-bit code can only say "positive" or "negative", so the magnitude has
    // to come from somewhere else. This educational IQ1 layout stores:
    //   * `d`          block scale = largest |w| in the block
    //   * `qs`         1 sign bit per weight
    //   * `importance` one 4-bit magnitude per group of 8 weights: the mean |w|
    //                  of the group's ordinary weights, as a fraction of `d`
    //   * `qh`         one 4-bit outlier slot per group of 8 weights: a valid
    //                  flag plus the 3-bit index of the group's most important
    //                  weight, which is reconstructed at full block scale `d`
    //
    // The outlier slot is where importance pays off: the one weight per group
    // that matters most keeps its magnitude, everything else shares an average.

    const IQ1_GROUP: usize = 8;

    /// IQ1 quantization - 1-bit with importance preservation
    fn quantizeIQ1(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_IQ - 1) / QK_IQ;
        const result = try self.allocator.alloc(u8, num_blocks * BlockIQ1S.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var importance_scores: [QK_IQ]f32 = undefined;

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ1S, result, block_idx);
            const start = block_idx * QK_IQ;
            const weights = tensor.data[start..@min(start + QK_IQ, tensor.data.len)];
            const importance = importance_scores[0..weights.len];
            self.calculateImportance(weights, importance);

            const d = maxAbs(weights);
            block.d = @floatCast(d);

            // Sign bits.
            for (weights, 0..) |w, i| {
                if (w >= 0) block.qs[i / 8] |= @as(u8, 1) << @as(u3, @intCast(i % 8));
            }

            // Per-group outlier + shared magnitude.
            var group_start: usize = 0;
            var group: usize = 0;
            while (group_start < weights.len) : ({
                group_start += IQ1_GROUP;
                group += 1;
            }) {
                const group_end = @min(group_start + IQ1_GROUP, weights.len);

                // The most important weight in the group becomes the outlier,
                // but only if it is important in absolute terms (> 0.5).
                var best: usize = group_start;
                for (group_start..group_end) |i| {
                    if (importance[i] > importance[best]) best = i;
                }
                const has_outlier = importance[best] > 0.5;

                var sum: f32 = 0;
                var count: f32 = 0;
                for (group_start..group_end) |i| {
                    if (has_outlier and i == best) continue;
                    sum += @abs(weights[i]);
                    count += 1;
                }
                const mean = if (count > 0) sum / count else 0;
                const level: u8 = if (d > 0) @intFromFloat(@min(15.0, @round(mean / d * 15.0))) else 0;
                const outlier: u8 = if (has_outlier) 0x8 | @as(u8, @intCast(best - group_start)) else 0;

                const shift: u3 = if (group % 2 == 0) 0 else 4;
                block.importance[group / 2] |= level << shift;
                block.qh[group / 2] |= outlier << shift;
            }
        }

        return result;
    }

    fn dequantizeIQ1(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockIQ1S.size(), (total + QK_IQ - 1) / QK_IQ);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ1S, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const start = block_idx * QK_IQ;
            const n = @min(QK_IQ, total - start);

            for (0..n) |i| {
                const group = i / IQ1_GROUP;
                const shift: u3 = if (group % 2 == 0) 0 else 4;
                const level = (block.importance[group / 2] >> shift) & 0x0F;
                const outlier = (block.qh[group / 2] >> shift) & 0x0F;
                const is_outlier = (outlier & 0x8) != 0 and (outlier & 0x7) == i % IQ1_GROUP;

                const magnitude = if (is_outlier) d else d * @as(f32, @floatFromInt(level)) / 15.0;
                const positive = (block.qs[i / 8] >> @as(u3, @intCast(i % 8))) & 1 == 1;
                result.data[start + i] = if (positive) magnitude else -magnitude;
            }
        }

        return result;
    }

    // ------------------------------------------------------------------
    // IQ2: 2-bit signed codes with importance-aware sub-block scales
    // ------------------------------------------------------------------
    //
    // Each weight gets one of four levels {-1, -1/3, +1/3, +1} on one of two
    // grids:
    //   * the fine grid of its 32-weight sub-block, scaled by s (`scales`)
    //   * the coarse grid of the whole block, scaled by d = max |w| (`d`)
    // `importance_map` holds one bit per weight saying which grid it uses.
    // Ordinary weights sit on the fine grid; outliers that the fine grid
    // cannot reach (the weights that matter most) switch to the coarse grid
    // and keep their magnitude.
    //
    // The sub-block scale s is chosen by trying every representable value and
    // keeping the one with the smallest *importance-weighted* squared error,
    // so important weights pull the fine grid towards themselves.

    const IQ2_SUB: usize = 32;
    const iq2_levels = [4]f32{ -1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0 };

    fn iq2Encode(w: f32, s: f32) u8 {
        if (s <= 0) return 2; // +1/3 * 0 = 0
        const t = w / s * 1.5 + 1.5; // maps [-s, s] onto [0, 3]
        return @intFromFloat(std.math.clamp(@round(t), 0.0, 3.0));
    }

    /// Best encoding of `w` given a fine scale `s` and the block scale `d`.
    fn iq2Choose(w: f32, s: f32, d: f32) struct { code: u8, coarse: bool, err: f32 } {
        const fine = iq2Encode(w, s);
        const coarse = iq2Encode(w, d);
        const fine_err = @abs(w - iq2_levels[fine] * s);
        const coarse_err = @abs(w - iq2_levels[coarse] * d);
        if (coarse_err < fine_err) return .{ .code = coarse, .coarse = true, .err = coarse_err };
        return .{ .code = fine, .coarse = false, .err = fine_err };
    }

    /// IQ2 quantization - 2-bit with adaptive precision
    fn quantizeIQ2(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_IQ - 1) / QK_IQ;
        const result = try self.allocator.alloc(u8, num_blocks * BlockIQ2XS.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var importance_scores: [QK_IQ]f32 = undefined;

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ2XS, result, block_idx);
            const start = block_idx * QK_IQ;
            const weights = tensor.data[start..@min(start + QK_IQ, tensor.data.len)];
            const importance = importance_scores[0..weights.len];
            self.calculateImportance(weights, importance);

            block.d = @floatCast(maxAbs(weights));
            const d: f32 = @floatCast(block.d);

            var sub_start: usize = 0;
            var sub: usize = 0;
            while (sub_start < weights.len) : ({
                sub_start += IQ2_SUB;
                sub += 1;
            }) {
                const sub_w = weights[sub_start..@min(sub_start + IQ2_SUB, weights.len)];
                const sub_imp = importance[sub_start..][0..sub_w.len];
                const local_max = maxAbs(sub_w);

                // Search every representable fine scale (s = d * code / 255).
                // Each squared error is weighted by (0.1 + importance) so
                // unimportant weights still count a little.
                var best_code: u8 = 0;
                var best_err: f32 = std.math.inf(f32);
                for (1..256) |c| {
                    const code: u8 = @intCast(c);
                    const s = d * @as(f32, @floatFromInt(code)) / 255.0;
                    if (s > local_max * 1.05 + 1e-12) break;
                    var err: f32 = 0;
                    for (sub_w, sub_imp) |w, imp| {
                        const e = iq2Choose(w, s, d).err;
                        err += (0.1 + imp) * e * e;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_code = code;
                    }
                }
                block.scales[sub] = best_code;
                const s = d * @as(f32, @floatFromInt(best_code)) / 255.0;

                for (sub_w, 0..) |w, j| {
                    const i = sub_start + j;
                    const choice = iq2Choose(w, s, d);
                    block.qs[i / 4] |= choice.code << @as(u3, @intCast((i % 4) * 2));
                    if (choice.coarse) block.importance_map[i / 8] |= @as(u8, 1) << @as(u3, @intCast(i % 8));
                }
            }
        }

        return result;
    }

    fn dequantizeIQ2(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockIQ2XS.size(), (total + QK_IQ - 1) / QK_IQ);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ2XS, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const start = block_idx * QK_IQ;
            const n = @min(QK_IQ, total - start);

            for (0..n) |i| {
                const coarse = (block.importance_map[i / 8] >> @as(u3, @intCast(i % 8))) & 1 == 1;
                const s = if (coarse) d else d * @as(f32, @floatFromInt(block.scales[i / IQ2_SUB])) / 255.0;
                const code = (block.qs[i / 4] >> @as(u3, @intCast((i % 4) * 2))) & 0x03;
                result.data[start + i] = iq2_levels[code] * s;
            }
        }

        return result;
    }

    // ------------------------------------------------------------------
    // IQ3: 3-bit magnitudes + separate sign bits
    // ------------------------------------------------------------------
    //
    // |w| is quantized to 8 levels (0..7) of the block scale `d` and packed as
    // 3-bit codes (8 codes per 3 bytes); signs live in their own bitmap.
    // `importance_levels` (2 bits per weight) and `qh` (one "highly important"
    // bit per weight in the first 64) are recorded for inspection.

    /// IQ3 quantization - 3-bit with importance clustering
    fn quantizeIQ3(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_IQ - 1) / QK_IQ;
        const result = try self.allocator.alloc(u8, num_blocks * BlockIQ3S.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var importance_scores: [QK_IQ]f32 = undefined;

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ3S, result, block_idx);
            const start = block_idx * QK_IQ;
            const weights = tensor.data[start..@min(start + QK_IQ, tensor.data.len)];
            const importance = importance_scores[0..weights.len];
            self.calculateImportance(weights, importance);

            const d = maxAbs(weights);
            block.d = @floatCast(d);
            const d_stored: f32 = @floatCast(block.d);
            const inv = if (d_stored > 0) 7.0 / d_stored else 0.0;

            for (weights, importance, 0..) |w, imp, i| {
                const code: u8 = @intFromFloat(@min(7.0, @round(@abs(w) * inv)));
                putBits(&block.qs, i * 3, 3, code);
                if (w >= 0) block.signs[i / 8] |= @as(u8, 1) << @as(u3, @intCast(i % 8));

                const level: u8 = @intFromFloat(@min(3.0, @round(imp * 3.0)));
                block.importance_levels[i / 4] |= level << @as(u3, @intCast((i % 4) * 2));
                if (imp > 0.75 and i / 8 < block.qh.len) {
                    block.qh[i / 8] |= @as(u8, 1) << @as(u3, @intCast(i % 8));
                }
            }
        }

        return result;
    }

    fn dequantizeIQ3(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockIQ3S.size(), (total + QK_IQ - 1) / QK_IQ);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ3S, data, block_idx);
            const d: f32 = @floatCast(block.d);
            const start = block_idx * QK_IQ;
            const n = @min(QK_IQ, total - start);

            for (0..n) |i| {
                const code = getBits(&block.qs, i * 3, 3);
                const magnitude = d * @as(f32, @floatFromInt(code)) / 7.0;
                const positive = (block.signs[i / 8] >> @as(u3, @intCast(i % 8))) & 1 == 1;
                result.data[start + i] = if (positive) magnitude else -magnitude;
            }
        }

        return result;
    }

    // ------------------------------------------------------------------
    // IQ4_NL: 4-bit indices into a learned, non-linear 16-entry codebook
    // ------------------------------------------------------------------
    //
    // A uniform 4-bit grid wastes levels where there are no weights. Here each
    // block learns its own 16 reconstruction values ("cluster centers") with
    // importance-weighted k-means, so the codebook is non-linear and bends
    // towards the weights that matter most. Each weight stores a 4-bit index
    // into that codebook. `importance_curve` records the sqrt curve used to
    // seed the centers and `cluster_assignments` keeps the coarse group
    // (index / 4) of every weight, both for inspection.

    const IQ4_KMEANS_ITERATIONS: usize = 10;

    fn nearestCenter(centers: []const f32, w: f32) u8 {
        var best: u8 = 0;
        var best_dist: f32 = std.math.inf(f32);
        for (centers, 0..) |c, idx| {
            const dist = @abs(w - c);
            if (dist < best_dist) {
                best_dist = dist;
                best = @intCast(idx);
            }
        }
        return best;
    }

    /// IQ4 quantization - 4-bit with non-linear importance
    fn quantizeIQ4(self: Self, tensor: Tensor(f32)) ![]u8 {
        const num_blocks = (tensor.data.len + QK_IQ - 1) / QK_IQ;
        const result = try self.allocator.alloc(u8, num_blocks * BlockIQ4NL.size());
        errdefer self.allocator.free(result);
        @memset(result, 0);

        var importance_scores: [QK_IQ]f32 = undefined;

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ4NL, result, block_idx);
            const start = block_idx * QK_IQ;
            const weights = tensor.data[start..@min(start + QK_IQ, tensor.data.len)];
            const importance = importance_scores[0..weights.len];
            self.calculateImportance(weights, importance);

            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (weights) |w| {
                lo = @min(lo, w);
                hi = @max(hi, w);
            }
            block.d = @floatCast(@max(@abs(lo), @abs(hi)));

            // Seed the centers along a square-root curve between lo and hi,
            // which puts more of them near the larger values.
            for (0..32) |i| {
                const t = @as(f32, @floatFromInt(i)) / 31.0;
                block.importance_curve[i] = @floatCast(std.math.sqrt(t));
            }
            var centers: [16]f32 = undefined;
            for (0..16) |c| {
                const t = std.math.sqrt(@as(f32, @floatFromInt(c)) / 15.0);
                centers[c] = lo + (hi - lo) * t;
            }

            // Importance-weighted k-means (Lloyd iterations).
            for (0..IQ4_KMEANS_ITERATIONS) |_| {
                var sums = [_]f32{0} ** 16;
                var mass = [_]f32{0} ** 16;
                for (weights, importance) |w, imp| {
                    const c = nearestCenter(&centers, w);
                    const weight = 0.1 + imp;
                    sums[c] += weight * w;
                    mass[c] += weight;
                }
                for (0..16) |c| {
                    if (mass[c] > 0) centers[c] = sums[c] / mass[c];
                }
            }

            // Store the codebook at f16 precision and assign against the stored
            // values so encoding and decoding agree exactly.
            for (0..16) |c| {
                block.cluster_centers[c] = @floatCast(centers[c]);
                centers[c] = @floatCast(block.cluster_centers[c]);
            }

            for (weights, 0..) |w, i| {
                const idx = nearestCenter(&centers, w);
                block.qs[i / 2] |= idx << @as(u3, if (i % 2 == 0) 0 else 4);
                block.cluster_assignments[i / 4] |= (idx >> 2) << @as(u3, @intCast((i % 4) * 2));
            }
        }

        return result;
    }

    fn dequantizeIQ4(self: Self, data: []const u8, shape: []const usize) !Tensor(f32) {
        var result = try Tensor(f32).init(self.allocator, shape);
        errdefer result.deinit();
        const total = elementCount(shape);
        const num_blocks = @min(data.len / BlockIQ4NL.size(), (total + QK_IQ - 1) / QK_IQ);

        for (0..num_blocks) |block_idx| {
            const block = blockAt(BlockIQ4NL, data, block_idx);
            const start = block_idx * QK_IQ;
            const n = @min(QK_IQ, total - start);

            for (0..n) |i| {
                const idx = (block.qs[i / 2] >> @as(u3, if (i % 2 == 0) 0 else 4)) & 0x0F;
                result.data[start + i] = @floatCast(block.cluster_centers[idx]);
            }
        }

        return result;
    }

    /// Get compression ratio for IQ type
    pub fn getCompressionRatio(iq_type: IQType) f32 {
        switch (iq_type) {
            .IQ1_S, .IQ1_M => return 32.0 / 1.2, // ~26.7x compression
            .IQ2_XXS => return 32.0 / 2.0, // ~16x compression
            .IQ2_XS, .IQ2_S => return 32.0 / 2.1, // ~15.2x compression
            .IQ2_M => return 32.0 / 2.3, // ~13.9x compression
            .IQ3_XXS => return 32.0 / 3.0, // ~10.7x compression
            .IQ3_XS, .IQ3_S => return 32.0 / 3.2, // ~10x compression
            .IQ3_M => return 32.0 / 3.4, // ~9.4x compression
            .IQ4_XS => return 32.0 / 4.1, // ~7.8x compression
            .IQ4_NL => return 32.0 / 4.3, // ~7.4x compression
        }
    }

    /// Get quality retention estimate for IQ type
    pub fn getQualityRetention(iq_type: IQType) f32 {
        switch (iq_type) {
            .IQ1_S, .IQ1_M => return 0.85, // 85% quality (impressive for 1-bit)
            .IQ2_XXS => return 0.90, // 90% quality
            .IQ2_XS, .IQ2_S => return 0.92, // 92% quality
            .IQ2_M => return 0.94, // 94% quality
            .IQ3_XXS => return 0.94, // 94% quality
            .IQ3_XS, .IQ3_S => return 0.96, // 96% quality
            .IQ3_M => return 0.97, // 97% quality
            .IQ4_XS => return 0.97, // 97% quality
            .IQ4_NL => return 0.98, // 98% quality (best IQ format)
        }
    }
};
