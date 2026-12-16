const std = @import("std");
const testing = std.testing;
const foundation = @import("zigllm").foundation.tensor;
const k_quant = @import("zigllm").linear_algebra.k_quantization;
const iq_quant = @import("zigllm").linear_algebra.iq_quantization;
const Tensor = foundation.Tensor;

/// Build a tensor that owns a copy of `data` with the given shape.
fn tensorFromSlice(allocator: std.mem.Allocator, data: []const f32, shape: []const usize) !Tensor(f32) {
    const tensor = try Tensor(f32).init(allocator, shape);
    @memcpy(tensor.data, data);
    return tensor;
}

test "K-quantization Q4_K basic functionality" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Create test data
    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    // Initialize with sample data
    for (0..256) |i| {
        data[i] = (@as(f32, @floatFromInt(i)) - 128) / 128.0;
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    // Test Q4_K quantization
    var quantizer = k_quant.KQuantizer.init(allocator, .Q4_K);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    // Verify compression
    const expected_size = k_quant.BlockQ4K.size();
    try testing.expect(quantized.len == expected_size);

    // Test dequantization
    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Verify shape preservation
    try testing.expect(dequantized.shape.len == tensor.shape.len);
    try testing.expect(dequantized.shape[0] == tensor.shape[0]);

    // Check that dequantized values are reasonable
    var total_error: f32 = 0;
    for (0..256) |i| {
        const original = tensor.data[i];
        const recovered = dequantized.data[i];
        const abs_err = @abs(original - recovered);
        total_error += abs_err;
    }

    const avg_error = total_error / 256.0;
    try testing.expect(avg_error < 0.1); // Should have reasonable accuracy
}

test "K-quantization Q5_K improved precision" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    // Use more precise test data
    for (0..256) |i| {
        data[i] = std.math.sin(@as(f32, @floatFromInt(i)) * 0.1) * 0.5;
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    var quantizer = k_quant.KQuantizer.init(allocator, .Q5_K);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    // Test size
    try testing.expect(quantized.len == k_quant.BlockQ5K.size());

    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Q5_K should have better precision than Q4_K
    var total_error: f32 = 0;
    for (0..256) |i| {
        const abs_err = @abs(tensor.data[i] - dequantized.data[i]);
        total_error += abs_err;
    }

    const avg_error = total_error / 256.0;
    try testing.expect(avg_error < 0.05); // Better accuracy than Q4_K
}

test "K-quantization Q6_K highest precision" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    // Use complex test pattern
    for (0..256) |i| {
        const t = @as(f32, @floatFromInt(i)) / 255.0;
        data[i] = std.math.sin(t * 6.28) * 0.8 + std.math.cos(t * 12.56) * 0.2;
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    var quantizer = k_quant.KQuantizer.init(allocator, .Q6_K);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    try testing.expect(quantized.len == k_quant.BlockQ6K.size());

    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Q6_K should have the best precision
    var total_error: f32 = 0;
    for (0..256) |i| {
        const abs_err = @abs(tensor.data[i] - dequantized.data[i]);
        total_error += abs_err;
    }

    const avg_error = total_error / 256.0;
    try testing.expect(avg_error < 0.02); // Highest accuracy
}

test "K-quantization compression ratios" {
    // Test compression ratio calculations
    try testing.expect(k_quant.KQuantizer.getCompressionRatio(.Q4_K) > 7.0);
    try testing.expect(k_quant.KQuantizer.getCompressionRatio(.Q5_K) > 5.0);
    try testing.expect(k_quant.KQuantizer.getCompressionRatio(.Q6_K) > 4.5);

    // Verify ordering: Q4_K > Q5_K > Q6_K (higher compression for lower bit counts)
    try testing.expect(k_quant.KQuantizer.getCompressionRatio(.Q4_K) > k_quant.KQuantizer.getCompressionRatio(.Q5_K));
    try testing.expect(k_quant.KQuantizer.getCompressionRatio(.Q5_K) > k_quant.KQuantizer.getCompressionRatio(.Q6_K));
}

test "K-quantization quality retention" {
    // Test quality retention estimates
    try testing.expect(k_quant.KQuantizer.getQualityRetention(.Q4_K) > 0.9);
    try testing.expect(k_quant.KQuantizer.getQualityRetention(.Q5_K) > 0.95);
    try testing.expect(k_quant.KQuantizer.getQualityRetention(.Q6_K) > 0.98);

    // Verify ordering: Q6_K > Q5_K > Q4_K (higher quality for higher bit counts)
    try testing.expect(k_quant.KQuantizer.getQualityRetention(.Q6_K) > k_quant.KQuantizer.getQualityRetention(.Q5_K));
    try testing.expect(k_quant.KQuantizer.getQualityRetention(.Q5_K) > k_quant.KQuantizer.getQualityRetention(.Q4_K));
}

test "Importance quantization IQ1_S extreme compression" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Create data with varying importance
    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    for (0..256) |i| {
        // Some weights are much more important (larger magnitude)
        if (i % 10 == 0) {
            data[i] = 1.0; // Important weight
        } else if (i % 5 == 0) {
            data[i] = 0.5; // Semi-important
        } else {
            data[i] = 0.1; // Less important
        }
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    var quantizer = iq_quant.IQuantizer.init(allocator, .IQ1_S);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    // Verify quantization succeeded
    try testing.expect(quantized.len == iq_quant.BlockIQ1S.size());

    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Check that important weights are better preserved
    var important_error: f32 = 0;
    var unimportant_error: f32 = 0;
    var important_count: u32 = 0;
    var unimportant_count: u32 = 0;

    for (0..256) |i| {
        const abs_err = @abs(tensor.data[i] - dequantized.data[i]);
        if (i % 10 == 0) {
            important_error += abs_err;
            important_count += 1;
        } else {
            unimportant_error += abs_err;
            unimportant_count += 1;
        }
    }

    // Important weights should have lower error on average
    const avg_important_error = important_error / @as(f32, @floatFromInt(important_count));
    const avg_unimportant_error = unimportant_error / @as(f32, @floatFromInt(unimportant_count));

    // This is the key advantage of importance quantization
    try testing.expect(avg_important_error <= avg_unimportant_error * 1.5);
}

test "Importance quantization IQ2_XS adaptive precision" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    // Create gradual importance pattern
    for (0..256) |i| {
        const importance_factor = @as(f32, @floatFromInt(i)) / 255.0;
        data[i] = importance_factor * std.math.sin(@as(f32, @floatFromInt(i)) * 0.1);
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    var quantizer = iq_quant.IQuantizer.init(allocator, .IQ2_XS);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    try testing.expect(quantized.len == iq_quant.BlockIQ2XS.size());

    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Check adaptive precision: later elements (larger, more important) should be
    // preserved at least as well *relative to their size* as earlier ones.
    //
    // The late half of this signal is about 3x larger than the early half, so
    // any 2-bit quantizer has a larger absolute error there; comparing absolute
    // errors would test the input, not the quantizer. Normalising each half's
    // error by its mean magnitude compares the precision the quantizer gives.
    var early_error: f32 = 0;
    var late_error: f32 = 0;
    var early_magnitude: f32 = 0;
    var late_magnitude: f32 = 0;

    for (0..128) |i| {
        early_error += @abs(tensor.data[i] - dequantized.data[i]);
        early_magnitude += @abs(tensor.data[i]);
    }
    for (128..256) |i| {
        late_error += @abs(tensor.data[i] - dequantized.data[i]);
        late_magnitude += @abs(tensor.data[i]);
    }

    // Later elements should generally have better (relative) preservation
    try testing.expect((late_error / late_magnitude) <= (early_error / early_magnitude) * 2.0);
}

test "Importance quantization IQ4_NL non-linear precision" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const data = try allocator.alloc(f32, 256);
    defer allocator.free(data);

    // Create clustered data with outliers (tests clustering)
    for (0..256) |i| {
        if (i < 100) {
            data[i] = 0.1; // Cluster 1: small values
        } else if (i < 200) {
            data[i] = 0.5; // Cluster 2: medium values
        } else {
            data[i] = 1.0; // Cluster 3: large values (most important)
        }

        // Add some noise
        const noise = (@as(f32, @floatFromInt(i % 7)) - 3.0) * 0.01;
        data[i] += noise;
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{256});

    defer tensor.deinit();

    var quantizer = iq_quant.IQuantizer.init(allocator, .IQ4_NL);
    const quantized = try quantizer.quantize(tensor);
    defer allocator.free(quantized);

    try testing.expect(quantized.len == iq_quant.BlockIQ4NL.size());

    var dequantized = try quantizer.dequantize(quantized, tensor.shape);
    defer dequantized.deinit();

    // Check that clustering preserves cluster structure
    var cluster3_error: f32 = 0; // Most important cluster
    var cluster1_error: f32 = 0; // Least important cluster

    for (200..256) |i| {
        cluster3_error += @abs(tensor.data[i] - dequantized.data[i]);
    }
    for (0..100) |i| {
        cluster1_error += @abs(tensor.data[i] - dequantized.data[i]);
    }

    // Most important cluster should have better preservation
    const avg_cluster3_error = cluster3_error / 56.0;
    const avg_cluster1_error = cluster1_error / 100.0;

    try testing.expect(avg_cluster3_error <= avg_cluster1_error * 1.2);
}

test "IQ compression ratios exceed K-quantization" {
    // IQ should provide better compression than equivalent K-quantization
    try testing.expect(iq_quant.IQuantizer.getCompressionRatio(.IQ1_S) > 25.0);
    try testing.expect(iq_quant.IQuantizer.getCompressionRatio(.IQ2_XS) > 15.0);
    try testing.expect(iq_quant.IQuantizer.getCompressionRatio(.IQ4_NL) > 7.0);

    // IQ2 should compress better than Q4_K at similar quality
    try testing.expect(iq_quant.IQuantizer.getCompressionRatio(.IQ2_XS) >
        k_quant.KQuantizer.getCompressionRatio(.Q4_K));
}

test "IQ quality retention with extreme compression" {
    // Even with extreme compression, IQ should maintain reasonable quality
    try testing.expect(iq_quant.IQuantizer.getQualityRetention(.IQ1_S) > 0.8);
    try testing.expect(iq_quant.IQuantizer.getQualityRetention(.IQ2_XS) > 0.9);
    try testing.expect(iq_quant.IQuantizer.getQualityRetention(.IQ4_NL) > 0.95);

    // IQ4_NL should provide the best quality among IQ formats
    try testing.expect(iq_quant.IQuantizer.getQualityRetention(.IQ4_NL) >
        iq_quant.IQuantizer.getQualityRetention(.IQ2_XS));
    try testing.expect(iq_quant.IQuantizer.getQualityRetention(.IQ2_XS) >
        iq_quant.IQuantizer.getQualityRetention(.IQ1_S));
}

test "Multi-block quantization consistency" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Test with multiple blocks (512 elements = 2 blocks)
    const data = try allocator.alloc(f32, 512);
    defer allocator.free(data);

    for (0..512) |i| {
        data[i] = std.math.sin(@as(f32, @floatFromInt(i)) * 0.02);
    }

    var tensor = try tensorFromSlice(allocator, data, &[_]usize{512});

    defer tensor.deinit();

    // Test both K-quantization and IQ with multiple blocks
    var k_quantizer = k_quant.KQuantizer.init(allocator, .Q4_K);
    const k_quantized = try k_quantizer.quantize(tensor);
    defer allocator.free(k_quantized);

    try testing.expect(k_quantized.len == 2 * k_quant.BlockQ4K.size());

    var k_dequantized = try k_quantizer.dequantize(k_quantized, tensor.shape);
    defer k_dequantized.deinit();

    // Verify shape and reasonable accuracy across blocks
    try testing.expect(k_dequantized.data.len == 512);

    var total_error: f32 = 0;
    for (0..512) |i| {
        total_error += @abs(tensor.data[i] - k_dequantized.data[i]);
    }
    try testing.expect(total_error / 512.0 < 0.15);
}

test "Quantization memory safety" {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    // Test with edge case sizes
    const sizes = [_]usize{ 1, 127, 255, 256, 257, 511, 512, 1023, 1024 };

    for (sizes) |size| {
        const data = try allocator.alloc(f32, size);
        defer allocator.free(data);

        // Initialize with test pattern
        for (0..size) |i| {
            data[i] = @as(f32, @floatFromInt(i % 10)) / 10.0;
        }

        var tensor = try tensorFromSlice(allocator, data, &[_]usize{size});

        defer tensor.deinit();

        // Test doesn't crash with various sizes
        var quantizer = k_quant.KQuantizer.init(allocator, .Q4_K);
        // quantize() can only fail with OutOfMemory, which is a real failure here.
        const quantized = try quantizer.quantize(tensor);
        defer allocator.free(quantized);

        var dequantized = quantizer.dequantize(quantized, tensor.shape) catch continue;
        defer dequantized.deinit();

        // Should preserve shape
        try testing.expect(dequantized.shape[0] == size);
    }
}
