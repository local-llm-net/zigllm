//! A minimal row-major 2-D matrix of f32.
//!
//! `Tensor(T)` in tensor.zig is the general N-dimensional type. Some layers
//! (the multi-modal vision encoder in models/multi_modal.zig) think in plain
//! 2-D terms -- `[rows, cols]` with an explicit `rows`/`cols` pair -- so this
//! small type keeps that code readable without shape bookkeeping.
//!
//! ## Memory layout
//! Element `(r, c)` lives at `data[r * cols + c]` (row-major, like C and NumPy).
//! Reshaping to another `[rows', cols']` with the same element count therefore
//! keeps the data in the same order; only the interpretation changes.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const MatrixError = error{IncompatibleShapes} || Allocator.Error;

pub const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []f32,

    /// Allocate a zero-filled `rows x cols` matrix.
    pub fn init(allocator: Allocator, rows: usize, cols: usize) Allocator.Error!Matrix {
        const data = try allocator.alloc(f32, rows * cols);
        @memset(data, 0.0);
        return .{ .rows = rows, .cols = cols, .data = data };
    }

    /// Free the matrix data. Takes the matrix by value so `const` matrices can
    /// be released with `defer m.deinit(allocator)`.
    pub fn deinit(self: Matrix, allocator: Allocator) void {
        allocator.free(self.data);
    }

    /// Deep copy.
    pub fn clone(self: Matrix, allocator: Allocator) Allocator.Error!Matrix {
        return .{ .rows = self.rows, .cols = self.cols, .data = try allocator.dupe(f32, self.data) };
    }

    /// Copy into a new matrix with a different shape and the same element count.
    pub fn reshape(self: Matrix, allocator: Allocator, rows: usize, cols: usize) MatrixError!Matrix {
        if (rows * cols != self.data.len) return error.IncompatibleShapes;
        return .{ .rows = rows, .cols = cols, .data = try allocator.dupe(f32, self.data) };
    }

    /// Matrix product `a (m x n) @ b (n x p) -> (m x p)`.
    ///
    /// The loops run in i-k-j order: the innermost loop walks a row of `b` and
    /// a row of the result contiguously, which is much friendlier to the CPU
    /// cache than the textbook i-j-k order (that one strides down a column of
    /// `b` for every output element).
    pub fn matmul(a: Matrix, b: Matrix, allocator: Allocator) MatrixError!Matrix {
        if (a.cols != b.rows) return error.IncompatibleShapes;
        const result = try Matrix.init(allocator, a.rows, b.cols);
        const p = b.cols;
        for (0..a.rows) |i| {
            const out_row = result.data[i * p .. (i + 1) * p];
            for (0..a.cols) |k| {
                const a_ik = a.data[i * a.cols + k];
                if (a_ik == 0.0) continue;
                const b_row = b.data[k * p .. (k + 1) * p];
                for (out_row, b_row) |*o, bv| o.* += a_ik * bv;
            }
        }
        return result;
    }
};

test "matrix matmul, reshape and clone" {
    const allocator = std.testing.allocator;

    // [1 2 3]   [1 0]   [ 4  5]
    // [4 5 6] @ [0 1] = [10 11]
    //           [1 1]
    const a = try Matrix.init(allocator, 2, 3);
    defer a.deinit(allocator);
    @memcpy(a.data, &[_]f32{ 1, 2, 3, 4, 5, 6 });
    const b = try Matrix.init(allocator, 3, 2);
    defer b.deinit(allocator);
    @memcpy(b.data, &[_]f32{ 1, 0, 0, 1, 1, 1 });

    const c = try Matrix.matmul(a, b, allocator);
    defer c.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), c.rows);
    try std.testing.expectEqual(@as(usize, 2), c.cols);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 4, 5, 10, 11 }, c.data);

    try std.testing.expectError(error.IncompatibleShapes, Matrix.matmul(a, a, allocator));

    const r = try a.reshape(allocator, 3, 2);
    defer r.deinit(allocator);
    try std.testing.expectEqualSlices(f32, a.data, r.data);
    try std.testing.expectError(error.IncompatibleShapes, a.reshape(allocator, 4, 2));

    const d = try a.clone(allocator);
    defer d.deinit(allocator);
    d.data[0] = 42;
    try std.testing.expectEqual(@as(f32, 1), a.data[0]);
}
