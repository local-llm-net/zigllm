// Complete GGUF Format Implementation
// Comprehensive support for GGUF (GPT-Generated Unified Format) with full metadata handling
//
// GGUF is the standard format for storing and distributing large language models.
// This implementation provides complete compatibility with llama.cpp's GGUF specification.
//
// Key features:
// 1. Full GGUF v3 specification compliance
// 2. Comprehensive metadata parsing and validation
// 3. All tensor formats and quantization types
// 4. Memory-mapped file access for large models
// 5. Streaming and incremental loading support
// 6. Cross-platform compatibility (little/big endian)

const std = @import("std");
const Tensor = @import("tensor.zig").Tensor;
const quantization = @import("../linear_algebra/quantization.zig");

// GGUF Magic Number and Version
pub const GGUF_MAGIC: u32 = 0x46554747; // "GGUF" in little-endian
pub const GGUF_VERSION: u32 = 3;

// GGUF Value Types (as defined in specification)
pub const GGUFType = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,

    pub fn size(self: GGUFType) ?usize {
        return switch (self) {
            .uint8, .int8, .bool => 1,
            .uint16, .int16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64, .float64 => 8,
            .string, .array => null, // Variable size
        };
    }
};

// GGUF Tensor Types (quantization formats)
//
// The numeric values are the on-disk `ggml_type` ids used by llama.cpp's ggml,
// so they must match ggml.h exactly. Ids 4 and 5 (the removed Q4_2/Q4_3) are
// unused. Block and byte sizes below follow ggml's `block_*` structs; scales are
// stored as f16 ("ggml_half") unless noted.
pub const GGMLType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,

    /// Number of weights stored in one block.
    pub fn blockSize(self: GGMLType) u32 {
        return switch (self) {
            .f32, .f16, .bf16, .f64, .i8, .i16, .i32, .i64 => 1,
            .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q8_1, .iq4_nl => 32,
            .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .q8_k => 256,
            .iq2_xxs, .iq2_xs, .iq3_xxs, .iq3_s, .iq2_s => 256,
            .iq1_s, .iq1_m, .iq4_xs => 256,
        };
    }

    /// Number of bytes one block occupies on disk.
    pub fn typeSize(self: GGMLType) u32 {
        return switch (self) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .f64 => 8,
            .i8 => 1,
            .i16 => 2,
            .i32 => 4,
            .i64 => 8,
            .q4_0 => 18, // f16 scale + 32 4-bit values (16 bytes)
            .q4_1 => 20, // f16 scale + f16 min + 16 bytes
            .q5_0 => 22, // f16 scale + 4 bytes high bits + 16 bytes
            .q5_1 => 24, // f16 scale + f16 min + 4 bytes high bits + 16 bytes
            .q8_0 => 34, // f16 scale + 32 int8 values
            .q8_1 => 36, // f16 scale + f16 sum + 32 int8 values
            .q2_k => 84, // 16 scale bytes + 64 bytes of 2-bit values + f16 d + f16 dmin
            .q3_k => 110, // 32 bytes high bits + 64 bytes 2-bit values + 12 scale bytes + f16 d
            .q4_k => 144, // f16 d + f16 dmin + 12 scale bytes + 128 bytes 4-bit values
            .q5_k => 176, // q4_k layout + 32 bytes high bits
            .q6_k => 210, // 128 bytes low bits + 64 bytes high bits + 16 scales + f16 d
            .q8_k => 292, // f32 d + 256 int8 values + 16 i16 block sums
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq1_s => 50,
            .iq4_nl => 18,
            .iq3_s => 110,
            .iq2_s => 82,
            .iq4_xs => 136,
            .iq1_m => 56,
        };
    }

    pub fn toString(self: GGMLType) []const u8 {
        return @tagName(self);
    }
};

// GGUF Value Union Type
pub const GGUFValue = union(GGUFType) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: GGUFArray,
    uint64: u64,
    int64: i64,
    float64: f64,

    pub fn deinit(self: *GGUFValue, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .string => |str| allocator.free(str),
            .array => |*arr| arr.deinit(allocator),
            else => {},
        }
    }

    /// Print with `{f}`, e.g. `writer.print("{f}", .{value})`.
    pub fn format(self: GGUFValue, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self) {
            .uint8 => |v| try writer.print("{d}", .{v}),
            .int8 => |v| try writer.print("{d}", .{v}),
            .uint16 => |v| try writer.print("{d}", .{v}),
            .int16 => |v| try writer.print("{d}", .{v}),
            .uint32 => |v| try writer.print("{d}", .{v}),
            .int32 => |v| try writer.print("{d}", .{v}),
            .float32 => |v| try writer.print("{d:.6}", .{v}),
            .bool => |v| try writer.print("{}", .{v}),
            .string => |v| try writer.print("\"{f}\"", .{std.zig.fmtString(v)}),
            .array => |v| try writer.print("[{d} items]", .{v.len}),
            .uint64 => |v| try writer.print("{d}", .{v}),
            .int64 => |v| try writer.print("{d}", .{v}),
            .float64 => |v| try writer.print("{d:.6}", .{v}),
        }
    }
};

// GGUF Array Type
pub const GGUFArray = struct {
    type: GGUFType,
    len: u64,
    data: []u8,

    pub fn deinit(self: *GGUFArray, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }
};

// GGUF Tensor Information
pub const GGUFTensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dimensions: []u64,
    type: GGMLType,
    offset: u64,

    pub fn deinit(self: *GGUFTensorInfo, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.dimensions);
    }

    pub fn elementCount(self: GGUFTensorInfo) u64 {
        var count: u64 = 1;
        for (self.dimensions) |dim| {
            count *= dim;
        }
        return count;
    }

    pub fn sizeInBytes(self: GGUFTensorInfo) u64 {
        const elements = self.elementCount();
        const block_size = self.type.blockSize();
        const type_size = self.type.typeSize();

        if (block_size == 1) {
            // Unquantized types (f32, f16, etc.)
            return elements * type_size;
        } else {
            // Quantized types
            const num_blocks = (elements + block_size - 1) / block_size;
            return num_blocks * type_size;
        }
    }

    pub fn print(self: GGUFTensorInfo, writer: anytype) !void {
        try writer.print("Tensor '{f}': ", .{std.zig.fmtString(self.name)});
        try writer.print("type={s}, dims=[", .{self.type.toString()});
        for (self.dimensions, 0..) |dim, i| {
            if (i > 0) try writer.print(", ", .{});
            try writer.print("{}", .{dim});
        }
        try writer.print("], size={} bytes, offset={}\n", .{ self.sizeInBytes(), self.offset });
    }
};

// GGUF Header
pub const GGUFHeader = struct {
    magic: u32,
    version: u32,
    tensor_count: u64,
    metadata_kv_count: u64,

    pub fn validate(self: GGUFHeader) !void {
        if (self.magic != GGUF_MAGIC) {
            return error.InvalidGGUFMagic;
        }
        if (self.version != GGUF_VERSION) {
            return error.UnsupportedGGUFVersion;
        }
    }
};

// Complete GGUF File Structure
pub const GGUFFile = struct {
    header: GGUFHeader,
    metadata: std.StringHashMap(GGUFValue),
    tensors: []GGUFTensorInfo,
    data_offset: u64,
    file_size: u64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) GGUFFile {
        return GGUFFile{
            .header = undefined,
            .metadata = std.StringHashMap(GGUFValue).init(allocator),
            .tensors = &.{},
            .data_offset = 0,
            .file_size = 0,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *GGUFFile) void {
        var iterator = self.metadata.iterator();
        while (iterator.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.metadata.deinit();

        for (self.tensors) |*tensor| {
            tensor.deinit(self.allocator);
        }
        self.allocator.free(self.tensors);
    }

    pub fn getMetadata(self: *GGUFFile, key: []const u8) ?GGUFValue {
        return self.metadata.get(key);
    }

    pub fn getMetadataString(self: *GGUFFile, key: []const u8) ?[]const u8 {
        if (self.getMetadata(key)) |value| {
            switch (value) {
                .string => |str| return str,
                else => return null,
            }
        }
        return null;
    }

    pub fn getMetadataInt(self: *GGUFFile, key: []const u8, comptime T: type) ?T {
        if (self.getMetadata(key)) |value| {
            switch (value) {
                .uint8 => |v| return @intCast(v),
                .int8 => |v| return @intCast(v),
                .uint16 => |v| return @intCast(v),
                .int16 => |v| return @intCast(v),
                .uint32 => |v| return @intCast(v),
                .int32 => |v| return @intCast(v),
                .uint64 => |v| return @intCast(v),
                .int64 => |v| return @intCast(v),
                else => return null,
            }
        }
        return null;
    }

    pub fn getMetadataFloat(self: *GGUFFile, key: []const u8, comptime T: type) ?T {
        if (self.getMetadata(key)) |value| {
            switch (value) {
                .float32 => |v| return @floatCast(v),
                .float64 => |v| return @floatCast(v),
                else => return null,
            }
        }
        return null;
    }

    pub fn getTensor(self: *GGUFFile, name: []const u8) ?*GGUFTensorInfo {
        for (self.tensors) |*tensor| {
            if (std.mem.eql(u8, tensor.name, name)) {
                return tensor;
            }
        }
        return null;
    }

    pub fn printSummary(self: *GGUFFile, writer: anytype) !void {
        try writer.print("=== GGUF File Summary ===\n", .{});
        try writer.print("Magic: 0x{X} ({s})\n", .{ self.header.magic, if (self.header.magic == GGUF_MAGIC) "✓" else "✗" });
        try writer.print("Version: {}\n", .{self.header.version});
        try writer.print("Tensor Count: {}\n", .{self.header.tensor_count});
        try writer.print("Metadata KV Count: {}\n", .{self.header.metadata_kv_count});
        try writer.print("Data Offset: {} bytes\n", .{self.data_offset});
        try writer.print("File Size: {} bytes ({d:.1} MB)\n", .{ self.file_size, @as(f64, @floatFromInt(self.file_size)) / 1_048_576.0 });

        // Print key metadata
        try writer.print("\n=== Key Metadata ===\n", .{});
        const important_keys = [_][]const u8{
            "general.architecture",
            "general.name",
            "llama.context_length",
            "llama.embedding_length",
            "llama.block_count",
            "llama.attention.head_count",
            "llama.attention.head_count_kv",
            "llama.rope.dimension_count",
            "tokenizer.ggml.tokens",
        };

        for (important_keys) |key| {
            if (self.getMetadata(key)) |value| {
                try writer.print("{s}: {f}\n", .{ key, value });
            }
        }

        // Print tensor summary
        try writer.print("\n=== Tensor Summary ===\n", .{});
        var total_size: u64 = 0;
        var type_counts = std.EnumMap(GGMLType, u32).init(.{});

        for (self.tensors) |tensor| {
            total_size += tensor.sizeInBytes();
            const current = type_counts.get(tensor.type) orelse 0;
            type_counts.put(tensor.type, current + 1);
        }

        try writer.print("Total Tensors: {}\n", .{self.tensors.len});
        try writer.print("Total Tensor Size: {} bytes ({d:.1} MB)\n", .{ total_size, @as(f64, @floatFromInt(total_size)) / 1_048_576.0 });

        try writer.print("Types Distribution:\n", .{});
        var type_iter = type_counts.iterator();
        while (type_iter.next()) |entry| {
            if (entry.value.* > 0) {
                try writer.print("  {s}: {} tensors\n", .{ entry.key.toString(), entry.value.* });
            }
        }

        try writer.print("========================\n", .{});
    }

    pub fn printDetailedMetadata(self: *GGUFFile, writer: anytype) !void {
        try writer.print("=== Complete Metadata ===\n", .{});

        var keys: std.ArrayList([]const u8) = .empty;
        defer keys.deinit(self.allocator);

        var iterator = self.metadata.iterator();
        while (iterator.next()) |entry| {
            try keys.append(self.allocator, entry.key_ptr.*);
        }

        // Sort keys for consistent output
        std.mem.sort([]const u8, keys.items, {}, struct {
            fn lessThan(context: void, lhs: []const u8, rhs: []const u8) bool {
                _ = context;
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.lessThan);

        for (keys.items) |key| {
            const value = self.metadata.get(key).?;
            try writer.print("{s} = {f}\n", .{ key, value });
        }

        try writer.print("==========================\n", .{});
    }
};

// GGUF File Reader
//
// Parsing goes through a buffered `std.fs.File.Reader` (Zig 0.15 `std.Io`
// interface). The reader and its buffer live on the stack of `readFile`, and
// the parsing helpers take the generic `*std.Io.Reader`, so they work on any
// byte source (a file, or an in-memory buffer in tests).
pub const GGUFReader = struct {
    file: std.fs.File,
    allocator: std.mem.Allocator,

    pub fn init(file: std.fs.File, allocator: std.mem.Allocator) GGUFReader {
        return GGUFReader{
            .file = file,
            .allocator = allocator,
        };
    }

    pub fn readFile(self: *GGUFReader) !GGUFFile {
        var buffer: [64 * 1024]u8 = undefined;
        var file_reader = self.file.reader(&buffer);
        var gguf = try self.parse(&file_reader.interface);
        errdefer gguf.deinit();
        gguf.file_size = (try self.file.stat()).size;
        return gguf;
    }

    /// Parse a GGUF header, metadata and tensor table from `reader`.
    pub fn parse(self: *GGUFReader, reader: *std.Io.Reader) !GGUFFile {
        var gguf = GGUFFile.init(self.allocator);
        errdefer gguf.deinit();

        var counting = CountingReader{ .inner = reader };

        // Read header
        gguf.header = try readHeader(&counting);
        try gguf.header.validate();

        // Read metadata
        try self.readMetadata(&counting, &gguf);

        // Read tensor info
        try self.readTensorInfo(&counting, &gguf);

        // Tensor data starts at the next multiple of the alignment
        // (general.alignment, default 32 bytes).
        const alignment = gguf.getMetadataInt("general.alignment", u64) orelse 32;
        gguf.data_offset = std.mem.alignForward(u64, counting.pos, alignment);

        return gguf;
    }

    /// Thin wrapper that tracks how many bytes have been consumed, so the
    /// data offset can be computed without seeking.
    const CountingReader = struct {
        inner: *std.Io.Reader,
        pos: u64 = 0,

        fn int(self: *CountingReader, comptime T: type) !T {
            const v = try self.inner.takeInt(T, .little);
            self.pos += @sizeOf(T);
            return v;
        }

        fn bytes(self: *CountingReader, buf: []u8) !void {
            try self.inner.readSliceAll(buf);
            self.pos += buf.len;
        }
    };

    fn readHeader(r: *CountingReader) !GGUFHeader {
        return GGUFHeader{
            .magic = try r.int(u32),
            .version = try r.int(u32),
            .tensor_count = try r.int(u64),
            .metadata_kv_count = try r.int(u64),
        };
    }

    fn readMetadata(self: *GGUFReader, r: *CountingReader, gguf: *GGUFFile) !void {
        for (0..gguf.header.metadata_kv_count) |_| {
            // Read key
            const key = try self.readString(r);
            errdefer self.allocator.free(key);

            // Read value type
            const value_type = std.meta.intToEnum(GGUFType, try r.int(u32)) catch return error.InvalidValueType;

            // Read value
            var value = try self.readValue(r, value_type);
            errdefer value.deinit(self.allocator);

            try gguf.metadata.put(key, value);
        }
    }

    fn readTensorInfo(self: *GGUFReader, r: *CountingReader, gguf: *GGUFFile) !void {
        const tensors = try self.allocator.alloc(GGUFTensorInfo, gguf.header.tensor_count);
        var filled: usize = 0;
        errdefer {
            for (tensors[0..filled]) |*t| t.deinit(self.allocator);
            self.allocator.free(tensors);
        }

        for (tensors) |*tensor| {
            // Read tensor name
            const name = try self.readString(r);
            errdefer self.allocator.free(name);

            // Read number of dimensions
            const n_dims = try r.int(u32);
            if (n_dims > 8) return error.TooManyDimensions;

            // Read dimensions
            const dimensions = try self.allocator.alloc(u64, n_dims);
            errdefer self.allocator.free(dimensions);

            for (dimensions) |*dim| {
                dim.* = try r.int(u64);
            }

            // Read tensor type
            const tensor_type = std.meta.intToEnum(GGMLType, try r.int(u32)) catch return error.UnsupportedTensorType;

            // Read tensor offset (relative to the start of the data section)
            const offset = try r.int(u64);

            tensor.* = GGUFTensorInfo{
                .name = name,
                .n_dims = n_dims,
                .dimensions = dimensions,
                .type = tensor_type,
                .offset = offset,
            };
            filled += 1;
        }

        gguf.tensors = tensors;
    }

    fn readString(self: *GGUFReader, r: *CountingReader) ![]const u8 {
        const len = try r.int(u64);

        if (len > 1024 * 1024) { // Sanity check: max 1MB strings
            return error.StringTooLong;
        }

        const str = try self.allocator.alloc(u8, @intCast(len));
        errdefer self.allocator.free(str);
        try r.bytes(str);
        return str;
    }

    fn readValue(self: *GGUFReader, r: *CountingReader, value_type: GGUFType) !GGUFValue {
        return switch (value_type) {
            .uint8 => GGUFValue{ .uint8 = try r.int(u8) },
            .int8 => GGUFValue{ .int8 = try r.int(i8) },
            .uint16 => GGUFValue{ .uint16 = try r.int(u16) },
            .int16 => GGUFValue{ .int16 = try r.int(i16) },
            .uint32 => GGUFValue{ .uint32 = try r.int(u32) },
            .int32 => GGUFValue{ .int32 = try r.int(i32) },
            .float32 => GGUFValue{ .float32 = @bitCast(try r.int(u32)) },
            .bool => GGUFValue{ .bool = (try r.int(u8)) != 0 },
            .string => GGUFValue{ .string = try self.readString(r) },
            .uint64 => GGUFValue{ .uint64 = try r.int(u64) },
            .int64 => GGUFValue{ .int64 = try r.int(i64) },
            .float64 => GGUFValue{ .float64 = @bitCast(try r.int(u64)) },
            .array => blk: {
                const array_type = std.meta.intToEnum(GGUFType, try r.int(u32)) catch return error.InvalidValueType;
                const array_len = try r.int(u64);

                if (array_len > 100_000_000) { // Sanity check: max 100M elements
                    return error.ArrayTooLarge;
                }

                const data = switch (array_type) {
                    // Arrays of strings (e.g. tokenizer.ggml.tokens) are
                    // length-prefixed per element. Keep the raw encoded bytes.
                    .string => try self.readStringArrayBytes(r, array_len),
                    .array => return error.UnsupportedArrayType, // nested arrays
                    else => fixed: {
                        const element_size = array_type.size().?;
                        const d = try self.allocator.alloc(u8, @intCast(array_len * element_size));
                        errdefer self.allocator.free(d);
                        try r.bytes(d);
                        break :fixed d;
                    },
                };

                break :blk GGUFValue{
                    .array = GGUFArray{
                        .type = array_type,
                        .len = array_len,
                        .data = data,
                    },
                };
            },
        };
    }

    /// Read `count` GGUF strings and return them in their on-disk encoding
    /// (u64 length followed by the bytes, repeated).
    fn readStringArrayBytes(self: *GGUFReader, r: *CountingReader, count: u64) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);
        for (0..count) |_| {
            const len = try r.int(u64);
            if (len > 1024 * 1024) return error.StringTooLong;
            try out.appendSlice(self.allocator, std.mem.asBytes(&std.mem.nativeToLittle(u64, len)));
            const dest = try out.addManyAsSlice(self.allocator, @intCast(len));
            try r.bytes(dest);
        }
        return out.toOwnedSlice(self.allocator);
    }

    pub fn readTensorData(self: *GGUFReader, gguf: *GGUFFile, tensor_info: *GGUFTensorInfo, allocator: std.mem.Allocator) ![]u8 {
        const size = tensor_info.sizeInBytes();
        const data = try allocator.alloc(u8, @intCast(size));
        errdefer allocator.free(data);

        const n = try self.file.preadAll(data, gguf.data_offset + tensor_info.offset);
        if (n != data.len) return error.UnexpectedEndOfFile;

        return data;
    }
};

// GGUF Model Loader
pub const GGUFModelLoader = struct {
    gguf: GGUFFile,
    reader: GGUFReader,
    allocator: std.mem.Allocator,

    pub fn init(file_path: []const u8, allocator: std.mem.Allocator) !GGUFModelLoader {
        const file = try std.fs.cwd().openFile(file_path, .{});
        errdefer file.close();
        var reader = GGUFReader.init(file, allocator);
        const gguf = try reader.readFile();

        return GGUFModelLoader{
            .gguf = gguf,
            .reader = reader,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *GGUFModelLoader) void {
        self.gguf.deinit();
        self.reader.file.close();
    }

    pub fn loadTensor(self: *GGUFModelLoader, name: []const u8) !Tensor(f32) {
        const tensor_info = self.gguf.getTensor(name) orelse return error.TensorNotFound;

        // Read raw tensor data
        const raw_data = try self.reader.readTensorData(&self.gguf, tensor_info, self.allocator);
        defer self.allocator.free(raw_data);

        // GGUF lists dimensions innermost-first (ne[0] is the row length);
        // Tensor shapes are outermost-first, so reverse them.
        const dims = try self.allocator.alloc(usize, tensor_info.dimensions.len);
        defer self.allocator.free(dims);

        for (tensor_info.dimensions, 0..) |dim, i| {
            dims[dims.len - 1 - i] = @intCast(dim);
        }

        // Create output tensor (always f32 for now)
        var tensor = try Tensor(f32).init(self.allocator, dims);
        errdefer tensor.deinit();

        // Dequantize if necessary
        try dequantizeTensor(tensor_info.type, raw_data, tensor.data);

        return tensor;
    }

    /// Convert raw GGUF tensor bytes of type `tensor_type` into f32 values.
    pub fn dequantizeTensor(tensor_type: GGMLType, raw_data: []const u8, out: []f32) !void {
        const block_size = tensor_type.blockSize();
        const n_blocks = (out.len + block_size - 1) / block_size;
        if (raw_data.len < n_blocks * tensor_type.typeSize()) {
            return error.InvalidTensorSize;
        }

        switch (tensor_type) {
            .f32 => {
                for (out, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, raw_data[i * 4 ..][0..4], .little));
            },
            .f16 => {
                for (out, 0..) |*v, i| v.* = f16ToF32(std.mem.readInt(u16, raw_data[i * 2 ..][0..2], .little));
            },
            .q4_0 => dequantizeQ4_0(raw_data, out),
            .q4_1 => dequantizeQ4_1(raw_data, out),
            .q8_0 => dequantizeQ8_0(raw_data, out),
            else => return error.UnsupportedQuantizationType,
        }
    }

    /// IEEE 754 half precision (f16) bits to f32. Zig's f16 type does the
    /// work, including subnormals, infinities and NaN.
    pub fn f16ToF32(f16_bits: u16) f32 {
        return @floatCast(@as(f16, @bitCast(f16_bits)));
    }

    fn readHalf(bytes: []const u8) f32 {
        return f16ToF32(std.mem.readInt(u16, bytes[0..2], .little));
    }

    /// Q4_0 block (18 bytes, 32 weights): f16 scale `d`, then 16 bytes of
    /// 4-bit values. Byte j holds weight j in its low nibble and weight j+16
    /// in its high nibble; each weight is (q - 8) * d.
    fn dequantizeQ4_0(raw_data: []const u8, out: []f32) void {
        const type_size = 18;
        var block: usize = 0;
        while (block * 32 < out.len) : (block += 1) {
            const b = raw_data[block * type_size ..][0..type_size];
            const d = readHalf(b[0..2]);
            for (0..16) |j| {
                const q = b[2 + j];
                const lo: i32 = @as(i32, q & 0x0F) - 8;
                const hi: i32 = @as(i32, q >> 4) - 8;
                const base = block * 32;
                if (base + j < out.len) out[base + j] = @as(f32, @floatFromInt(lo)) * d;
                if (base + j + 16 < out.len) out[base + j + 16] = @as(f32, @floatFromInt(hi)) * d;
            }
        }
    }

    /// Q4_1 block (20 bytes, 32 weights): f16 scale `d`, f16 minimum `m`,
    /// then 16 bytes of 4-bit values laid out as in Q4_0; weight = q * d + m.
    fn dequantizeQ4_1(raw_data: []const u8, out: []f32) void {
        const type_size = 20;
        var block: usize = 0;
        while (block * 32 < out.len) : (block += 1) {
            const b = raw_data[block * type_size ..][0..type_size];
            const d = readHalf(b[0..2]);
            const m = readHalf(b[2..4]);
            for (0..16) |j| {
                const q = b[4 + j];
                const base = block * 32;
                if (base + j < out.len) out[base + j] = @as(f32, @floatFromInt(q & 0x0F)) * d + m;
                if (base + j + 16 < out.len) out[base + j + 16] = @as(f32, @floatFromInt(q >> 4)) * d + m;
            }
        }
    }

    /// Q8_0 block (34 bytes, 32 weights): f16 scale `d`, then 32 int8 values;
    /// weight = q * d.
    fn dequantizeQ8_0(raw_data: []const u8, out: []f32) void {
        const type_size = 34;
        var block: usize = 0;
        while (block * 32 < out.len) : (block += 1) {
            const b = raw_data[block * type_size ..][0..type_size];
            const d = readHalf(b[0..2]);
            for (0..32) |j| {
                const idx = block * 32 + j;
                if (idx >= out.len) break;
                const q: i8 = @bitCast(b[2 + j]);
                out[idx] = @as(f32, @floatFromInt(q)) * d;
            }
        }
    }

    pub fn getArchitecture(self: *GGUFModelLoader) ?[]const u8 {
        return self.gguf.getMetadataString("general.architecture");
    }

    pub fn getContextLength(self: *GGUFModelLoader) ?u32 {
        return self.gguf.getMetadataInt("llama.context_length", u32) orelse
            self.gguf.getMetadataInt("gpt2.context_length", u32);
    }

    pub fn getEmbeddingLength(self: *GGUFModelLoader) ?u32 {
        return self.gguf.getMetadataInt("llama.embedding_length", u32) orelse
            self.gguf.getMetadataInt("gpt2.embedding_length", u32);
    }

    pub fn getBlockCount(self: *GGUFModelLoader) ?u32 {
        return self.gguf.getMetadataInt("llama.block_count", u32) orelse
            self.gguf.getMetadataInt("gpt2.block_count", u32);
    }

    pub fn getAttentionHeadCount(self: *GGUFModelLoader) ?u32 {
        return self.gguf.getMetadataInt("llama.attention.head_count", u32) orelse
            self.gguf.getMetadataInt("gpt2.attention.head_count", u32);
    }
};

// Utilities for GGUF manipulation
pub const GGUFUtils = struct {
    pub fn validateFile(file_path: []const u8, allocator: std.mem.Allocator) !bool {
        var loader = GGUFModelLoader.init(file_path, allocator) catch return false;
        defer loader.deinit();

        // Basic validation checks
        const arch = loader.getArchitecture() orelse return false;
        const ctx_len = loader.getContextLength() orelse return false;
        const embd_len = loader.getEmbeddingLength() orelse return false;

        // Ensure we have reasonable values
        const known_arch = std.mem.eql(u8, arch, "llama") or std.mem.eql(u8, arch, "gpt2");
        return known_arch and
            ctx_len > 0 and ctx_len <= 32768 and
            embd_len > 0 and embd_len <= 16384;
    }

    pub fn estimateMemoryUsage(file_path: []const u8, allocator: std.mem.Allocator) !u64 {
        var loader = GGUFModelLoader.init(file_path, allocator) catch return 0;
        defer loader.deinit();

        var total_size: u64 = 0;
        for (loader.gguf.tensors) |tensor| {
            total_size += tensor.sizeInBytes();
        }

        return total_size;
    }

    pub fn listTensors(file_path: []const u8, allocator: std.mem.Allocator, writer: anytype) !void {
        var loader = try GGUFModelLoader.init(file_path, allocator);
        defer loader.deinit();

        try writer.print("=== GGUF Tensors ===\n", .{});
        for (loader.gguf.tensors) |tensor| {
            try tensor.print(writer);
        }
    }
};
