const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;
const Allocator = std.mem.Allocator;
const foundation = @import("tensor.zig");
const Tensor = foundation.Tensor;

/// Minimum page alignment of every mapping (a compile-time constant).
const page_align = std.heap.page_size_min;

/// A typed, non-owning view into mapped memory.
///
/// ## Educational Note: Views vs. Tensors
/// `Tensor(T)` owns its buffer and frees it with its allocator. Mapped memory
/// belongs to the `MemoryMap` and is released by `munmap`, so handing it out
/// as a `Tensor` would invite a double free. A view only borrows the bytes:
/// it is valid until the mapping is unmapped and needs no cleanup itself.
pub fn TensorView(comptime T: type) type {
    return struct {
        data: []T,
        shape: []const usize,
    };
}

/// Memory mapping support for large model files
/// Provides efficient loading of model weights without full memory allocation
pub const MemoryMap = struct {
    ptr: [*]align(page_align) u8,
    len: usize,
    /// True when the mapping is backed by a file (msync is meaningful).
    file_backed: bool,
    locked: bool,

    const Self = @This();

    /// Memory mapping protection flags
    pub const Protection = struct {
        read: bool = true,
        write: bool = false,
        exec: bool = false,
    };

    /// Memory mapping flags
    pub const Flags = struct {
        shared: bool = false, // Share mapping with other processes
        private: bool = true, // Create private copy-on-write mapping
        anonymous: bool = false, // Create anonymous mapping (no file)
        populate: bool = false, // Populate page tables (pre-fault pages, Linux only)
        huge_pages: bool = false, // Use huge pages if available (Linux only)
    };

    /// Create memory mapping from file
    pub fn fromFile(path: []const u8, protection: Protection, flags: Flags) !Self {
        // Open file
        const file = std.fs.cwd().openFile(path, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                std.log.err("Memory mapping file not found: {s}", .{path});
                return err;
            },
            else => return err,
        };
        // The mapping stays valid after the file descriptor is closed.
        defer file.close();

        // Get file size
        const file_size = try file.getEndPos();
        if (file_size == 0) {
            return error.EmptyFile;
        }

        var map_flags = createMappingFlags(flags);
        map_flags.ANONYMOUS = false;
        const memory = posix.mmap(null, file_size, createProtectionFlags(protection), map_flags, file.handle, 0) catch |err| switch (err) {
            error.MemoryMappingNotSupported => {
                std.log.err("Memory mapping not supported on this platform", .{});
                return error.UnsupportedOperation;
            },
            error.OutOfMemory => {
                std.log.err("Failed to map file: out of virtual memory", .{});
                return error.OutOfMemory;
            },
            else => return err,
        };

        return Self{
            .ptr = memory.ptr,
            .len = memory.len,
            .file_backed = true,
            .locked = false,
        };
    }

    /// Create anonymous memory mapping (no backing file)
    pub fn anonymous(size: usize, protection: Protection, flags: Flags) !Self {
        var map_flags = createMappingFlags(flags);
        map_flags.ANONYMOUS = true;

        const memory = posix.mmap(null, size, createProtectionFlags(protection), map_flags, -1, 0) catch |err| switch (err) {
            error.MemoryMappingNotSupported => return error.UnsupportedOperation,
            error.OutOfMemory => {
                std.log.err("Failed to create anonymous mapping: out of virtual memory", .{});
                return error.OutOfMemory;
            },
            else => return err,
        };

        return Self{
            .ptr = memory.ptr,
            .len = memory.len,
            .file_backed = false,
            .locked = false,
        };
    }

    /// Unmap memory
    pub fn deinit(self: *Self) void {
        if (self.locked) {
            self.unlock() catch {};
        }
        posix.munmap(self.ptr[0..self.len]);
    }

    /// Errors from `lock`/`unlock`, spelled out so callers can match on them
    /// on every platform (only Linux can produce the non-Unsupported ones).
    pub const LockError = error{ UnsupportedOperation, OutOfMemory, PermissionDenied, Unexpected };

    /// Lock pages in physical memory (prevent swapping).
    /// Implemented with the mlock syscall on Linux; other platforms report
    /// error.UnsupportedOperation.
    pub fn lock(self: *Self) LockError!void {
        if (self.locked) return;
        if (builtin.os.tag != .linux) return error.UnsupportedOperation;

        const linux = std.os.linux;
        switch (linux.E.init(linux.mlock(self.ptr, self.len))) {
            .SUCCESS => {},
            .NOMEM, .AGAIN => {
                std.log.warn("Failed to lock memory: insufficient physical memory or locked memory limit reached", .{});
                return error.OutOfMemory;
            },
            .PERM => {
                std.log.warn("Failed to lock memory: insufficient permissions", .{});
                return error.PermissionDenied;
            },
            .NOSYS => return error.UnsupportedOperation,
            else => |e| return posix.unexpectedErrno(e),
        }

        self.locked = true;
        std.log.info("Locked {d} MB of memory in RAM", .{self.len / (1024 * 1024)});
    }

    /// Unlock pages (allow swapping)
    pub fn unlock(self: *Self) LockError!void {
        if (!self.locked) return;
        if (builtin.os.tag != .linux) return error.UnsupportedOperation;

        const linux = std.os.linux;
        switch (linux.E.init(linux.munlock(self.ptr, self.len))) {
            .SUCCESS => {},
            else => |e| {
                std.log.warn("Failed to unlock memory: {s}", .{@tagName(e)});
                return posix.unexpectedErrno(e);
            },
        }

        self.locked = false;
    }

    /// Prefault pages (load into memory)
    pub fn prefault(self: *Self) !void {
        // Touch every page to ensure it's loaded. The volatile read keeps the
        // compiler from optimizing the otherwise unused load away.
        const page_size = std.heap.pageSize();
        var offset: usize = 0;

        while (offset < self.len) {
            _ = @as(*volatile u8, &self.ptr[offset]).*;
            offset += page_size;
        }

        std.log.info("Prefaulted {d} MB of memory mapping", .{self.len / (1024 * 1024)});
    }

    /// Advise kernel about memory usage patterns
    pub fn advise(self: *Self, advice: MemoryAdvice) !void {
        const madv_advice: u32 = switch (advice) {
            .Normal => posix.MADV.NORMAL,
            .Random => posix.MADV.RANDOM,
            .Sequential => posix.MADV.SEQUENTIAL,
            .WillNeed => posix.MADV.WILLNEED,
            .DontNeed => posix.MADV.DONTNEED,
        };

        posix.madvise(self.ptr, self.len, madv_advice) catch |err| {
            std.log.warn("Failed to set memory advice: {s}", .{@errorName(err)});
        };
    }

    /// Get slice of mapped memory
    pub fn getSlice(self: *Self, comptime T: type, offset: usize, count: usize) ![]T {
        const byte_size = count * @sizeOf(T);
        if (offset + byte_size > self.len) {
            return error.OutOfBounds;
        }
        if ((@intFromPtr(self.ptr) + offset) % @alignOf(T) != 0) {
            return error.MisalignedOffset;
        }

        const byte_ptr = self.ptr + offset;
        const typed_ptr: [*]T = @ptrCast(@alignCast(byte_ptr));
        return typed_ptr[0..count];
    }

    /// Create a tensor view over a mapped memory region (no copy).
    /// `shape` is borrowed, not copied: it must outlive the view.
    pub fn createTensor(self: *Self, comptime T: type, offset: usize, shape: []const usize) !TensorView(T) {
        var total_elements: usize = 1;
        for (shape) |dim| total_elements *= dim;

        return .{
            .data = try self.getSlice(T, offset, total_elements),
            .shape = shape,
        };
    }

    /// Synchronize mapped memory with backing file
    pub fn sync(self: *Self, async_sync: bool) !void {
        if (!self.file_backed) return; // Anonymous mapping, nothing to sync

        const flags: i32 = if (async_sync) posix.MSF.ASYNC else posix.MSF.SYNC;
        try posix.msync(self.ptr[0..self.len], flags);
    }

    /// Get memory usage statistics
    pub fn getStats(self: *Self) MemoryStats {
        const page_size = std.heap.pageSize();
        return MemoryStats{
            .total_size = self.len,
            .page_size = page_size,
            .num_pages = (self.len + page_size - 1) / page_size,
            .is_locked = self.locked,
            .estimated_resident = if (self.locked) self.len else self.len / 2, // Rough estimate
        };
    }

    // Helper functions
    fn createProtectionFlags(protection: Protection) u32 {
        var prot: u32 = posix.PROT.NONE;
        if (protection.read) prot |= posix.PROT.READ;
        if (protection.write) prot |= posix.PROT.WRITE;
        if (protection.exec) prot |= posix.PROT.EXEC;
        return prot;
    }

    fn createMappingFlags(flags: Flags) posix.MAP {
        var map: posix.MAP = .{ .TYPE = if (flags.shared) .SHARED else .PRIVATE };
        map.ANONYMOUS = flags.anonymous;
        // MAP_POPULATE and MAP_HUGETLB only exist on Linux.
        if (@hasField(posix.MAP, "POPULATE")) {
            if (flags.populate) map.POPULATE = true;
        }
        if (@hasField(posix.MAP, "HUGETLB")) {
            if (flags.huge_pages) map.HUGETLB = true;
        }
        return map;
    }
};

/// Memory usage advice for kernel optimization
pub const MemoryAdvice = enum {
    Normal, // No special treatment
    Random, // Expect random page references
    Sequential, // Expect sequential page references
    WillNeed, // Expect access in near future
    DontNeed, // Don't expect access in near future
};

/// Memory mapping statistics
pub const MemoryStats = struct {
    total_size: usize, // Total mapped size
    page_size: usize, // System page size
    num_pages: usize, // Number of pages
    is_locked: bool, // Whether memory is locked
    estimated_resident: usize, // Estimated resident memory
};

/// High-level model file mapping manager
pub const ModelFileMapper = struct {
    mappings: std.ArrayList(MemoryMap),
    allocator: Allocator,

    const Self = @This();

    pub fn init(allocator: Allocator) Self {
        return Self{
            .mappings = .empty,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Self) void {
        for (self.mappings.items) |*mapping| {
            mapping.deinit();
        }
        self.mappings.deinit(self.allocator);
    }

    /// Load model file with memory mapping
    pub fn loadModelFile(self: *Self, path: []const u8, lock_memory: bool, prefault: bool) !*MemoryMap {
        const protection = MemoryMap.Protection{
            .read = true,
            .write = false,
            .exec = false,
        };

        const flags = MemoryMap.Flags{
            .private = true,
            .shared = false,
            .populate = prefault,
        };

        var mapping = try MemoryMap.fromFile(path, protection, flags);

        // Lock in memory if requested
        if (lock_memory) {
            mapping.lock() catch |err| switch (err) {
                error.UnsupportedOperation, error.PermissionDenied => {
                    std.log.warn("Could not lock model in memory: {s}", .{@errorName(err)});
                },
                else => return err,
            };
        }

        // Prefault pages if requested and not done via MAP_POPULATE
        if (prefault and !flags.populate) {
            try mapping.prefault();
        }

        // Advise kernel about access patterns
        mapping.advise(.Sequential) catch {};

        try self.mappings.append(self.allocator, mapping);
        return &self.mappings.items[self.mappings.items.len - 1];
    }

    /// Create tensor from model file section
    pub fn createModelTensor(self: *Self, mapping: *MemoryMap, comptime T: type, offset: usize, shape: []const usize) !TensorView(T) {
        _ = self; // No state needed for this operation
        return try mapping.createTensor(T, offset, shape);
    }

    /// Get total memory usage across all mappings
    pub fn getTotalMemoryUsage(self: *Self) MemoryStats {
        var total_stats = MemoryStats{
            .total_size = 0,
            .page_size = std.heap.pageSize(),
            .num_pages = 0,
            .is_locked = false,
            .estimated_resident = 0,
        };

        var any_locked = false;
        for (self.mappings.items) |*mapping| {
            const stats = mapping.getStats();
            total_stats.total_size += stats.total_size;
            total_stats.num_pages += stats.num_pages;
            total_stats.estimated_resident += stats.estimated_resident;
            if (stats.is_locked) any_locked = true;
        }

        total_stats.is_locked = any_locked;
        return total_stats;
    }

    /// Print memory usage summary
    pub fn printMemoryUsage(self: *Self) void {
        const stats = self.getTotalMemoryUsage();
        const total_mb = @as(f64, @floatFromInt(stats.total_size)) / (1024.0 * 1024.0);
        const resident_mb = @as(f64, @floatFromInt(stats.estimated_resident)) / (1024.0 * 1024.0);

        std.log.info("Memory mapping usage:", .{});
        std.log.info("  Total mapped: {d:.1} MB ({d} pages)", .{ total_mb, stats.num_pages });
        std.log.info("  Estimated resident: {d:.1} MB", .{resident_mb});
        std.log.info("  Memory locked: {}", .{stats.is_locked});
        std.log.info("  Page size: {d} KB", .{stats.page_size / 1024});
    }
};

/// GGUF file memory mapping utilities
pub const GGUFMapper = struct {
    file_mapper: ModelFileMapper,

    const Self = @This();

    pub fn init(allocator: Allocator) Self {
        return Self{
            .file_mapper = ModelFileMapper.init(allocator),
        };
    }

    pub fn deinit(self: *Self) void {
        self.file_mapper.deinit();
    }

    /// Load GGUF file with optimal memory mapping settings
    pub fn loadGGUFFile(self: *Self, path: []const u8, lock_weights: bool) !*MemoryMap {
        std.log.info("Loading GGUF file with memory mapping: {s}", .{path});

        // Load with memory mapping optimized for model inference
        const mapping = try self.file_mapper.loadModelFile(path, lock_weights, // Lock if requested
            true // Prefault pages for better performance
        );

        // Advise kernel that we'll access data sequentially initially,
        // then randomly during inference
        mapping.advise(.Sequential) catch {};

        std.log.info("GGUF file loaded successfully", .{});
        self.file_mapper.printMemoryUsage();

        return mapping;
    }

    /// Create weight tensor from GGUF mapping
    pub fn createWeightTensor(self: *Self, mapping: *MemoryMap, comptime T: type, offset: usize, shape: []const usize) !TensorView(T) {
        _ = self;
        const tensor = try mapping.createTensor(T, offset, shape);

        // For weight tensors, advise kernel we'll access randomly. madvise
        // works on whole pages, so round the start down to a page boundary.
        const page_size = std.heap.pageSize();
        const start = @intFromPtr(tensor.data.ptr);
        const page_start = start - (start % page_size);
        const length = start + tensor.data.len * @sizeOf(T) - page_start;
        const page_ptr: [*]align(page_align) u8 = @ptrFromInt(page_start);

        posix.madvise(page_ptr, length, posix.MADV.RANDOM) catch |err| {
            std.log.debug("Could not set random access advice for tensor: {s}", .{@errorName(err)});
        };

        return tensor;
    }
};

/// Utilities for optimal memory mapping based on system characteristics
pub const MappingOptimizer = struct {
    /// Detect optimal mapping strategy based on system resources
    pub fn detectOptimalStrategy(file_size: usize) MappingStrategy {
        // Get available system memory
        const available_memory = getAvailableMemory() catch file_size * 2;

        if (file_size > available_memory) {
            // Large model, prefer memory mapping with selective locking
            return MappingStrategy{
                .use_mmap = true,
                .lock_memory = false,
                .prefault = false,
                .advice = .Random,
            };
        } else if (file_size > available_memory / 2) {
            // Medium model, use mapping with prefaulting
            return MappingStrategy{
                .use_mmap = true,
                .lock_memory = false,
                .prefault = true,
                .advice = .WillNeed,
            };
        } else {
            // Small model, can afford to lock in memory
            return MappingStrategy{
                .use_mmap = true,
                .lock_memory = true,
                .prefault = true,
                .advice = .WillNeed,
            };
        }
    }

    /// Get available system memory (rough estimate)
    fn getAvailableMemory() !usize {
        // This is platform-specific and simplified
        // In practice, would use proper system calls
        return 8 * 1024 * 1024 * 1024; // Assume 8GB available
    }
};

pub const MappingStrategy = struct {
    use_mmap: bool,
    lock_memory: bool,
    prefault: bool,
    advice: MemoryAdvice,
};
