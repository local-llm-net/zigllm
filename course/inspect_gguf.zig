//! Print the header, some metadata and the first few tensors of a GGUF file,
//! using the library's GGUFReader (src/models/gguf.zig).
//!
//!     zig build course-inspect-gguf -- path/to/model.gguf

const std = @import("std");
const zigllm = @import("zigllm");

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    if (args.len != 2) {
        std.debug.print("usage: zig build course-inspect-gguf -- path/to/model.gguf\n", .{});
        return error.MissingPath;
    }

    var reader = try zigllm.models.gguf.GGUFReader.open(args[1], alloc);
    defer reader.close();
    try reader.printInfo(std.fs.File.stdout().deprecatedWriter());
}
