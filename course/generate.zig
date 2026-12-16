//! Lesson 6 finale: generate text with your own decoding loop.
//!
//!     zig build course-generate
//!
//! It builds the toy LLaMA model from toy_model.zig, encodes a prompt, runs
//! your `generateGreedy` from exercises/lesson06.zig and decodes the result.

const std = @import("std");
const lesson = @import("lesson");
const toy_model = @import("toy_model");

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var toy = try toy_model.init(alloc);
    defer toy.deinit();

    const prompt = "hello";
    // SimpleTokenizer.encode wraps the prompt in <s> ... </s>; drop those.
    const encoded = try toy.tokenizer.encode(prompt);
    defer alloc.free(encoded);
    const prompt_ids = encoded[1 .. encoded.len - 1];

    const new_ids = lesson.generateGreedy(alloc, &toy.model, prompt_ids, 20) catch |err| {
        std.debug.print("generateGreedy returned {s}. Finish exercise 6.3 in course/exercises/lesson06.zig first.\n", .{@errorName(err)});
        return err;
    };
    defer alloc.free(new_ids);

    const all = try std.mem.concat(alloc, u32, &.{ prompt_ids, new_ids });
    defer alloc.free(all);
    const text = try toy.tokenizer.decode(all);
    defer alloc.free(text);

    std.debug.print("prompt:    {s}\ngenerated: {s}\n", .{ prompt, text });
    if (!std.mem.eql(u8, text, toy_model.expected_text)) {
        std.debug.print("expected:  {s}\n", .{toy_model.expected_text});
        return error.UnexpectedOutput;
    }
}
