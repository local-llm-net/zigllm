const std = @import("std");

/// Test files under tests/. Each one imports the library as `@import("zigllm")`
/// and is compiled into its own test binary.
const test_files = [_][]const u8{
    "tests/advanced_quantization_test.zig",
    "tests/chat_templates_test.zig",
    "tests/gguf_test.zig",
    "tests/model_converter_test.zig",
    "tests/models_test.zig",
    "tests/multi_modal_basic_test.zig",
    "tests/multi_modal_concepts_test.zig",
    "tests/multi_modal_simple_test.zig",
    "tests/multi_modal_test.zig",
    "tests/perplexity_test.zig",
    "tests/production_parity_test.zig",
    "tests/server_test.zig",
    "tests/test_basic_linear_algebra.zig",
    "tests/test_inference.zig",
    "tests/test_models.zig",
    "tests/test_neural_primitives.zig",
    "tests/test_transformer_components.zig",
    "tests/threading_test.zig",
    "tests/unit/test_linear_algebra.zig",
    "tests/unit/test_tensor.zig",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // The library, importable as @import("zigllm") by tests and examples.
    const zigllm = b.addModule("zigllm", .{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });

    // `zig build` installs the zigllm demo executable (src/main.zig's main).
    const exe = b.addExecutable(.{ .name = "zigllm", .root_module = zigllm });
    b.installArtifact(exe);
    const run_step = b.step("run", "Run the zigllm demo");
    run_step.dependOn(&b.addRunArtifact(exe).step);

    // `zig build test` runs the inline tests in src/ and every file in tests/.
    const test_step = b.step("test", "Run all tests (src/ and tests/)");
    const test_lib_step = b.step("test-lib", "Run the inline tests in src/");
    const test_files_step = b.step("test-files", "Run the test files in tests/");

    const lib_tests = b.addTest(.{ .name = "zigllm", .root_module = zigllm });
    const run_lib_tests = b.addRunArtifact(lib_tests);
    test_lib_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_lib_tests.step);

    for (test_files) |path| {
        const t = b.addTest(.{
            .name = std.fs.path.stem(path),
            .root_module = b.createModule(.{
                .root_source_file = b.path(path),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "zigllm", .module = zigllm }},
            }),
        });
        const run = b.addRunArtifact(t);
        test_files_step.dependOn(&run.step);
        test_step.dependOn(&run.step);
    }

    // Per-layer steps for working through one layer at a time.
    addLayerTest(b, target, optimize, "test-foundation", "Test foundation layer", "src/foundation/tensor.zig");
    addLayerTest(b, target, optimize, "test-linear-algebra", "Test linear algebra layer", "src/linear_algebra/matrix_ops.zig");

    // Benchmark step
    _ = b.step("bench", "Run performance benchmarks (use: zig run examples/benchmark_demo.zig)");
}

fn addLayerTest(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    name: []const u8,
    description: []const u8,
    path: []const u8,
) void {
    const step = b.step(name, description);
    const t = b.addTest(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = target,
            .optimize = optimize,
        }),
    });
    step.dependOn(&b.addRunArtifact(t).step);
}
