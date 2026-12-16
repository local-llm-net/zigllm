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

/// Examples built by `zig build examples` (installed to zig-out/bin/examples/).
/// examples/multi_modal_demo.zig is not listed: it depends on
/// src/models/multi_modal.zig, which is not part of the library build yet.
const example_files = [_][]const u8{
    "examples/simple_demo.zig",
    "examples/benchmark_demo.zig",
    "examples/parity_demo.zig",
    "examples/multi_modal_concepts_demo.zig",
    "examples/educational_demo.zig",
    "examples/gguf_demo.zig",
    "examples/model_architectures_demo.zig",
    "examples/chat_templates_demo.zig",
    "examples/perplexity_demo.zig",
    "examples/threading_demo.zig",
    "examples/main.zig",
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

    // Command-line tools, also installed by `zig build`.
    const imports: []const std.Build.Module.Import = &.{.{ .name = "zigllm", .module = zigllm }};
    const tools = [_]struct { name: []const u8, path: []const u8 }{
        .{ .name = "zigllm-convert", .path = "src/tools/converter_cli.zig" },
        .{ .name = "zigllm-server", .path = "src/server/cli.zig" },
    };
    for (tools) |tool| {
        b.installArtifact(b.addExecutable(.{
            .name = tool.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(tool.path),
                .target = target,
                .optimize = optimize,
                .imports = imports,
            }),
        }));
    }

    // `zig build examples` builds every example against the zigllm module.
    // Run one with e.g. `./zig-out/bin/examples/simple_demo`.
    const examples_step = b.step("examples", "Build the examples into zig-out/bin/examples");
    for (example_files) |path| {
        const example = b.addExecutable(.{
            .name = std.fs.path.stem(path),
            .root_module = b.createModule(.{
                .root_source_file = b.path(path),
                .target = target,
                .optimize = optimize,
                .imports = imports,
            }),
        });
        const install = b.addInstallArtifact(example, .{
            .dest_dir = .{ .override = .{ .custom = "bin/examples" } },
        });
        examples_step.dependOn(&install.step);
    }

    // `zig build bench` runs the benchmark harness (build with -Doptimize=ReleaseFast).
    const bench = b.addExecutable(.{
        .name = "zigllm-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("benchmarks/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = imports,
        }),
    });
    const bench_step = b.step("bench", "Run the benchmark harness (use -Doptimize=ReleaseFast)");
    bench_step.dependOn(&b.addRunArtifact(bench).step);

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
