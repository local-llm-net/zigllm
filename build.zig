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
    "examples/multi_modal_demo.zig",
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
    // Each step runs the inline tests of one layer directory in src/, using a
    // test-name filter on the library tests (names are prefixed with the
    // file's path in the module, e.g. "linear_algebra.matrix_ops.test...").
    const layers = [_]struct { step: []const u8, prefix: []const u8, desc: []const u8 }{
        .{ .step = "test-foundation", .prefix = "foundation.", .desc = "Test layer 1: foundation (src/foundation/)" },
        .{ .step = "test-linear-algebra", .prefix = "linear_algebra.", .desc = "Test layer 2: linear algebra (src/linear_algebra/)" },
        .{ .step = "test-neural-primitives", .prefix = "neural_primitives.", .desc = "Test layer 3: neural primitives (src/neural_primitives/)" },
        .{ .step = "test-transformers", .prefix = "transformers.", .desc = "Test layer 4: transformers (src/transformers/)" },
        .{ .step = "test-models", .prefix = "models.", .desc = "Test layer 5: models (src/models/)" },
        .{ .step = "test-inference", .prefix = "inference.", .desc = "Test layer 6: inference (src/inference/)" },
    };
    for (layers) |layer| {
        const t = b.addTest(.{ .name = layer.step, .root_module = zigllm, .filters = &.{layer.prefix} });
        b.step(layer.step, layer.desc).dependOn(&b.addRunArtifact(t).step);
    }

    addCourse(b, target, optimize, zigllm);
}

/// The "Build an LLM in Zig" course in course/ (see course/README.md).
///
/// - `zig build course-lesson-N` runs lesson N's tests against your code in
///   course/exercises/lessonNN.zig. They fail until you fill in the stubs.
/// - `zig build course-generate` runs the lesson 6 program: your greedy
///   decoding loop driving a tiny LLaMAModel to generate text.
/// - `zig build course-solutions` runs the same tests and program against the
///   reference answers in course/solutions/. CI runs it so the course stays
///   in step with the library.
///
/// None of this is part of `zig build test`, so the stubs never turn it red.
fn addCourse(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, zigllm: *std.Build.Module) void {
    const toy_model = b.createModule(.{
        .root_source_file = b.path("course/toy_model.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zigllm", .module = zigllm }},
    });
    const solutions_step = b.step("course-solutions", "Run every course test against the reference solutions");

    // `zig build course-inspect-gguf -- model.gguf` (lesson 5 and 6). CI only
    // compiles it, as part of course-solutions: it needs a model file to run.
    const inspect = b.addExecutable(.{
        .name = "course-inspect-gguf",
        .root_module = b.createModule(.{
            .root_source_file = b.path("course/inspect_gguf.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zigllm", .module = zigllm }},
        }),
    });
    const run_inspect = b.addRunArtifact(inspect);
    if (b.args) |args| run_inspect.addArgs(args);
    b.step("course-inspect-gguf", "Course: print a summary of a GGUF file (pass its path after --)").dependOn(&run_inspect.step);
    solutions_step.dependOn(&inspect.step);

    const lessons = [_][]const u8{ "lesson01", "lesson02", "lesson03", "lesson04", "lesson05", "lesson06" };
    for (lessons, 1..) |lesson, n| {
        for ([_][]const u8{ "exercises", "solutions" }) |dir| {
            const answers = b.createModule(.{
                .root_source_file = b.path(b.fmt("course/{s}/{s}.zig", .{ dir, lesson })),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "zigllm", .module = zigllm }},
            });
            const t = b.addTest(.{
                .name = b.fmt("course-{s}-{s}", .{ lesson, dir }),
                .root_module = b.createModule(.{
                    .root_source_file = b.path(b.fmt("course/exercises/{s}_test.zig", .{lesson})),
                    .target = target,
                    .optimize = optimize,
                    .imports = &.{
                        .{ .name = "zigllm", .module = zigllm },
                        .{ .name = "lesson", .module = answers },
                        .{ .name = "toy_model", .module = toy_model },
                    },
                }),
            });
            const run = b.addRunArtifact(t);
            if (std.mem.eql(u8, dir, "exercises")) {
                b.step(b.fmt("course-lesson-{d}", .{n}), b.fmt("Course: check your lesson {d} exercises", .{n})).dependOn(&run.step);
            } else {
                solutions_step.dependOn(&run.step);
            }

            if (n == lessons.len) {
                // Lesson 6 ends by generating text with your decoding loop.
                const generate = b.addExecutable(.{
                    .name = b.fmt("course-generate-{s}", .{dir}),
                    .root_module = b.createModule(.{
                        .root_source_file = b.path("course/generate.zig"),
                        .target = target,
                        .optimize = optimize,
                        .imports = &.{
                            .{ .name = "zigllm", .module = zigllm },
                            .{ .name = "lesson", .module = answers },
                            .{ .name = "toy_model", .module = toy_model },
                        },
                    }),
                });
                const run_generate = b.addRunArtifact(generate);
                if (std.mem.eql(u8, dir, "exercises")) {
                    b.step("course-generate", "Course: generate text with your lesson 6 code").dependOn(&run_generate.step);
                } else {
                    solutions_step.dependOn(&run_generate.step);
                }
            }
        }
    }
}
