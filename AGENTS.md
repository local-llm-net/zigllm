# AGENTS.md

Guidance for coding agents and new contributors working on zigllm, an educational project that builds an LLM inference stack in Zig, one layer at a time.

## Build and test

zigllm targets **Zig 0.15.2** (pinned in `build.zig.zon` and in CI, `.github/workflows/ci.yml`). CI runs these on Linux x86_64 and macOS arm64:

```bash
zig build                      # installs zigllm, zigllm-convert, zigllm-server
zig build test                 # inline tests in src/ plus every file in tests/
zig fmt --check .              # formatting
```

Narrower steps:

```bash
zig build test-lib             # inline tests in src/ only
zig build test-files           # the files in tests/ only
zig build test-foundation      # src/foundation/tensor.zig
zig build test-linear-algebra  # src/linear_algebra/matrix_ops.zig
zig build examples             # builds examples/ into zig-out/bin/examples/
zig build bench -Doptimize=ReleaseFast
```

The course in `course/` has its own steps, outside `zig build test`:

```bash
zig build course-solutions     # every lesson's tests against course/solutions/ (run in CI)
zig build course-lesson-1      # lesson 1 tests against course/exercises/ (fail until solved)
```

Keep the stubs in `course/exercises/lessonNN.zig` unsolved. If you change a library API the course uses, update the lessons' source references and `course/solutions/` too.

Tests and examples import the library as `@import("zigllm")`; new test files go in the `test_files` list in `build.zig`, new examples in `example_files`.

Known gaps:

- `src/models/{bert,gemma,mamba,starcoder}.zig` are not part of the build. They were written against modules that don't exist (`foundation/model_config.zig`, `foundation/attention.zig`, ...) and have never compiled.

## Layout

The source follows the learning path, one directory per layer:

- `src/foundation/`: tensors, memory mapping, GGUF format, BLAS integration, threading.
- `src/linear_algebra/`: matrix operations and quantization (including K- and IQ-quantization).
- `src/neural_primitives/`: activations, normalization, embeddings.
- `src/transformers/`: attention, feed-forward, transformer block.
- `src/models/`: model architectures plus config, GGUF loading, tokenizer and chat templates.
- `src/inference/`: generation, sampling, KV cache, batching, streaming, grammar constraints, profiling.
- `src/evaluation/`, `src/server/`, `src/tools/`: perplexity, CLI/HTTP server, model converter.
- `src/main.zig`: library root, also the root of `zig build test`.
- `tests/`: per-topic test files. `examples/`: runnable demos. `benchmarks/`: benchmark harness (not in the build).
- `docs/`: per-layer write-ups. `documentation/`: MkDocs site sources.

## Conventions

- This is a teaching codebase. Keep code readable, and keep the explanatory doc comments in step with the code you change.
- Add a `test` block next to new functionality, and make sure the file it lives in is reached by a `zig build` step.
- Run `zig fmt` on the files you touch.

## What not to touch

- Don't bump the Zig version in unrelated changes; update `build.zig.zon`, the CI workflow and the README together.
- Don't change the README screenshots. The website and docs links are tracked in #2, which needs a maintainer decision.

## Picking work

Open work is on the [local-llm-net roadmap board](https://github.com/orgs/local-llm-net/projects/1). Issues labelled `agent-ready` name the files involved and list when the work is done; `good first issue` marks small, self-contained items. Comment on an issue before starting and link it from your PR. The contributor guide is in [CONTRIBUTING.md](CONTRIBUTING.md).
