# AGENTS.md

Guidance for coding agents and new contributors working on zigllm, an educational project that builds an LLM inference stack in Zig, one layer at a time.

## Build and test

There is no CI yet (see #3). These commands work today with **Zig 0.14.1**:

```bash
zig build test-foundation                          # tests in src/foundation/tensor.zig
zig run examples/simple_demo.zig
zig run -O ReleaseFast examples/benchmark_demo.zig
zig run examples/parity_demo.zig
zig run examples/multi_modal_concepts_demo.zig
zig fmt --check src tests examples                 # formatting
```

Known gaps, each tracked on the board:

- `zig build test` and `zig build test-linear-algebra` do not compile on any Zig release yet: part of `src/` uses the Zig 0.15 standard library while `build.zig` uses the 0.14 build API (#1).
- The files in `tests/` and the examples that import `../src/...` are not built by `build.zig` (#4).
- `zig build bench` is an empty step.

`build.zig` uses the Zig 0.14 build API (`root_source_file` in `addTest`). Keep new build code consistent with it unless your change is the version migration.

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

- Don't mix the Zig 0.14 to 0.15 migration into unrelated changes; it is tracked in #1.
- Don't change the README screenshots. The website and docs links are tracked in #2, which needs a maintainer decision.

## Picking work

Open work is on the [local-llm-net roadmap board](https://github.com/orgs/local-llm-net/projects/1). Issues labelled `agent-ready` name the files involved and list when the work is done; `good first issue` marks small, self-contained items. Comment on an issue before starting and link it from your PR. The contributor guide is in [CONTRIBUTING.md](CONTRIBUTING.md).
