# Contributing to zigllm

zigllm teaches how LLMs work by building one in Zig, in six layers that each build on the one below: tensors, linear algebra, neural primitives, transformers, models, and inference. It's a teaching codebase, so a clear explanation counts as much as fast code, and a test that proves a layer computes the right numbers is one of the most useful things you can add.

This file covers what is specific to zigllm. For claiming issues, the Contributors team, mentorship, security reporting and the code of conduct, see the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Dev setup

You need:

- Zig. See the [README's Prerequisites](README.md#prerequisites) for the supported Zig version. `build.zig` follows the build API of that version, and other versions may not configure it.
- Any x86_64 or arm64 machine. AVX/AVX2 makes the SIMD benchmark more interesting but isn't required. No GPU and no model file needed.
- Python 3, only for the golden-value issues below (`pip install gguf numpy`, or `torch numpy`).

```bash
git clone https://github.com/local-llm-net/zigllm.git
cd zigllm
```

These are the commands CI runs (see `.github/workflows/ci.yml`, which is the source of truth for what must pass):

```bash
zig build                  # build the library and demo
zig build test             # all tests: inline tests in src/ plus every file in tests/
zig build examples         # build every example into zig-out/bin/examples/
zig fmt --check .          # formatting
```

While you work, the narrower steps are faster:

```bash
zig build test-lib                 # inline tests in src/ only
zig build test-files               # files in tests/ only
zig build test-foundation          # one layer at a time (also test-linear-algebra, ...)
zig run examples/simple_demo.zig   # narrated tour of the six layers
```

Expect 10 minutes from a clean machine, most of it downloading Zig.

Known gaps, each tracked in an issue. Please don't try to fix them as part of an unrelated change:

- The `bert`, `gemma`, `mamba` and `starcoder` models import modules that don't exist yet, so they are left out of the build (the README lists them).
- The converter's load/save and the server's text generation are placeholders.
- Generic and `anytype` functions are only type-checked where something uses them, so give new generic code a test that instantiates it.

**Running a single file's tests.** `zig test src/linear_algebra/quantization.zig` fails with `import of file outside module path`, because files under `src/` import their siblings with `../`. Run them from a test root at the top of `src/` instead. For example, a file `src/my_test.zig` containing `test { _ = @import("linear_algebra/quantization.zig"); }` runs with `zig test src/my_test.zig`. The same works for `neural_primitives/*.zig`.

## Code map

| Path | What lives there | Start here if you want to... |
|---|---|---|
| `src/foundation/` | Layer 1: `tensor.zig`, memory mapping, the GGUF file format, BLAS hooks, threading | understand the core `Tensor` type, or read a GGUF header |
| `src/linear_algebra/` | Layer 2: `matrix_ops.zig` (naive and SIMD matmul), `quantization.zig` (Q4_0/Q4_1/Q8_0), K- and IQ-quantization | work on quantization (#17) or SIMD |
| `src/neural_primitives/` | Layer 3: activations (GELU, SiLU, SwiGLU), normalization (LayerNorm, RMSNorm), embeddings and RoPE | check the math against a reference (#10) |
| `src/transformers/` | Layer 4: attention, feed-forward, the transformer block | learn or change how a block is assembled |
| `src/models/` | Layer 5: one file per architecture (`llama.zig`, `gpt2.zig`, `mistral.zig`, ...), plus `config.zig`, `gguf.zig`, `tokenizer.zig`, `chat_templates.zig` | add or fix an architecture or the tokenizer |
| `src/inference/` | Layer 6: generation, sampling, KV cache, batching, streaming, grammar constraints, profiling | work on text generation |
| `src/evaluation/`, `src/server/`, `src/tools/` | Perplexity, the CLI and HTTP server, the model converter | work on tooling around the layers |
| `src/main.zig` | Library root, and the root of `zig build test` | see how the layers are exported |
| `build.zig` | Build and test steps | add a build step (#7) |
| `tests/` | Per-topic test files, run by `zig build test-files` | find existing tests for a component |
| `examples/` | Runnable demos (see the README for which ones run today) | try the code, or add a demo |
| `benchmarks/` | Benchmark harness (not in the build yet) | work on performance measurement |
| `docs/01-foundations/` ... `docs/06-inference/` | One write-up per layer, the learning path | learn a layer before you change it, or improve an explanation |
| `documentation/` | MkDocs site sources | fix the docs site |

[AGENTS.md](AGENTS.md) has the same layout plus the coding conventions.

## Your first change

These are open, unclaimed code tasks. Comment on the issue to claim it first.

- **#7 Make `zig build bench` run the matmul benchmark.** Start at the `bench` step in `build.zig`, which runs `benchmarks/main.zig`. `examples/benchmark_demo.zig` only imports `std`, so it needs nothing else from the library.
- **#17 Golden-value tests for Q4_0, Q4_1 and Q8_0.** Start at `quantizeTensor` and `dequantizeTensor` in `src/linear_algebra/quantization.zig`, generate expected bytes with `gguf.quants` in Python, and run the tests from a test root as described under "Running a single file's tests".
- **#10 Golden-value tests for RMSNorm, LayerNorm, SwiGLU, GELU and RoPE.** Start with `rmsNorm` in `src/neural_primitives/normalization.zig` and `rotaryPositionalEmbedding` in `src/neural_primitives/embeddings.zig`, with reference outputs from PyTorch.

The [roadmap board](https://github.com/orgs/local-llm-net/projects/1) has the rest, including the models that don't build yet.

## How to test a change

- Run `zig build test` and `zig build examples`. Both must pass, as they do in CI.
- Add a `test` block next to new code, and make sure a `zig build` step or a test root reaches it. A test that nothing compiles doesn't count. Say in the PR exactly which command runs it.
- Run `zig fmt .` before you commit; CI checks it.
- If you change an explanation in code, update the matching write-up in `docs/0N-.../` so the two agree.

## What a good PR looks like

- One issue per PR, linked with `Fixes #N`.
- A description that says what changed, why, the Zig version you used, and the commands you ran.
- Readable code with comments that explain why, since people will learn from it. Clarity wins over micro-optimisation.
- No Zig version migration mixed into an unrelated change, and no unrelated reformatting.

## Releasing

1. Move the `## [Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under a new `## [X.Y.Z] - YYYY-MM-DD` heading and bump `.version` in `build.zig.zon`.
2. Tag the release commit `vX.Y.Z` and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
3. The Release workflow publishes a GitHub Release with that changelog section as its notes. If the section is missing, the workflow fails and no release is made.

## Everything else

Claiming issues, becoming a member of the Contributors team, mentorship, design discussions and the code of conduct are covered in the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

Please don't report security problems in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability**. [SECURITY.md](SECURITY.md) says what to include.
