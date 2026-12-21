# zigllm

**Learn how LLMs work by building one in Zig -- from tensors to text generation.**

**New here? [Take the course](course/README.md): build an LLM in Zig in 6 lessons, with exercises your build checks.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/local-llm-net/zigllm/actions/workflows/ci.yml/badge.svg)](https://github.com/local-llm-net/zigllm/actions/workflows/ci.yml)
[![Zig](https://img.shields.io/badge/Zig-0.15.2-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/download/#release-0.15.2)
[![Tests](https://img.shields.io/badge/tests-368-blue)](#testing)
[![Models](https://img.shields.io/badge/architectures-15%20(11%20build)-blueviolet)](#model-architectures)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/local-llm-net/zigllm/pulls)

**[Docs](https://github.com/local-llm-net/zigllm/tree/main/documentation/docs)** · **[GitHub](https://github.com/local-llm-net/zigllm)** · [local-llm.net](https://www.local-llm.net) (project site and hosted docs coming soon)

[![The zigllm website homepage: "Learn how LLMs work by building one in Zig", with a numerically-stable softmax code listing](docs/images/website-homepage.png)](https://github.com/local-llm-net/zigllm/tree/main/documentation/docs)

zigllm is an educational implementation of transformer architectures in Zig. It implements 15 model architectures (LLaMA, Mistral, GPT-2, Falcon, Mamba, BERT, Mixture of Experts, and more) across 6 progressive layers, each building on the last. Every component is documented to teach *why* it works, not just *how*.

It is also a demonstration that Zig is a viable language for ML/AI workloads -- offering manual memory control, comptime generics, and first-class SIMD without a runtime or garbage collector.

## Why zigllm?

- **Learn transformers by building one.** Progressive architecture takes you from raw tensor ops to full text generation. No magic -- every layer is explicit.
- **Zig for ML/AI.** Comptime, SIMD intrinsics, and deterministic memory management make Zig uniquely suited for high-performance inference. This project proves it.
- **Read real code, not slides.** 368 tests serve as executable documentation. Each test demonstrates a concept and validates the math.

## Quick Start

```bash
git clone https://github.com/local-llm-net/zigllm.git
cd zigllm
zig build test-foundation                         # Layer 1 tests
zig run -O ReleaseFast examples/benchmark_demo.zig  # Naive vs SIMD matmul benchmark
```

![Real terminal output with Zig 0.14.1: zig build test-foundation passes 6/6 tests, then benchmark_demo reports 4.1x to 4.2x SIMD speedups over naive matrix multiplication for 64x64, 128x128 and 256x256](docs/images/zig-build-test-and-benchmark.png)

<sub>Real output from Zig 0.14.1 on x86_64; the benchmark output is trimmed after the matmul section (the analytical quantization table follows). Timings vary by machine and load.</sub>

### Prerequisites

- [Zig 0.15.2](https://ziglang.org/download/#release-0.15.2). This exact version is pinned in `build.zig.zon` and CI. Zig 0.16 and later changed the standard library (`std.Io`), so they won't build this code yet.
- A modern CPU (AVX/AVX2 recommended but not required)

> **Build status:** `zig build`, `zig build test` and `zig build examples` pass on Zig 0.15.2. [CI](https://github.com/local-llm-net/zigllm/actions/workflows/ci.yml) checks them on Linux x86_64 and macOS arm64. `src/models/{bert,gemma,mamba,starcoder}.zig` were written against modules that don't exist yet. They are not part of the build, so 11 of the 15 architectures below compile.

## Architecture

zigllm builds understanding through 6 progressive layers:

```
 6. Inference         Text generation, sampling, KV caching, streaming
 5. Models            LLaMA, GPT-2, Mistral, Falcon, GGUF loading, tokenization
 4. Transformers      Multi-head attention, feed-forward networks, full blocks
 3. Neural Primitives Activations (SwiGLU, GELU), normalization (RMSNorm), RoPE
 2. Linear Algebra    SIMD matrix ops, K-quantization, IQ-quantization (20 formats)
 1. Foundation        Tensors, memory management, memory mapping
```

Each layer only depends on the layers below it. Start at the bottom and work up.

## Model Architectures

15 model architectures are implemented under [`src/models/`](src/models/):

| Category | Architectures |
|---|---|
| **Core LLMs** | LLaMA/LLaMA2, Mistral, GPT-2, Falcon, Qwen, Phi, GPT-J, GPT-NeoX, BLOOM |
| **Specialized** | Mamba (state-space), BERT (bidirectional), Gemma, StarCoder (code) |
| **Advanced** | Mixture of Experts (MoE), Multi-modal (vision-language) |

Supporting infrastructure (GGUF format, BLAS integration, CPU threading/NUMA) is covered alongside them in [docs/MODEL_ARCHITECTURES.md](docs/MODEL_ARCHITECTURES.md).

## Features

**Optimizations** -- KV caching, SIMD-vectorized matrix multiplication (3-5x over naive in `benchmark_demo`), 20 quantization formats (F32/F16, Q4_0/Q4_1/Q8_0, Q4_K/Q5_K/Q6_K, 12 IQ variants), memory mapping, batch processing.

**Sampling** -- Greedy, top-k, top-p, temperature, Mirostat, typical, tail-free, and contrastive decoding. Grammar-constrained generation (JSON, regex, CFG).

**Format support** -- GGUF reader (header, metadata, tensor info, tensor loading with dequantization) following the llama.cpp file format. End-to-end inference from a loaded GGUF model is not implemented yet.

## Documentation

| Path | What you'll learn |
|---|---|
| [Quick tour](docs/README.md) | The big picture |
| [Layer 1: Foundations](docs/01-foundations/) | Tensors and memory |
| [Layer 2: Linear Algebra](docs/02-linear-algebra/PERFORMANCE_ANALYSIS.md) | SIMD and quantization |
| [Layer 3: Neural Primitives](docs/03-neural-primitives/) | Activations and normalization |
| [Layer 4: Transformers](docs/04-transformers/) | Attention and FFN |
| [Layer 5: Models](docs/05-models/) | LLaMA architecture and GGUF |
| [Layer 6: Inference](docs/06-inference/) | Generation and optimization |
| [Model architectures](docs/MODEL_ARCHITECTURES.md) | Every implemented architecture in detail |

## Testing

`zig build test` runs 368 tests: 117 inline in `src/` and 251 in [`tests/`](tests/). It also type-checks every non-generic declaration in the library.

```bash
zig build test                    # Everything: src/ and tests/
zig build test-lib                # Inline tests in src/ only
zig build test-files              # Files in tests/ only
zig build test-foundation         # One layer at a time: test-foundation, test-linear-algebra,
                                  # test-neural-primitives, test-transformers, test-models, test-inference
```

## Examples

`zig build examples` builds every example into `zig-out/bin/examples/`. These standalone ones also run directly with `zig run`:

| Example | Description |
|---|---|
| [`examples/simple_demo.zig`](examples/simple_demo.zig) | Narrated tour of the six layers |
| [`examples/benchmark_demo.zig`](examples/benchmark_demo.zig) | Timed naive vs SIMD matmul, quantization memory math |
| [`examples/parity_demo.zig`](examples/parity_demo.zig) | Quantization formats and architectures vs llama.cpp |
| [`examples/multi_modal_concepts_demo.zig`](examples/multi_modal_concepts_demo.zig) | Vision-language concepts |

```bash
zig run examples/simple_demo.zig
```

These examples import the library as `@import("zigllm")`. Build them with `zig build examples`, then run them from `zig-out/bin/examples/`:

| Example | Description |
|---|---|
| [`examples/educational_demo.zig`](examples/educational_demo.zig) | Layer-by-layer walkthrough |
| [`examples/gguf_demo.zig`](examples/gguf_demo.zig) | GGUF format structure and tensor loading |
| [`examples/model_architectures_demo.zig`](examples/model_architectures_demo.zig) | Comparing the implemented architectures |

## Contributing

Contributions that improve educational value are especially welcome:

- Clearer explanations and documentation
- Additional tests and edge cases
- New model architecture implementations
- Visualization tools for attention patterns and tensor operations

Please keep code readable -- educational clarity takes priority over micro-optimizations. See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## License

[MIT](LICENSE)

## Acknowledgments

- [Meta AI](https://ai.meta.com/) -- LLaMA architecture
- [Georgi Gerganov / llama.cpp](https://github.com/ggml-org/llama.cpp) -- production reference
- [Zig](https://ziglang.org/) -- the language

## Which local-llm.net project should I use?

| If you want to... | Use |
|---|---|
| Run local models today: a production server and in-process bindings, backed by llama.cpp | [mullama](https://github.com/local-llm-net/mullama) |
| Run many model architectures in pure Rust | [unillm](https://github.com/local-llm-net/unillm) |
| Understand GPU serving, with every inference step an inspectable micro-op | [rullur](https://github.com/local-llm-net/rullur) |
| Measure honestly: evaluation methodology and AOT-compiled deployment bundles | [smid](https://github.com/local-llm-net/smid) |
| Run GGUF models from .NET | [llmdot](https://github.com/local-llm-net/llmdot) |
| Run models on-device in a Flutter / mobile app | [llamafu](https://github.com/local-llm-net/llamafu) |
| Use a desktop app to chat with local models and your documents | [clowd](https://github.com/local-llm-net/clowd) |
| Explore an experiment: LLM inference in a bare-metal unikernel | [cllm](https://github.com/local-llm-net/cllm) |
| Learn how LLMs work by building one | [zigllm](https://github.com/local-llm-net/zigllm) |

---

## Part of the local-llm.net stack

**[local-llm.net](https://www.local-llm.net)** builds open-source LLM inference for every language and every device — *LLM inference, everywhere.* This project is one of nine:

| Project | Language | What it does |
|---|---|---|
| [mullama](https://github.com/local-llm-net/mullama) | Python · Node · Go · PHP · Rust · C | Local LLM runtime & server, drop-in Ollama alternative |
| [unillm](https://github.com/local-llm-net/unillm) | Rust | Modular pure-Rust inference runtime, 47 architectures implemented (LLaMA validated with real weights) |
| [llamafu](https://github.com/local-llm-net/llamafu) | Dart / Flutter | On-device inference for mobile apps |
| [llmdot](https://github.com/local-llm-net/llmdot) | C# / .NET | Local GGUF inference for the .NET ecosystem |
| [cllm](https://github.com/local-llm-net/cllm) | C | Bare-metal unikernel — boots and serves HTTP; linking inference in is in progress |
| zigllm **(this project)** | Zig | Learn LLMs by building one, from tensors to text |
| [clowd](https://github.com/local-llm-net/clowd) | Rust / Tauri | CPU-first desktop AI assistant with document RAG and MCP tools |
| [rullur](https://github.com/local-llm-net/rullur) | Rust | Transparent inference engine, every step an inspectable micro-op |
| [smid](https://github.com/local-llm-net/smid) | Rust | Compile a known LLM deployment into an immutable .smid bundle |

🌐 [www.local-llm.net](https://www.local-llm.net) · 📚 docs.local-llm.net (coming soon) · 🐙 [github.com/local-llm-net](https://github.com/local-llm-net)

---
