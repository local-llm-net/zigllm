# How to help test zigllm

You don't need to write code to help zigllm. Running it on your own machine and telling us what happened is one of the most useful contributions there is: it shows where zigllm works, where it breaks, and how fast it is on hardware we don't have.

## What to run

Install zigllm with [Zig 0.14.1](https://ziglang.org/download/) and a clone of the repository. Then:

1. `zig build test-foundation`
2. `zig run -O ReleaseFast examples/benchmark_demo.zig` (note the SIMD speedups)
3. `zig run examples/simple_demo.zig` and `zig run examples/parity_demo.zig`
4. Optional: repeat with Zig 0.15.x / 0.16.x

Write down the tokens/s, peak memory and load time if they're shown, plus every step that didn't work as documented.

## How to report

- **Open a [Test report](https://github.com/local-llm-net/zigllm/issues/new?template=test-report.yml)** issue. The form asks for OS, CPU, GPU, RAM, version, model, command, tokens/s, result and logs, and labels it `test-report`.
- Or comment on the **[community test matrix](https://github.com/local-llm-net/zigllm/issues/13)** with the same details; it tracks which platforms have been tested.
- If something is clearly a bug (a crash, wrong output, an error message), a bug report with the logs is even better.

Reports that say "it works" are as valuable as failures.

## What we're especially looking for

- Operating systems and CPU architectures that CI doesn't cover (Windows, macOS, ARM64)
- Low-memory machines (8 GB RAM or less)
- Install friction on a clean machine

Issues labelled [`testing`](https://github.com/local-llm-net/zigllm/labels/testing) list specific things to try, and some of them are about writing tests if you'd rather code.
