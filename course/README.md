# Build an LLM in Zig, in 6 lessons

This course walks you through zigllm from the bottom up: from a plain array of
numbers to a model that generates text. Each lesson explains one layer of the
library, takes you through the real source files, and ends with small
exercises that your build checks for you.

You won't train a model or download gigabytes of weights. You will write the
pieces every LLM is made of (strides, dot products, softmax, RMSNorm, RoPE,
attention, quantisation, BPE, sampling, the generation loop) and test each one
against the library's own implementation.

## Before you start

- **Zig 0.15.2.** Other versions will probably not build. Get it from
  [ziglang.org/download](https://ziglang.org/download/#release-0.15.2).
- **Some programming experience.** You should be comfortable with loops,
  arrays and functions. Knowing Zig helps, but you can pick up what you need
  as you go; [Zig's language reference](https://ziglang.org/documentation/0.15.2/)
  is the place to look things up.
- **No machine-learning background needed.** High-school maths is enough: sums,
  powers, `exp`, `sin` and `cos`. Each lesson explains the ideas it uses.

Check your setup:

```bash
git clone https://github.com/local-llm-net/zigllm.git
cd zigllm
zig version          # 0.15.2
zig build test       # the library's own tests: all should pass
```

## The lessons

| # | Lesson | You implement | Library layer | Time |
|---|--------|---------------|---------------|------|
| 1 | [Tensors](lesson-01-tensors.md) | strides, flat indexing, transpose | `src/foundation/` | ~1 h |
| 2 | [Linear algebra and SIMD](lesson-02-linear-algebra-simd.md) | dot product, SIMD dot product, SIMD matmul | `src/linear_algebra/` | ~1.5 h |
| 3 | [Neural primitives](lesson-03-neural-primitives.md) | softmax, RMSNorm, RoPE | `src/neural_primitives/` | ~1.5 h |
| 4 | [Attention and the transformer block](lesson-04-attention-transformer.md) | causal mask, attention, SwiGLU feed-forward | `src/transformers/`, `src/models/llama.zig` | ~2 h |
| 5 | [Tokens, quantisation and GGUF](lesson-05-tokens-quantisation-gguf.md) | Q8_0 quantisation, BPE merging, GGUF header | `src/models/`, `src/linear_algebra/` | ~2 h |
| 6 | [Inference: from logits to text](lesson-06-inference-sampling.md) | argmax, top-k sampling, the generation loop | `src/inference/` | ~1.5 h |

The times are rough: reading the lesson, the source tour and doing the
exercises. Take longer if you like; nothing here is timed.

```mermaid
flowchart LR
    T["text"] -->|"lesson 5: tokenizer"| I["token ids"]
    I -->|"lesson 3: embeddings"| H["vectors<br/>(lesson 1 tensors)"]
    H -->|"lesson 4: transformer blocks<br/>(lessons 2-3 inside)"| H2["vectors"]
    H2 -->|"lesson 4: output projection"| L["logits"]
    L -->|"lesson 6: sampling"| N["next token id"]
    N -->|"append, repeat"| I
```

## How the exercises work

Each lesson has three files:

```
course/exercises/lessonNN.zig        <- your code goes here (stubs to fill in)
course/exercises/lessonNN_test.zig   <- the tests (no need to edit)
course/solutions/lessonNN.zig        <- reference answers, if you get stuck
```

Every stub returns `error.NotImplemented`, so the tests fail until you write
the function. Check a lesson with:

```bash
zig build course-lesson-1      # ... up to course-lesson-6
```

A test fails with the name of the exercise and the reason, for example:

```
error: 'lesson03_test.test.3.1 softmax is stable for large inputs' failed: ...
```

When everything passes, the step prints nothing and exits with status 0.
Add `--summary all` to see the count of passing tests.

When you finish lesson 6, run

```bash
zig build course-generate
```

and your own generation loop will drive a (tiny) LLaMA model to write a
sentence.

Some practical notes:

- Each stub starts with `_ = name;` lines that tell Zig the parameters are
  unused. Delete a line once you use that parameter, or Zig will complain
  about a "pointless discard".
- The tests compare your code with the library's, usually to within `1e-5`,
  so small floating-point differences are fine.
- Stuck? The reference answers are in `course/solutions/`. Reading one after a
  real attempt is a fine way to learn.
- Want to check the course itself? `zig build course-solutions` runs every
  test against the reference answers, plus the lesson 6 program. CI runs this
  on every change, so the lessons stay in step with the library.
- The course steps are separate from `zig build test`, so the unsolved stubs
  never make the library's own tests fail.

## A note on honesty

zigllm is a teaching codebase. Its LLaMA model has the right shape (embeddings,
RMSNorm, attention, SwiGLU, output projection), but it can't load trained
weights yet and it leaves out a few things a real model needs: its attention
uses no causal mask and no RoPE, and there is no KV cache in the generation
loop. The lessons point these out where they come up, and lesson 6 ends with a
list of what it would take to run a real model such as TinyLlama. Those gaps
make good projects once you finish.

## Going further

- The longer per-layer write-ups in [`docs/`](../docs/README.md) cover more
  of each layer (K-quants, other model architectures, batching, streaming).
- `zig build test-foundation`, `test-linear-algebra`, ... `test-inference` run
  the library's own tests one layer at a time.
- [CONTRIBUTING.md](../CONTRIBUTING.md) explains how to send a change. A fix to
  one of the gaps above would be very welcome.
