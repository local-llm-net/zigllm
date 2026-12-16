# Lesson 3: Neural primitives

[Course home](README.md) · Previous: [Lesson 2](lesson-02-linear-algebra-simd.md) · Next: [Lesson 4](lesson-04-attention-transformer.md)

Matrix multiplication only ever mixes numbers linearly. A transformer needs a
few other small operations between the matmuls: something to turn scores into
probabilities (softmax), something to keep values at a sensible scale
(normalisation), something non-linear (activations), and a way to tell the
model where each token sits in the sentence (position embeddings). Each is a
handful of lines.

## Concepts

### Softmax

Softmax turns any list of numbers ("logits") into probabilities: all
positive, summing to 1, with bigger inputs getting bigger shares.

```
softmax(x)[i] = exp(x[i]) / sum_j exp(x[j])

x        = [1.0,  2.0,  3.0]
softmax  = [0.09, 0.24, 0.67]
```

`exp(1000)` is far beyond what an `f32` can hold, so you never compute it.
Subtract the maximum first: `exp(x[i] - max) / sum_j exp(x[j] - max)` gives
exactly the same answer (the `exp(-max)` factor cancels top and bottom), and
now the largest term is `exp(0) = 1`. A `-inf` input becomes `exp(-inf) = 0`,
which is how masking works in lesson 4.

### RMSNorm

As values flow through dozens of layers they can drift very large or very
small. Normalisation rescales each token's vector to a standard size. LLaMA
uses RMSNorm, the simplest kind:

```
rms    = sqrt( mean(x^2) + eps )       eps is tiny, e.g. 1e-6, to avoid dividing by 0
out[i] = x[i] / rms * weight[i]        weight is learned, one number per dimension
```

LayerNorm, used by GPT-2, also subtracts the mean first. RMSNorm skips that
step and works just as well in practice.

### Activations: SiLU

The non-linearity in LLaMA's feed-forward network is SiLU (also called swish):

```
silu(z) = z * sigmoid(z) = z / (1 + exp(-z))

  z:     -4     -1      0      1      4
silu: -0.07  -0.27   0.00   0.73   3.93
```

Close to `z` for large positive inputs, close to 0 for large negative ones,
smooth in between. You'll use it in lesson 4.

### Position: RoPE

Attention (lesson 4) compares tokens with each other, but on its own it has no
idea of order: "dog bites man" and "man bites dog" look the same. Rotary
position embedding (RoPE) fixes this by *rotating* each query and key vector
by an angle that depends on the token's position.

Split a vector of length `d` into pairs and rotate pair `i` by
`theta_i = pos / 10000^(2i/d)`:

```
  (x[2i], x[2i+1])                 rotated by theta
        ^                               ^
        |   /                           |  \
        |  /  (x, y)          -->       |   \ (x cos - y sin,
        | /                             |    \  x sin + y cos)
        +-------->                      +-------->
```

Early pairs spin quickly as `pos` grows, later pairs slowly, like the hands of
a clock. A rotation never changes a vector's length, only its direction. And
when you take the dot product of a query rotated by position `m` with a key
rotated by position `n`, the result depends only on `m - n`: attention sees
*relative* position, which is what you want.

## Guided tour

**Normalisation:** [`src/neural_primitives/normalization.zig`](../src/neural_primitives/normalization.zig)

- `NORM_EPSILON` is `1e-6` ([line 35](../src/neural_primitives/normalization.zig#L35)).
- `rmsNorm` ([line 147](../src/neural_primitives/normalization.zig#L147)) treats
  the last dimension as the vector to normalise and loops over all the others,
  so it works on `[d]`, `[seq, d]` and `[batch, seq, d]` alike. The RMS itself
  is [line 168](../src/neural_primitives/normalization.zig#L168).
- `layerNorm` ([line 65](../src/neural_primitives/normalization.zig#L65)) is
  worth a read for comparison.

**Activations:** [`src/neural_primitives/activations.zig`](../src/neural_primitives/activations.zig)

- `silu` ([line 140](../src/neural_primitives/activations.zig#L140)) and
  `gelu` ([line 99](../src/neural_primitives/activations.zig#L99)), each a
  single loop.
- `swiglu` ([line 271](../src/neural_primitives/activations.zig#L271)) splits
  one input in half and gates one half with the other. LLaMA's feed-forward
  layer does the same gating with two separate weight matrices; you'll build
  that in lesson 4.

**Embeddings:** [`src/neural_primitives/embeddings.zig`](../src/neural_primitives/embeddings.zig)

- `TokenEmbedding` ([line 68](../src/neural_primitives/embeddings.zig#L68)) is
  a `[vocab_size, d_model]` table; `forward`
  ([line 132](../src/neural_primitives/embeddings.zig#L132)) copies one row per
  token id. That's all an embedding is: a lookup.
- `rotaryPositionalEmbedding` ([line 221](../src/neural_primitives/embeddings.zig#L221))
  applies RoPE to a `[seq_len, d_model]` tensor. The angle is computed at
  [line 235](../src/neural_primitives/embeddings.zig#L235). There's a second,
  per-head copy of the same idea in `applyRoPE` in
  [`src/transformers/attention.zig`, line 305](../src/transformers/attention.zig#L305).

**Softmax** has no file of its own here; it lives where it's used. Look at
`softmaxLastDim` in
[`src/transformers/attention.zig`, line 467](../src/transformers/attention.zig#L467):
find the max ([line 479](../src/transformers/attention.zig#L479)),
exponentiate and sum, divide.

```bash
zig build test-neural-primitives
```

## Exercises

Your code goes in [`course/exercises/lesson03.zig`](exercises/lesson03.zig).
Check it with:

```bash
zig build course-lesson-3
```

**3.1 `softmax(input, output)`.** Stable softmax on a slice. The tests use
inputs around 1000 (where a naive version produces `NaN`) and a `-inf` entry.

**3.2 `rmsNorm(input, weight, eps, output)`.** One vector at a time. The test
compares each row with the library's `rmsNorm` on a `[3, 8]` tensor.

**3.3 `rope(x, pos)`.** Rotate one vector in place. Be careful to use the
*old* `x[2i]` when computing the new `x[2i+1]`. The tests check that position
0 changes nothing, that every pair keeps its length, and that you match
`rotaryPositionalEmbedding` at positions 0 to 5.
