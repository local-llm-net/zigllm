# Lesson 4: Attention and the transformer block

[Course home](README.md) · Previous: [Lesson 3](lesson-03-neural-primitives.md) · Next: [Lesson 5](lesson-05-tokens-quantisation-gguf.md)

This is the heart of the course. Attention is how a token gathers information
from the tokens before it; the transformer block wraps attention and a
feed-forward network into a layer you can stack. Stack enough of them, add an
embedding table at the bottom and a projection to the vocabulary at the top,
and you have LLaMA.

## Concepts

### Attention in one paragraph

Each token's vector is projected three ways: a *query* ("what am I looking
for?"), a *key* ("what do I contain?") and a *value* ("what do I pass on if
chosen?"). Token `i` scores every token `j` by the dot product of its query
with `j`'s key, turns the scores into weights with softmax, and takes the
weighted average of the values.

```
Attention(Q, K, V) = softmax( Q K^T / sqrt(d) ) V

Q: [n, d]   K: [n, d]   V: [n, d]
Q K^T: [n, n]  -- score of every query against every key
```

Dividing by `sqrt(d)` keeps the scores from growing with the vector length,
which would make the softmax too sharp.

### The causal mask

A language model predicts the next token, so token `i` must not peek at
tokens after it. Before the softmax, add a mask that is `-inf` above the
diagonal; softmax turns `-inf` into a weight of exactly 0.

```
            key j ->   0     1     2     3
query i = 0     [      0  -inf  -inf  -inf ]
          1     [      0     0  -inf  -inf ]
          2     [      0     0     0  -inf ]
          3     [      0     0     0     0 ]
```

### Multi-head attention

Instead of one attention over the full `d_model`, split the vector into
`num_heads` slices of `d_k = d_model / num_heads` and run attention on each
slice separately, then glue the results back together and apply one more
projection `W_o`. Different heads can learn to look for different things.

### The feed-forward network (SwiGLU)

After attention, each token goes through a small two-layer network on its
own. LLaMA's version has a *gate*:

```
gate = silu(x W_gate)          [n, d_ff]
up   = x W_up                  [n, d_ff]
out  = (gate * up) W_down      [n, d_model]     (* is element-wise)
```

`d_ff` is usually about 2.7 times `d_model`. These three matrices hold about
two thirds of a LLaMA model's weights.

### The block, and the model

LLaMA uses *pre-norm* blocks with *residual* connections: each sub-layer reads
a normalised copy of the stream and *adds* its result back.

```
x ──┬──────────────────────────────(+)──┬────────────────────────(+)──> out
    └─> RMSNorm ─> Attention ───────┘   └─> RMSNorm ─> SwiGLU ────┘
```

The whole model:

```mermaid
flowchart TB
    ids["token ids [n]"] --> emb["TokenEmbedding<br/>[n, d_model]"]
    emb --> b1["block 1"] --> b2["block 2"] --> dots["..."] --> bN["block N"]
    bN --> norm["final RMSNorm"]
    norm --> proj["output projection<br/>[d_model, vocab]"]
    proj --> logits["logits [n, vocab]"]
```

Row `i` of the logits scores every vocabulary entry as the token that comes
after token `i`. Lesson 6 turns the last row into a choice.

## Guided tour

**Attention:** [`src/transformers/attention.zig`](../src/transformers/attention.zig)

- `scaledDotProductAttention` ([line 222](../src/transformers/attention.zig#L222))
  is the formula above, on 4-D `[batch, heads, seq, d_k]` tensors: scores
  ([line 229](../src/transformers/attention.zig#L229)), scale
  ([line 233](../src/transformers/attention.zig#L233)), optional mask,
  softmax ([line 244](../src/transformers/attention.zig#L244)), weighted sum
  of values ([line 248](../src/transformers/attention.zig#L248)).
- `createCausalMask` ([line 266](../src/transformers/attention.zig#L266))
  builds the mask. `applyMask` ([line 456](../src/transformers/attention.zig#L456))
  requires the mask and scores to have the same number of elements, so as
  written it only handles one batch and one head at a time.
- `MultiHeadAttention` ([line 69](../src/transformers/attention.zig#L69)) holds
  `w_q`, `w_k`, `w_v`, `w_o`; its `forward`
  ([line 163](../src/transformers/attention.zig#L163)) projects, splits into
  heads, attends, merges heads and projects with `w_o`.

**Feed-forward:** [`src/transformers/feed_forward.zig`](../src/transformers/feed_forward.zig)

- `FeedForward` ([line 66](../src/transformers/feed_forward.zig#L66)) has
  `w1`, `w2` and, for gated variants, `w3`.
- `forwardSwiGLU` ([line 202](../src/transformers/feed_forward.zig#L202)):
  watch the names. It applies SiLU to `x·w3`
  ([line 214](../src/transformers/feed_forward.zig#L214)) and multiplies by
  `x·w1`. So in this file `w3` is the gate and `w1` the up projection, the
  other way round from the usual LLaMA naming. The maths is the same once you
  match them up; the exercise test does exactly that.

**The block and the model:** [`src/models/llama.zig`](../src/models/llama.zig)

- `LLaMAConfig` ([line 45](../src/models/llama.zig#L45)) and
  `getParameterCount` ([line 138](../src/models/llama.zig#L138)): try working
  out the 7B count by hand from the sizes in `init`.
- `LLaMATransformerLayer.forward` ([line 419](../src/models/llama.zig#L419))
  is the pre-norm diagram above, residuals at
  [lines 430](../src/models/llama.zig#L430) and
  [442](../src/models/llama.zig#L442).
- `LLaMAModel.forward` ([line 272](../src/models/llama.zig#L272)): embed, run
  the layers, final RMSNorm ([line 294](../src/models/llama.zig#L294)),
  project to logits.

Two things the library's LLaMA layer leaves out, as the comment at
[line 425](../src/models/llama.zig#L425) admits: it calls attention with
`mask = null` (no causal mask), and it never applies RoPE, although
`LLaMAConfig` has a `use_rope` field. With random weights you can't tell the
difference, but a trained model would produce nonsense without them. You
build both pieces in this course; wiring them into `LLaMATransformerLayer` is
a good project afterwards.

The more general `TransformerBlock` in
[`src/transformers/transformer_block.zig`](../src/transformers/transformer_block.zig)
([line 71](../src/transformers/transformer_block.zig#L71)) supports encoder,
decoder and pre/post-norm variants, if you want to compare.

```bash
zig build test-transformers
zig build test-models
```

## Exercises

Your code goes in [`course/exercises/lesson04.zig`](exercises/lesson04.zig).
Check it with:

```bash
zig build course-lesson-4
```

**4.1 `causalMask(allocator, seq_len)`.** Compared with `createCausalMask`.

**4.2 `attention(allocator, q, k, v, causal)`.** Single-head attention on
`[n, d]` tensors. You can build it from `Tensor.matmul` and your lesson 1
transpose, or write the loops directly (one row of scores at a time keeps
memory small). The test compares you with `scaledDotProductAttention` with
and without the mask, and checks that with the mask the first token's output
is exactly its own value vector.

**4.3 `swigluFfn(allocator, x, w_gate, w_up, w_down)`.** The LLaMA
feed-forward network, compared with the library's `FeedForward` in SwiGLU
mode.

With these three, plus your RMSNorm and RoPE from lesson 3, you have every
piece of a LLaMA block.
