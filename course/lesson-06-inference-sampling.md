# Lesson 6: Inference, from logits to text

[Course home](README.md) · Previous: [Lesson 5](lesson-05-tokens-quantisation-gguf.md)

The model gives you a score for every word in the vocabulary. Turning those
scores into text is a loop: pick a token, append it, run the model again.
How you pick the token changes the text a great deal. By the end of this
lesson your own loop will make a (tiny) LLaMA model write a sentence.

## Concepts

### The generation loop

```
tokens = encode(prompt)
repeat:
    logits = model.forward(tokens)        [len(tokens), vocab]
    next   = choose(logits[last row])     the prediction for what comes next
    if next == </s>: stop
    tokens.append(next)
text = decode(tokens)
```

Only the last row matters for choosing the next token. The other rows are
predictions for positions you already know, which is why real engines keep a
*KV cache*: they store each layer's keys and values for earlier tokens and
only run the new token through the model. zigllm's generation loop runs the
whole sequence again each step, which is simpler but gets slower as the text
grows.

### Choosing a token

```
logits:   the: 3.1   a: 2.9   cat: 1.0   zig: -2.0   ...
```

- **Greedy:** take the highest. Deterministic, but tends to repeat itself.
- **Temperature:** divide the logits by `T` before softmax. `T < 1` sharpens
  the distribution towards the top choice, `T > 1` flattens it.
- **Top-k:** keep only the `k` highest logits, softmax those, and draw at
  random in proportion to their probabilities. Unlikely junk can never be
  picked.
- **Top-p (nucleus):** keep the smallest set of tokens whose probabilities add
  up to `p`. Like top-k, but the number kept adapts to how confident the model
  is.

Drawing from a distribution is a walk along the cumulative sum:

```
probs:     0.5        0.3       0.2
         |----------|------|----|
         0         0.5    0.8  1.0
r = 0.63            ^ falls in the 2nd interval -> pick token 2
```

## Guided tour

**Generation:** [`src/inference/generation.zig`](../src/inference/generation.zig)

- `GenerationConfig` ([line 52](../src/inference/generation.zig#L52)) holds
  the knobs; `deterministic()` ([line 136](../src/inference/generation.zig#L136))
  is plain greedy decoding.
- `TextGenerator.generate` ([line 286](../src/inference/generation.zig#L286))
  is the loop above: encode the prompt, then `while`
  ([line 312](../src/inference/generation.zig#L312)) run `model.forward`
  ([line 315](../src/inference/generation.zig#L315)), slice out the last row
  ([line 320](../src/inference/generation.zig#L320)), apply a repetition
  penalty, sample ([line 330](../src/inference/generation.zig#L330)) and
  check for a stop token ([line 335](../src/inference/generation.zig#L335)).
- The samplers: `sampleGreedy` ([line 388](../src/inference/generation.zig#L388)),
  `sampleTopK` ([line 408](../src/inference/generation.zig#L408)),
  `sampleTopP` ([line 438](../src/inference/generation.zig#L438)),
  `sampleTemperature` ([line 490](../src/inference/generation.zig#L490)), with
  helpers `applySoftmax` ([line 530](../src/inference/generation.zig#L530)) and
  `sampleFromDistribution` ([line 555](../src/inference/generation.zig#L555)),
  the cumulative walk in the diagram.
- `applyRepetitionPenalty` ([line 571](../src/inference/generation.zig#L571))
  makes tokens that already appeared less likely.

`LLaMAModel.generate` in [`src/models/llama.zig`, line 316](../src/models/llama.zig#L316)
is a shorter, greedy-only version of the same loop.

**KV cache:** [`src/inference/kv_cache.zig`](../src/inference/kv_cache.zig)
has the data structure (`KVCacheEntry`, [line 19](../src/inference/kv_cache.zig#L19)),
but the model's forward pass doesn't use it yet.

### The toy model

[`course/toy_model.zig`](toy_model.zig) builds a real `LLaMAModel` (one
transformer layer, `d_model` = 12, a vocabulary of 12) and then sets its
weights by hand:

```
embedding of token t     = one-hot vector e_t
attention W_o, FFN W2    = 0             (the layer adds nothing)
output projection        = word i  ->  word i+1, last word -> </s>
```

With attention and the feed-forward network switched off, the hidden state
for a token is just its one-hot embedding, RMSNorm scales it, and the output
projection maps it to a high score for the next word in "hello world from a
tiny model in zig". It's a bigram lookup table running through LLaMA's real
code path, so greedy decoding from "hello" has one right answer on every
machine. (Curious? Comment out the line that zeroes `w_o` and see what
happens to the output.)

## Exercises

Your code goes in [`course/exercises/lesson06.zig`](exercises/lesson06.zig).
Check it with:

```bash
zig build course-lesson-6
```

**6.1 `argmax(logits)`.** Greedy choice.

**6.2 `sampleTopK(allocator, logits, k, temperature, random)`.** Keep the
top `k`, apply temperature, softmax, draw. Testing randomness needs care, so
the tests use a fixed seed and check properties rather than exact values:
`k = 1` is always greedy; only the top `k` tokens ever appear; with logits
whose softmax is `0.5, 0.3, 0.2`, 20,000 draws land within 2% of those
shares; and a low temperature picks the top token more often than a high one.

**6.3 `generateGreedy(allocator, model, prompt, max_new_tokens)`.** The loop.
Remember to `deinit` the logits each step; the test allocator reports leaks.
The test runs your loop on the toy model and expects
`world from a tiny model in zig`.

Then run:

```bash
zig build course-generate
```

```
prompt:    hello
generated: hello world from a tiny model in zig
```

That's your code (sampling and the generation loop) driving the library's
LLaMA forward pass, which runs the RMSNorm, attention, SwiGLU and output
projection from lessons 3 and 4.

## Trying a real model

You'll want to point this at a real model next. Here's where zigllm stands,
so you know what to expect.

**What works:** reading a real model file's structure. The course includes a
small inspector built on `GGUFReader`:

```bash
zig build course-inspect-gguf -- path/to/model.gguf
```

For TinyLlama 1.1B Chat
([`tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF),
about 670 MB) it prints:

```
GGUF Model Information:
  Version: 3
  Tensors: 201
  Metadata entries: 23
  Data alignment: 32 bytes
  Model name: tinyllama_tinyllama-1.1b-chat-v1.0
  Context length: 2048

Tensors:
    output.weight: { 2048, 32000 } (Q6_K)
    token_embd.weight: { 2048, 32000 } (Q4_K)
    blk.0.attn_norm.weight: { 2048 } (F32)
    blk.0.ffn_down.weight: { 5632, 2048 } (Q6_K)
    blk.0.ffn_gate.weight: { 2048, 5632 } (Q4_K)
    ... and 196 more tensors
```

The much smaller [`stories260K.gguf`](https://huggingface.co/ggml-org/models/blob/main/tinyllamas/stories260K.gguf)
(1 MB, all `F32`) is a quicker download to try first.

**What doesn't work yet:** generating text with those weights. zigllm can't
do that today, for these reasons:

1. Nothing copies GGUF tensors into an `LLaMAModel`; it always starts from
   its own initial weights.
2. `GGUFReader.loadTensor` ([`src/models/gguf.zig`, line 474](../src/models/gguf.zig#L474))
   handles `F32`, `F16`, `Q4_0` and `Q8_0`. TinyLlama's Q4_K_M file uses
   `Q4_K` and `Q6_K`, which return `error.QuantizedFormatsNotImplemented`.
   (An `F16` or `Q8_0` conversion of the model avoids this one.)
3. The LLaMA layer applies no causal mask and no RoPE (lesson 4).
4. TinyLlama uses grouped-query attention, with 4 key/value heads shared by
   32 query heads. You can see it above in stories260K's
   `blk.0.attn_k.weight: { 64, 32 }`, half the width of `attn_q`.
   `MultiHeadAttention` assumes every head has its own keys and values.
5. GGUF lists dimensions fastest-varying first, so `output.weight: { 2048, 32000 }`
   is 32000 rows of 2048 numbers: the transpose of the `[in, out]` layout
   `Tensor.matmul` expects. A loader has to account for that.

Each of these is a well-defined piece of work, and together they are a
satisfying project: you now know every part they touch. If you take one on,
open an issue first so others can see it's in progress.

## Where you are now

You've written strides and a transpose, a SIMD matmul, softmax, RMSNorm and
RoPE, attention with a causal mask and a SwiGLU network, Q8_0 quantisation,
BPE merging and a GGUF header parser, top-k sampling and a generation loop.
That is the whole path from bytes on disk to text on screen. Thanks for
working through it.
