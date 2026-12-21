# Lesson 5: Tokens, quantisation and GGUF

[Course home](README.md) · Previous: [Lesson 4](lesson-04-attention-transformer.md) · Next: [Lesson 6](lesson-06-inference-sampling.md)

Lesson 4 gave you the model. This lesson is about what goes in and what it's
stored as: text has to become token ids (tokenisation), weights have to fit
in memory (quantisation), and both have to be shipped in a file (GGUF, the
format llama.cpp and most local-LLM tools use).

## Concepts

### Tokenisation with BPE

A model works on integer token ids, not characters. Whole words would make
the vocabulary enormous and fail on new words; single characters would make
sequences very long. Byte-pair encoding (BPE) sits in between.

A BPE tokenizer comes with an ordered list of *merges*. To encode a word,
start from its characters and repeatedly join the adjacent pair whose merge
comes earliest in the list, until no pair can be joined:

```
merges (rank order):  1. l+o   2. lo+w   3. e+r

l  o  w  e  r        candidates: l+o (rank 1), e+r (rank 3)  -> join l+o
lo w  e  r           candidates: lo+w (2), e+r (3)           -> join lo+w
low   e  r           candidates: e+r (3)                     -> join e+r
low   er             no merges left. Tokens: "low", "er"
```

Each final piece is then looked up in the vocabulary to get its id.
SentencePiece-style tokenizers (LLaMA's) first replace spaces with `▁`, so
" world" becomes the piece `▁world`.

### Quantisation

A 7B model in `f32` is 28 GB. Quantisation stores each weight in fewer bits.
The simplest useful scheme, Q8_0, works on blocks of 32 weights:

```
32 floats:  [0.12, -1.27, 0.40, ...]
scale = max(|w|) / 127 = 1.27 / 127 = 0.01
q[i]  = round(w[i] / scale)           -> [12, -127, 40, ...]   (int8)
stored:  scale + 32 x int8             (vs 32 x f32)
read back:  w[i] ≈ q[i] * scale        error at most scale/2 per weight
```

That is nearly a 4x size cut with very little loss. Q4_0 does the same with 4-bit
values (about 7x), and the K-quant formats use cleverer block layouts to
squeeze further.

### GGUF

A GGUF file is laid out as:

```
+--------------------------------------------------+
| magic "GGUF" | version u32 | n_tensors u64 | n_kv u64 |   24-byte header
+--------------------------------------------------+
| metadata: n_kv x (key string, type u32, value)   |   architecture, sizes,
|                                                  |   tokenizer vocab + merges
+--------------------------------------------------+
| tensor infos: n_tensors x (name, dims, type, offset) |
+--------------------------------------------------+
| padding to alignment (usually 32)                |
+--------------------------------------------------+
| tensor data (possibly quantised)                 |
+--------------------------------------------------+
```

All integers are little-endian; strings are a `u64` length followed by bytes.
Everything a runtime needs, including the tokenizer, travels in one file.

## Guided tour

**Tokenizers:** [`src/models/tokenizer.zig`](../src/models/tokenizer.zig)

- `SpecialTokens` ([line 23](../src/models/tokenizer.zig#L23)): ids 0-3 are
  `<unk>`, `<s>` (begin), `</s>` (end) and `<pad>`.
- `SimpleTokenizer` ([line 220](../src/models/tokenizer.zig#L220)) splits on
  spaces and looks up whole words (`encode`,
  [line 249](../src/models/tokenizer.zig#L249)). Lesson 6's toy model uses it.
- `BPETokenizer` ([line 380](../src/models/tokenizer.zig#L380)) is the real
  algorithm. `addMerge` ([line 438](../src/models/tokenizer.zig#L438)) stores
  each merge under the key `"left right"`; `encode`
  ([line 464](../src/models/tokenizer.zig#L464)) adds `▁`, splits into UTF-8
  characters, and runs the merge loop at
  [line 510](../src/models/tokenizer.zig#L510), the same loop you'll write.
  `loadFromGGUF` ([line 611](../src/models/tokenizer.zig#L611)) fills it from
  the vocabulary and merge arrays a GGUF file carries.

**Quantisation:** [`src/linear_algebra/quantization.zig`](../src/linear_algebra/quantization.zig)

- `QuantType` ([line 36](../src/linear_algebra/quantization.zig#L36)) lists
  the formats; `quantizeTensor` ([line 149](../src/linear_algebra/quantization.zig#L149))
  dispatches on one at compile time.
- `quantizeQ8_0` ([line 253](../src/linear_algebra/quantization.zig#L253)):
  blocks of 32, the scale at [line 282](../src/linear_algebra/quantization.zig#L282),
  each block stored as 4 bytes of `f32` scale then 32 bytes
  ([line 258](../src/linear_algebra/quantization.zig#L258)). Its inverse is
  `dequantizeQ8_0` ([line 413](../src/linear_algebra/quantization.zig#L413)).
- One detail to notice: the GGUF *file* format stores the Q8_0 scale as a
  16-bit float, 34 bytes per block (see `GGMLType` in
  [`src/models/gguf.zig`, line 85](../src/models/gguf.zig#L85)). The
  in-memory format here uses a full `f32` scale. Both are fine; they just
  aren't byte-compatible.

**GGUF:** [`src/models/gguf.zig`](../src/models/gguf.zig)

- `GGUF_MAGIC` ([line 21](../src/models/gguf.zig#L21)) is `0x46554747`: the
  bytes `G G U F` read as a little-endian `u32`.
- `GGUFReader.open` ([line 259](../src/models/gguf.zig#L259)) runs
  `parseHeader` ([line 300](../src/models/gguf.zig#L300)), `parseMetadata`
  ([line 312](../src/models/gguf.zig#L312)) and `parseTensors`
  ([line 341](../src/models/gguf.zig#L341)) in order, following the diagram.
- `loadTensor` ([line 474](../src/models/gguf.zig#L474)) seeks to a tensor's
  data and converts it to `f32`, dequantising if needed. `printInfo`
  ([line 579](../src/models/gguf.zig#L579)) prints a summary.

The reader works on real files. Pointed at the 1 MB
[`stories260K.gguf`](https://huggingface.co/ggml-org/models/blob/main/tinyllamas/stories260K.gguf)
(a tiny LLaMA-architecture model), `printInfo` reports GGUF version 3, 48
tensors, 19 metadata entries, and tensors such as `token_embd.weight` with
dimensions `{ 64, 512 }`. Lesson 6 shows the few lines of code to try it.

```bash
zig build test-models
```

## Exercises

Your code goes in [`course/exercises/lesson05.zig`](exercises/lesson05.zig).
Check it with:

```bash
zig build course-lesson-5
```

**5.1 `quantizeQ8_0` and `dequantizeQ8_0`.** One block of 32. The test
checks your bytes are identical to the library's, and that the round trip
loses at most half a step per weight.

**5.2 `bpeMerge(allocator, symbols, merges)`.** The merge loop on a list of
strings. Besides the `lower` example above and a tie-breaking case, the test
builds a `BPETokenizer`, encodes `"hello world"`, and checks your pieces match
its tokens one for one. This one involves the most memory management in the
course: every string you return must be allocated, and every string you
replace must be freed. The test allocator reports any leak.

**5.3 `parseGgufHeader(bytes)`.** Read the 24-byte header. The test writes a
tiny but valid GGUF file (header plus one `general.name` entry), parses it
with your function, opens it with the library's `GGUFReader`, and checks you
agree.
