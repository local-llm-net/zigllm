# Lesson 1: Tensors

[Course home](README.md) · Next: [Lesson 2](lesson-02-linear-algebra-simd.md)

Everything a language model does is arithmetic on big grids of numbers.
The grid type is called a *tensor*. In this lesson you'll see how zigllm
stores one, and how a coordinate like `[1, 2, 3]` turns into a position in
memory.

## Concepts

### Shape

A tensor is a block of numbers with a *shape*: a list of sizes, one per
dimension.

| Shape | What it might hold in an LLM |
|-------|------------------------------|
| `[4096]` | one token's hidden state (a vector) |
| `[4096, 4096]` | one weight matrix |
| `[seq_len, 4096]` | the hidden states of a whole prompt |
| `[batch, heads, seq_len, head_dim]` | attention inputs, split into heads |

### Memory is flat

Memory is one long line of numbers, so a 2-D or 4-D tensor has to be laid out
along that line. zigllm uses *row-major* order: the last index changes
fastest.

```
shape [2, 3]                     memory
[[a, b, c],        ------>      [a, b, c, d, e, f]
 [d, e, f]]                       0  1  2  3  4  5
```

### Strides

The *stride* of a dimension is how far you move in memory when that index
goes up by one. For shape `[2, 3, 4]`:

```
dimension:   0      1     2
size:        2      3     4
stride:     12      4     1      (12 = 3*4, 4 = 4, 1)
```

The last stride is always 1, and each earlier stride is the next stride times
the next size. With strides, any coordinate maps to a memory position:

```
offset = i0*stride0 + i1*stride1 + i2*stride2
[1, 2, 3]  ->  1*12 + 2*4 + 3*1 = 23
```

Strides are why a few operations are cheap: a transpose, for example, could
just swap strides without moving any data. zigllm keeps things simple and
always copies, which is what you'll do too.

### Matrix multiplication

The one operation that matters most is matrix multiplication. For `A`
(m x n) and `B` (n x p), `C = A B` is m x p and

```
C[i, j] = sum over k of A[i, k] * B[k, j]
```

Each output is a dot product of a row of `A` and a column of `B`. In an LLM
almost all the compute time goes here: every projection, every feed-forward
layer, every attention score. Lesson 2 makes it fast.

## Guided tour

Open [`src/foundation/tensor.zig`](../src/foundation/tensor.zig).

- **The type** ([line 52](../src/foundation/tensor.zig#L52)): `Tensor(T)` is a
  function that returns a struct type. That is how Zig does generics: `T` is a
  compile-time parameter, and `Tensor(f32)` and `Tensor(f16)` are different
  types. The struct holds `data`, `shape`, `strides`, `size` and the
  `allocator` that owns the memory.
- **`init`** ([line 86](../src/foundation/tensor.zig#L86)): checks the shape,
  allocates the data, copies the shape, and computes strides right to left
  ([line 110](../src/foundation/tensor.zig#L110) sets the last stride to 1).
  Note the `errdefer` lines: if a later allocation fails, the earlier ones are
  freed. Zig has no garbage collector, so every `init` needs a matching
  `deinit` ([line 133](../src/foundation/tensor.zig#L133)), which is why the
  tests are full of `defer t.deinit();`.
- **`get` and `set`** ([lines 162](../src/foundation/tensor.zig#L162) and
  [175](../src/foundation/tensor.zig#L175)): the stride formula above, with
  bounds checks. The loop at [line 168](../src/foundation/tensor.zig#L168) is
  exactly `offset += index * stride`.
- **`matmul`** ([line 267](../src/foundation/tensor.zig#L267)): a 3-D by 2-D
  case first ([line 269](../src/foundation/tensor.zig#L269), used by the model
  for `[batch, seq, d] @ [d, p]`), then the textbook triple loop
  ([line 305](../src/foundation/tensor.zig#L305)). It calls `get` and `set` for
  every element, which is clear but slow. Lesson 2 fixes that.

Run the library's own tests for this layer:

```bash
zig build test-foundation
```

## Exercises

Your code goes in [`course/exercises/lesson01.zig`](exercises/lesson01.zig).
Check it with:

```bash
zig build course-lesson-1
```

**1.1 `computeStrides(shape, strides)`.** Fill `strides` for a row-major
`shape`. The tests compare your strides with the ones `Tensor.init` computes.
Hint: walk the shape from the end and keep a running product.

**1.2 `flatIndex(strides, indices)`.** Turn a coordinate into a memory
position. The test fills a tensor so that each element holds its own position,
then checks your answer against `Tensor.get` for every coordinate.

**1.3 `transpose(allocator, t)`.** Return a new tensor with rows and columns
swapped. Besides a small example, the test checks a real identity:
`(A B)^T = B^T A^T`, using the library's `matmul`.

When all eight tests pass, you're ready for [lesson 2](lesson-02-linear-algebra-simd.md).
