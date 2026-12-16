# Lesson 2: Linear algebra and SIMD

[Course home](README.md) · Previous: [Lesson 1](lesson-01-tensors.md) · Next: [Lesson 3](lesson-03-neural-primitives.md)

A 7-billion-parameter model does about 7 billion multiply-adds for every token
it generates (one per weight), nearly all of them inside matrix
multiplications. This lesson is about doing those faster on one CPU core,
using SIMD: one instruction that works on several numbers at once.

## Concepts

### The dot product

A matrix multiplication is a pile of dot products:

```
dot(a, b) = a[0]*b[0] + a[1]*b[1] + ... + a[n-1]*b[n-1]
```

### SIMD

Modern CPUs have wide registers that hold several floats. With AVX on x86-64
a register holds 8 `f32`s, and one instruction multiplies all 8 pairs:

```
scalar: 8 multiplies, 8 adds, one at a time

SIMD:   [a0 a1 a2 a3 a4 a5 a6 a7]
      * [b0 b1 b2 b3 b4 b5 b6 b7]
      = [p0 p1 p2 p3 p4 p5 p6 p7]     one instruction
```

Zig exposes this directly with `@Vector(8, f32)`. Arithmetic on vectors works
lane by lane, `@splat(x)` copies one value into every lane, and
`@reduce(.Add, v)` adds the lanes together. The compiler picks the
instructions for your CPU; on a machine with 4-lane registers (ARM NEON, for
example) an 8-lane vector simply becomes two operations.

### The tail

Lengths are rarely a multiple of 8. The usual pattern is: process full chunks
of 8 with vectors, then finish the leftover elements with an ordinary loop.

```
index:  0 ......... 7 | 8 ........ 15 | 16 17 18
        SIMD chunk    | SIMD chunk    | scalar tail
```

### A SIMD-friendly matmul

The naive matmul reads a *column* of `B` for each output, jumping `p`
elements in memory each step. SIMD wants *contiguous* loads. So flip the
loops: for row `i` of `A`, take 8 neighbouring output columns `j..j+8` at
once and accumulate

```
C[i, j..j+8] += A[i, l] * B[l, j..j+8]      for l = 0 .. n-1
                ^ splat    ^ 8 contiguous floats from row l of B
```

Row `l` of `B` is contiguous in row-major memory, so each step is one vector
load, one broadcast and one fused multiply-add.

## Guided tour

Open [`src/linear_algebra/matrix_ops.zig`](../src/linear_algebra/matrix_ops.zig).

- **`SimdConfig`** ([line 30](../src/linear_algebra/matrix_ops.zig#L30)) picks
  a vector width at compile time from the target CPU (8 lanes with AVX, 4 on
  aarch64). `builtin.cpu` is known at compile time, so this costs nothing at
  run time.
- **`matmulSIMD`** ([line 99](../src/linear_algebra/matrix_ops.zig#L99))
  checks shapes and chooses a kernel: the blocked one for matrices of 64 or
  more in every dimension ([line 115](../src/linear_algebra/matrix_ops.zig#L115)),
  the simple one otherwise.
- **`matmulSIMD_f32_simple`** ([line 140](../src/linear_algebra/matrix_ops.zig#L140))
  is the pattern above: broadcast `A[i, l]`
  ([line 166](../src/linear_algebra/matrix_ops.zig#L166)), load 8 floats of
  `B`'s row, accumulate ([line 173](../src/linear_algebra/matrix_ops.zig#L173)),
  then a scalar loop for the remaining columns
  ([line 180](../src/linear_algebra/matrix_ops.zig#L180)). Notice it works on
  `a.data` directly instead of calling `get` per element: bounds-checked
  accessors would undo most of the gain.
- **`matmulSIMD_f32_blocked`** ([line 207](../src/linear_algebra/matrix_ops.zig#L207))
  does the same work in tiles that fit in the CPU cache. Read the comment
  above it; you don't need it for the exercises.

To see the speed-up on your machine:

```bash
zig run -O ReleaseFast examples/benchmark_demo.zig
```

It reimplements a naive and a SIMD matmul side by side and times them. Always
measure with `-O ReleaseFast`; debug builds are many times slower.

The same directory holds quantisation (`quantization.zig`,
`k_quantization.zig`, `iq_quantization.zig`), which shrinks weights to 8 or 4
bits. You'll implement one format in lesson 5.

## Exercises

Your code goes in [`course/exercises/lesson02.zig`](exercises/lesson02.zig).
Check it with:

```bash
zig build course-lesson-2
```

**2.1 `dot(a, b)`.** The plain loop. Zig's multi-object `for (a, b) |x, y|`
is handy here.

**2.2 `dotSimd(a, b)`.** The same result, 8 lanes at a time, with a scalar
tail. The test tries every length from 0 to 40, so the tail must be right.
Floating-point addition isn't associative, so your answer may differ from
`dot` in the last few bits; the test allows for that.

**2.3 `matmulSimd(allocator, a, b)`.** The broadcast-and-accumulate matmul.
The test checks it against both `Tensor.matmul` and the library's
`matmulSIMD`, including a 13-column case (one full vector plus a 5-column
tail).

If you want to go further: copy the benchmark idea and time your
`matmulSimd` against `Tensor.matmul` on 256 x 256 matrices in `ReleaseFast`.
