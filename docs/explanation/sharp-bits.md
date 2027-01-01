# Sharp bits

## Compilers rewrite floating-point code

Error-free transformations are exact only if evaluated as written. Three
compiler rewrites break them, and `dwax` defends against each. The probes in
`tests/test_backends.py` catch all three; see
[How to check dwax on a new backend](../how-to/check-a-new-backend.md) before
trusting results on a GPU, TPU or Apple GPU.

**FMA contraction.** LLVM (behind XLA:CPU, XLA:GPU, Triton and Mosaic GPU) may
fuse a rounded product into a following add or subtract. That breaks Dekker's
TwoProduct, which subtracts the rounded product back off. On x86,
`jax.jit(lambda a, b, c: a * b + c)` disagrees with the unfused result in about
20% of elements (23% of a million standard-normal float32 triples, JAX 0.10.2 on
x86-64). So by default `dwax.eft.two_prod` never lets a rounded product enter an
addition: it rounds each operand to its top `p // 2` bits with integer
arithmetic on the bits ([`split_bits`](../reference/api/eft.md)), so both halves
fit in `p // 2` bits and the four partial products are exact for every float
dtype, and sums them with TwoSum. An FMA on an exact product changes nothing.
The cost is about 24 flops, plus about 25 compares, selects and power-of-two
multiplies for the rescaling below (counted in `dwax.eft.two_prod`'s docstring)
and an error term rounded at most twice (the bound is in
[Algorithms](algorithms.md#floating-point)). Operands are rescaled by powers of
two where a partial product would otherwise overflow or flush to zero. The exact
Veltkamp version, which relies on a select trick that is verified on XLA:CPU
only, is an opt-in: `dwax.eft.set_two_prod_algorithm("veltkamp")`. Do not use it
inside Triton or Mosaic GPU kernels, which contract multiply-adds by default.
The choice is part of JAX's cache keys, so jitted functions re-trace when it
changes.

**Constant folding.** XLA's algebraic simplifier rewrites `(x + c) - c` to `x`
when `c` is a constant, which zeroes TwoSum's error term: `u / (1 + u)` lost
seven digits under `jit` (noted in `dwax/_src/rules.py`). Every constant or
plain array entering a `DoubleWord`, and every double-word operand of an
operation (which covers a `DoubleWord` built from constants inside `jit` or
captured from outside it), passes through `lax.optimization_barrier`, which XLA
cannot see through. Pallas kernels lower the barrier as an identity, since their
compilers run no such simplifier. Importing `dwax` registers that identity for
every Pallas Triton and Mosaic TPU kernel, not only dwax's.

**Excess precision.** XLA:GPU removes a `float64 -> float32 -> float64` round
trip, so splitting a traced float64 into `(hi, lo)` gave `lo = 0`. A barrier on
`hi` keeps the round trip.

**Flush to zero.** XLA:CPU and GPUs flush subnormals to zero, so a split or an
error term below the smallest normal number is lost. TwoProduct rescales a tiny
operand (and the other one inversely) so its split survives; error terms of
results that are themselves near the bottom of the range are still lost.

**Fusion.** XLA's fusion inlines (recomputes) a producer into each consumer. A
double-word operation is a wide graph with heavy reuse, so unfenced chains blow
up: on XLA:CPU, a slice that read the graph of `exp` made the fusion emitter run
one kernel for minutes. Each double-word operation therefore ends in a fence, so
it is one fusion. `lax.optimization_barrier` fences on accelerators, but XLA:CPU
expands barriers before fusion, so there the fence is a conditional that XLA
cannot fuse across or simplify away (it branches on whether `hi[0]` is NaN, and
both branches return the pair unchanged). The CPU fence costs a little: a scalar
read per operation, and under SPMD sharding on CPU that read is a broadcast of
one element per operation. For the same reason the polynomial series inside
`exp`, `sin` or `erf` are fenced only every few steps, not after each one.
Inside Pallas kernels the fence is an identity.

**Fast math** reassociates freely and defeats all of this; see the end of this
page.

## The dtype a `DoubleWord` reports

With `jax_enable_x64` on, a float32 `DoubleWord` reports `dtype=float64` to JAX,
because its precision (about 48 bits) is far closer to float64's than float32's.
Python constants and float64 arrays then reach `dwax` unrounded and are split
into two float32s (about 49 bits, so a float64 keeps all but its last few bits),
`jnp.finfo(x.dtype)` gives float64 tolerances (about 16 times tighter than a
float32 pair achieves, so loosen them), and `x.astype(jnp.float32)` rounds to
`hi`. A float64 value outside float32's range becomes `inf` or `0`. The
component dtype is always available as `x.component_dtype`.

Without x64, and for float16 or float64 components, a `DoubleWord` reports its
component dtype. Then a Python constant such as the `0.1` in `x * 0.1` is
rounded to that dtype before `dwax` sees it, and tolerances taken from
`jnp.finfo(x.dtype)` stop at component accuracy.
[How to keep constants at double-word precision](../how-to/keep-constants-exact.md)
shows the way round both.

## Mixing component dtypes

A float32 `DoubleWord` combined with a float64 `DoubleWord` gives a float64
`DoubleWord`. A plain array combined with a `DoubleWord` is split into the
`DoubleWord`'s components, keeping any extra precision it has.

## Double-word integers

**The dtype it reports.** A `DoubleInt` has to report some JAX dtype, and with
`jax_enable_x64` off JAX has no int64, so an int32-word `DoubleInt` reports
int32, just as a float32 `DoubleWord` reports float32. The width it holds and
the width it reports then differ, and a few things follow that look wrong until
you know this. `x.astype(jnp.int32)` is a no-op that leaves it a `DoubleInt`. A
Python integer constant in `x + c` is cut to int32 before dwax sees it. An
out-of-bounds gather with `mode="fill"` fills with the pair's minimum or maximum
where `jnp` would pass the reported dtype's. With x64 on the same holds one
width up: int64 words (an int128) report int64, so `astype(jnp.int64)` leaves
all 128 bits in place. The full table is in
[Supported operations](../reference/supported.md#the-dtype-a-doubleint-reports),
and
[How to use 64-bit integers without x64](../how-to/use-64-bit-integers-without-x64.md)
covers the patterns that follow from it: building wide constants, `jnp.sum`'s
`dtype`, loop carries and conversions.

**Converting to float keeps the width.** With x64 off, `astype(jnp.float32)`,
and so mixed integer and float arithmetic, which `jnp` does by converting the
integer, gives a `DoubleWord` accurate to about `2**-48`: the float64 stand-in
for the int64 stand-in. With x64 on it gives a float64.

**`vmap` axes stay within the value.** Both words live in one array with a
trailing axis of 2, so a `jax.vmap` axis on a `DoubleInt` must be non-negative
and below its own rank: `in_axes=-1`, or an axis equal to the rank, would map
the word axis. Where the result no longer ends in an axis of 2, reading it
raises; otherwise it is wrong silently.

**Cost.** Addition and comparisons are a handful of word operations;
multiplication about a dozen. Division and remainder are `2N` (64) sequential
steps of long division, so they are far slower than a native division, and `//`
and `%` each run it twice (once for the quotient, once for the remainder).
`.at[].set` with indices that may repeat scatters the updates' positions and
then gathers both words from the winner, so the two words always come from the
same update; pass `unique_indices=True` to skip that. `dot_general` forms every
product at once, `(B, M, K, N)` of them, so its memory grows with the contracted
size: fine for index arithmetic, not for large integer matrix products.

What does not run yet is listed under
[Supported operations](../reference/supported.md#doubleint).

## Range is the component dtype's

Double-word extends precision, not range. The exponent is the component dtype's,
so float32 pairs overflow past ~3e38, and `lo` underflows long before `hi` does:
below about 1e-31 for float32 pairs, `lo` is lost and precision falls back to
float32 (products are still rounded correctly down to the float32 normal range).
XLA flushes subnormals to zero on CPU as well as on GPU and TPU, so there is no
gradual underflow to soften this.

This is why float16 pairs are rarely useful. Float16's normal range starts at
6e-5, so the error term of a product underflows once the operands are much below
1: TwoProduct on float16 values near 0.01 is no longer exact. Float16 pairs only
help for well-scaled data on hardware with no float32.

## Every function needs an algorithm

`materialise()` raises on purpose, so `jax.scipy.special.i0e(x)` is an error
rather than a float32 answer. A double-word function cannot be had by composing
component functions: each transcendental needs its own algorithm, an argument
reduction plus a polynomial or a Newton step, as in the QD library, and
constants held to two or three words. [Algorithms](algorithms.md) describes the
ones dwax has, and [Supported operations](../reference/supported.md) lists them
with their accuracy and range.

The same reasoning explains a quieter failure. Some `jax.numpy` functions are
built from supported primitives and a constant, so they run without raising but
only at the constant's precision: `jnp.log10` multiplies by `1/log(10)` computed
in the dtype the `DoubleWord` reports. Nothing raises, because every primitive
had a rule; the precision was lost before dwax saw the constant.

## Cost

A double-word operation is tens of component operations. Counting the
floating-point additions, multiplications, divisions and square roots in each
operation's jaxpr, with the default TwoProduct, an addition is 21, a
multiplication 44, a square root 65 and a division 161, plus comparisons and bit
operations.

Measured on XLA:CPU with float32 components against native float64, on arrays of
a million elements, an elementwise addition or multiplication was 2 to 2.5×
slower, a division 6 to 7× and a sum about 30× (the pairwise tree is not fused
into one loop, and the ratio grows with the array: about 90× at ten million).
Those are the fastest of 15 runs under `jit`, on 4 cores of a 2.1 GHz Intel Xeon
with JAX 0.12.2 in December 2026; expect other ratios on other machines. On a
CPU with native float64, float32 pairs are therefore a test bed; the point is
hardware where float64 is missing or slow, or precision past float64.

## What a `precision` block covers

[`dwax.precision`](../reference/api/dwax.md) trades accuracy or special values
for speed. A `with` block applies to the operations inside it, and may itself be
inside a jitted function, so one function can mix settings. A `DoubleWord`
operation records the settings it is made under, and its derivatives and its
batched form under `jax.vmap` use them too.

It has to be made inside the block, though, and under `quaxify` that is not
always where it is written. `jax.lax.scan` first traces its body to plain
`jax.lax` operations, and they become double-word operations only when `quaxify`
runs the result, after a block in the body has ended. Put the block around the
`scan`:

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

import dwax

x = dwax.DoubleWord.from_numpy(np.array([np.inf, 1.0]))


def in_the_body(x):
    def double(c, _):
        with dwax.precision(checks="none"):
            return c + c, None

    return jax.lax.scan(double, x, length=1)[0]


def around(x):
    with dwax.precision(checks="none"):
        return jax.lax.scan(lambda c, _: (c + c, None), x, length=1)[0]


print(jax.jit(quax.quaxify(in_the_body))(x).hi)  # [inf  2.]: no effect
print(jax.jit(quax.quaxify(around))(x).hi)  # [nan  2.]: inf is not fixed up
```

The same goes for `cond`, `while_loop`, `jit` and `checkpoint` inside `quaxify`.
For `jax.grad` inside `quaxify`, the block covers the function's value but not
the backward pass, which has the settings in force around `jax.grad`. With
`quaxify` inside instead, as in `jax.grad(lambda x: quaxify(f)(x).hi)`, the
backward pass of each operation keeps that operation's settings.

## Kernels are opt-in

`dwax.set_kernel_mode("pallas")` routes `dot_general` and `sum` through Pallas
kernels. CI tests their results on CPU only, through Pallas's interpreter. Their
tests have also passed on NVIDIA GPUs (A100 and H200), but the kernels are not
tuned, and have not been run on a TPU yet. So the default `"auto"` mode uses the
reference implementation everywhere for now.
[How to use Pallas kernels with dwax](../how-to/use-pallas-kernels.md) covers
turning them on, and running dwax arithmetic inside a kernel of your own.

## Fast math breaks everything

`XLA_FLAGS=--xla_cpu_enable_fast_math=true` lets XLA reassociate floating-point
arithmetic, which silently destroys every error-free transformation. `dwax`
warns at import if it sees the flag.

## Built on experimental JAX

The double-word type is a `jax.experimental.hijax` type, reached through
`quax.experimental.hijax`. Both are experimental: expect renames between JAX
releases, and pin JAX if you depend on `dwax`. `dwax.pair` and `dwax.eft` use
neither, and `import dwax` still succeeds without them, so code written against
`dwax.pair` does not share this risk (see
[Three layers](design.md#three-layers-eft-pair-and-doubleword)).

Known rough edges:

- **JAX 0.10.2 reports leaked tracers that are not.** With
  `JAX_CHECK_TRACER_LEAKS=1`, any jitted hijax primitive is reported as a leak
  on JAX 0.10.2 through 0.11.0. It is a JAX regression, fixed in 0.11.1. The
  `dwax` test suite turns the check off.
- **`eqx.filter_jit`, `jacfwd`, `jacrev` and `hessian` go inside `quaxify`.**
  Outside it, Equinox does not recognise the hijax leaf as an array, so
  `eqx.filter_jit` treats it as static and fails, and JAX cannot build the basis
  that a Jacobian with respect to a `DoubleWord` needs. Both fail loudly; see
  [Transforms](../reference/supported.md#transforms). (A design that keeps
  `DoubleWord` a plain pytree would fix these, but then `jax.grad` outside
  `quaxify` accumulates cotangents with plain float adds and silently drops to
  component precision.)
