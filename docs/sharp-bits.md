# Sharp bits

## Compilers rewrite floating-point code

Error-free transformations are exact only if evaluated as written. Three
compiler rewrites break them, and `dwax` defends against each. The probes in
`tests/test_backends.py` catch all three: run them on every new backend (GPU,
TPU, Metal) before trusting results there.

**FMA contraction.** LLVM (behind XLA:CPU, XLA:GPU and Triton) may fuse a
rounded product into a following add or subtract. That breaks Dekker's
TwoProduct, which subtracts the rounded product back off. On x86,
`jax.jit(lambda a, b, c: a * b + c)` disagrees with the unfused result in about
20% of elements. So by default `dwax.eft.two_prod` never lets a rounded product
enter an addition: it rounds each operand to its top `p // 2` bits with integer
arithmetic on the bits ([`split_bits`](api/eft.md)), so both halves fit in
`p // 2` bits and the four partial products are exact for every float dtype, and
sums them with TwoSum. An FMA on an exact product changes nothing. The cost is
about 24 flops (plus the rescaling selects below, about 1.25× in all) and an
error term rounded at most twice: `p + e` equals `a * b` to `2**(1 - 2p)` (about
7e-15 for float32). Operands are rescaled by powers of two where a partial
product would otherwise overflow or flush to zero. The exact Veltkamp version,
which relies on a select trick that is verified on XLA:CPU only, is an opt-in:
`dwax.eft.set_two_prod_algorithm("veltkamp")`. Do not use it inside Triton
kernels, which contract multiply-adds by default. The choice is part of JAX's
cache keys, so jitted functions re-trace when it changes.

**Constant folding.** XLA's algebraic simplifier rewrites `(x + c) - c` to `x`
when `c` is a constant, which zeroes TwoSum's error term: `u / (1 + u)` lost
seven digits under `jit`. Every constant or plain array entering a `DoubleWord`,
and every double-word operand of an operation (which covers a `DoubleWord` built
from constants inside `jit` or captured from outside it), passes through
`lax.optimization_barrier`, which XLA cannot see through. Pallas kernels lower
the barrier as an identity, since their compilers run no such simplifier.
Importing `dwax` registers that identity for every Pallas Triton and Mosaic TPU
kernel, not only dwax's.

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
one element per operation. Inside Pallas kernels the fence is an identity.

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
`jnp.finfo(x.dtype)` stop at component accuracy. Build exact constants as a
`DoubleWord` (`DoubleWord.from_numpy(0.1)`) and pass tolerances explicitly.

## Mixing component dtypes

A float32 `DoubleWord` combined with a float64 `DoubleWord` gives a float64
`DoubleWord`. A plain array combined with a `DoubleWord` is split into the
`DoubleWord`'s components, keeping any extra precision it has.

## Double-word integers

**The dtype it reports.** An int32-word `DoubleInt` reports int64 with
`jax_enable_x64` on. With it off JAX has no int64, so it reports int32, as a
float32 `DoubleWord` reports float32. Then `x.astype(jnp.int32)` is a no-op (it
stays a `DoubleInt`; use `x.lo`, bit-cast, for the low word), and a Python
integer constant in `x + c` must fit in an int32 before dwax sees it. Build wide
constants with `DoubleInt.from_numpy`. An out-of-bounds gather (`mode="fill"`)
fills with the pair's minimum (or maximum) where `jnp` passes the reported
dtype's, so with x64 off an explicit `fill_value` of int32's min or max also
becomes int64's. Likewise int64 words (an int128, with x64) report int64, so
`astype(jnp.int64)` leaves all 128 bits in place, and int32 words with x64 on
report int64, so there too `astype(jnp.int64)` stays a `DoubleInt`. Leave the
type with `to_numpy`, or `astype` to another dtype.

**`jnp` widens small integers.** int8 and int16 words report int16 and int32.
`jnp.sum` and `jnp.prod` widen those to the default integer, which turns the
`DoubleInt` into a plain array first. Pass `dtype=x.dtype` to keep it.

**Converting to float.** With x64 off, `astype(jnp.float32)` (and so mixed
integer and float arithmetic, which `jnp` does by converting the integer) gives
a `DoubleWord` accurate to about `2**-48`: the float64 stand-in for the int64
stand-in. With x64 on it gives a float64. A `DoubleWord` converted with
`astype(int)` still rounds to a plain integer; use `DoubleInt.from_doubleword`
for the full width.

**Loop carries start as a `DoubleInt`.** A `scan`, `fori_loop` or `while_loop`
carry must have one type throughout, so start it as one:
`DoubleInt.from_int(jnp.zeros(n, jnp.int32))`, or `x * 0` for an existing
`DoubleInt` `x` (`jnp.zeros_like(x)` is a plain array). Starting from a plain
integer is a carry mismatch error.

**`vmap` axes stay within the value.** Both words live in one array with a
trailing axis of 2, so a `jax.vmap` axis on a `DoubleInt` must be non-negative
and below its own rank: `in_axes=-1`, or an axis equal to the rank, would map
the word axis. Where the result no longer ends in an axis of 2, reading it
raises; otherwise it is wrong silently.

**Conversions run outside `quaxify`.** `DoubleInt.from_doubleword` and
`DoubleInt.to_doubleword` take and return the values themselves, so call them
outside `quax.quaxify` (under `jax.jit` is fine). Inside, use `astype`.

**One word width per reported dtype, inside library loops.** quax (0.5.0rc1)
caches the quaxified body of a `scan` or `while_loop` by the body's jaxpr and
the operands' pytree structure, not their leaf dtypes. A library function such
as `jnp.searchsorted` has one jaxpr per _reported_ dtype, so calling it on int16
words and then on int32 words (both report int32 with x64 off) reuses the first
body and fails to compile. Stick to one word width per reported dtype in a
process. (`DoubleWord`s of float32 and float64 words under x64 share this.)

**Cost.** Addition and comparisons are a handful of word operations;
multiplication about a dozen. Division and remainder are `2N` (64) sequential
steps of long division, so they are far slower than a native division, and `//`
and `%` each run it twice (once for the quotient, once for the remainder).
`.at[].set` with indices that may repeat scatters the updates' positions and
then gathers both words from the winner, so the two words always come from the
same update; pass `unique_indices=True` to skip that. `dot_general` forms every
product at once, `(B, M, K, N)` of them, so its memory grows with the contracted
size: fine for index arithmetic, not for large integer matrix products.

**Not yet supported:** scatter with a combiner (`.at[].add`, `.at[].max`,
`.at[].apply`, ...) and the `lax` integer primitives not listed in the
[overview](index.md#double-word-integers). Each raises rather than truncating to
a word.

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

`materialise()` raises on purpose, so `jnp.tanh(x)` is an error. Each
transcendental needs its own double-word algorithm (argument reduction plus a
polynomial or Newton step, as in the QD library). `exp`, `expm1`, `log`,
`log1p`, `log2`, `sin` and `cos` have one, accurate to a few `u²` (about `1e-14`
relative for float32 components, `1e-31` for float64) on well-scaled arguments.
`log` reduces by the exponent, so it stays accurate across the whole range.
`sin` and `cos` stay accurate up to `|x|` of about `2**(p-2)` (about `4e6` for
float32 components, `1e15` for float64); beyond that `k pi/2` is no longer exact
in three words, and they return the plain component-precision value with
`lo = 0`. Near their zeros (`x` close to a multiple of `pi/2`) the error of
`sin` and `cos` stays about `u²` in absolute terms but grows in relative terms,
because `pi` is held to three words.

Two more exceptions. Results near the bottom of the range (for example `exp` of
a large negative number) lose `lo` to underflow, as described above. And
`jax.grad` of `jnp.expm1` taken inside `quaxify` uses JAX's own rule
`expm1(x) + 1`, which cancels for `x` far below zero; take the gradient outside
`quaxify` (on the `DoubleWord` function) to get dwax's `exp(x)` rule.

Some `jax.numpy` functions are built from supported primitives and a constant,
so they run without raising but only at the constant's precision: `jnp.log2`,
`jnp.log10` and `jnp.deg2rad` divide or multiply by a constant such as `log(2)`
computed in the dtype the `DoubleWord` reports. Write them with a `DoubleWord`
constant instead, for example `jnp.log(x) / DoubleWord.from_numpy(np.log(2))`
with a float64 or better value of the constant.

Gradients through `jnp.concatenate`, `jnp.roll` and `lax.dynamic_slice` of a
`DoubleWord` are not supported yet and raise.

## Cost

A double-word operation is roughly 10 to 40 component operations. Measured on
XLA:CPU with float32 components, against native float64: an elementwise multiply
was 2 to 3.5× slower, a division about 9×, and a large sum about 24× (the
pairwise tree is not fused into one loop). On a CPU with native float64, float32
pairs are therefore a test bed; the point is hardware where float64 is missing
or slow, or precision past float64.

## Kernels are opt-in

`dwax.set_kernel_mode("pallas")` routes `dot_general` and `sum` through Pallas
kernels. They are tested on CPU through Pallas's interpreter only, and are not
yet tuned (or confirmed to compile) for TPU and GPU, so the default `"auto"`
mode uses the reference implementation everywhere for now.

## Fast math breaks everything

`XLA_FLAGS=--xla_cpu_enable_fast_math=true` lets XLA reassociate floating-point
arithmetic, which silently destroys every error-free transformation. `dwax`
warns at import if it sees the flag.

## Built on experimental JAX

The double-word type is a `jax.experimental.hijax` type, reached through
`quax.experimental.hijax`. Both are experimental: expect renames between JAX
releases, and pin JAX if you depend on `dwax`.

Known rough edges:

- **JAX 0.10.2 reports leaked tracers that are not.** With
  `JAX_CHECK_TRACER_LEAKS=1`, any jitted hijax primitive is reported as a leak
  on JAX 0.10.2 through 0.11.0. It is a JAX regression, fixed in 0.11.1. The
  `dwax` test suite turns the check off.
- **`eqx.filter_jit` and `jacfwd`/`hessian` do not work.** Equinox does not
  recognise the hijax leaf as an array, so `eqx.filter_jit` treats it as static
  and fails; use `jax.jit`. Forward-mode Jacobians are not supported by hijax
  yet. Both fail loudly. (A design that keeps `DoubleWord` a plain pytree would
  fix these, but then `jax.grad` outside `quaxify` accumulates cotangents with
  plain float adds and silently drops to component precision.)
