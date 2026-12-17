# Design

## Why not a dtype?

The natural home for float-float would be a dtype, like the `ml_dtypes` ones. It
cannot be, today.

**A real dtype.** `ml_dtypes` (bfloat16, the float8s, int4) only defines the
NumPy side. JAX accepts those dtypes because XLA already has a matching
`PrimitiveType` (`BF16`, `F8E4M3FN`, `S4`, ...), and every backend knows how to
compile operations on it. There is no hook to add a `PrimitiveType` from Python,
and a structured NumPy dtype such as `[("hi", f4), ("lo", f4)]` is rejected by
`jnp.asarray`. A true double-word dtype would be an upstream XLA feature: a new
primitive type, plus a pass that expands each operation on it into
component-dtype pairs on every backend.

**A JAX extended dtype, or a hijax type.** JAX has two extension points for
types it does not know. Extended dtypes (`jax.dtypes.extended`, behind
`jax.random.key`) are private API, and every existing primitive rejects them:
`key + key` raises `add does not accept dtype key<fry>` (structural operations
such as reshape and slicing do work on them). Hijax (`jax.experimental.hijax`)
is the public, experimental successor, and it behaves the same way by design: a
hi type gets only the primitives written for it. Either gives a type that shows
up honestly in a jaxpr, but no existing `jnp` code runs on it.

**A quax `ArrayValue`.** A pytree of two arrays with a dispatch rule per
primitive. Existing code runs on it unchanged, and anything without a rule fails
loudly. But the type disappears from the jaxpr, and autodiff sees two
independent float arrays: `jax.grad(quax.quaxify(f))` differentiates the
error-free transformations themselves, which (for example) sends the same
cotangent to both words and doubles the gradient.

**Both: a quax value around a hijax leaf (what dwax does).** Each half covers
the other's gap. The hijax type, `dw32`/`dw64`, is what JAX sees: it appears in
jaxprs, carries its own `jvp`, `vjp` and batching rules written in double-word
arithmetic, and lowers to two component arrays only at the end. The quax
`DoubleWord` around it is what `jnp` sees: it routes every existing primitive to
the double-word primitive that implements it.

|                                      | Real dtype                | Hijax alone                   | quax alone     | quax + hijax (dwax)   |
| ------------------------------------ | ------------------------- | ----------------------------- | -------------- | --------------------- |
| Can ship as a library today          | No (needs XLA)            | Yes (experimental)            | Yes            | Yes (experimental)    |
| Existing `jnp`/`lax` code runs on it | Yes, once XLA supports it | No                            | Yes            | Yes                   |
| Type visible in the jaxpr            | Yes                       | Yes                           | No             | Yes                   |
| `grad` in either order               | Native                    | Rules you write per transform | Only one order | Both, in double words |

## The representation

`DoubleWord` is a `quax` value with one field, `leaf`, a hijax value of type
`DWTy(shape, dtype)`. That type lowers to two arrays of the component dtype,
`hi` and `lo`, kept normalised (`hi == fl(hi + lo)`), which makes comparisons
exact and cheap (lexicographic on `(hi, lo)`). To JAX's shape and dtype queries
a `DoubleWord` reports its shape and the component dtype, except that a float32
`DoubleWord` reports float64 when `jax_enable_x64` is on.

```text
{ lambda ; a:dw32[8]. let
    b:dw32[8] = call_hi_primitive[_prim=Elementwise[{'op': 'mul', 'n': 0}]] a a
    c:dw32[] = call_hi_primitive[_prim=Sum[{'axes': (0,), 'impl': 'reference'}]] b
  in (c,) }
```

(`jax.make_jaxpr(quax.quaxify(lambda x: jnp.sum(x * x)))(x)`.)

The hijax primitives are few and general:

- `Elementwise(op)`: arithmetic, `sqrt`, `abs`, `sign`, `max`/`min`, integer
  powers, and the elementary functions. Its derivative rules are written in
  double-word arithmetic, so a gradient is as accurate as a value.
- `Compare(op)`: the six comparisons, returning `bool`.
- `Linear(prim)`: any structural primitive (reshape, transpose, slice, pad,
  concatenate, `where`, ...), applied to `hi` and `lo` separately. Its transpose
  comes from the array primitive's own.
- `Sum` and `Matmul`: the reductions, which can lower to Pallas kernels.
- `Pack` and `Unpack`: the only ways in and out of the type.

Each primitive's result passes a fusion fence, so XLA compiles one fusion per
double-word operation instead of recomputing wide double-word graphs in every
consumer (see [the sharp bits](sharp-bits.md)).

## The algorithms

All arithmetic is built from three error-free transformations in
[`dwax.eft`](api/eft.md):

- **TwoSum** (Knuth): `s = fl(a + b)` and its exact error, in 6 operations.
- **FastTwoSum** (Dekker): the same in 3 operations, when `|a| >= |b|`.
- **TwoProduct**, by default from Dekker's exact partial products: each operand
  is rounded, with integer arithmetic on its bits, to its top `p // 2`
  significand bits, so both halves fit in `p // 2` bits and the four partial
  products are exact; TwoSum adds them and a final FastTwoSum normalises the
  pair. No rounded product ever enters an addition, so no compiler's FMA
  contraction can change it (see [the sharp bits](sharp-bits.md)). `p + e` is
  `a * b` to `2**(1 - 2p)`. The classic Dekker–Veltkamp TwoProduct, exact but
  dependent on the compiler not contracting, is an opt-in.

Addition and multiplication are the "accurate" double-word algorithms of Joldes,
Muller and Popescu (2017), with relative error bounds of about `3u²` and `7u²`
(the no-FMA multiply; about `4u²` more with the default TwoProduct) for unit
roundoff `u` of the component dtype. Division is long division with two
correction steps; `sqrt` is one Newton step from the component-precision root.
`exp` and `expm1` reduce by `k ln 2` (Cody-Waite, `ln 2` as three words), scale
by a further power of two, sum a Taylor series and square back; `log` and
`log1p` take the component-precision logarithm `x0` and correct it with
`log(1 + y)` for the small residual `y = a e**-x0 - 1`; `sin` and `cos` reduce
by `k pi/2` and sum Taylor series on `|r| <= pi/4`. Their constants are rounded
to two or three words at trace time; `log` first reduces by the exponent,
`log a = e ln 2 + log1p(m - 1)`, and `log2 a = e + log1p(m - 1) / ln 2`, exact
at powers of two (JAX 0.12 and later bind `log2` as a primitive of its own;
earlier, `jnp.log2` divides `log` by a rounded `ln 2`). Sums use a balanced tree
of double-word additions, so error grows like `log2(n) u²`. `dot_general` forms
exact products in blocks along the contraction, sums each block pairwise, and
accumulates the blocks in double-word, so memory stays bounded.

Special values follow IEEE semantics on `hi`: where the plain
component-precision result is inf or NaN, it is returned with `lo = 0` (the
error-free transformations alone would give NaN), and exact zeros keep their
IEEE sign. The Veltkamp split scales very large inputs by a power of two, so
products and quotients near the top of the range stay exact.

These are "double-word" algorithms in the sense of the literature, which is
where the name comes from: the same type could host other algorithm families
(for example, FMA-based TwoProduct where an FMA primitive is available, or
sloppy-but-faster addition) behind the same interface.

## Integers

`DoubleInt` is the integer counterpart: the two's-complement integer
`hi * 2**N + lo` of width `2N`, with `hi` a signed and `lo` an unsigned `N`-bit
word. Two int32 words make an int64 for code that has to run with
`jax_enable_x64` off, or where 64-bit integers are slow or missing.

Integer arithmetic is exact, so most of what shapes `DoubleWord` does not apply.
There is no error term for a compiler to fold away, and nothing to fence: XLA's
simplifier only applies identities that hold for wrapping integers. And integers
have no derivatives, which was the main reason for the hijax type. So
`DoubleInt` is a plain quax value whose one leaf holds both words, an array of
shape `(*shape, 2)`: it needs no mapping spec for `vmap` and works through
`scan`, `cond` and `while_loop` like any pytree. It does not appear in jaxprs as
a type of its own. One leaf rather than two keeps a loop honest: a carry that
starts as a plain integer and comes back a `DoubleInt` is a shape mismatch that
JAX reports, not two leaves that `scan` would silently misassign.

The algorithms are the schoolbook ones, all on the unsigned view of the words,
where XLA's integer arithmetic wraps by definition:

- **Add and subtract** carry (or borrow) by an unsigned comparison of the low
  words: `lo = a.lo + b.lo` carried iff `lo < a.lo`.
- **Multiply** forms the full `2N`-bit product of the low words from `N/2`-bit
  halves (four partial products, each fitting in `N` bits), then adds the two
  cross products `a.hi * b.lo + a.lo * b.hi` to the high word, modulo `2**N`.
- **Divide** is restoring long division of the magnitudes, one quotient bit per
  step for `2N` steps in a `fori_loop`, then the signs. It follows XLA at the
  edges: `x / 0 == -1`, `x % 0 == x`, and `min / -1` wraps to `min`.
- **Compare** is lexicographic: signed `hi`, then unsigned `lo`. Sorting sorts
  by those two keys.
- **Shifts** move bits across the word boundary, with amounts of `2N` or more
  giving `0` (or the sign, for an arithmetic right shift), as XLA does.
- **Reductions** use `lax.reduce` over both words at once, with the pair
  operation as the reducer, so sums wrap exactly as an int64 sum would.

Conversions to a float go through four `N/2`-bit limbs, each exact in the float,
summed in double-word arithmetic, so an int64 becomes a float32 `DoubleWord`
accurate to about `2**-48`, exactly when it fits in 48 bits.
`DoubleInt.from_doubleword` goes back exactly (truncating or flooring).

## References

- T. J. Dekker, "A floating-point technique for extending the available
  precision", Numerische Mathematik 18, 1971.
- D. E. Knuth, _The Art of Computer Programming_, Vol. 2, §4.2.2.
- M. Joldes, J.-M. Muller, V. Popescu, "Tight and rigorous error bounds for
  basic building blocks of double-word arithmetic", ACM TOMS 44(2), 2017.
- Y. Hida, X. S. Li, D. H. Bailey, "Library for double-double and quad-double
  arithmetic" (the QD library), 2007.
