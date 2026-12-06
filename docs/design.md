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
loudly.

|                                      | Real dtype                | Extended dtype / hijax        | quax `ArrayValue` (dwax)     |
| ------------------------------------ | ------------------------- | ----------------------------- | ---------------------------- |
| Can ship as a library today          | No (needs XLA)            | Yes (hijax is experimental)   | Yes                          |
| Existing `jnp`/`lax` code runs on it | Yes, once XLA supports it | No                            | Yes                          |
| Type visible in the jaxpr            | Yes                       | Yes                           | No: two component arrays     |
| `jit`, `vmap`, `grad`                | Native                    | Rules you write per transform | From the rules' `jnp` bodies |

## The representation

A `DoubleWord` is an `equinox.Module` with two array fields, `hi` and `lo`, of
the same floating dtype and shape. It reports itself to JAX as an array of that
dtype and shape, which is what lets `jnp` functions accept it. The pair is kept
normalised, `hi == fl(hi + lo)`, which makes comparisons exact and cheap
(lexicographic on `(hi, lo)`).

## The algorithms

All arithmetic is built from three error-free transformations in
[`dwax.eft`](api/eft.md):

- **TwoSum** (Knuth): `s = fl(a + b)` and its exact error, in 6 operations.
- **FastTwoSum** (Dekker): the same in 3 operations, when `|a| >= |b|`.
- **TwoProduct** (Dekker, with Veltkamp splitting): `p = fl(a * b)` and its
  exact error, without needing an FMA. The splitting constant is
  `2**ceil(p/2) + 1` for a `p`-bit significand, which is the only
  dtype-dependent part: 4097 for float32, 134217729 for float64.

Addition and multiplication are the "accurate" double-word algorithms of Joldes,
Muller and Popescu (2017), with relative error bounds of about `3u²` and `7u²`
(the no-FMA multiply) for unit roundoff `u` of the component dtype. Division is
long division with two correction steps; `sqrt` is one Newton step from the
component-precision root. Sums use a balanced tree of double-word additions, so
error grows like `log2(n) u²`. `dot_general` forms exact products in blocks
along the contraction, sums each block pairwise, and accumulates the blocks in
double-word, so memory stays bounded.

Special values follow IEEE semantics on `hi`: where the plain
component-precision result is inf or NaN, it is returned with `lo = 0` (the
error-free transformations alone would give NaN), and exact zeros keep their
IEEE sign. The Veltkamp split scales very large inputs by a power of two, so
products and quotients near the top of the range stay exact.

These are "double-word" algorithms in the sense of the literature, which is
where the name comes from: the same type could host other algorithm families
(for example, FMA-based TwoProduct where an FMA primitive is available, or
sloppy-but-faster addition) behind the same interface.

## References

- T. J. Dekker, "A floating-point technique for extending the available
  precision", Numerische Mathematik 18, 1971.
- D. E. Knuth, _The Art of Computer Programming_, Vol. 2, §4.2.2.
- M. Joldes, J.-M. Muller, V. Popescu, "Tight and rigorous error bounds for
  basic building blocks of double-word arithmetic", ACM TOMS 44(2), 2017.
- Y. Hida, X. S. Li, D. H. Bailey, "Library for double-double and quad-double
  arithmetic" (the QD library), 2007.
