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
- `Linalg(prim)`: the matrix factorisations and solves. Its derivatives are
  JAX's own rules for the primitive, run on `DoubleWord`s.
- `Pack` and `Unpack`: the only ways in and out of the type.

Each primitive's result passes a fusion fence, so XLA compiles one fusion per
double-word operation instead of recomputing wide double-word graphs in every
consumer (see [the sharp bits](sharp-bits.md)).

## Three layers: eft, pair and DoubleWord

The double-word arithmetic is written once, as plain functions of two arrays,
and reached through three public layers. Each one exists because some reader
needs to stop at that level.

**`dwax.eft`** is the bottom: TwoSum, TwoProduct and the splits, each turning
one floating-point operation into its rounded result and the exact error.
Nothing above it is possible without it, and it is all that an author of a new
double-word algorithm, or a hand-fused kernel, needs from dwax.

**`dwax.pair`** is double-word arithmetic on a `Pair`, a named tuple of two
plain arrays. Its functions are the ones the hijax primitives run inside, behind
the same two guards (a barrier on the operands, a fusion fence on the result),
so a `dwax.pair` function and the matching `DoubleWord` operation give the same
bits. It needs nothing but `jax.numpy`.

**`DoubleWord`** wraps those functions in the hijax type and the quax rules
described above, so that existing `jax.numpy` code runs on it and gradients come
back in double words.

Why keep the middle layer public, when `DoubleWord` can do everything it can?
Three reasons, in order of weight.

The first is that `DoubleWord` rests on `jax.experimental.hijax`, which is
experimental and changes between JAX releases (see
[the sharp bits](sharp-bits.md#built-on-experimental-jax)). A JAX release that
reworks hijax could break every `DoubleWord` until dwax catches up. `dwax.pair`
does not import hijax or quax at all, and `import dwax` still succeeds when they
fail to import, so code written against `dwax.pair` keeps running through such a
release. It is a hedge on the one dependency dwax cannot control.

The second is that some code is naturally written on the two words: a Pallas
kernel body, which receives `hi` and `lo` as separate refs, or a loop that
carries them by hand. Such code gains nothing from a hijax type, and with
`dwax.pair` it does not need quax in the kernel or the loop at all. A `Pair` is
an ordinary pytree: `jit`, `vmap`, `scan` and Pallas see two arrays and nothing
else.

The third is that a smaller surface is easier to check. A new backend can be
tested against `dwax.pair` without the hijax and quax machinery in the way, and
any difference found there is a difference in the arithmetic.

What the middle layer gives up is what the top layer was built for. Existing
`jax.numpy` code does not run on a `Pair`; it has to be rewritten as `dwax.pair`
calls. And `jax.grad` through `dwax.pair` code sees two independent floats: it
differentiates the error-free transformations themselves (`pair.eigh` has a rule
of its own, in the same precision), so the gradient is only as accurate as the
component dtype (the quax-alone column of the table above). If gradients matter,
`DoubleWord` is the right layer; if they do not, and the code is yours to write,
`dwax.pair` is the lighter one.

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

The algorithms behind both types are in [Algorithms](algorithms.md).
