# Supported operations

What runs on a `DoubleWord` and on a `DoubleInt` under `quax.quaxify`, what
raises, and the [`dwax.pair`](#dwaxpair) function for each `DoubleWord`
operation. An operation not listed here raises rather than rounding to the
component dtype; [Errors and warnings](errors.md) has the message.

## `DoubleWord`

| Kind        | Operations                                                                                                                                                                                      |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arithmetic  | `+`, `-`, `*`, `/`, `sqrt`, `square`, integer powers, `abs`, `sign`, `maximum`, `minimum`                                                                                                       |
| Functions   | `exp`, `expm1`, `log`, `log1p`, `log2`, `sin`, `cos` (a few `u²`), `floor`, `ceil`, `clip` (exact)                                                                                              |
| Comparisons | `<`, `<=`, `>`, `>=`, `==`, `!=` (exact)                                                                                                                                                        |
| Reductions  | `sum` (pairwise), `mean`, `var`, `max`, `min`, `argmax`, `argmin` (exact), `cumsum` and `cumprod` (pairwise), `cummax` and `cummin` (exact), and `dot_general`, so `@`, `jnp.dot`, `jnp.einsum` |
| Linear algebra | `jnp.linalg.cholesky`, `jax.scipy.linalg.solve_triangular`, `cho_solve`, `lax.linalg.triangular_solve` (every side, triangle and transpose; batched), `jnp.linalg.eigh`, `eigvalsh`, `lax.linalg.eigh` (with `subset_by_index`), `jnp.linalg.norm` (all but the matrix `ord=2` and `'nuc'`), `jnp.cross`, `jax.scipy.linalg.block_diag`; see [below](#linear-algebra) |
| Structure   | reshape, transpose, broadcast, slicing, `pad`, `dynamic_slice`, `dynamic_update_slice`, `where`, `concatenate`, `stack`, `split`, `unstack`, `squeeze`, `flip`, `astype`, array indexing (gather, exact), `.at[].set` and `.at[].add` (scatter; repeated indices are summed as a pairwise tree) |
| Transforms  | `jit`, `vmap`, `grad` and `vjp` (either order), `jvp`, `scan`, `cond`, `while_loop`, `fori_loop`, `stop_gradient`                                                                               |

`u` is the unit roundoff of the component dtype.

`cumprod` multiplies runs of neighbours before it reaches the whole prefix, so a
run that overflows or underflows on its own gives `inf` or 0 there, even where
the prefix product is in range.

### Converting between dtypes

`astype` on a `DoubleWord`, by the dtype it is given:

| Component dtype      | `astype` to                               | Result                                         |
| -------------------- | ----------------------------------------- | ---------------------------------------------- |
| any                  | the dtype it reports                      | unchanged                                      |
| any                  | float16 or bfloat16, if not its component | a `DoubleWord` with components of that dtype   |
| float16 or bfloat16  | float32                                   | a `DoubleWord` with float32 components         |
| float16 or bfloat16  | float64                                   | a plain array holding `hi + lo`                |
| float32              | float64, if it does not report float64    | a plain array holding `hi + lo`                |
| float32, with x64 on | float32                                   | `hi`, a plain array                            |
| float64              | float32                                   | `hi` rounded, a plain array                    |
| any                  | an integer dtype                          | `hi + lo` truncated toward zero, a plain array |

Half-precision components stay double-word because `jnp.sum`, `jnp.mean` and
`jnp.var` cast half-precision input to float32 and back. Use `.to_hi()` to leave
the type on purpose.

### Linear algebra

The factorisations and solves work on a stack of matrices, `(..., n, n)`, one
column or row per step, each step vectorised over the batch. They are meant for
small matrices: the compiled graph grows with `n`. Inner products are
double-word products summed pairwise, so the classical backward-error bounds
(Higham, _Accuracy and Stability of Numerical Algorithms_, 2nd ed., chapters 8
and 10) hold with the unit roundoff replaced by a small multiple of `u²`.

| Operation        | Backward error (tested bound)                                         | Observed |
| ---------------- | --------------------------------------------------------------------- | -------- |
| Cholesky         | `L Lᵀ = A + ΔA`, `\|ΔA\| <= 8 n u² \|L\| \|Lᵀ\|` elementwise           | `<= 3.3 u²` for `n <= 6` |
| Triangular solve | `op(T) x = b + Δb`, `\|Δb\| <= 8 n u² \|op(T)\| \|x\|` elementwise | `<= 1.8 u²` for `n <= 6` |
| Eigh             | `\|A V - V Λ\| <= 16 n u² max\|A\|`, `\|Vᵀ V - I\| <= 16 n u²`          | `<= 1.5 n u²` and `<= 4 n u²` for `n <= 6` |

The forward error of the Cholesky factor grows with the condition number
`κ(A)`, as in any precision: the tests check it is below `8 n κ(A) u²`, and it
stays below `0.07 κ(A) u²` on random matrices with `κ(A)` up to `1e6`.

A matrix that is not positive definite gives NaNs, as JAX's Cholesky does on
CPU. Derivatives use JAX's own formulas, in either order.

`eigh` is cyclic Jacobi entirely in double-word arithmetic, which keeps the
eigenvectors orthogonal to `u²` whatever the spectrum, clusters and repeated
eigenvalues included. Each rotation takes the angle of `symSchur2` (Golub and
Van Loan, _Matrix Computations_, 4th ed., 2013) and updates the diagonal as
Rutishauser does (_Numer. Math._ 9, 1, 1966). The matrix is first scaled by a
power of two, so no square overflows. Sweeps repeat until every off-diagonal
`hi` is below `eps²` times the largest entry, at most `6 + ceil(log2 n)` of
them; random matrices need 5 to 7. The eigenvalues come out ascending, each
within the backward error of the exact ones (Weyl). The derivative is JAX's
first-order perturbation formula, so it is infinite for repeated eigenvalues,
as in JAX, and not defined with `subset_by_index`.

### Accuracy of the functions

| Function                | Accuracy                                                                                                 | Range                                                                                                                                                                                                                                                                                    |
| ----------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exp`, `expm1`, `log1p` | a few `u²` (about `1e-14` relative for float32 components, `1e-31` for float64) on well-scaled arguments | results near the bottom of the range lose `lo` to underflow                                                                                                                                                                                                                              |
| `log`, `log2`           | a few `u²`                                                                                               | the whole range: it reduces by the exponent first                                                                                                                                                                                                                                        |
| `sin`, `cos`            | a few `u²`                                                                                               | up to a magnitude of about `2**(p-2)` (about `4e6` for float32 components, `2e15` for float64); beyond that, the plain component-precision value with `lo = 0`. Near a zero (`x` close to a multiple of `pi/2`) the error stays about `u²` in absolute terms but grows in relative terms |

`log2` is accurate from JAX 0.12, where it is a primitive of its own; on JAX
0.10, `jnp.log2` divides by a rounded `ln 2`. `jnp.log10` and `jnp.deg2rad` run,
but only at the precision of the constant they use; see
[How to keep constants at double-word precision](../how-to/keep-constants-exact.md).

### Not yet supported

- Other transcendental functions: `tan`, `tanh`, `pow` with a non-integer
  exponent, and so on. Each needs its own double-word algorithm.
- Scatter with another combiner: `.at[].mul`, `.at[].max`, `.at[].apply`, and so
  on.
- `jax.checkpoint`.
- `jnp.linalg.norm` with `ord=2`, `ord=-2` or `ord='nuc'` on matrices: they
  need an SVD.
- `jax.jacfwd`, `jax.jacrev` and `jax.hessian`.
- `eqx.filter_jit`: use `jax.jit`.
- `jax.grad` of `jnp.expm1` _inside_ `quaxify` uses JAX's own rule, which
  cancels for `x` far below zero. Take the gradient outside `quaxify` for dwax's
  rule.

### `vmap`

Inside `quaxify`, ordinary `in_axes` work. Outside it, each `DoubleWord`
argument and output needs `dwax.MAPPED`; see
[How to `vmap` a function of `DoubleWord`s](../how-to/vmap-a-doubleword-function.md).

## `dwax.pair`

The [`dwax.pair`](api/pair.md) functions run the same algorithms as the
`DoubleWord` operations above, with the same accuracy. Each takes `Pair`s, and
the binary ones also take plain arrays and Python numbers as one operand.

| `DoubleWord` operation                   | `dwax.pair` function                   |
| ---------------------------------------- | -------------------------------------- |
| `+`, `-`, `*`, `/`, unary `-`            | `add`, `sub`, `mul`, `div`, `neg`      |
| `sqrt`, `square`, `x ** n` (integer `n`) | `sqrt`, `square`, `integer_pow`        |
| `abs`, `sign`, `maximum`, `minimum`      | `abs`, `sign`, `maximum`, `minimum`    |
| `exp`, `expm1`, `log`, `log1p`, `log2`   | `exp`, `expm1`, `log`, `log1p`, `log2` |
| `sin`, `cos`, `floor`, `ceil`            | `sin`, `cos`, `floor`, `ceil`          |
| `<`, `<=`, `>`, `>=`, `==`, `!=`         | `lt`, `le`, `gt`, `ge`, `eq`, `ne`     |
| `jnp.where`                              | `where`                                |
| `jnp.sum`                                | `sum`                                  |
| `@`, `jnp.matmul`, `lax.dot_general`     | `matmul`, `dot_general`                |
| `DoubleWord.from_numpy`, `.to_numpy()`   | `from_float`, `to_numpy`               |

Structural operations (reshape, slicing, `concatenate`, ...) have no `dwax.pair`
function: apply the `jax.numpy` one to `hi` and to `lo`. `pair.log2` holds
`1 / ln 2` to double-word precision on every JAX version. `clip`, `mean` and
`var` have no function of their own; build them from `maximum`, `minimum`, `sum`
and `div`.

Under `jax.grad`, `dwax.pair` code is differentiated as two independent floats,
so gradients are only as accurate as the component dtype.

## `DoubleInt`

| Kind        | Operations                                                                                                                             |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Arithmetic  | `+`, `-`, `*`, `//`, `%`, `lax.div`, `lax.rem`, integer powers, `abs`, `sign`, `maximum`, `minimum`, `clip`                            |
| Comparisons | the six comparisons                                                                                                                    |
| Bits        | the bitwise operations and shifts, `population_count`, `clz`                                                                           |
| Reductions  | `sum`, `prod`, `max`, `min`, `argmax`, `argmin`, `jnp.bitwise_xor.reduce`, the cumulative reductions, `sort`, `argsort`, `dot_general` |
| Structure   | the `DoubleWord` structural operations, plus array indexing (gather) and `.at[].set` (scatter)                                         |
| Conversion  | `astype`. With x64 off, `astype(jnp.float32)` gives a `DoubleWord`                                                                     |

Words of int8, int16, int32 and int64 (an int128, with x64) are supported.

### Not yet supported

- Scatter with a combiner: `.at[].add`, `.at[].max`, `.at[].apply`, and so on.
- The `lax` integer primitives not listed above.

Each raises rather than truncating to a word; see
[Errors and warnings](errors.md#doubleint).

### The dtype a `DoubleInt` reports

JAX sees one dtype for the pair. It is twice the word width where JAX has that
dtype, and int32 where it would be int64 with `jax_enable_x64` off.

| Words | Reported, x64 off         | Reported, x64 on |
| ----- | ------------------------- | ---------------- |
| int8  | int16                     | int16            |
| int16 | int32                     | int32            |
| int32 | int32                     | int64            |
| int64 | not allowed (`TypeError`) | int64            |

[Sharp bits](../explanation/sharp-bits.md#double-word-integers) explains what
follows from this, and what `DoubleInt` operations cost.
