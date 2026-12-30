# Supported operations

What runs on a `DoubleWord` and on a `DoubleInt` under `quax.quaxify`, what
raises, and the [`dwax.pair`](#dwaxpair) function for each `DoubleWord`
operation. A `jax.lax` primitive without a dwax rule raises rather than rounding
to the component dtype; [Errors and warnings](errors.md) has the message. Some
JAX functions built from supported primitives
[lose precision without an error](#accuracy-of-the-functions).

## `DoubleWord`

| Kind        | Operations                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arithmetic  | `+`, `-`, `*`, `/`, `sqrt`, `square`, integer powers, `pow` (`x ** y`), `abs`, `sign`, `maximum`, `minimum`, `jnp.polyval`                                                                                                                                                                                                                                                                                                                                                                        |
| Functions   | `exp`, `exp2`, `expm1`, `log`, `log1p`, `log2`, `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`, `cbrt`, `lax.rsqrt`, `erf`, `erfc`, `erfinv`, `gammaln`, `digamma`, `jax.nn.sigmoid` (`lax.logistic`), `fmod`, `mod` (`%`), `//` (a few `u²`), `floor`, `ceil`, `trunc`, `round`, `rint`, `clip` (exact)                                                                                                                   |
| Comparisons | `<`, `<=`, `>`, `>=`, `==`, `!=` and the total orders `lax.lt_to_p`, `lax.le_to_p`, `lax.eq_to_p` (exact), so `searchsorted`, `digitize`, `histogram` and `interp`                                                                                                                                                                                                                                                                                                                                |
| Reductions  | `sum` and `prod` (pairwise), `mean`, `var`, `max`, `min`, `argmax`, `argmin` (exact), `cumsum` and `cumprod` (pairwise), `cummax` and `cummin` (exact), `sort` and `argsort` (exact, ordered by both words), so `median` and `quantile`, `lax.top_k` (exact, by a full sort), `dot_general`, so `@`, `jnp.dot`, `jnp.einsum`, and `lax.conv_general_dilated`, so `jnp.convolve`, `jnp.correlate` and `jax.scipy.linalg.toeplitz`                                                                  |
| Matrices    | `jnp.linalg.cholesky`, `lax.linalg.triangular_solve`, `jax.scipy.linalg.solve_triangular`, `cho_factor` and `cho_solve`, `lax.linalg.lu`, `lu_factor` and `lu_solve`, `jnp.linalg.solve`, `inv`, `det` and `slogdet`, `jnp.linalg.eigh` and `eigvalsh`, `jax.scipy.linalg.eigh`, `lax.linalg.eigh` ([accuracy](#linear-algebra)), `jnp.linalg.norm` (except a matrix norm that needs singular values), `jnp.cross`, `jax.scipy.linalg.block_diag`, `jax.scipy.sparse.linalg.bicgstab` and `gmres` |
| Structure   | reshape, transpose, broadcast, slicing, `pad`, `dynamic_slice`, `dynamic_update_slice`, `where`, `concatenate`, `stack`, `split`, `unstack`, `squeeze`, `flip`, `astype`, `jax.device_put`, array indexing (gather, exact), `.at[].set`, and `.at[].add`, `.subtract`, `.multiply`, `.divide`, `.power`, `.max`, `.min` and `.apply` (scatter; updates to one index are combined as a pairwise tree), so `jax.ops.segment_sum`, `segment_prod`, `segment_max` and `segment_min`                   |
| Transforms  | `jit`, `vmap`, `grad` and `vjp` (either order), `jvp`, `scan`, `cond`, `while_loop`, `fori_loop`, `stop_gradient`, and `checkpoint`, `jacfwd`, `jacrev`, `hessian` and `eqx.filter_jit` ([with limits](#transforms))                                                                                                                                                                                                                                                                              |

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
| any                  | a complex dtype                           | raises a `TypeError`                           |

Half-precision components stay double-word because `jnp.sum`, `jnp.mean` and
`jnp.var` cast half-precision input to float32 and back. Use `.to_hi()` to leave
the type on purpose.

### Accuracy of the functions

| Function                          | Accuracy                                                                                                 | Range                                                                                                                                                                                                                                                                                    |
| --------------------------------- | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `exp`, `expm1`, `log1p`           | a few `u²` (about `1e-14` relative for float32 components, `1e-31` for float64) on well-scaled arguments | results near the bottom of the range lose `lo` to underflow                                                                                                                                                                                                                              |
| `logistic`                        | a few `u²`                                                                                               | the whole range: `exp(-abs(x))` cannot overflow. As for `exp`, results near the bottom of the range lose `lo` to underflow                                                                                                                                                               |
| `pow`                             | about `(few + abs(y ln x)) u²`: `exp` turns the absolute error of `y ln x` into relative error           | a negative `x` needs an integer `y` (NaN otherwise, as in `jax.lax.pow`); `x ** 0` is 1                                                                                                                                                                                                  |
| `exp2`                            | a few `u²`, with no growth for large arguments; exact at integers                                        | as for `exp`                                                                                                                                                                                                                                                                             |
| `log`, `log2`                     | a few `u²`                                                                                               | the whole range: it reduces by the exponent first                                                                                                                                                                                                                                        |
| `sin`, `cos`                      | a few `u²`                                                                                               | up to a magnitude of about `2**(p-2)` (about `4e6` for float32 components, `2e15` for float64); beyond that, the plain component-precision value with `lo = 0`. Near a zero (`x` close to a multiple of `pi/2`) the error stays about `u²` in absolute terms but grows in relative terms |
| `tan`                             | a few `u²`                                                                                               | as `sin` and `cos`                                                                                                                                                                                                                                                                       |
| `arcsin`, `arccos`, `arctanh`     | a few `u²`                                                                                               | `[-1, 1]`, NaN outside. The edge is decided by both words: a value just inside 1 whose `hi` is 1 is still in range                                                                                                                                                                       |
| `arctan`, `arctan2`               | a few `u²`                                                                                               | the whole range; infinities and signed zeros give multiples of `pi/4` to both words                                                                                                                                                                                                      |
| `sinh`, `cosh`, `tanh`, `arcsinh` | a few `u²`, near 0 included                                                                              | the whole range                                                                                                                                                                                                                                                                          |
| `arccosh`                         | a few `u²`, near 1 included                                                                              | `x >= 1`, NaN below                                                                                                                                                                                                                                                                      |
| `cbrt`, `rsqrt`                   | a few `u²`                                                                                               | the whole range                                                                                                                                                                                                                                                                          |
| `fmod`, `mod`                     | a few `u²` times the divisor                                                                             | while the quotient is below about `2**(p-2)`, as for `sin`; beyond that, the plain component-precision value with `lo = 0`                                                                                                                                                               |
| `erf`, `erfc`                     | a few `u²`                                                                                               | the whole line: `erf` keeps its relative accuracy near 0, and `erfc` in its tail until the result nears `tiny / u²` (about `3e-24` for float32 components, `x` near 7; `2e-276` for float64, `x` near 25), below which `lo` underflows as for `exp`                                      |
| `erfinv`                          | a few `u²`, near 0 and near 1 included                                                                   | `[-1, 1]`, NaN outside. A value whose `hi` is 1 is still in range if `lo` puts it inside, down to `1 - abs(x)` near `3e-24` for float32 components and `2e-276` for float64, below which the accuracy falls to component precision                                                       |
| `gammaln`                         | a few `u²` for `x > -1/2`, near its zeros at 1 and 2 included                                            | the whole line, infinite at 0 and the negative integers. Below `-1/2` the error is relative to the larger of the result and 1, as the zeros there are not representable                                                                                                                  |
| `digamma`                         | a few `u²` times the larger of the result and 1                                                          | the whole line, NaN at the negative integers. Its zeros, near 1.46 and between the negative integers, are not representable                                                                                                                                                              |

`log2` is accurate from JAX 0.12, where it is a primitive of its own; on JAX
0.10, `jnp.log2` divides by a rounded `ln 2`. `jnp.log10` and `jnp.deg2rad` run,
but only at the precision of the constant they use; see
[How to keep constants at double-word precision](../how-to/keep-constants-exact.md).
The same holds for `jnp.linalg.norm` of a vector with an `ord` whose reciprocal
is rounded, such as 3: JAX takes the root as a power of the rounded `1/ord`.

JAX builds many other functions from constants or polynomial coefficients of its
own, rounded to the dtype the `DoubleWord` reports. These run without an error,
but the result is at best good to about the component precision. (With float32
components and x64 on, the reported dtype is float64, and most of them lose
little.) Among them are these. `r` is `jnp.sqrt` of a `DoubleWord` 2, and `pi`
is a `DoubleWord`:

| Function                                                     | In double-word precision instead                                                                                                                                |
| ------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `jax.scipy.special.ndtr(x)`                                  | `erfc(-x / r) / 2`                                                                                                                                              |
| `jax.scipy.special.log_ndtr(x)`                              | `log1p(-erfc(x / r) / 2)` for `x > 0`. Below, `log(erfc(-x / r) / 2)`, down to `x` about -9 (float32 components) or -35 (float64), where `erfc` nears underflow |
| `jnp.linspace(a, b, n)`                                      | `a + (b - a) * jnp.arange(n) / (n - 1)`, for `n > 1`                                                                                                            |
| `jax.scipy.special.ndtri(p)`                                 | `r * erfinv(2 * p - 1)`, for `p` not close to 0                                                                                                                 |
| `jax.nn.gelu(x, approximate=False)`                          | `x * erfc(-x / r) / 2`                                                                                                                                          |
| `jnp.sinc(x)`                                                | `sin(pi * x) / (pi * x)`, for `x != 0`                                                                                                                          |
| `jax.scipy.special.betaln(a, b)`, if `a` or `b` is 8 or more | `gammaln(a) + gammaln(b) - gammaln(a + b)`, for `a` and `b` not very large                                                                                      |
| `jax.scipy.special.expi`, `exp1`                             | none                                                                                                                                                            |
| `jax.scipy.special.spence`                                   | none                                                                                                                                                            |

From JAX 0.12, `ndtr`, `log_ndtr`, `ndtri` and `betaln` split their argument by
its bits, so they raise instead.
[How to keep constants at double-word precision](../how-to/keep-constants-exact.md#replace-functions-that-hide-a-constant)
shows `ndtr` as an example.

### Linear algebra

The matrix functions take one matrix or a stack of them. With `n` the size of
the matrix (its shorter side, for LU) and `u` the unit roundoff of the component
dtype, the tests check these bounds element by element:

| Operation        | Result                             | Bound                             |
| ---------------- | ---------------------------------- | --------------------------------- |
| Cholesky         | `L Lᵀ = A + E`                     | `abs(E) <= 8 n u² abs(L) abs(Lᵀ)` |
| LU               | `P A = L U + E`                    | `abs(E) <= 8 n u² abs(L) abs(U)`  |
| Eigh             | `A V = V Λ + E`                    | `abs(E) <= 8 n u² max(abs(Λ))`    |
| Eigh             | `Vᵀ V = I + F`                     | `abs(F) <= 16 n u²`               |
| Triangular solve | `T x = b + e`, for any side of `T` | `abs(e) <= 8 n u² abs(T) abs(x)`  |

The error of the factor or of a solution is larger by up to the condition number
of the matrix, as in any precision. A float32 `DoubleWord` therefore solves
systems that are singular to float32: about `14 - log10(κ)` digits are right for
a condition number `κ`.

- A matrix that is not positive definite gives a Cholesky factor of NaNs, and a
  zero on the diagonal of a triangular matrix divides by zero. Neither raises.
- Like other results near the bottom of the range, these lose `lo` to underflow:
  for float32 components, when the entries of `A`, `b`, the factor or the
  solution, or a product of two of them, are below about `1e-24`. A pivot above
  about `8e37` can give a solution that is 0 or wrong. Plain JAX fails there
  too.
- With float16 or bfloat16 components, the factorisations raise a `TypeError`
  from JAX 0.12, as they do there for a plain array. On older JAX, and in
  `dwax.pair`, `eigh` of a finite float16 matrix can give NaNs, because the
  squares of small entries underflow.
- `solve` and `lu_factor` need their matrix as a `DoubleWord`, even when the
  right-hand side is one: JAX factors a plain matrix in plain precision, and the
  solution is then no better than that, without an error. Pass `DoubleWord(a)`.
  The same holds for the `b` of `jax.scipy.linalg.eigh(a, b)`, which newer JAX
  accepts.
- LU picks its pivots by `hi`. They can differ from the ones JAX picks for the
  `hi` words alone, because the updates behind them are more accurate.
- A pivot of exactly zero gives determinant 0, and `solve` then divides by zero.
  Rounding can leave a tiny pivot in a singular matrix instead, as in JAX: the
  determinant is then tiny, and the solution is large and meaningless.
- `det` of a matrix up to 3x3 does not use LU. Older JAX, such as 0.10, adds up
  products of the entries instead, and the relative error of a 3x3 one can then
  grow like `κ²` instead of `κ`. `slogdet` uses LU from 3x3 up.
- `eigh` keeps these bounds for repeated, clustered and graded eigenvalues. Each
  eigenvalue is then good to a small multiple of `n u² max(abs(Λ))`, so a small
  one next to a large one has fewer correct digits. The error of an eigenvector
  is about that divided by the gap to the nearest other eigenvalue. A matrix
  that is not finite, or that has not converged after 100 sweeps, gives NaNs.
  `lax.linalg.eigh` always uses the Jacobi method and always sorts, whatever
  `implementation` and `sort_eigenvalues` say.
- Where eigenvalues repeat, the derivative of an eigenvector and the second
  derivative of an eigenvalue are infinite or NaN, as in JAX. There is no
  derivative of a part of the spectrum (`subset_by_index`).
- With `hermitian=True`, `jnp.linalg.svd`, `matrix_rank` and `pinv` run through
  `eigh`. `matrix_rank` and `pinv` drop eigenvalues smaller in size than a
  cut-off. JAX's default cut-off does not suit double-word precision, so the
  rank and the `pinv` can come out wrong. Pass one of your own: for an `n` by
  `n` matrix, `tol = 10 * n * jnp.finfo(x.component_dtype).eps**2` in
  `pinv(x, rtol=tol, hermitian=True)`. `matrix_rank` compares its `rtol` with
  the singular values as they are, so multiply `tol` by the largest one there.
- Derivatives are JAX's own formulas in double-word arithmetic, inside and
  outside `quaxify`, with three exceptions outside it:
  - The derivatives of `solve` and `inv`, of `jnp.linalg` and
    `jax.scipy.linalg`, raise. Use `lu_factor` and `lu_solve`, or `cho_solve`.
  - Those of `slogdet` raise for 1x1 and 2x2 matrices, and from the second
    derivative on for larger ones. Take them inside `quaxify`.
  - Those of `cg`, `bicgstab` and `gmres` raise. Take them inside `quaxify`.
- The `tol` of `cg`, `bicgstab` and `gmres` is `1e-5` by default, so pass a
  smaller one. `gmres` can stop before it reaches `tol`, without an error, so
  check the residual.
- The loops take one column, row or rotation at a time, not in blocks as LAPACK
  does, so these are meant for small and medium matrices.

### Not yet supported

- In `jnp.linalg` and `jax.scipy.linalg`, among others: `qr`, `eig`, `svd` and
  `pinv` (except with `hermitian=True`), `lstsq`, `expm`, and the matrix norms
  with `ord=2`, `ord=-2` and `ord="nuc"`.
- Complex numbers: `astype(complex)`, `x * 1j`, and functions that work in
  complex arithmetic, such as `jax.scipy.linalg.sqrtm`.
- Other special functions: the Bessel functions, `betainc`, `gammainc` and so
  on. Each needs its own double-word algorithm. `jax.scipy.special.gamma` splits
  `x` by its bits, so it raises too, as does `factorial` from JAX 0.12: for
  positive `x`, use `jnp.exp(gammaln(x))`.
- `jnp.histogram`, `histogram2d` and `histogramdd` with a number of bins, for
  close values: JAX makes the edges with `jnp.linspace`, whose steps are plain
  numbers of the dtype the `DoubleWord` reports. So the edges are good to about
  `u`. Pass the edges as a `DoubleWord` instead. For `n` bins from `a` to `b`,
  they are `jnp.append(a + (b - a) * jnp.arange(n) / n, b)`. The last two with
  `density=True` also need `DoubleWord` weights, or the result is good to about
  `u`. Neither applies to float32 components with x64 on.
- The options `preferred_element_type` and `out_sharding` of a convolution. A
  convolution copies out every window before it sums, so it is meant for short
  kernels.
- `jax.scipy.sparse.linalg.cg` from JAX 0.12.1, where it splits numbers by their
  bits.
- `polygamma(m, x)` for `m` above 1, and so the third derivative of `gammaln`.
- `jax.grad` of `.at[].apply` _inside_ `quaxify`: JAX has no rule for it. Taking
  the gradient outside `quaxify` works when no index can repeat (a slice, one
  index, or `unique_indices=True`).
- `jax.grad` _inside_ `quaxify` of a `lax.cond` raises
  `RuntimeError: No dwax rule for this primitive` if a branch has a plain
  gradient, such as the zeros of an input it does not use. Take the gradient
  outside `quaxify`.
- `jax.grad` of `jnp.expm1` _inside_ `quaxify` uses JAX's own rule, which
  cancels for `x` far below zero. Take the gradient outside `quaxify` for dwax's
  rule.
- `jax.grad` of `jnp.exp2`, `jnp.cbrt` and `erfinv` _inside_ `quaxify` uses
  JAX's own rules, whose `ln 2`, `1/3` and `sqrt(pi)/2` are rounded to the dtype
  the `DoubleWord` reports, so with x64 off that gradient is good to about `u`.
  `jnp.tanh`'s is `1 - tanh(x)**2`, which cancels for large `abs(x)`. Taking the
  gradient outside `quaxify` uses dwax's rules, which do neither.
- `jax.grad` of `erf` and `erfc` _inside_ `quaxify` uses JAX's own rule. From
  JAX 0.12 that rule splits `x` by its bits, so it raises
  `RuntimeError: No dwax rule for this primitive`; on earlier versions its
  `2/sqrt(pi)` is rounded to the component dtype, so that gradient is good to
  about `u`. Taking the gradient outside,
  `jax.grad(lambda x: quaxify(f)(x).hi)`, uses dwax's rule on every version and
  keeps `u²`.

### Transforms

`jax.checkpoint`, `jax.jacfwd`, `jax.jacrev`, `jax.hessian` and `eqx.filter_jit`
all work inside `quaxify`, as in `quaxify(jax.hessian(f))`. The one exception is
the gradient of a `checkpoint` around a `scan`, which needs JAX 0.12.2. Outside
`quaxify`:

| Transform                     | Outside `quaxify`, as in `jax.hessian(quaxify(f))`                                                                                                                         |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `checkpoint`                  | From JAX 0.12.1. Older versions of JAX lose the type of a `DoubleWord` argument                                                                                            |
| `jacfwd`, `jacrev`, `hessian` | Only of a function that takes and returns plain arrays, with `DoubleWord`s in between, and no `cond` or `scan` over a `DoubleWord`. `jacfwd` and `hessian` need JAX 0.12.2 |
| `eqx.filter_jit`              | No: Equinox takes a `DoubleWord` for a static argument, and the error says so. Use `jax.jit`, or put `filter_jit` inside                                                   |

JAX starts a derivative from plain ones and zeros. Until these meet a
`DoubleWord`, arithmetic on them has only component precision. The derivative of
`jnp.mean(x)` is then `1/n` rounded to a float32, and `jax.jacfwd` of a function
that starts with `jnp.mean(x)` or `jnp.var(x)` is good to about `u`. Multiply by
a `DoubleWord` one to keep `u²`, before the function for `jacfwd` and after it
for `grad` and `jacrev`:

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

from dwax import DoubleWord

x = DoubleWord.from_numpy(np.linspace(0.3, 1.7, 6))
one = DoubleWord.from_numpy(1.0)

g = quax.quaxify(lambda x, one: jax.grad(lambda x: jnp.mean(x) * one)(x))(x, one)
print(abs(g.to_numpy() - 1 / 6).max() < 1e-15)  # True
```

Outside `jit`, the gradient of a function that moves a `DoubleWord` to another
device with `jax.device_put` can stay on that device, or raise an error about
incompatible devices. Pass the device it comes from as `src`.

### `vmap`

Inside `quaxify`, ordinary `in_axes` work. Outside it, each `DoubleWord`
argument and output needs `dwax.MAPPED`; see
[How to `vmap` a function of `DoubleWord`s](../how-to/vmap-a-doubleword-function.md).

## `dwax.pair`

The [`dwax.pair`](api/pair.md) functions run the same algorithms as the
`DoubleWord` operations above, with the same accuracy. Each takes `Pair`s, and
the binary ones also take plain arrays and Python numbers as one operand.

| `DoubleWord` operation                             | `dwax.pair` function                   |
| -------------------------------------------------- | -------------------------------------- |
| `+`, `-`, `*`, `/`, unary `-`                      | `add`, `sub`, `mul`, `div`, `neg`      |
| `sqrt`, `square`, `x ** n` (integer `n`)           | `sqrt`, `square`, `integer_pow`        |
| `x ** y`, `jnp.power`, `lax.pow`                   | `pow`                                  |
| `abs`, `sign`, `maximum`, `minimum`, `jnp.polyval` | `abs`, `sign`, `maximum`, `minimum`    |
| `exp`, `expm1`, `log`, `log1p`, `log2`             | `exp`, `expm1`, `log`, `log1p`, `log2` |
| `jnp.exp2`, `jnp.cbrt`, `lax.rsqrt`                | `exp2`, `cbrt`, `rsqrt`                |
| `sin`, `cos`, `tan`                                | `sin`, `cos`, `tan`                    |
| `arcsin`, `arccos`, `arctan`, `arctan2`            | `asin`, `acos`, `atan`, `atan2`        |
| `sinh`, `cosh`, `tanh`                             | `sinh`, `cosh`, `tanh`                 |
| `arcsinh`, `arccosh`, `arctanh`                    | `asinh`, `acosh`, `atanh`              |
| `jnp.fmod`, `lax.rem`                              | `rem`                                  |
| `floor`, `ceil`, `jnp.round`, `jnp.rint`           | `floor`, `ceil`, `rint`                |
| `jax.nn.sigmoid` (`lax.logistic`)                  | `logistic`                             |
| `jax.scipy.special.erf`, `erfc`                    | `erf`, `erfc`                          |
| `jax.scipy.special.erfinv`, `gammaln`, `digamma`   | `erfinv`, `gammaln`, `digamma`         |
| `<`, `<=`, `>`, `>=`, `==`, `!=`                   | `lt`, `le`, `gt`, `ge`, `eq`, `ne`     |
| `jnp.where`                                        | `where`                                |
| `jnp.sum`                                          | `sum`                                  |
| `@`, `jnp.matmul`, `lax.dot_general`               | `matmul`, `dot_general`                |
| `lax.linalg.cholesky`, `lu`, `triangular_solve`    | `cholesky`, `lu`, `triangular_solve`   |
| `jnp.linalg.eigh`                                  | `eigh`                                 |
| `DoubleWord.from_numpy`, `.to_numpy()`             | `from_float`, `to_numpy`               |

Structural operations (reshape, slicing, `concatenate`, ...) have no `dwax.pair`
function: apply the `jax.numpy` one to `hi` and to `lo`. `pair.log2` holds
`1 / ln 2` to double-word precision on every JAX version. `clip`, `mean`, `var`
and `prod` have no function of their own; build them from `maximum`, `minimum`,
`sum`, `mul` and `div`.

Under `jax.grad`, `dwax.pair` code is differentiated in plain floats of the
component dtype, so gradients are only as accurate as that dtype.

## `DoubleInt`

| Kind        | Operations                                                                                                                                                                                                                                                  |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arithmetic  | `+`, `-`, `*`, `//`, `%`, `lax.div`, `lax.rem`, integer powers, `abs`, `sign`, `maximum`, `minimum`, `clip`                                                                                                                                                 |
| Comparisons | the six comparisons and the total orders, so `searchsorted` and `digitize`                                                                                                                                                                                  |
| Bits        | the bitwise operations and shifts, `population_count`, `clz`                                                                                                                                                                                                |
| Reductions  | `sum`, `prod`, `max`, `min`, `argmax`, `argmin`, `jnp.bitwise_xor.reduce`, the cumulative reductions, `sort`, `argsort`, `dot_general`                                                                                                                      |
| Structure   | the `DoubleWord` structural operations, plus array indexing (gather), and `.at[].set`, `.add`, `.subtract`, `.multiply`, `.max`, `.min` and `.apply` (scatter; exact, with repeated indices too), so `jax.ops.segment_sum` and the other segment reductions |
| Conversion  | `astype`. With x64 off, `astype(jnp.float32)` gives a `DoubleWord`                                                                                                                                                                                          |

Words of int8, int16, int32 and int64 (an int128, with x64) are supported.

### Not yet supported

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
