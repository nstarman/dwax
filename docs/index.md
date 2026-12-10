# dwax

`dwax` is compensated **double-word** arithmetic for
[JAX](https://docs.jax.dev). Each number is an unevaluated sum `hi + lo` of two
floats of one dtype, the _component dtype_, and error-free transformations keep
the pair accurate to about twice the precision of one component:

| Components                          | Significand | Decimal digits                                     |
| ----------------------------------- | ----------- | -------------------------------------------------- |
| float32 + float32                   | ~48 bits    | ~14                                                |
| float64 + float64 ("double-double") | ~106 bits   | ~32                                                |
| float16 + float16                   | ~22 bits    | ~6 (narrow range; see [sharp bits](sharp-bits.md)) |

It is built on [`quax`](https://github.com/nstarman/quax) and JAX's experimental
[hijax](https://docs.jax.dev) types, so the JAX code you already have
(`jnp.sum`, `x @ y`, `jnp.where`, a solver you did not write) runs on a
`DoubleWord` unchanged, under `jit`, `vmap`, `grad`, `jvp` and `scan`, and the
double-word type shows up in your jaxprs as `dw32` or `dw64`.

**When to use it.** Where float64 is missing or slow: TPUs, Apple GPUs, consumer
NVIDIA GPUs (float64 at 1/32 or 1/64 of the float32 rate). Or where float64
itself is not enough. On a CPU with native float64, float32 pairs are slower
than plain float64, so there they only make sense as a test bed.

## Installation

```bash
pip install dwax
```

`dwax` needs JAX 0.10.2 or newer, and `quax` 0.5.0rc1 or newer (for
`quax.experimental.hijax` and `quax.register(..., unwrap=)`).

## Quick start

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

from dwax import DoubleWord

# Split float64 host data into float32 (hi, lo) pairs.
x = DoubleWord.from_numpy(np.linspace(0.5, 2.0, 1000))


@jax.jit
@quax.quaxify
def f(x):
    return jnp.sum(3 * x**3 + x / (x + 1))


y = f(x)  # a DoubleWord
print(y.to_numpy())  # agrees with float64 to ~1e-15 relative
```

Three things to know straight away:

1. **Wrap with `quax.quaxify`.** It is what makes `jnp` code dispatch to the
   double-word rules. Put `jit` outside it.
2. **Gradients work in either order.** `quax.quaxify(jax.grad(f))(x)` and
   `jax.grad(lambda x: quax.quaxify(f)(x).hi)(x)` both return a `DoubleWord`
   gradient in double-word precision: the derivative rules are written in
   double-word arithmetic, not derived from the algorithm.
3. **Unsupported operations raise.** `jnp.tanh(x)` is an error, not a silent
   float32 answer. See [what is supported](#what-is-supported).

Float64 components need x64 enabled:

```python
jax.config.update("jax_enable_x64", True)
x = DoubleWord.from_numpy(np.linspace(0.5, 2.0, 10, dtype=np.longdouble), jnp.float64)
```

## What is supported

| Kind        | Operations                                                                                                                                           |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| Arithmetic  | `+`, `-`, `*`, `/`, `sqrt`, `square`, integer powers, `abs`, `sign`, `maximum`, `minimum`                                                            |
| Functions   | `exp`, `expm1`, `log`, `log1p`, `sin`, `cos` (a few `u²`), `floor`, `ceil`, `clip` (exact)                                                           |
| Comparisons | `<`, `<=`, `>`, `>=`, `==`, `!=` (exact)                                                                                                             |
| Reductions  | `sum` (pairwise), `mean`, `var`, and `dot_general`, so `@`, `jnp.dot`, `jnp.einsum`                                                                  |
| Structure   | reshape, transpose, broadcast, slicing, `pad`, `dynamic_slice`, `dynamic_update_slice`, `where`, `concatenate`, `stack`, `squeeze`, `flip`, `astype` |
| Transforms  | `jit`, `vmap`, `grad` and `vjp` (either order), `jvp`, `scan`, `cond`, `while_loop`, `fori_loop`, `stop_gradient`                                    |

Not yet supported: other transcendental functions (`tan`, `tanh`, `pow` with a
non-integer exponent, ...; each needs its own double-word algorithm),
`reduce_max`/`argmax` (so `jnp.max`), `cumsum`, indexing with arrays
(gather/scatter), `jax.checkpoint`, and `jacfwd`/`jacrev`/`hessian`.

`vmap` outside `quaxify` needs to be told how the double-word type is mapped:
`jax.vmap(quax.quaxify(f), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=n)`.
Inside `quaxify`, ordinary axes work.

## Next

- [Design](design.md): why this is a `quax` value around a hijax type rather
  than a dtype, and the algorithms used.
- [Sharp bits](sharp-bits.md): XLA's FMA contraction, dtype reporting, range,
  cost, and the experimental parts.
