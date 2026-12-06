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

It is built on [`quax`](https://github.com/nstarman/quax), so the JAX code you
already have (`jnp.sum`, `x @ y`, `jnp.where`, a solver you did not write) runs
on a `DoubleWord` unchanged, under `jit`, `vmap`, `grad` and `scan`.

**When to use it.** Where float64 is missing or slow: TPUs, Apple GPUs, consumer
NVIDIA GPUs (float64 at 1/32 or 1/64 of the float32 rate). Or where float64
itself is not enough. On a CPU with native float64, float32 pairs are slower
than plain float64, so there they only make sense as a test bed.

## Installation

```bash
pip install dwax
```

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
2. **Gradients: `quaxify` outside `grad`.** `quax.quaxify(jax.grad(f))(x)`
   returns a `DoubleWord` gradient in double-word precision. The other order,
   `jax.grad(quax.quaxify(f))`, differentiates the algorithm and is only
   component-precision accurate.
3. **Unsupported operations raise.** `jnp.exp(x)` is an error, not a silent
   float32 answer. See [what is supported](#what-is-supported).

Float64 components need x64 enabled:

```python
jax.config.update("jax_enable_x64", True)
x = DoubleWord.from_numpy(np.linspace(0.5, 2.0, 10, dtype=np.longdouble), jnp.float64)
```

## What is supported

| Kind        | Operations                                                                                                                           |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Arithmetic  | `+`, `-`, `*`, `/`, `sqrt`, integer powers, `abs`, `sign`, `maximum`, `minimum`                                                      |
| Comparisons | `<`, `<=`, `>`, `>=`, `==`, `!=` (exact)                                                                                             |
| Reductions  | `sum` (pairwise), `mean`, and `dot_general`, so `@`, `jnp.dot`, `jnp.einsum`                                                         |
| Structure   | reshape, transpose, broadcast, slicing, `dynamic_slice`, `dynamic_update_slice`, `where`, `concatenate`, `squeeze`, `flip`, `astype` |
| Transforms  | `jit`, `vmap`, `grad` (with `quaxify` outside), `jvp`, `scan`, `cond`, `while_loop`                                                  |

Not yet supported: transcendental functions (`exp`, `log`, `sin`, ...; each
needs its own double-word algorithm), `square` (so `jnp.var`/`std`),
`reduce_max`/`argmax`, `cumsum`, indexing with arrays (gather/scatter), `pad`,
`stack`, `jax.checkpoint`, `jacfwd`/`hessian`.

## Next

- [Design](design.md): why this is a `quax` type rather than a dtype, and the
  algorithms used.
- [Sharp bits](sharp-bits.md): XLA's FMA contraction, dtype reporting, range,
  and cost.
