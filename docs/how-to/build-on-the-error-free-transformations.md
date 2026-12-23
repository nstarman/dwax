# How to build a double-word algorithm from `dwax.eft`

The error-free transformations in [`dwax.eft`](../reference/api/eft.md) return a
result and its rounding error, as two plain arrays. A `(result, error)` pair
from `two_sum` or `two_prod` is already a normalised double-word value, so you
can hand it straight to [`dwax.pair`](../reference/api/pair.md). This guide
shows how to do that, using a dot product of plain float32 arrays as the
example. It suits algorithms `dwax.pair` does not have, and inputs you do not
want to convert to pairs first.

## Turn exact products into a double-word sum

Here, `x` and `y` are plain float32 arrays, and `math.fsum` of their products in
float64 is the exact answer to compare against:

```python
import math

import jax
import jax.numpy as jnp
import numpy as np

from dwax import eft, pair

rng = np.random.default_rng(0)
x = jnp.asarray(rng.normal(size=100_000), jnp.float32)
y = jnp.asarray(rng.normal(size=100_000), jnp.float32)
exact = math.fsum(np.asarray(x, np.float64) * np.asarray(y, np.float64))
print(float(jnp.dot(x, y)) - exact)  # 4.3411623664724175e-05
```

`eft.two_prod` splits each product into its float32 value and error. Treat the
two as a `Pair` and sum it with `pair.sum`:

```python
def dot2(x, y):
    p, e = eft.two_prod(x, y)
    return pair.sum(pair.Pair(p, e))


d = jax.jit(dot2)(x, y)
print(pair.to_numpy(d) - exact)  # -6.821210263296962e-13
```

The result is a `Pair`, so it can go on into more `dwax.pair` arithmetic. If you
want one float32 at the end, take `d.hi`.

To build on `two_sum` instead, for example to add two plain arrays without
losing the low bits, do the same with its `(s, e)`:
`pair.Pair(*eft.two_sum(a, b))`.

## Pick the TwoProduct algorithm

`eft.two_prod` uses the FMA-proof `two_prod_split` by default. If you have
checked that your backend does not contract multiply-adds (see
[How to check dwax on a new backend](check-a-new-backend.md)), you can use the
cheaper exact Veltkamp product for one block of code:

```python
with eft.two_prod_algorithm("veltkamp"):
    d2 = jax.jit(dot2)(x, y)
print(pair.to_numpy(d2) - exact)  # -6.821210263296962e-13
```

To change it for the whole process, call
`eft.set_two_prod_algorithm("veltkamp")`. The choice is part of `jax.jit`'s
cache key, so a function traced under one algorithm is traced again under the
other. Do not use Veltkamp inside Triton kernels, which contract multiply-adds
by default.

## Keep XLA from undoing the algorithm

If an input can be a constant to XLA (built inside `jax.jit`, or captured from
outside it), pass it through `lax.optimization_barrier` before the first
error-free transformation. Otherwise XLA's simplifier can fold `(a + b) - a`
back to `b` and zero the error term. `dwax.pair` functions already do this for
their operands; plain `dwax.eft` calls do not.

## See also

- [`dwax.eft`](../reference/api/eft.md) for each transformation's exact
  guarantee.
- [Algorithms](../explanation/algorithms.md) for how dwax composes them into
  addition, multiplication and the elementary functions.
- [Sharp bits: compilers rewrite floating-point code](../explanation/sharp-bits.md#compilers-rewrite-floating-point-code)
  for FMA contraction and constant folding.
