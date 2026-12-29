# How to move between `DoubleWord` and `dwax.pair`

A `DoubleWord` and a [`dwax.pair.Pair`](../reference/api/pair.md) hold the same
two words, `hi` and `lo`, so converting is free: no rounding and no copy. This
guide shows how to cross between them, for example to run part of a computation
with `dwax.pair` inside a kernel or a hand-written loop, and the rest as
`jax.numpy` code on a `DoubleWord`.

## Turn a `DoubleWord` into a `Pair`

Pass its two words to `Pair`:

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

import dwax
from dwax import pair

x = dwax.DoubleWord.from_numpy(np.array([0.1, 0.2, 0.3]))
p = pair.Pair(x.hi, x.lo)
```

## Turn a `Pair` into a `DoubleWord`

Pass its two words to `DoubleWord`:

```python
q = pair.log2(p)
y = dwax.DoubleWord(q.hi, q.lo)
print(
    jax.jit(quax.quaxify(lambda y: jnp.sum(y * y)))(y).to_numpy()
)  # 19.44360582074637
```

`dwax.pair` functions return normalised pairs (`hi == fl(hi + lo)`), which is
what `DoubleWord(hi, lo)` expects. If the two arrays come from somewhere else
and may not be normalised, use `DoubleWord.from_parts(hi, lo)`, which normalises
them.

## Cross inside one compiled function

Convert outside `quax.quaxify`, where a `DoubleWord` still has its `hi` and
`lo`; inside `quax.quaxify` they are not reachable. Both conversions can sit
inside `jax.jit`:

```python
@jax.jit
def g(x):
    q = pair.log2(pair.Pair(x.hi, x.lo))
    return quax.quaxify(lambda y: jnp.sum(y * y))(dwax.DoubleWord(q.hi, q.lo))


print(g(x).to_numpy())  # 19.44360582074637
```

## If you need gradients

`jax.grad` through `dwax.pair` code differentiates `hi` and `lo` as two separate
floats, so the gradient of that part is only as accurate as the component dtype.
If the gradient must be double-word too, write that part with `DoubleWord` under
`quax.quaxify` instead. A `jax.custom_vjp` of your own on `(x.hi, x.lo)` does
not help: the cotangent of `x` is the one your rule returns for `x.hi`, and the
one for `x.lo` is ignored.
[Three layers](../explanation/design.md#three-layers-eft-pair-and-doubleword)
explains why.

## See also

- [`dwax.pair`](../reference/api/pair.md) for every function and the operands
  each accepts.
- [How to use Pallas kernels with dwax](use-pallas-kernels.md#without-quax-inside-the-kernel)
  for `dwax.pair` inside a kernel.
