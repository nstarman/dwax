# How to `vmap` a function of `DoubleWord`s

A `DoubleWord` is a hijax type, so `jax.vmap` outside `quaxify` has to be told
how it is mapped. Inside `quaxify`, nothing special is needed.

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

import dwax
from dwax import DoubleWord

x = DoubleWord.from_numpy(np.arange(12.0).reshape(3, 4))


def row_sum(row):
    return jnp.sum(row * row)
```

## Put `vmap` inside `quaxify`

If you can, map the plain function and quaxify the result. Ordinary `in_axes`
work:

```python
inside = quax.quaxify(jax.vmap(row_sum))(x)
print(inside.to_numpy())  # [ 14. 126. 366.]
```

## Put `vmap` outside `quaxify` with `dwax.MAPPED`

If the `vmap` has to be outside, for example because the quaxified function
comes from a library, pass [`dwax.MAPPED`](../reference/api/dwax.md) for every
`DoubleWord` argument and output:

```python
outside = jax.vmap(
    quax.quaxify(row_sum), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=3
)(x)
print(outside.to_numpy())  # [ 14. 126. 366.]
```

`axis_size` is needed when no plain array is mapped, because JAX cannot read a
size off a `DoubleWord`. If a plain array is mapped too, give it an ordinary
axis and leave `axis_size` out:

```python
scale = jnp.asarray([1.0, 2.0, 3.0])
mixed = jax.vmap(
    quax.quaxify(lambda r, s: jnp.sum(r) * s),
    in_axes=(dwax.MAPPED, 0),
    out_axes=dwax.MAPPED,
)(x, scale)
print(mixed.to_numpy())  # [  6.  44. 114.]
```

With the default `in_axes=0` on a `DoubleWord`, JAX raises
`ValueError: vmap was requested to map its argument along axis 0, which implies that its rank should be at least 1, but is only 0`.
