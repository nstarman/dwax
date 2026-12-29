# How to keep constants at double-word precision

A Python constant in `x * 0.1` reaches dwax already rounded to the dtype the
`DoubleWord` reports. With float32 components and `jax_enable_x64` off, that is
float32, so the product is only float32-accurate. This guide shows how to keep
constants, and functions built on them, at full precision.

```python
import jax.numpy as jnp
import numpy as np
import quax

from dwax import DoubleWord

xs = np.linspace(1.0, 2.0, 5)
x = DoubleWord.from_numpy(xs)

rounded = quax.quaxify(lambda x: x * 0.1)(x)
print(np.max(np.abs(rounded.to_numpy() - xs * 0.1) / (xs * 0.1)))  # 1.49e-08
```

## Build the constant as a `DoubleWord`

`DoubleWord.from_numpy` splits a float64 (or wider) host value into the pair, so
pass the constant as an argument:

```python
tenth = DoubleWord.from_numpy(0.1)
exact = quax.quaxify(lambda x, c: x * c)(x, tenth)
print(np.max(np.abs(exact.to_numpy() - xs * 0.1) / (xs * 0.1)))  # 7.4e-16
```

## Replace functions that hide a constant

`jnp.log10` and `jnp.deg2rad` multiply by a constant computed in the reported
dtype, so they run without error at component precision. Write them with a
`DoubleWord` constant instead:

```python
ref = np.log10(xs[1:])

hidden = quax.quaxify(jnp.log10)(x)
print(np.max(np.abs(hidden.to_numpy()[1:] - ref) / ref))  # 2.3e-08

ln10 = DoubleWord.from_numpy(np.log(10))
explicit = quax.quaxify(lambda x, c: jnp.log(x) / c)(x, ln10)
print(np.max(np.abs(explicit.to_numpy()[1:] - ref) / ref))  # 1.9e-15
```

Use a float64 or better value of the constant: `np.log(10)` is float64. On JAX
0.10, `jnp.log2` hides a constant too, so write it the same way, with
`np.log(2)`; from JAX 0.12 it is a primitive of its own, and dwax's rule for it
is accurate.

Other JAX functions hide a constant or a polynomial in the same way;
[Supported operations](../reference/supported.md#accuracy-of-the-functions)
lists some. The normal distribution function, `jax.scipy.special.ndtr`, is one
of them (from JAX 0.12 it raises instead). Build it from `erfc`, which dwax
computes itself:

```python
from jax.scipy.special import erfc

two = DoubleWord.from_numpy(2.0)
cdf = quax.quaxify(lambda x, two: erfc(-x / jnp.sqrt(two)) / 2)(x, two)
print(cdf.to_numpy()[0])  # 0.841344746068543
```

## Pass tolerances explicitly

`jnp.finfo(x.dtype)` gives the reported dtype's tolerances, which are the
component dtype's when x64 is off:

```python
print(x.dtype, jnp.finfo(x.dtype).eps)  # float32 1.1920929e-07
```

Write tolerances as numbers for the precision you expect from the pair rather
than reading them off the dtype. With x64 on, a float32 `DoubleWord` reports
float64 instead, and `jnp.finfo` is then about 16 times tighter than the pair
achieves.

## See also

- [Sharp bits](../explanation/sharp-bits.md#the-dtype-a-doubleword-reports)
  explains which dtype a `DoubleWord` reports, and why.
