# How to make a `DoubleWord` from your data

`DoubleWord.from_` takes whatever you have and dispatches (with `plum`) on its
type. For the most common case, float64 data into float32 pairs, use the
shorthand `dwax.dw32`.

## From float64 data: `dwax.dw32`

```python
import jax
import jax.numpy as jnp
import numpy as np

import dwax

x = dwax.dw32(np.array([0.1, 1 / 3]))  # two float32s per number
print(x.component_dtype)  # float32
print(np.abs(x.to_numpy() - [0.1, 1 / 3]).max() < 1e-15)  # True
```

`dwax.dw32(v)` is `DoubleWord.from_(v, dtype=jnp.float32)`: `hi` is `v` rounded
to float32, and `lo` holds most of what that rounding dropped (about 48 of
float64's 53 bits survive). `dwax.dw64` does the same with float64 components,
and needs `jax_enable_x64`.

## Inside `jax.jit`

`DoubleWord.from_numpy` works only on host values. `DoubleWord.from_` and
`dwax.dw32` also split a JAX float64 array on device, so they work on tracers:

```python
with jax.enable_x64(True):
    data = jnp.linspace(0.5, 2.0, 5)  # float64 on device

    @jax.jit
    def make(data):
        return dwax.dw32(data)

    x = make(data)
    print(x.component_dtype)  # float32
```

## Everything `from_` accepts

| Call                                | Gives                                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------------------------- |
| `DoubleWord.from_(v, dtype=...)`    | `v` (NumPy, Python, list, or JAX array) split into two words of `dtype` (float32 by default) |
| `DoubleWord.from_(hi, lo)`          | the pair, normalised (as `from_parts`)                                                       |
| `DoubleWord.from_(dw, dtype=...)`   | the same value, components widened or rounded to `dtype`                                     |
| `DoubleWord.from_(di, dtype=...)`   | a `DoubleInt` to double-word accuracy                                                        |
| `DoubleInt.from_(v, dtype=...)`     | integers (host or JAX) split into words of `dtype` (int32 by default)                        |
| `DoubleInt.from_(hi, lo)`           | the two words                                                                                |
| `DoubleInt.from_(dw, rounding=...)` | a `DoubleWord` rounded exactly to an integer                                                 |

`DoubleWord.from_.methods` lists the registered methods. To accept a type of
your own, register a method. Here, an exact `Fraction` is rounded straight to
two words:

```python
from fractions import Fraction
from typing import Any

from dwax import DoubleWord


@DoubleWord.from_.dispatch
def from_fraction(
    cls: type[DoubleWord], x: Fraction, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    hi = np.asarray(float(x), dtype)
    lo = np.asarray(float(x - Fraction(float(hi))), dtype)
    return cls.from_parts(hi, lo)


x = DoubleWord.from_(Fraction(1, 3))
print(x.component_dtype)  # float32
print(abs(x.to_numpy() - 1 / 3) < 1e-15)  # True
```
