# How to make a `DoubleWord` from your data

`DoubleWord.from_` takes whatever you have and dispatches (with `plum`) on its
type.

## From float64 data

```python
import jax
import jax.numpy as jnp
import numpy as np

from dwax import DoubleWord

x = DoubleWord.from_(np.array([0.1, 1 / 3]))  # two float32s per number
print(x.component_dtype)  # float32
print(np.abs(x.to_numpy() - [0.1, 1 / 3]).max() < 1e-15)  # True
```

The default component dtype is float32: `hi` is the value rounded to float32,
and `lo` holds most of what that rounding dropped (about 48 of float64's 53 bits
survive). Pass `dtype=jnp.float64` for double-double, which needs
`jax_enable_x64`.

## Inside `jax.jit`

`DoubleWord.from_numpy` works only on host values. `DoubleWord.from_` also
splits a JAX float64 array on device, so it works on tracers:

```python
with jax.enable_x64(True):
    data = jnp.linspace(0.5, 2.0, 5)  # float64 on device

    @jax.jit
    def make(data):
        return DoubleWord.from_(data)

    x = make(data)
    print(x.component_dtype)  # float32
```

## Everything `from_` accepts

| Call                                | Gives                                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------------------------- |
| `DoubleWord.from_(v, dtype=...)`    | `v` (NumPy, Python, list, or JAX array) split into two words of `dtype` (float32 by default) |
| `DoubleWord.from_(q, dtype=...)`    | a `fractions.Fraction` or `decimal.Decimal`, rounded exactly to two words                    |
| `DoubleWord.from_(hi, lo)`          | the pair, normalised (as `from_parts`)                                                       |
| `DoubleWord.from_(dw, dtype=...)`   | the same value, components widened or rounded to `dtype`                                     |
| `DoubleWord.from_(di, dtype=...)`   | a `DoubleInt` to double-word accuracy                                                        |
| `DoubleInt.from_(v, dtype=...)`     | integers (host or JAX) split into words of `dtype` (int32 by default)                        |
| `DoubleInt.from_(hi, lo)`           | the two words                                                                                |
| `DoubleInt.from_(dw, rounding=...)` | a `DoubleWord` rounded exactly to an integer                                                 |

A `Fraction` or a `Decimal` is the way to give a constant more digits than a
float64 holds, for float64 components especially:

```python
from decimal import Decimal
from fractions import Fraction

third = DoubleWord.from_(Fraction(1, 3))  # hi + lo is 1/3 to about 48 bits
tenth = DoubleWord.from_(Decimal("0.1"))  # 1/10, not the float64 nearest it
```

`DoubleWord.from_.methods` lists the registered methods. To accept a type of
your own, register a method. Here, a string is parsed as a `Decimal` and handed
on:

```python
from typing import Any


@DoubleWord.from_.dispatch
def from_str(
    cls: type[DoubleWord], x: str, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    return cls.from_(Decimal(x), dtype=dtype)


x = DoubleWord.from_("0.1")
print(x.component_dtype)  # float32
print(abs(x.to_numpy() - 0.1) < 1e-15)  # True
```

## With `plum.convert`

`plum.convert` goes between arrays and dwax types. From an array it runs the
same code as `from_`, with the default `dtype`:

```python
import plum

x = plum.convert(np.array([0.1, 1 / 3]), DoubleWord)  # DoubleWord.from_
y = plum.convert(x, np.ndarray)  # x.to_numpy()
z = plum.convert(x, jax.Array)  # x.to_array(); float32 here, as x64 is off
print(type(y).__name__, z.dtype)  # ndarray float32
```

The sources are JAX arrays (traced ones too), NumPy arrays, Python numbers,
lists and tuples. A `DoubleInt` converts from the same sources and to
`np.ndarray`, but not to `jax.Array`, which cannot hold its values without
64-bit JAX integers.

`plum` also converts return values: if a `plum`-dispatched function annotated
`-> jax.Array` returns a `DoubleWord`, the caller gets it rounded to one array,
without an error.
