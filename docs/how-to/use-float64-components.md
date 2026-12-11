# How to get more precision than float64

Use float64 components: a pair of float64s ("double-double") carries about 106
significand bits, about 32 decimal digits. This needs `jax_enable_x64`.

Turn on x64 before creating any arrays:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

Pass `jnp.float64` as the component dtype to `DoubleWord.from_numpy`:

```python
from fractions import Fraction

import jax.numpy as jnp
import numpy as np
import quax

from dwax import DoubleWord

one = DoubleWord.from_numpy(np.array([1.0]), jnp.float64)
third = quax.quaxify(lambda x: x / 3)(one)
print(third.component_dtype)  # float64
```

To check the result beyond float64, add the two words exactly, here with
`fractions.Fraction`:

```python
value = Fraction(float(third.hi[0])) + Fraction(float(third.lo[0]))
print(float(abs(value - Fraction(1, 3)) * 3))  # 3.08e-33, relative error
```

A float64 `1/3` is off by about `5.6e-17`.

To start from data more precise than float64, pass a `np.longdouble` array to
`from_numpy`; `to_numpy` returns `np.longdouble` for float64 components. On
x86-64, `np.longdouble` holds 64 significand bits, fewer than the pair, so it
cannot show the last digits.

## See also

- [Supported operations](../reference/supported.md) lists the accuracy of each
  function for float64 components.
- [Sharp bits](../explanation/sharp-bits.md#range-is-the-component-dtypes): a
  pair extends precision, not range.
