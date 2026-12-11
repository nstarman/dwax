# Quickstart

Sum a function of a thousand numbers to float64 accuracy using float32 pairs.

```bash
pip install dwax
```

dwax needs JAX 0.10.2 or newer, and quax 0.5.0rc1 or newer.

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


y = f(x)
print(type(y).__name__)  # DoubleWord
print(y.to_numpy())  # 8510.836909011692
```

The float64 value is `8510.83690901168`: the two agree to a relative `1.5e-15`.
`quax.quaxify` is what makes the `jnp` code run on the pairs, and `jax.jit` goes
outside it.

To learn more, work through the tutorial
[Get float64 accuracy from float32 pairs](../tutorials/float64-accuracy-from-float32.md).
