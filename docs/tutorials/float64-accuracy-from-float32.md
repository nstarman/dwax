# Get float64 accuracy from float32 pairs

In this tutorial we will sum a slowly converging series in float32, see how much
accuracy it loses, and then get the float64 answer back by running the same
function on float32 pairs. At the end we will differentiate it and compile it.

Everything here runs on a CPU with only dwax installed (see
[Installation](../index.md#installation)).

## 1. Sum a series in float32

The sum of `1/n²` for `n` from 1 to 100,000 is close to `π²/6`. First, the
reference value, computed in float64 by NumPy:

```python
import numpy as np

n = np.arange(1, 100_001, dtype=np.float64)
exact = np.sum(1 / n**2)
print(exact)  # 1.6449240668982266
```

Now the same sum in JAX's default dtype, float32:

```python
import jax
import jax.numpy as jnp


def basel(x):
    return jnp.sum(1 / x**2)


single = basel(jnp.asarray(n, dtype=jnp.float32))
print(single)  # 1.6449239
print(abs(float(single) - exact) / exact)  # 8.602126331589047e-08
```

Notice that only the first seven digits agree. That is all float32 can hold.

## 2. Make float32 pairs

A `DoubleWord` holds each number as the sum of two float32s. Build one from the
float64 data:

```python
import quax

from dwax import DoubleWord

x = DoubleWord.from_numpy(n)
print(x.shape, x.component_dtype)  # (100000,) float32
```

The shape is the data's, and each component is float32. JAX has not been asked
for float64 anywhere.

## 3. Run the same function on the pairs

Wrap `basel` in `quax.quaxify` and call it on `x`. We do not change `basel`:

```python
total = quax.quaxify(basel)(x)
print(type(total).__name__)  # DoubleWord
print(total.to_numpy())  # 1.6449240668982323
print(abs(total.to_numpy() - exact) / exact)  # 3.5096815982132545e-15
```

The result is a `DoubleWord` again, and `to_numpy` adds its two words in
float64. Notice that the error went from about `1e-7` to about `1e-15`: the same
code, on float32 components, now agrees with the float64 sum to almost every
digit.

## 4. Differentiate it

Take the gradient with respect to `x`. `jax.grad` needs a plain number to
differentiate, so we return the leading word, `.hi`:

```python
grad = jax.grad(lambda x: quax.quaxify(basel)(x).hi)(x)
print(type(grad).__name__)  # DoubleWord
print(grad.to_numpy()[:3])  # [-2.         -0.25       -0.07407407]
```

The derivative of `1/n²` is `-2/n³`, and the first three values are `-2`, `-1/4`
and `-2/27`. The gradient is a `DoubleWord` too. Let's check all 100,000 of them
against float64:

```python
print(
    np.max(np.abs(grad.to_numpy() - (-2 / n**3)) / (2 / n**3))
)  # 1.8181884352402944e-14
```

## 5. Compile it

Put `jax.jit` outside `quax.quaxify`:

```python
fast = jax.jit(quax.quaxify(basel))
print(fast(x).to_numpy())  # 1.6449240668982323
```

The compiled function gives the same answer.

## What we did

We summed a series in float32, saw it keep seven digits, and got the float64
answer by passing float32 pairs through the unchanged function. Then we
differentiated it and compiled it.

Where to go next:

- [How-to guides](../how-to/index.md): constants, float64 components, `vmap`.
- [Supported operations](../reference/supported.md): what else runs on a
  `DoubleWord`.
- [Design](../explanation/design.md): why a `DoubleWord` is a quax value around
  a hijax type.
- [Sharp bits](../explanation/sharp-bits.md): where double-word arithmetic stops
  helping.
