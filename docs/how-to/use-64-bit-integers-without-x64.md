# How to use 64-bit integers without x64

Use `dwax.DoubleInt` when you need int64 arithmetic with `jax_enable_x64` off,
or on hardware without fast 64-bit integers. Two int32 words make one int64, and
arithmetic on it is exact and wraps like any int64.

## Build the value outside `quaxify`

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

import dwax

x = dwax.DoubleInt.from_numpy(np.array([2**40, -3, 7]))  # int32 words
```

Build wide constants the same way. With x64 off, a Python integer in `x + c`
must fit in an int32 before dwax sees it.

## Run your function under `quaxify`

```python
y = jax.jit(quax.quaxify(lambda x: (x * 3 + 1) // 2))(x)
print(repr(y.to_numpy()))  # array([1649267441664,            -4,            11])
```

`to_numpy` leaves the type and returns the full-width values.
[Supported operations](../reference/supported.md#doubleint) lists what runs.

## Keep `jnp.sum` and `jnp.prod` on the pair

For int8 and int16 words, pass the value's own dtype. Otherwise `jnp` widens it
to the default integer, which turns the `DoubleInt` into a plain array first:

```python
total = jax.jit(quax.quaxify(lambda x: jnp.sum(x, dtype=x.dtype)))(x)
print(repr(total.to_numpy()))  # np.int64(1099511627780)
```

## Start a loop carry as a `DoubleInt`

A `scan`, `fori_loop` or `while_loop` carry has one type throughout, so start it
as one. `jnp.zeros_like(x)` is a plain array and gives a carry mismatch; use
`DoubleInt.from_int(jnp.zeros(n, jnp.int32))`, or `x * 0` inside `quaxify`:

```python
def step(carry, v):
    return carry + v, None


zero = dwax.DoubleInt.from_int(jnp.zeros(3, jnp.int32))
out, _ = quax.quaxify(lambda z, x: jax.lax.scan(step, z, jnp.stack([x, x])))(zero, x)
print(repr(out.to_numpy()))  # array([2199023255552,            -6,            14])
```

## Convert to and from a float

Inside `quaxify`, use `astype`. With x64 off, `astype(jnp.float32)` gives a
`DoubleWord`, so the result keeps about 48 bits:

```python
half = quax.quaxify(lambda x: x.astype(jnp.float32) * 0.5)(x)
print(type(half).__name__)  # DoubleWord
```

To go back to an integer at full width, call `DoubleInt.from_doubleword` outside
`quaxify` (under `jax.jit` is fine). It truncates toward zero, or floors with
`rounding="floor"`:

```python
back = dwax.DoubleInt.from_doubleword(half)
print(repr(back.to_numpy()))  # array([549755813888,           -1,            3])
```

A `DoubleWord` converted with `astype(int)` rounds to a plain integer instead.

## See also

[Sharp bits: double-word integers](../explanation/sharp-bits.md#double-word-integers)
explains the dtype a `DoubleInt` reports and what its operations cost.
