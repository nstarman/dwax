# Work with nanosecond timestamps without x64

In this tutorial we will take four nanosecond timestamps, see JAX lose them with
`jax_enable_x64` off, and then do exact 64-bit arithmetic on them with
`DoubleInt`, a pair of int32 words. We will find the gaps between them, the hour
of day of each, and the gaps in seconds, and compile it at the end.

Everything here runs on a CPU with only dwax installed (see
[Installation](../index.md#installation)). It assumes you have done
[the first tutorial](float64-accuracy-from-float32.md), or know what
`quax.quaxify` does.

## 1. Lose the timestamps in int32

A nanosecond timestamp is an int64: the number of nanoseconds since 1970. NumPy
makes four of them:

```python
import numpy as np

stamps = np.array(
    [
        "2026-03-14T09:26:53.589793238",
        "2026-03-14T09:26:54.000000001",
        "2026-03-14T17:02:11.123456789",
        "2026-03-15T00:00:00.000000000",
    ],
    dtype="datetime64[ns]",
)
ns = stamps.astype(np.int64)
print(ns[0])  # 1773480413589793238
```

JAX's default integer is int32, which holds numbers up to about `2.1e9`. Give it
the timestamps:

```python
import jax.numpy as jnp

print(jnp.asarray(ns))  # [  874637782  1284844545 -1878668523  1568735232]
```

Notice that the numbers are nothing like the timestamps, and that JAX gave no
error. It kept the low 32 bits of each and dropped the rest.

## 2. Make int32 pairs

A `DoubleInt` holds each number in two int32 words, a high one and a low one.
Build one from the int64 data:

```python
import dwax

t = dwax.DoubleInt.from_numpy(ns)
print(t.shape, t.component_dtype)  # (4,) int32
print(t.to_numpy()[0])  # 1773480413589793238
```

The shape is the data's, and each word is int32. `to_numpy` puts the two words
back together into an int64 NumPy array, and the timestamp is all there.

## 3. Find the gaps

Write the gap between neighbouring timestamps as you would for any JAX array,
wrap it in `quax.quaxify`, and call it on `t`:

```python
import quax


def gaps(t):
    return t[1:] - t[:-1]


g = quax.quaxify(gaps)(t)
print(type(g).__name__)  # DoubleInt
print(g.to_numpy())  # [     410206763 27317123456788 25068876543211]
```

The result is a `DoubleInt` too. Let's check it against NumPy's int64:

```python
print(np.array_equal(g.to_numpy(), np.diff(ns)))  # True
```

Integer arithmetic on the pairs is exact: every digit agrees, not just the
leading ones.

## 4. Divide by a wide constant

The hour of day is the timestamp divided by the nanoseconds in an hour,
`3_600_000_000_000`, modulo 24. That constant does not fit in an int32 either,
so build it as a `DoubleInt` the same way, and pass it in:

```python
hour = dwax.DoubleInt.from_numpy(np.array(3_600_000_000_000))


def hour_of_day(t, hour):
    return (t // hour) % 24


print(quax.quaxify(hour_of_day)(t, hour).to_numpy())  # [ 9  9 17  0]
```

The hours are 9, 9, 17 and 0, as in the timestamps. The small constant `24` fits
in an int32, so it can be written as a plain number.

## 5. Add up the gaps

`jnp.sum` normally widens a small integer type to the default integer. Pass the
value's own dtype to keep the sum on the pair:

```python
total = quax.quaxify(lambda g: jnp.sum(g, dtype=g.dtype))(g)
print(total.to_numpy())  # 52386410206762
print(ns[-1] - ns[0])  # 52386410206762
```

The gaps add up to the time from first to last timestamp, to the nanosecond.

## 6. Convert to seconds

Converting to a float keeps the width. With x64 off, `astype(jnp.float32)` gives
a `DoubleWord`, a pair of float32s, so we can divide by `1e9` without dropping
to seven digits:

```python
seconds = quax.quaxify(lambda g: g.astype(jnp.float32) / 1e9)(g)
print(type(seconds).__name__)  # DoubleWord
print(seconds.to_numpy())  # [4.10206763e-01 2.73171235e+04 2.50688765e+04]
```

## 7. Compile it

Put `jax.jit` outside `quax.quaxify`:

```python
import jax

fast = jax.jit(quax.quaxify(hour_of_day))
print(fast(t, hour).to_numpy())  # [ 9  9 17  0]
```

The compiled function gives the same answer.

## What we did

We saw int32 silently drop the top of nanosecond timestamps, and got exact int64
arithmetic back from pairs of int32s: differences, integer division by a wide
constant, a sum and a conversion to seconds, all with `jax_enable_x64` off and
the functions unchanged.

Where to go next:

- [How to use 64-bit integers without x64](../how-to/use-64-bit-integers-without-x64.md):
  loop carries, converting back from a `DoubleWord`, and the other patterns.
- [Supported operations](../reference/supported.md#doubleint): what else runs on
  a `DoubleInt`.
- [Sharp bits: double-word integers](../explanation/sharp-bits.md#double-word-integers):
  the dtype a `DoubleInt` reports, and what its operations cost.
