# Integrate an orbit with float32 pairs, by hand

In this tutorial we will integrate a planet's orbit for 20,000 steps in float32,
see it drift away from the float64 answer, and then bring it back by writing the
integrator with `dwax.pair`: double-word arithmetic on plain pairs of float32
arrays, carried through `jax.lax.scan`. At the end we will compile it.

Everything here runs on a CPU with only dwax installed (see
[Installation](../index.md#installation)).

## 1. Integrate the orbit in float64

A planet starts at `(1, 0)` with velocity `(0, 1)`, around a unit mass at the
origin, so its acceleration is `-x / |x|³`. We step it forward with leapfrog: a
half kick to the velocity, a drift of the position, another half kick. First the
reference, in float64 with NumPy:

```python
import numpy as np

dt, steps = 1e-3, 20_000


def accel64(x):
    return -x / np.linalg.norm(x) ** 3


x, v = np.array([1.0, 0.0]), np.array([0.0, 1.0])
for _ in range(steps):
    v = v + 0.5 * dt * accel64(x)
    x = x + dt * v
    v = v + 0.5 * dt * accel64(x)
exact = x
print(exact)  # [0.40808779 0.91294285]
```

## 2. Integrate it in float32

Now the same integrator in JAX's default dtype, float32, with `jax.lax.scan`
doing the loop:

```python
import jax
import jax.numpy as jnp


def step32(state, _):
    x, v = state
    v = v + 0.5 * dt * (-x / jnp.linalg.norm(x) ** 3)
    x = x + dt * v
    v = v + 0.5 * dt * (-x / jnp.linalg.norm(x) ** 3)
    return (x, v), None


start = (jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0]))
(x32, v32), _ = jax.lax.scan(step32, start, length=steps)
print(x32)  # [0.40799984 0.912979  ]
print(np.max(np.abs(np.asarray(x32) - exact)))  # 8.794839971348889e-05
```

Notice that the planet is already off by about `1e-4` after 20,000 steps. Each
step rounds to float32's seven digits, and the rounding errors pile up.

## 3. Make float32 pairs

A `Pair` holds each number as two float32 arrays, `hi` and `lo`, whose sum is
the value. Build the starting position and velocity from the float64 data:

```python
from dwax import pair

x0 = pair.from_float(np.array([1.0, 0.0]))
v0 = pair.from_float(np.array([0.0, 1.0]))
print(x0)
# Pair(hi=Array([1., 0.], dtype=float32), lo=Array([0., 0.], dtype=float32))
```

The `lo` words are zero because `1` and `0` fit in a float32 exactly. Let's try
a number that does not:

```python
h = pair.from_float(np.float64(0.1))
print(h)
# Pair(hi=Array(0.1, dtype=float32), lo=Array(-1.4901161e-09, dtype=float32))
print(pair.to_numpy(h))  # 0.09999999999999998
```

Notice that `lo` now holds the part of `0.1` that float32 could not, and
`to_numpy` adds the two words back up in float64: sixteen digits, from two
float32s.

## 4. Write the acceleration with pairs

`dwax.pair` has a function for each operation: `pair.mul` for `*`, `pair.sqrt`
for `jnp.sqrt`, and so on. Write the acceleration with them:

```python
def accel(x):
    r2 = pair.sum(pair.square(x))
    r3 = pair.mul(r2, pair.sqrt(r2))
    return pair.neg(pair.div(x, r3))


probe = np.array([0.3, 0.7])
print(pair.to_numpy(accel(pair.from_float(probe))) - accel64(probe))
# [-2.55351296e-15 -9.32587341e-15]
```

The pair version agrees with float64 to about `1e-14`, though every array in it
is float32.

## 5. Integrate the orbit with pairs

The leapfrog step is the same three lines as before, written with `pair.add` and
`pair.mul`. The Python floats `0.5 * dt` and `dt` go straight in: `pair.mul`
splits them into two float32 words, as `from_float` did. `jax.lax.scan` carries
the two `Pair`s from step to step:

```python
def step(state, _):
    x, v = state
    v = pair.add(v, pair.mul(accel(x), 0.5 * dt))
    x = pair.add(x, pair.mul(v, dt))
    v = pair.add(v, pair.mul(accel(x), 0.5 * dt))
    return (x, v), None


(x, v), _ = jax.lax.scan(step, (x0, v0), length=steps)
print(np.max(np.abs(pair.to_numpy(x) - exact)))  # 3.3909541841126156e-12
```

Notice that the error went from about `1e-4` to about `3e-12`, the same size as
float64's own rounding error after 20,000 steps: the float32 pairs now track the
float64 orbit.

## 6. Compile it

Put `jax.jit` around the whole loop:

```python
run = jax.jit(lambda x, v: jax.lax.scan(step, (x, v), length=steps)[0])
xj, vj = run(x0, v0)
print(np.max(np.abs(pair.to_numpy(xj) - exact)))  # 3.3909541841126156e-12
print(xj.hi.dtype)  # float32
```

The compiled loop gives the same answer, and its state is still float32 pairs.

## What we did

We integrated an orbit in float32, watched it drift by `1e-4`, and brought it
back to float64 accuracy by writing the integrator with `dwax.pair` functions on
float32 pairs, looped with `jax.lax.scan` and compiled with `jax.jit`.

Where to go next:

- [`dwax.pair`](../reference/api/pair.md): every function, and what each
  accepts.
- [How to write a Pallas kernel with dwax arithmetic](../how-to/use-pallas-kernels.md#run-dwax-arithmetic-in-your-own-kernel):
  the same functions inside a kernel.
- [Get float64 accuracy from float32 pairs](float64-accuracy-from-float32.md):
  the other way, running existing `jax.numpy` code on `DoubleWord`s unchanged.
- [Three layers](../explanation/design.md#three-layers-eft-pair-and-doubleword):
  when to write with `dwax.pair` and when with `DoubleWord`.
