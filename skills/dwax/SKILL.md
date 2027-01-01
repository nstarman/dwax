---
name: dwax
description:
  Use when writing, reviewing, or debugging JAX code that uses dwax, or that
  needs more precision than its float dtype gives (float64 accuracy from float32
  on a TPU or GPU, double-double, int64 with jax_enable_x64 off). Covers
  dwax.DoubleWord, dwax.DoubleInt, dwax.pair and dwax.eft. Also use when a
  DoubleWord result is only component-accurate, "No dwax rule for this
  primitive" is raised, a DoubleWord fails with `_QuaxTracer` or "add requires
  ndarray" errors, jax.grad or jax.vmap misbehaves on one, or a loop returns a
  DoubleWord of the wrong shape.
---

# Using dwax effectively

`dwax` stores each number as an unevaluated sum `hi + lo` of two components of
one dtype. Two float32s carry about 14 decimal digits, two float64s about 32. It
extends precision, not range: a float32 pair still overflows near 3e38.

The type is a [`quax`](https://github.com/nstarman/quax) value, so existing
`jax.numpy` code runs on it inside `quax.quaxify`. For how dispatch and the
`quaxify` boundary work in general, read the
[quax skill](https://github.com/nstarman/quax/blob/main/skills/quax/SKILL.md).

Checked against dwax v0.1.0 (`jax>=0.10.2`, `quax>=0.5.0`, Python >=3.11). Docs:
<https://nstarman.github.io/dwax>.

## Quick start

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax

import dwax
from dwax import DoubleInt, DoubleWord, pair

xs = np.linspace(0.5, 2.0, 1000)  # float64, in NumPy
x = DoubleWord.from_(xs)  # two float32 words


@jax.jit
@quax.quaxify
def f(x):
    return jnp.sum(3 * x**3 + x / (x + 1))


y = f(x)  # a DoubleWord
ref = np.sum(3 * xs**3 + xs / (xs + 1))
assert abs(y.to_numpy() / ref - 1) < 1e-13
```

Three steps, always in this order: **build** the value outside `quaxify`,
**compute** inside `jax.jit(quax.quaxify(f))`, **leave** the type outside, with
`.to_numpy()` (full precision, on the host), `.to_array()` (`hi + lo` as one JAX
array, also under `jit`; not in v0.1.0) or `.to_hi()` (rounded to the component
dtype). `.hi`, `.lo` and those methods do not exist inside `quaxify`, where the
value is a tracer.

## Which layer

| You have                                                                 | Use                                                                      |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| Existing `jax.numpy` code, or you need gradients                         | `DoubleWord` under `quaxify`                                             |
| A Pallas kernel body, a hand-written loop, or no wish to depend on hijax | `dwax.pair`: functions on a `Pair(hi, lo)`                               |
| int64 arithmetic with `jax_enable_x64` off                               | `DoubleInt` under `quaxify`                                              |
| A new double-word algorithm                                              | `dwax.eft` (`two_sum`, `two_prod`), then wrap in a `Pair`                |
| A CPU, and float64 is enough                                             | Plain float64 with x64 on. It is faster: 2x to 30x in dwax's own timings |

## Precision is lost before dwax sees it

This is the most common mistake, and nothing raises. A value that is rounded to
float32 on its way in stays rounded, however exact the arithmetic after it.

```python
def rel_err(got, want):
    return np.max(np.abs(got.to_numpy() / want - 1))


# Building the value. With x64 off, jnp.asarray rounds float64 data to float32.
assert rel_err(DoubleWord.from_(jnp.asarray(xs / 3)), xs / 3) > 1e-9  # wrong
assert rel_err(DoubleWord(xs / 3), xs / 3) > 1e-9  # wrong: hi only, lo = 0
assert rel_err(DoubleWord.from_(xs / 3), xs / 3) < 1e-14  # right: a NumPy array

# Constants. The 0.1 in `x * 0.1` is float32 by the time dwax gets it.
assert rel_err(quax.quaxify(lambda x: x * 0.1)(x), xs * 0.1) > 1e-9  # wrong
tenth = DoubleWord.from_(0.1)
assert rel_err(quax.quaxify(lambda x, c: x * c)(x, tenth), xs * 0.1) < 1e-14
assert rel_err(quax.quaxify(lambda x: x / 10)(x), xs * 0.1) < 1e-14  # 10 is exact
```

- Small integers and dyadic fractions (`3`, `0.5`) are exact, so they are safe.
- `DoubleWord.from_("0.1")` is not defined. For a constant good to all of a
  float64 pair's digits, use `from_(Decimal("0.1"), dtype=jnp.float64)` or a
  `Fraction`. Float64 components need `jax_enable_x64`; without it you silently
  get float32 ones.
- Some JAX functions hide a constant or a polynomial and run only at float32
  accuracy, without an error: `jnp.log10`, `jnp.deg2rad`, `jnp.sinc`, exact
  `jax.nn.gelu`, and `ndtr`, `expi`, `exp1` and `spence` of `jax.scipy.special`
  (`ndtr` raises from JAX 0.12). For `log10`, divide by a `DoubleWord` of
  `np.log(10)`; build `ndtr(x)` as `erfc(-x / r) / 2`, with `r` the `sqrt` of a
  `DoubleWord` 2.
- With `jax_enable_x64` on, a float32 `DoubleWord` reports `dtype` float64, and
  Python constants then arrive unrounded. `x.component_dtype` is always the real
  one.
- `jnp.finfo(x.dtype).eps` is the reported dtype's. Write tolerances as numbers.

## Pass every DoubleWord as an argument

Only a `DoubleWord` that crossed the `quaxify` boundary as an argument works
inside, so combining an argument with a closure or with one built inside fails:
`unsupported operand type(s) for *: '_QuaxTracer' and 'DoubleWord'` in v0.1.0,
`No dwax rule for this primitive` later. Outside `quaxify`, from the release
after v0.1.0, the arithmetic and ordering operators (`+ - * / ** @`, unary `-`,
`+`, `abs`, `< <= > >=`) quaxify themselves, so `x + 1.0` works; `==` and `!=`
compare pytrees. `x[0]`, `jnp.sum(x)` and `float(x)` raise a `TypeError`.
`np.asarray(x)` does not raise: it gives a useless object array. Use
`.to_numpy()`.

## Loop carries must start as a DoubleWord

In dwax v0.1.0, a `scan` or `fori_loop` whose carry starts as a plain array and
becomes a `DoubleWord` can return a **silently wrong result**: float32 accuracy,
with `lo` in the shape of the whole history. `while_loop` raises, with an
unhelpful message. `jax.grad` of a `scan` _inside_ `quaxify` has the same
problem even with a `DoubleWord` carry. Later versions lift the carry themselves
([#33](https://github.com/nstarman/dwax/pull/33)), so check `dwax.__version__`,
and start the carry as a `DoubleWord` where v0.1.0 has to work:

```python
def step(carry, v):
    return carry + v, None


def total(x):
    # Not jnp.zeros(()) or 0.0: those are plain arrays.
    return jax.lax.scan(step, x[0] * 0, x)[0]


s = jax.jit(quax.quaxify(total))(x)
assert s.hi.shape == s.lo.shape == ()
assert rel_err(s, np.sum(xs)) < 1e-13
```

Multiplying by 0 carries an infinity or NaN along; pass
`DoubleWord.from_(np.zeros(shape))` as an argument if the data may hold one.

The two branches of `cond` must both return a `DoubleWord`, in every version.

## Gradients

Both orders give double-word gradients. Outside `quaxify`, `jax.grad` needs a
plain scalar, so take `.hi` of the output; the gradient does not lose precision
by it.

```python
def loss(x):
    return jnp.sum(x**3)


inside = jax.jit(quax.quaxify(jax.grad(loss)))(x)
outside = jax.jit(jax.grad(lambda x: quax.quaxify(loss)(x).hi))(x)
for g in (inside, outside):
    assert rel_err(g, 3 * xs**2) < 1e-13
```

- **Prefer outside for `erf`, `erfc` and `expm1`.** Inside, JAX's own derivative
  rule runs: for `erf` it is component-accurate on older JAX and raises from
  0.12.
- `jax.jacfwd`, `jax.jacrev` and `jax.hessian` with respect to a `DoubleWord` go
  inside `quaxify`. Outside it they only take a function with plain inputs and
  outputs. `jax.checkpoint` works inside, and outside from JAX 0.12.1.
- `jax.grad` through `dwax.pair` functions is only component-accurate. Use
  `DoubleWord` when gradients matter.

## vmap and jit

```python
m = DoubleWord.from_(np.arange(12.0).reshape(3, 4))


def row_sum(row):
    return jnp.sum(row * row)


inside = quax.quaxify(jax.vmap(row_sum))(m)  # simplest: ordinary in_axes
outside = jax.vmap(
    quax.quaxify(row_sum), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=3
)(m)
np.testing.assert_array_equal(inside.to_numpy(), outside.to_numpy())
```

Outside `quaxify`, use `jax.jit`: `eqx.filter_jit` treats the value as static
and fails. `quaxify(eqx.filter_jit(f))` works. Put `jit` outermost. Bare
`quaxify` calls are much slower.

## Integers

```python
n = DoubleInt.from_(np.array([2**40, -3, 7]))  # int32 words; x64 stays off
r = jax.jit(quax.quaxify(lambda n: (n * 3 + 1) // 2))(n)
np.testing.assert_array_equal(r.to_numpy(), [1649267441664, -4, 11])
```

Arithmetic is exact and wraps like an int64. With x64 off it reports int32, so a
Python integer in `n + c` must fit in an int32 (pass a `DoubleInt` for a wider
one), and `n.astype(jnp.int32)` does nothing. A `vmap` axis outside `quaxify`
must be non-negative and below the value's own rank.

## Without quax: dwax.pair

```python
p = pair.from_float(xs)  # a named tuple of two float32 arrays
q = jax.jit(lambda p: pair.sum(pair.mul(p, pair.exp(p))))(p)
assert abs(pair.to_numpy(q) / np.sum(xs * np.exp(xs)) - 1) < 1e-13

p = pair.mul(p, 0.1)  # a Python float keeps its float64 bits here
z = DoubleWord(p.hi, p.lo)  # and back: pair.Pair(z.hi, z.lo)
```

A `Pair` is a tuple, so `p + p` concatenates and `p * 2` repeats it, with no
error. Always call the `pair` functions. Reshape or slice `hi` and `lo`
separately.

## What is supported

[Supported operations](https://nstarman.github.io/dwax/reference/supported/) is
the full list. Arithmetic, powers, `exp`, `log`, the trigonometric and
hyperbolic functions and their inverses, `erf`, `erfinv`, `gammaln`, sums and
products, `@`/`einsum`, max/min, `sort`, cumulative sums, indexing,
`.at[].set`/`.add`/`.multiply`/`.apply` and the control-flow primitives run. Not
on a `DoubleWord` yet: functions without their own algorithm (the Bessel
functions, `betainc`, ...), and part of `jnp.linalg`, such as `qr` and `eig`.
These raise, by design. `solve`, `inv`, `det`, `cholesky`, `solve_triangular`,
`eigh` and `norm` do run. Pass `solve` its matrix as a `DoubleWord`: a plain one
is factored in plain precision, without an error.

To get past a missing operation, in order of preference:

1. Rewrite it with supported ones, as `tanh` below. Mind overflow and
   cancellation: the obvious `e = expm1(2 * x); e / (e + 2)` is NaN from `x`
   near 45.
2. If component precision is enough for that step, split the function there and
   call `.to_hi()` explicitly between the two halves.
3. Add a rule to dwax. Its
   [AGENTS.md](https://github.com/nstarman/dwax/blob/main/AGENTS.md) has the
   steps.

```python
def tanh(x):
    e = jnp.expm1(-2 * jnp.abs(x))
    return -jnp.sign(x) * e / (e + 2)


assert rel_err(quax.quaxify(tanh)(x), np.tanh(xs)) < 1e-13
```

## Troubleshooting

| Symptom                                                                                 | Cause and fix                                                                                                                                                                                                                    |
| --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Relative error near 1e-8 instead of 1e-14                                               | A constant or input was rounded on the way in. See [Precision is lost](#precision-is-lost-before-dwax-sees-it).                                                                                                                  |
| `lo` has a different shape from `hi`                                                    | A loop carry started as a plain array, in dwax v0.1.0. See [Loop carries](#loop-carries-must-start-as-a-doubleword).                                                                                                             |
| `RuntimeError: No dwax rule for this primitive`                                         | The operation is not supported, the two sides of a `cond` differ in type, or a `DoubleWord` was closed over inside `quaxify`. See [What is supported](#what-is-supported).                                                       |
| `TypeError: add requires ndarray or scalar arguments`                                   | A `jnp` call outside `quaxify`.                                                                                                                                                                                                  |
| `unsupported operand type(s) for *: '_QuaxTracer' and 'DoubleWord'`                     | A `DoubleWord` closed over, or built inside `quaxify`. Pass it as an argument.                                                                                                                                                   |
| `Gradient only defined for scalar-output functions`                                     | `jax.grad` outside `quaxify`: return `.hi`.                                                                                                                                                                                      |
| `vmap was requested to map its argument along axis 0 ... its rank should be at least 1` | `jax.vmap` outside `quaxify` without `dwax.MAPPED`.                                                                                                                                                                              |
| `ImportError: dwax.DoubleWord needs quax and jax.experimental.hijax`                    | This JAX release changed hijax. Pin an older JAX, or use `dwax.pair`, which does not need it.                                                                                                                                    |
| Right eagerly, wrong under `jit`                                                        | `XLA_FLAGS` enables fast math, or your own `dwax.eft` code lacks an `optimization_barrier` on a constant operand.                                                                                                                |
| Wrong on a GPU or TPU, right on a CPU                                                   | An unknown compiler rewrite. Run the [backend probes](https://nstarman.github.io/dwax/how-to/check-a-new-backend/) before trusting it.                                                                                           |
| A `with dwax.precision(...)` block has no effect                                        | The block is in the body of a `scan`, `cond`, `jit` or `checkpoint` inside `quaxify`. Put it around that call. See [What a block covers](https://nstarman.github.io/dwax/explanation/sharp-bits/#what-a-precision-block-covers). |
| `set_kernel_mode` has no effect                                                         | The function was already traced. Call `jax.clear_caches()`. Kernels are opt-in and not tuned for hardware yet.                                                                                                                   |
