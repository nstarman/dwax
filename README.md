<h1 align='center'> dwax </h1>
<h3 align="center">Compensated double-word arithmetic for <code>JAX</code></h3>

<p align="center">
    <a href="https://pypi.org/project/dwax/"> <img alt="PyPI: dwax" src="https://img.shields.io/pypi/v/dwax?style=flat" /> </a>
    <a href="https://pypi.org/project/dwax/"> <img alt="PyPI versions: dwax" src="https://img.shields.io/pypi/pyversions/dwax" /> </a>
    <a href="https://nstarman.github.io/dwax/"> <img alt="Docs" src="https://img.shields.io/badge/read_docs-here-orange" /> </a>
    <a href="https://pypi.org/project/dwax/"> <img alt="dwax license" src="https://img.shields.io/github/license/nstarman/dwax" /> </a>
</p>
<p align="center">
    <a href="https://github.com/nstarman/dwax/actions/workflows/ci.yml"> <img alt="CI status" src="https://github.com/nstarman/dwax/actions/workflows/ci.yml/badge.svg?branch=main" /> </a>
    <a href="https://codecov.io/gh/nstarman/dwax"> <img alt="codecov" src="https://codecov.io/gh/nstarman/dwax/graph/badge.svg" /> </a>
    <a href="https://scientific-python.org/specs/spec-0000/"> <img alt="SPEC 0" src="https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038" /> </a>
    <a href="https://docs.astral.sh/ruff/"> <img alt="ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/charliermarsh/ruff/main/assets/badge/v2.json" /> </a>
    <a href="https://pre-commit.com"> <img alt="pre-commit" src="https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit" /> </a>
</p>

---

`dwax` stores each number as an unevaluated sum `hi + lo` of two floats of the
same dtype, and uses error-free transformations so the pair carries twice the
precision of one: about 14 decimal digits from two float32s, about 32 from two
float64s ("double-double").

It is built on [`quax`](https://github.com/nstarman/quax) and JAX's experimental
hijax types, so existing JAX code (`jnp.sum`, `x @ y`, `jnp.where`, a solver you
did not write) runs on it unchanged under `jit`, `vmap`, `grad` and `scan`, and
the double-word type shows up in jaxprs as `dw32` / `dw64`.

Use it where float64 is missing or slow (TPUs, Apple GPUs, consumer NVIDIA
GPUs), or where float64 is not enough.

## Installation

```bash
pip install dwax
```

To run on an Apple GPU, install one of two extras. Each makes the GPU JAX's
default device:

```bash
pip install "dwax[graft]"  # jax-graft: any JAX that dwax supports
pip install "dwax[mps]"    # jax-mps, which runs on MLX: JAX 0.11 only
```

[jax-graft](https://github.com/dfm/jax-graft) needs macOS 26 or newer, and
[jax-mps](https://github.com/tillahoffmann/jax-mps) needs macOS 14 or newer.
Both need Apple silicon and Python 3.12 or newer. On Python 3.11, or on another
platform, the extras install nothing. Install only one of them. Float64 does not
work on an Apple GPU, and each plugin has
[other limits](https://nstarman.github.io/dwax/how-to/check-a-new-backend/#known-limits-on-an-apple-gpu).

`dwax` needs JAX 0.10.2 or newer and `quax` 0.5.1 or newer (for
`quax.experimental.hijax`, `quax.register(..., unwrap=)` and `quax.lift`).

## Quick start

```python
import jax
import jax.numpy as jnp
import numpy as np
import quax
import dwax

x = dwax.DoubleWord.from_(np.linspace(0.5, 2.0, 1000))  # float32 (hi, lo) pairs


@jax.jit
@quax.quaxify
def f(x):
    return jnp.sum(3 * x**3 + x / (x + 1))


y = f(x)  # a DoubleWord
y.to_numpy()  # agrees with float64 to ~1e-15 relative
```

Gradients come out as `DoubleWord`s in double-word precision, whether `quaxify`
is inside or outside `jax.grad`.

The arithmetic and comparison operators also work on a `DoubleWord` outside
`quaxify` (`0.5 * x`, `x + y`, `x < 1`), so a loop body written only with
operators needs no `quaxify`. As inside `quaxify`, a constant such as `0.1` is
rounded to float32 first unless x64 is on; see
[Keep constants exact](https://nstarman.github.io/dwax/how-to/keep-constants-exact/).

## What is supported

Arithmetic (`+ - * /`, `sqrt`, integer powers, `abs`, `sign`, `max`, `min`),
`exp`, `log` and their variants, the trigonometric and hyperbolic functions and
their inverses, `cbrt`, `erf`, `erfinv`, `gammaln`, `%`, `floor`, `ceil`,
`round`, `clip`, comparisons, `sort`, `sum`, `prod` and `dot_general` (so `@`,
`jnp.dot`, `jnp.einsum`), Cholesky and LU factorisation, triangular solves,
`jnp.linalg.solve`, `inv`, `det` and `eigh`, the structural operations (reshape,
transpose, broadcast, slicing, `pad`, `where`, `concatenate`, `stack`), and
indexed updates (`.at[].set`, `.add`, `.multiply`, `.max`, ...). Any other
primitive raises rather than silently rounding. The same code lowers inside
Pallas kernels (Mosaic GPU on NVIDIA, Mosaic on TPU), as far as the Pallas
compilers support it. See
[the sharp bits](https://nstarman.github.io/dwax/explanation/sharp-bits/) before
relying on it.

`dwax.pair` has the same double-word arithmetic as plain functions on a `Pair`
of two arrays (`pair.add`, `pair.exp`, `pair.sum`, ...), without quax or hijax:
for Pallas kernel bodies, hand-written loops, and code that should not depend on
JAX's experimental APIs. `dwax.eft` has the error-free transformations beneath
it.

`dwax.DoubleInt` is the integer counterpart: two int32 words as an int64 that
works with `jax_enable_x64` off, with exact wrapping arithmetic, division,
bitwise operations and shifts, comparisons, reductions, sorting and indexing.

## Citation

If you use `dwax` in your work, please cite the repository.
