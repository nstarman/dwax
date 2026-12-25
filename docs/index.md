# dwax

`dwax` is compensated **double-word** arithmetic for
[JAX](https://docs.jax.dev). Each number is an unevaluated sum `hi + lo` of two
floats of one dtype, which keeps about twice the precision of one: about 14
digits from float32 pairs, about 32 from float64 pairs. The JAX code you already
have runs on it unchanged, through [quax](https://github.com/nstarman/quax).

## Where to start

- **I want to know what this is and whether it fits.**
  [What dwax does](start/what-it-does.md), then
  [Is dwax right for you?](start/is-it-right.md)
- **I want to see it run.** [Quickstart](start/quickstart.md).
- **I want to learn the basics.** The [tutorial](tutorials/index.md) gets
  float64 accuracy out of float32 pairs, then differentiates and compiles it.
- **I need to get something done.** The [how-to guides](how-to/index.md) cover
  constants, float64 components, 64-bit integers, `vmap` and new backends.
- **I need to look something up.** The [reference](reference/index.md) has the
  supported operations, the error messages and the API.
- **I want to understand how it works.** The [explanation](explanation/index.md)
  pages cover the design, the algorithms, and the sharp bits.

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
[other limits](how-to/check-a-new-backend.md#known-limits-on-an-apple-gpu).

dwax needs JAX 0.10.2 or newer, and quax 0.5.0 or newer (from `pyproject.toml`).

## Quick start

[Quickstart](start/quickstart.md) has a complete example.

## What is supported

[Supported operations](reference/supported.md) lists what runs on a `DoubleWord`
and a `DoubleInt`, and what does not yet.

## Double-word integers

`dwax.DoubleInt` makes an int64 from two int32 words, for code that runs with
`jax_enable_x64` off. See
[How to use 64-bit integers without x64](how-to/use-64-bit-integers-without-x64.md).
