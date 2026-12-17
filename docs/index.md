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

dwax is not on PyPI yet. Install it from GitHub:

```bash
pip install git+https://github.com/nstarman/dwax
```

dwax needs JAX 0.10.2 or newer, and quax 0.5.0rc1 or newer (from
`pyproject.toml`).

## Quick start

[Quickstart](start/quickstart.md) has a complete example.

## What is supported

[Supported operations](reference/supported.md) lists what runs on a `DoubleWord`
and a `DoubleInt`, and what does not yet.

## Double-word integers

`dwax.DoubleInt` makes an int64 from two int32 words, for code that runs with
`jax_enable_x64` off. See
[How to use 64-bit integers without x64](how-to/use-64-bit-integers-without-x64.md).
