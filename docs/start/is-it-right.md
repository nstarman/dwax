# Is dwax right for you?

## What you have

| You have                                                                                                                | Use                                                | Read more                                                                                       |
| ----------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| A TPU, an Apple GPU, or a consumer NVIDIA GPU, where float64 is missing or runs at a small fraction of the float32 rate | float32 pairs: `DoubleWord.from_numpy(data)`       | [Get float64 accuracy from float32 pairs](../tutorials/float64-accuracy-from-float32.md)        |
| A computation where float64 itself is not precise enough                                                                | float64 pairs, with `jax_enable_x64`               | [How to get more precision than float64](../how-to/use-float64-components.md)                   |
| int64 arithmetic that has to run with `jax_enable_x64` off                                                              | `dwax.DoubleInt`                                   | [How to use 64-bit integers without x64](../how-to/use-64-bit-integers-without-x64.md)          |
| JAX code you did not write, such as a solver                                                                            | `quax.quaxify` around it, with `DoubleWord` inputs | [Quickstart](quickstart.md)                                                                     |
| Code you write on the two words yourself, such as a Pallas kernel body or a hand-written loop                           | `dwax.pair` functions on `Pair`s                   | [Integrate an orbit with float32 pairs, by hand](../tutorials/integrate-an-orbit-with-pairs.md) |
| A new accelerator backend                                                                                               | the backend probes in dwax's test suite            | [How to check dwax on a new backend](../how-to/check-a-new-backend.md)                          |
| A CPU with native float64, and float64 is precise enough                                                                | nothing here: plain float64 is faster              |                                                                                                 |

## What you want

| You want                                                                        | dwax gives                                        | Read more                                                                     |
| ------------------------------------------------------------------------------- | ------------------------------------------------- | ----------------------------------------------------------------------------- |
| About 14 digits without float64                                                 | a float32 `DoubleWord`                            | [What dwax does](what-it-does.md)                                             |
| About 32 digits                                                                 | a float64 `DoubleWord`                            | [How to get more precision than float64](../how-to/use-float64-components.md) |
| Gradients in double-word precision                                              | `jax.grad`, in either order around `quax.quaxify` | [Supported operations](../reference/supported.md)                             |
| An error, not a silently rounded answer, for an unsupported `jax.lax` operation | an error from every operation without a rule      | [Errors and warnings](../reference/errors.md)                                 |

## What it does not do

- It does not extend range. The exponent is the component dtype's, so float32
  pairs overflow where float32 does. See
  [Sharp bits](../explanation/sharp-bits.md#range-is-the-component-dtypes).
- It does not cover every function: the Bessel functions, `betainc` and
  `jnp.linalg.qr` on a `DoubleWord` are among those not yet supported. See
  [Supported operations](../reference/supported.md).
- Some transforms, such as `jax.hessian` and `eqx.filter_jit`, only take a
  `DoubleWord` when they are inside `quax.quaxify`. See
  [Supported operations](../reference/supported.md#transforms).

## What it costs

- Speed: each double-word operation costs several component operations. See
  [Sharp bits](../explanation/sharp-bits.md#cost).
- Dependencies: recent JAX and quax ([versions](../index.md#installation)),
  through experimental APIs in both. Pin JAX if you depend on dwax. `dwax.pair`
  uses neither experimental API. See
  [Sharp bits](../explanation/sharp-bits.md#built-on-experimental-jax).
- Global state: importing dwax registers an identity lowering of
  `lax.optimization_barrier` for every Pallas Triton and Mosaic TPU kernel, not
  only dwax's, and lowerings of a few primitives (such as `is_finite` and
  `floor`) that Mosaic GPU kernels lack. See
  [Sharp bits](../explanation/sharp-bits.md#compilers-rewrite-floating-point-code).
