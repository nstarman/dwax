# What dwax does

`dwax` gives JAX numbers with about twice the precision of a float, made from
two floats of the same dtype.

Each number is an unevaluated sum `hi + lo` of two floats of one dtype, the
_component dtype_. Error-free transformations keep the pair accurate to about
twice the precision of one component:

| Components                          | Significand | Decimal digits                                                                                  |
| ----------------------------------- | ----------- | ----------------------------------------------------------------------------------------------- |
| float32 + float32                   | ~48 bits    | ~14                                                                                             |
| float64 + float64 ("double-double") | ~106 bits   | ~32                                                                                             |
| float16 + float16                   | ~22 bits    | ~6 (narrow range; see [sharp bits](../explanation/sharp-bits.md#range-is-the-component-dtypes)) |

You hand it float64 (or wider) data and get a `DoubleWord`. You pass that to the
JAX code you already have, wrapped in `quax.quaxify`, and get a `DoubleWord`
back: `jnp.sum`, `x @ y`, `jnp.where` and a solver you did not write all run on
it unchanged, under `jit`, `vmap`, `grad`, `jvp` and `scan`. In a jaxpr the type
shows up as `dw32` or `dw64`.

`dwax.DoubleInt` does the same for integers: two int32 words make an int64 that
works with `jax_enable_x64` off, with exact wrapping arithmetic.

`dwax.pair` is the same float arithmetic without the wrapper: functions such as
`pair.add` and `pair.exp` on a `Pair` of two plain arrays, for code you write on
the two words yourself, such as a Pallas kernel body.

## How it fits together

dwax is built on [quax](https://github.com/nstarman/quax), which runs existing
JAX code on custom types, and on JAX's experimental
[hijax](https://docs.jax.dev/en/latest/301/hijax-types.html) types, which give a
type its own derivative and batching rules. The quax layer is why your code runs
unchanged; the hijax layer is why gradients come out in double-word precision.
[Design](../explanation/design.md) says why it takes both, and why `dwax.pair`
and the error-free transformations beneath it, `dwax.eft`, need neither.

A `jax.lax` operation dwax has no algorithm for raises an error rather than
quietly rounding to the component dtype. Some JAX functions still lose
precision, because their own constants are already rounded;
[Supported operations](../reference/supported.md#accuracy-of-the-functions)
lists common ones.

## Where to next

- [Is dwax right for you?](is-it-right.md) matches your hardware and precision
  needs to what dwax offers.
- [Quickstart](quickstart.md) runs a double-word sum in a few lines.
