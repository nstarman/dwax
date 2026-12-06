# Sharp bits

## XLA contracts `a * b + c` into an FMA

Error-free transformations need each product rounded to the component dtype
before it is added or subtracted. XLA:CPU emits its fused kernels with LLVM's
`contract` flag, so inside one `jax.jit` a rounded product that feeds an add
can become a fused multiply-add. On x86, `jax.jit(lambda a, b, c: a * b + c)`
disagrees with the unfused result in about 20% of elements, and an early
prototype of this library lost seven digits on `x * x` under `jit` but not
eagerly.

None of `lax.optimization_barrier`, `lax.reduce_precision`, or an int32 bitcast
round trip survives XLA's optimisation. A data-dependent select does, so
[`dwax.eft.rounded`](api/eft.md) wraps each product that is later subtracted
back off:

```python
def rounded(x):
    return jnp.where(jnp.isnan(x), jnp.asarray(jnp.nan, x.dtype), x)
```

This works today on XLA:CPU, but it is a workaround, not a guarantee. The
test suite checks TwoSum and TwoProduct for exactness under `jit` on every
component dtype; run it on each new backend (GPU, TPU, Metal) before trusting
results there. A real fix would be an XLA option to disable contraction, or a
`lax.fma` primitive, which would also make TwoProduct a single instruction.

## A `DoubleWord` reports its component dtype

To JAX, a float32 `DoubleWord` is a float32 array. Code that branches on dtype
sees float32. The main victim is tolerances: a solver that uses
`jnp.finfo(x.dtype).eps` will stop at float32 accuracy. Pass tolerances
explicitly.

## Python constants are rounded first

In `x * 0.1`, JAX turns `0.1` into a component-dtype array before `dwax` sees
it, so the constant carries only component precision. For exact constants,
build them as a `DoubleWord`: `x * DoubleWord.from_numpy(0.1)`.

## Mixing with wider arrays follows JAX's promotion

A float32 `DoubleWord` combined with a float64 array is promoted, as JAX would
promote float32: the `DoubleWord` is widened to a plain float64 array
(`hi + lo`, nearly exact), and the result is a plain float64 array. A float32
`DoubleWord` combined with a float64 `DoubleWord` gives a float64 `DoubleWord`.

## Range is the component dtype's

Double-word extends precision, not range. The exponent is the component
dtype's, so float32 pairs overflow past ~3e38, and `lo` underflows long before
`hi` does. GPUs and TPUs that flush subnormals to zero lose `lo` sooner still.

This is why float16 pairs are rarely useful. Float16's normal range starts at
6e-5, so the error term of a product underflows once the operands are much
below 1: TwoProduct on float16 values near 0.01 is no longer exact. Float16
pairs only help for well-scaled data on hardware with no float32.

## Every function needs an algorithm

`materialise()` raises on purpose, so `jnp.exp(x)` is an error. Each
transcendental needs its own double-word algorithm (argument reduction plus a
polynomial or Newton step, as in the QD library).

## Cost

A double-word operation is roughly 10 to 20 component operations. Measured on
XLA:CPU with float32 components: an elementwise multiply took ~4× as long as
float32 and ~2× as long as native float64. The point is hardware where float64
is missing or slow, or precision past float64.

`dot_general` currently materialises the full broadcast product, which is
O(M·N·K) memory. A blocked version (for example a Pallas kernel) is future
work.
