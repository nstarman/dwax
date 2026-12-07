# Sharp bits

## XLA contracts `a * b + c` into an FMA

Error-free transformations need each product rounded to the component dtype
before it is added or subtracted. XLA:CPU emits its fused kernels with LLVM's
`contract` flag, so inside one `jax.jit` a rounded product that feeds an add can
become a fused multiply-add. On x86, `jax.jit(lambda a, b, c: a * b + c)`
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

This works today on XLA:CPU, but it is a workaround, not a guarantee. The test
suite checks TwoSum and TwoProduct for exactness under `jit` on every component
dtype; run it on each new backend (GPU, TPU, Metal) before trusting results
there. A real fix would be an XLA option to disable contraction, or a `lax.fma`
primitive, which would also make TwoProduct a single instruction.

## A `DoubleWord` reports its component dtype

To JAX, a float32 `DoubleWord` is a float32 array. Code that branches on dtype
sees float32. The main victim is tolerances: a solver that uses
`jnp.finfo(x.dtype).eps` will stop at float32 accuracy. Pass tolerances
explicitly.

## Python constants are rounded first

In `x * 0.1`, JAX turns `0.1` into a component-dtype array before `dwax` sees
it, so the constant carries only component precision. For exact constants, build
them as a `DoubleWord`: `x * DoubleWord.from_numpy(0.1)`.

## Mixing with wider arrays follows JAX's promotion

A float32 `DoubleWord` combined with a float64 array is promoted, as JAX would
promote float32: the `DoubleWord` is widened to a plain float64 array
(`hi + lo`, nearly exact), and the result is a plain float64 array. A float32
`DoubleWord` combined with a float64 `DoubleWord` gives a float64 `DoubleWord`.

## Range is the component dtype's

Double-word extends precision, not range. The exponent is the component dtype's,
so float32 pairs overflow past ~3e38, and `lo` underflows long before `hi` does:
below about 1e-31 for float32 pairs, `lo` is lost and precision falls back to
float32. XLA flushes subnormals to zero on CPU as well as on GPU and TPU, so
there is no gradual underflow to soften this.

This is why float16 pairs are rarely useful. Float16's normal range starts at
6e-5, so the error term of a product underflows once the operands are much below
1: TwoProduct on float16 values near 0.01 is no longer exact. Float16 pairs only
help for well-scaled data on hardware with no float32.

## Every function needs an algorithm

`materialise()` raises on purpose, so `jnp.exp(x)` is an error. Each
transcendental needs its own double-word algorithm (argument reduction plus a
polynomial or Newton step, as in the QD library).

## Cost

A double-word operation is roughly 10 to 40 component operations. Measured on
XLA:CPU with float32 components, against native float64: an elementwise multiply
was 2 to 3.5× slower, a division about 9×, and a large sum about 24× (the
pairwise tree is not fused into one loop). On a CPU with native float64, float32
pairs are therefore a test bed; the point is hardware where float64 is missing
or slow, or precision past float64.

## Kernels are opt-in

`dwax.set_kernel_mode("pallas")` routes `dot_general` and `sum` through Pallas
kernels. They are tested on CPU through Pallas's interpreter only, and are not
yet tuned (or confirmed to compile) for TPU and GPU, so the default `"auto"`
mode uses the reference implementation everywhere for now.

## Fast math breaks everything

`XLA_FLAGS=--xla_cpu_enable_fast_math=true` lets XLA reassociate floating-point
arithmetic, which silently destroys every error-free transformation. `dwax`
warns at import if it sees the flag.

## Built on experimental JAX

The double-word type is a `jax.experimental.hijax` type, reached through
`quax.experimental.hijax`. Both are experimental: expect renames between JAX
releases, and pin JAX if you depend on `dwax`.

Two known rough edges:

- **JAX 0.10.2 reports leaked tracers that are not.** With
  `JAX_CHECK_TRACER_LEAKS=1`, any jitted hijax primitive is reported as a leak
  on JAX 0.10.2 through 0.11.0. It is a JAX regression, fixed in 0.11.1. The
  `dwax` test suite turns the check off.
- **`lax.scan` over a `DoubleWord` input needs a quax fix.** A double-word
  _carry_ works. Scanning _over_ a double-word array inside `quaxify` needs a
  `quax` whose scan rule keeps hijax types when it slices the scanned input.
- **`eqx.filter_jit` and `jacfwd`/`hessian` do not work.** Equinox does not
  recognise the hijax leaf as an array, so `eqx.filter_jit` treats it as static
  and fails; use `jax.jit`. Forward-mode Jacobians are not supported by hijax
  yet. Both fail loudly. (A design that keeps `DoubleWord` a plain pytree would
  fix these, but then `jax.grad` outside `quaxify` accumulates cotangents with
  plain float adds and silently drops to component precision.)
