# Errors and warnings

The messages dwax raises for a `DoubleWord` and in `dwax.eft`, keyed by their
text. Values filled in at run time are shown in angle brackets, as `<mode>`.

## `RuntimeError`

``No dwax rule for this primitive, so the DoubleWord would be rounded to its component dtype. Register a rule, or leave the type explicitly with `.to_hi()`.``
: **When.** A function under `quax.quaxify` applies an operation to a
`DoubleWord` that dwax has no rule for, such as `jnp.tanh`. **Cause.** dwax
refuses to turn the pair into a plain array, which would silently round it to
the component dtype. **Fix.** Check [Supported operations](supported.md). If you
only need component precision for that step, convert explicitly with `.to_hi()`.

## `ValueError`

`unknown kernel mode <mode>` : **When.** [`dwax.set_kernel_mode`](api/dwax.md)
is given anything other than `"auto"`, `"reference"` or `"pallas"`.

`unknown two_prod algorithm <algorithm>` : **When.**
[`dwax.eft.set_two_prod_algorithm`](api/eft.md) is given anything other than
`"split"` or `"veltkamp"`.

## `TypeError`

`split_bits does not support <dtype>` : **When.**
[`dwax.eft.split_bits`](api/eft.md) is given a float dtype whose width has no
matching unsigned integer type.

`<op>: operands must share shape and dtype, got <avals>` : **When.** An internal
double-word elementwise primitive is applied to operands of different shapes or
dtypes. TODO(verify): whether user code can reach this, given that dwax
broadcasts and promotes operands before applying the primitive.

`matmul shapes <shape> and <shape> do not match` : **When.** The internal
double-word matrix product is applied to operands whose batch or contracted
sizes differ. TODO(verify): whether user code can reach this, given that
`dot_general` checks shapes first.

## Warnings

`RuntimeWarning: XLA_FLAGS enables xla_cpu_enable_fast_math, which lets XLA reassociate floating-point arithmetic. …`
: **When.** On import, when `XLA_FLAGS` contains
`--xla_cpu_enable_fast_math=true`. **Cause.** Reassociation destroys every
error-free transformation, so results are no better than the component dtype.
**Fix.** Remove the flag. See
[Sharp bits](../explanation/sharp-bits.md#fast-math-breaks-everything).

## Errors from JAX

`ValueError: vmap was requested to map its argument along axis 0, which implies that its rank should be at least 1, but is only 0 …`
: **When.** `jax.vmap` outside `quax.quaxify` is given a `DoubleWord` with the
default `in_axes=0`. **Fix.** See
[How to `vmap` a function of `DoubleWord`s](../how-to/vmap-a-doubleword-function.md).
