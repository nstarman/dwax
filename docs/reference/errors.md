# Errors and warnings

The messages dwax raises, keyed by their text. Values filled in at run time are
shown in angle brackets, as `<mode>`.

## `DoubleWord`

### `RuntimeError`

``No dwax rule for this primitive, so the DoubleWord would be rounded to its component dtype. Register a rule, or leave the type explicitly with `.to_hi()`.``
:   **When.** A function under `quax.quaxify` applies an operation to a
    `DoubleWord` that dwax has no rule for, such as `jnp.tanh`.
    **Cause.** dwax refuses to turn the pair into a plain array, which would
    silently round it to the component dtype.
    **Fix.** Check [Supported operations](supported.md). If you only need
    component precision for that step, convert explicitly with `.to_hi()`.

### `ValueError`

`unknown kernel mode <mode>`
:   **When.** [`dwax.set_kernel_mode`](api/dwax.md) is given anything other
    than `"auto"`, `"reference"` or `"pallas"`.

`unknown two_prod algorithm <algorithm>`
:   **When.** [`dwax.eft.set_two_prod_algorithm`](api/eft.md) is given anything
    other than `"split"` or `"veltkamp"`.

### `TypeError`

`split_bits does not support <dtype>`
:   **When.** [`dwax.eft.split_bits`](api/eft.md) is given a float dtype whose
    width has no matching unsigned integer type.

`<op>: operands must share shape and dtype, got <avals>`
:   **When.** Internal: an internal double-word elementwise primitive got
    operands of different shapes or dtypes. dwax broadcasts and promotes
    operands first, and no user-level call has been found that reaches it.

`matmul shapes <shape> and <shape> do not match`
:   **When.** Internal: the double-word matrix product got operands whose batch
    or contracted sizes differ. `@` and `jnp.dot` check shapes before it. A
    direct `lax.dot_general` on `DoubleWord`s with mismatched dimensions skips
    that check and fails later, at compile time, with JAX's
    `ValueError: Cannot lower jaxpr with verifier errors`.

## `DoubleInt`

### `RuntimeError`

``No dwax rule for this primitive, so the DoubleInt would be truncated to its component width. Register a rule, or leave the type explicitly with `.to_numpy()`.``
:   **When.** A function under `quax.quaxify` applies an operation to a
    `DoubleInt` that dwax has no rule for, such as `.at[].add`.
    **Cause.** dwax refuses to turn the pair into a plain array, which would
    silently truncate it to one word.
    **Fix.** Check [Supported operations](supported.md#doubleint), or leave the
    type with `.to_numpy()` outside `quaxify`.

### `NotImplementedError`

`DoubleInt does not support .at[].apply; gather, apply, then .set`
:   **When.** `x.at[idx].apply(f)` on a `DoubleInt` under `quaxify`.
    **Fix.** Gather `x[idx]`, apply `f`, and write it back with `.at[idx].set`.

### `TypeError`

`int64 words need jax_enable_x64 (JAX would truncate them to int32)`
:   **When.** A `DoubleInt` with int64 words is built with `jax_enable_x64`
    off.
    **Fix.** Turn x64 on, or use int32 words, which give an int64.

`from_numpy needs integers, got <dtype>`
:   **When.** `DoubleInt.from_numpy` is given a non-integer array, such as a
    float array. An object array that holds anything but Python integers gives
    `from_numpy needs integers (an object array of Python ints)`.
    **Fix.** Pass an integer array, or round first.

`cannot convert a DoubleInt to <dtype>`
:   **When.** `astype` on a `DoubleInt` is given a dtype that is neither an
    integer nor a float, such as a complex dtype.

## Warnings

`RuntimeWarning: XLA_FLAGS enables xla_cpu_enable_fast_math, which lets XLA reassociate floating-point arithmetic. …`
:   **When.** On import, when `XLA_FLAGS` contains
    `--xla_cpu_enable_fast_math=true`.
    **Cause.** Reassociation destroys every error-free transformation, so
    results are no better than the component dtype.
    **Fix.** Remove the flag. See
    [Sharp bits](../explanation/sharp-bits.md#fast-math-breaks-everything).

## Errors from JAX

`ValueError: vmap was requested to map its argument along axis 0, which implies that its rank should be at least 1, but is only 0 …`
:   **When.** `jax.vmap` outside `quax.quaxify` is given a `DoubleWord` with the
    default `in_axes=0`.
    **Fix.** See
    [How to `vmap` a function of `DoubleWord`s](../how-to/vmap-a-doubleword-function.md).
