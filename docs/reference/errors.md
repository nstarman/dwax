# Errors and warnings

The messages dwax raises, keyed by their text. Values filled in at run time are
shown in angle brackets, as `<mode>`.

## `DoubleWord`

### `RuntimeError`

``No dwax rule for this primitive, so the DoubleWord would be rounded to its component dtype. Register a rule, or leave the type explicitly with `.to_hi()`.``
:   **When.** A function under `quax.quaxify` applies an operation to a
    `DoubleWord` that dwax has no rule for, such as
    `jax.scipy.special.i0e`. Or it combines a `DoubleWord` argument with one
    that it closes over, using a Python operator.
    **Cause.** dwax refuses to turn the pair into a plain array, which would
    silently round it to the component dtype.
    **Fix.** Check [Supported operations](supported.md). If you only need
    component precision for that step, convert explicitly with `.to_hi()`.
    Pass a closed-over `DoubleWord` as an argument.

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

`dwax has no complex double-word type (<dtype>). Keep the real and imaginary parts as two double-word numbers.`
:   **When.** Something would turn a `DoubleWord` into a complex array, or
    combine the two: `astype(complex)`, `x @ c` with a complex `c`, or a JAX
    function that works in complex numbers, such as `jax.scipy.linalg.sqrtm`.
    `x * 1j` raises this too, or the `RuntimeError` above from JAX 0.12. A
    complex array given to a constructor or to `dwax.pair` arithmetic is another
    cause, and so is `DoubleWord.from_(x, dtype=complex)` of an array.
    **Fix.** Work with the real and imaginary parts. If one array of the dtype
    the `DoubleWord` reports is precise enough, call `.to_array()` before
    `quaxify`.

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

### `NotImplementedError`

``a convolution of a DoubleWord does not support `<option>` ``
:   **When.** A convolution is given `preferred_element_type` or `out_sharding`.
    **Fix.** Leave the option out.

`DoubleWord supports polygamma(m, x) only for a constant m of 0 or 1`
:   **When.** `jax.scipy.special.polygamma(m, x)` on a `DoubleWord` with another
    `m`, or under `jax.jit` with an `m` that JAX has traced. The third
    derivative of `gammaln` inside `quaxify` reaches it too.
    **Fix.** For `m = 1`, differentiate `digamma` instead.

`DoubleWord does not support derivatives of polygamma(1, x)`
:   **When.** The third derivative of `gammaln`, or the second of `digamma`,
    taken outside `quaxify`.

``Outside `quaxify`, dwax cannot differentiate a linear solve with respect to its matrix, as a second derivative of `slogdet` does. Take every derivative inside, as in `quaxify(jax.hessian(f))`.``
:   **When.** The gradient of `jnp.linalg.slogdet` is taken outside
    `quax.quaxify` and differentiated again. A second derivative that starts
    with `jax.jvp` raises an `AttributeError` about `_sub` instead.
    **Cause.** quax would lose part of the derivative there and give a zero.
    **Fix.** Put every derivative inside, as in `quaxify(jax.hessian(f))`.

## `DoubleInt`

### `RuntimeError`

``No dwax rule for this primitive, so the DoubleInt would be truncated to its component width. Register a rule, or leave the type explicitly with `.to_numpy()`.``
:   **When.** A function under `quax.quaxify` applies an operation to a
    `DoubleInt` that dwax has no rule for, such as `jax.lax.top_k`.
    **Cause.** dwax refuses to turn the pair into a plain array, which would
    silently truncate it to one word.
    **Fix.** Check [Supported operations](supported.md#doubleint), or leave the
    type with `.to_numpy()` outside `quaxify`.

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

## `dwax.pair`

### `TypeError`

`at least one operand must be a Pair`
:   **When.** A [`dwax.pair`](api/pair.md) function is called with only plain
    arrays or numbers, such as `pair.add(1.0, 2.0)`.
    **Cause.** The component dtype comes from the `Pair` operands, and there
    are none.
    **Fix.** Make one operand a `Pair`, for example with `pair.from_float`.

`Pair operands must share a component dtype, got <dtypes>`
:   **When.** A `dwax.pair` function is given `Pair`s with different component
    dtypes, such as one of float32 and one of float64.
    **Fix.** Convert one of them first, for example
    `pair.from_float(pair.to_numpy(p), jnp.float32)`.

`component dtype must be a float dtype, got <dtype>`
:   **When.** `pair.from_float` is given a `dtype` that is not a float dtype.

`n must be a Python int, got <type>`
:   **When.** `pair.integer_pow` is given an exponent that is not a Python
    `int`, such as a NumPy integer or an array.

### `ValueError`

`matmul operands must have at least one dimension`
:   **When.** `pair.matmul` is given a 0-d operand.

`matmul batch shapes must match, got <shape> and <shape>`
:   **When.** `pair.matmul` is given operands of more than two dimensions whose
    leading (batch) dimensions differ.
    **Fix.** Broadcast them to one batch shape first, or use
    `pair.dot_general`.

`<cholesky or eigh> needs square matrices, got shape <shape>.`
:   **When.** `pair.cholesky` or `pair.eigh` is given matrices that are not
    square.

`triangular_solve got incompatible shapes <shape> and <shape>.`
:   **When.** `pair.triangular_solve`, or `lax.linalg.triangular_solve` on a
    `DoubleWord`, is given stacks of different sizes. `pair.triangular_solve`
    also raises it for matrices that do not fit together, where `lax` has errors
    of its own.
    **Fix.** Broadcast both to one batch shape first. For a vector `b`, give
    `pair.triangular_solve` `b[:, None]` with `left_side=True`, and `b[None, :]`
    without it.

## Without quax or hijax

`ImportError: dwax.<name> needs quax and jax.experimental.hijax, which failed to import (<error>). Use dwax.pair instead.`
:   **When.** `dwax.DoubleWord`, `dwax.DoubleInt` or `dwax.MAPPED` is used after
    importing quax or `jax.experimental.hijax` failed, for example with a JAX
    release that changed hijax.
    **Cause.** These types are built on quax and hijax. `dwax.pair` and
    `dwax.eft` are not, and still work.
    **Fix.** Install a JAX and quax pair that dwax supports
    ([versions](../index.md#installation)), or use `dwax.pair`.

## Warnings

`RuntimeWarning: XLA_FLAGS enables xla_cpu_enable_fast_math, which lets XLA reassociate floating-point arithmetic. …`
:   **When.** On import, when `XLA_FLAGS` contains
    `--xla_cpu_enable_fast_math=true`.
    **Cause.** Reassociation destroys every error-free transformation, so
    results are no better than the component dtype.
    **Fix.** Remove the flag. See
    [Sharp bits](../explanation/sharp-bits.md#fast-math-breaks-everything).

`ImportWarning: dwax.DoubleWord is unavailable: importing its quax/hijax layer failed (<error>). dwax.pair and dwax.eft still work.`
:   **When.** On import, when quax or `jax.experimental.hijax` cannot be
    imported. Python hides `ImportWarning` by default; it shows with
    `python -W default`.
    **Fix.** As for the `ImportError` under
    [Without quax or hijax](#without-quax-or-hijax).

## Errors from JAX

`ValueError: Non-hashable static arguments are not supported. … A DoubleWord cannot be hashed, so it cannot be a static argument. …`
:   **When.** `eqx.filter_jit` outside `quax.quaxify` is given a `DoubleWord`.
    **Fix.** Write `quaxify(eqx.filter_jit(f))`, or use `jax.jit`.

`TypeError: Cannot determine dtype of DW(…)`
:   **When.** `jax.jacfwd`, `jax.jacrev` or `jax.hessian` outside
    `quax.quaxify` is given a function that takes or returns a `DoubleWord`.
    **Fix.** Put the transform inside, as in `quaxify(jax.hessian(f))`.

`ValueError: vmap was requested to map its argument along axis 0, which implies that its rank should be at least 1, but is only 0 …`
:   **When.** `jax.vmap` outside `quax.quaxify` is given a `DoubleWord` with the
    default `in_axes=0`.
    **Fix.** See
    [How to `vmap` a function of `DoubleWord`s](../how-to/vmap-a-doubleword-function.md).
