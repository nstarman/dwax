# Copyright (c) 2026, Nathaniel Starkman.
"""Double-word arithmetic on plain ``(hi, lo)`` pairs of arrays.

`dwax.pair` is the functional layer beneath `dwax.DoubleWord`: the same
algorithms, as pure functions of a `Pair`, a named tuple of two plain arrays
of one float dtype with ``hi == fl(hi + lo)``. It does not use hijax or quax,
so it works anywhere `jax.numpy` does: inside your own Pallas kernels, in
loops that carry ``(hi, lo)`` by hand, and in code that must not depend on
JAX's experimental APIs.

>>> import jax, jax.numpy as jnp, numpy as np
>>> from dwax import pair
>>> x = pair.from_float(np.array([1.0, 2.0, 3.0]) / 3)  # f64 -> 2 x f32
>>> y = jax.jit(lambda x: pair.sum(pair.mul(x, x)))(x)
>>> bool(np.abs(pair.to_numpy(y) - 14 / 9) < 1e-13)
True

Operands can mix `Pair`s with plain arrays and Python numbers, which are split
into the `Pair`'s component dtype (a float64 keeps its extra bits in ``lo``).
Comparisons return plain boolean arrays.

**Compared with `DoubleWord`.** A `Pair` is an ordinary pytree, so `jax.jit`,
`jax.vmap` and `jax.lax.scan` handle it with no extra setup, and
`DoubleWord(p.hi, p.lo)` / ``Pair(x.hi, x.lo)`` convert between the two.
What it lacks: existing `jax.numpy` code does not run on it (call these
functions instead), and `jax.grad` through it works in plain floats of the
component dtype, so gradients are only as accurate as that dtype. Use
`DoubleWord` for double-word gradients.

The building blocks underneath, TwoSum and TwoProduct, are in `dwax.eft`.
Drop down to them to write a double-word algorithm that is not here, or to
fuse several steps by hand.
"""

__all__ = (
    "Pair",
    "abs",
    "acos",
    "acosh",
    "add",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "ceil",
    "cholesky",
    "cos",
    "cosh",
    "digamma",
    "div",
    "dot_general",
    "eigh",
    "eq",
    "erf",
    "erfc",
    "erfinv",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "from_float",
    "gammaln",
    "ge",
    "gt",
    "integer_pow",
    "le",
    "log",
    "log1p",
    "log2",
    "logistic",
    "lt",
    "lu",
    "matmul",
    "maximum",
    "minimum",
    "mul",
    "ne",
    "neg",
    "pow",
    "rem",
    "rint",
    "rsqrt",
    "sign",
    "sin",
    "sinh",
    "sqrt",
    "square",
    "sub",
    "sum",
    "tan",
    "tanh",
    "to_numpy",
    "triangular_solve",
    "where",
)

from ._src.pair import (
    Pair,
    abs,  # noqa: A004
    acos,
    acosh,
    add,
    asin,
    asinh,
    atan,
    atan2,
    atanh,
    cbrt,
    ceil,
    cholesky,
    cos,
    cosh,
    digamma,
    div,
    dot_general,
    eigh,
    eq,
    erf,
    erfc,
    erfinv,
    exp,
    exp2,
    expm1,
    floor,
    from_float,
    gammaln,
    ge,
    gt,
    integer_pow,
    le,
    log,
    log1p,
    log2,
    logistic,
    lt,
    lu,
    matmul,
    maximum,
    minimum,
    mul,
    ne,
    neg,
    pow,  # noqa: A004
    rem,
    rint,
    rsqrt,
    sign,
    sin,
    sinh,
    sqrt,
    square,
    sub,
    sum,  # noqa: A004
    tan,
    tanh,
    to_numpy,
    triangular_solve,
    where,
)
