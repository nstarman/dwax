# Copyright (c) 2026, Nathaniel Starkman.
"""The public functional API on ``(hi, lo)`` pairs; see `dwax.pair`.

Each function guards its work the way the `DoubleWord` primitives do: an
`optimization_barrier` on the double-word operands (so XLA cannot fold a
constant operand through an error-free transformation) and a fusion fence on
the result (one XLA fusion per operation). Both are identities inside Pallas
kernels. Nothing here imports hijax or quax.
"""

__all__ = (
    "Pair",
    "abs",
    "add",
    "ceil",
    "cos",
    "div",
    "dot_general",
    "eq",
    "erf",
    "erfc",
    "exp",
    "expm1",
    "floor",
    "from_float",
    "ge",
    "gt",
    "integer_pow",
    "le",
    "log",
    "log1p",
    "log2",
    "logistic",
    "lt",
    "matmul",
    "maximum",
    "minimum",
    "mul",
    "ne",
    "neg",
    "pow",
    "sign",
    "sin",
    "sqrt",
    "square",
    "sub",
    "sum",
    "to_numpy",
    "where",
)

import builtins
import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jaxtyping import ArrayLike

from . import ops, transcendental
from .convert import split_plain
from .fence import fence
from .kernels.config import resolve_impl
from .ops import Pair

Operand = Pair | ArrayLike


# ---------------------------------------------------------------------------
# Conversions


def from_float(x: ArrayLike, dtype: Any = jnp.float32) -> Pair:
    """Split `x` into a `Pair` with components of `dtype`.

    A float wider than `dtype` (a float64 NumPy array or a Python float, with
    or without ``jax_enable_x64``) keeps its extra bits in ``lo``: about 49 of float64's
    53 bits survive in two float32s. A value outside the range of `dtype`
    becomes ``(+-inf, 0)``. Works on concrete values (split in NumPy) and on
    traced ones.

    Examples
    --------
    >>> import numpy as np
    >>> from dwax import pair
    >>> x = pair.from_float(np.float64(0.1))
    >>> x
    Pair(hi=Array(0.1, dtype=float32), lo=Array(-1.4901161e-09, dtype=float32))
    >>> float(pair.to_numpy(x))
    0.09999999999999998

    """
    if not jnp.issubdtype(dtype, jnp.floating):
        msg = f"component dtype must be a float dtype, got {dtype}"
        raise TypeError(msg)
    hi, lo = split_plain(x, dtype, numpy_width=True)
    return Pair(*lax.optimization_barrier((hi, lo)))


def to_numpy(x: Pair) -> np.ndarray:
    """Return ``hi + lo`` as a NumPy float64 array (or float128 when wider).

    Two float64 components hold more than float64 can: they are summed in
    `numpy.longdouble`, which keeps them only where that type is wider than
    float64 (x86 Linux, not macOS on Apple silicon).

    Examples
    --------
    >>> import numpy as np
    >>> from dwax import pair
    >>> pair.to_numpy(pair.from_float(np.array([0.5, 0.25])))
    array([0.5 , 0.25])

    """
    hi, lo = np.asarray(x.hi), np.asarray(x.lo)
    wide = np.float64 if hi.dtype.itemsize < 8 else np.longdouble
    return hi.astype(wide) + lo.astype(wide)


# ---------------------------------------------------------------------------
# Guards and operand handling


def _dtype(*xs: Operand) -> Any:
    dts = {jnp.dtype(x.hi.dtype) for x in xs if isinstance(x, Pair)}
    if not dts:
        msg = "at least one operand must be a Pair"
        raise TypeError(msg)
    if len(dts) > 1:
        msg = f"Pair operands must share a component dtype, got {sorted(map(str, dts))}"
        raise TypeError(msg)
    return dts.pop()


def _operand(x: Operand, dtype: Any) -> Pair:
    """Make one operand a `Pair` of ``dtype``, behind a barrier."""
    if isinstance(x, Pair):
        hi, lo = jnp.asarray(x.hi), jnp.asarray(x.lo, x.hi.dtype)
    else:
        hi, lo = split_plain(x, dtype, numpy_width=True)
    return Pair(*lax.optimization_barrier((hi, lo)))


def _operands(x: Operand, y: Operand) -> tuple[Pair, Pair]:
    """Make both operands `Pair`s of their common dtype, behind a barrier."""
    dtype = _dtype(x, y)
    return _operand(x, dtype), _operand(y, dtype)


def _binary(fn: Callable[[Pair, Pair], Pair], x: Operand, y: Operand) -> Pair:
    a, b = _operands(x, y)
    a, b = (
        Pair(*(jnp.broadcast_to(v, jnp.broadcast_shapes(a.shape, b.shape)) for v in p))
        for p in (a, b)
    )
    return fence(fn(a, b))


def _plain(y: Operand, dtype: Any) -> jax.Array | None:
    """Return `y` as a component-dtype array if it is exactly one, else None.

    Such a plain operand takes the mixed ``*_fp`` algorithms. An array of the
    component dtype qualifies; so does a Python or NumPy scalar or array that
    the component dtype holds exactly. A wider value that would need a ``lo``
    word does not: it takes the full double-word path.
    """
    if isinstance(y, Pair):
        return None
    try:
        arr = np.asarray(y)
    except jax.errors.TracerArrayConversionError:  # traced: its dtype decides
        return y if jnp.result_type(y) == dtype else None  # type: ignore[return-value]
    if isinstance(y, jax.Array):
        return y if y.dtype == dtype else None
    if not (
        jnp.issubdtype(arr.dtype, jnp.floating)
        or jnp.issubdtype(arr.dtype, jnp.integer)
    ):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        cast = arr.astype(dtype)
        exact = np.array_equal(cast.astype(arr.dtype), arr, equal_nan=True)
    return jnp.asarray(cast) if exact else None


def _mixed(
    fallback: Callable[[Pair, Pair], Pair],
    x: Operand,
    y: Operand,
    right: Callable[[Pair, jax.Array], Pair],
    left: Callable[[Pair, jax.Array], Pair] | None = None,
) -> Pair:
    """Pick the mixed algorithm when one operand is plain (`_plain`).

    ``right(x, y)`` for a `Pair` `x` and plain `y`, ``left(y, x)`` the other
    way round, else ``fallback(x, y)``.
    """
    p, q, fn = (x, y, right) if isinstance(x, Pair) else (y, x, left)
    if fn is not None and isinstance(p, Pair):
        dtype = _dtype(p)
        b = _plain(q, dtype)
        if b is not None:
            a = _operand(p, dtype)
            shape = jnp.broadcast_shapes(a.shape, jnp.shape(b))
            a = Pair(*(jnp.broadcast_to(v, shape) for v in a))
            return fence(fn(a, jnp.broadcast_to(lax.optimization_barrier(b), shape)))
    return _binary(fallback, x, y)


def _unary(fn: Callable[[Pair], Pair], x: Pair) -> Pair:
    a = _operand(x, _dtype(x))
    return fence(fn(a))


def _compare(op: str, x: Operand, y: Operand) -> jax.Array:
    a, b = _operands(x, y)
    return ops.compare(op, a, b)


# ---------------------------------------------------------------------------
# Arithmetic


def add(x: Operand, y: Operand, /) -> Pair:
    """``x + y``, relative error at most about ``3 u**2``.

    With one operand a plain array of the component dtype (or a value it holds
    exactly), DWPlusFP: ``2 u**2``, half the flops, the same value.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.add(pair.from_float(0.1), 0.2)
    >>> round(float(pair.to_numpy(x)), 14)
    0.3

    """
    return _mixed(ops.add, x, y, ops.add_fp, ops.add_fp)


def sub(x: Operand, y: Operand, /) -> Pair:
    """``x - y``, relative error at most about ``3 u**2`` (DWPlusFP as `add`).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.sub(pair.from_float(0.3), 0.1)
    >>> round(float(pair.to_numpy(x)), 14)
    0.2

    """
    return _mixed(
        ops.sub,
        x,
        y,
        lambda a, b: ops.add_fp(a, -b),
        lambda a, b: ops.add_fp(ops.neg(a), b),
    )


def mul(x: Operand, y: Operand, /) -> Pair:
    """``x * y``, relative error at most about ``11 u**2``.

    With one operand a plain array of the component dtype (or a value it holds
    exactly), DWTimesFP2: ``3 u**2`` (``2 u**2`` with an FMA), the same value.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.mul(pair.from_float(0.1), 3.0)
    >>> round(float(pair.to_numpy(x)), 14)
    0.3

    """
    return _mixed(ops.mul, x, y, ops.mul_fp, ops.mul_fp)


def div(x: Operand, y: Operand, /) -> Pair:
    """``x / y``, by long division with two correction steps.

    Under ``dwax.precision(accuracy="sloppy")``: DWDivDW2 (one correction), or
    DWDivFP3 (``3 u**2``) when `y` is a plain array of the component dtype.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.div(pair.from_float(1.0), 3.0)
    >>> round(float(pair.to_numpy(x)), 14)
    0.33333333333333

    """
    return _mixed(ops.div, x, y, ops.div_fp)


def maximum(x: Operand, y: Operand, /) -> Pair:
    """Elementwise maximum (exact, NaN-propagating).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.maximum(pair.from_float(0.1), 0.2)
    >>> round(float(pair.to_numpy(x)), 14)
    0.2

    """
    return _binary(ops.maximum, x, y)


def minimum(x: Operand, y: Operand, /) -> Pair:
    """Elementwise minimum (exact, NaN-propagating).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.minimum(pair.from_float(0.1), 0.2)
    >>> round(float(pair.to_numpy(x)), 14)
    0.1

    """
    return _binary(ops.minimum, x, y)


def neg(x: Pair, /) -> Pair:
    """``-x`` (exact).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.neg(pair.from_float(0.1))
    >>> round(float(pair.to_numpy(x)), 14)
    -0.1

    """
    return _unary(ops.neg, x)


def abs(x: Pair, /) -> Pair:  # mirrors jnp.abs
    """``|x|`` (exact).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.abs(pair.from_float(-0.1))
    >>> round(float(pair.to_numpy(x)), 14)
    0.1

    """
    return _unary(ops.abs, x)


def sign(x: Pair, /) -> Pair:
    """``sign(x)``, with ``lo = 0``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.sign(pair.from_float(-0.1))
    >>> float(pair.to_numpy(x))
    -1.0

    """
    return _unary(ops.sign, x)


def sqrt(x: Pair, /) -> Pair:
    """``sqrt(x)``, one Newton step from the component-precision root.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.sqrt(pair.from_float(2.0))
    >>> round(float(pair.to_numpy(x)), 14)
    1.4142135623731

    """
    return _unary(ops.sqrt, x)


def square(x: Pair, /) -> Pair:
    """``x * x``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.square(pair.from_float(0.1))
    >>> round(float(pair.to_numpy(x)), 14)
    0.01

    """
    return _unary(lambda a: ops.mul(a, a), x)


def integer_pow(x: Pair, n: int, /) -> Pair:
    """``x ** n`` for a Python integer `n`, by repeated squaring.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.integer_pow(pair.from_float(1.1), 3)
    >>> round(float(pair.to_numpy(x)), 14)
    1.331

    """
    if not isinstance(n, int):
        msg = f"n must be a Python int, got {type(n).__name__}"  # type: ignore[unreachable]
        raise TypeError(msg)
    return _unary(lambda a: ops.integer_pow(a, n), x)


# ---------------------------------------------------------------------------
# Comparisons (exact; normalised pairs compare lexicographically)


def lt(x: Operand, y: Operand, /) -> jax.Array:
    """``x < y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.lt(pair.from_float(1.0), 1.0 + 1e-12)
    Array(True, dtype=bool)

    """
    return _compare("lt", x, y)


def le(x: Operand, y: Operand, /) -> jax.Array:
    """``x <= y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.le(pair.from_float(1.0), 1.0)
    Array(True, dtype=bool)

    """
    return _compare("le", x, y)


def gt(x: Operand, y: Operand, /) -> jax.Array:
    """``x > y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.gt(pair.from_float(1.0 + 1e-12), 1.0)
    Array(True, dtype=bool)

    """
    return _compare("gt", x, y)


def ge(x: Operand, y: Operand, /) -> jax.Array:
    """``x >= y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.ge(pair.from_float(1.0), 1.0 + 1e-12)
    Array(False, dtype=bool)

    """
    return _compare("ge", x, y)


def eq(x: Operand, y: Operand, /) -> jax.Array:
    """``x == y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.eq(pair.from_float(1.0 + 1e-12), 1.0)
    Array(False, dtype=bool)

    """
    return _compare("eq", x, y)


def ne(x: Operand, y: Operand, /) -> jax.Array:
    """``x != y``.

    Examples
    --------
    >>> from dwax import pair
    >>> pair.ne(pair.from_float(1.0 + 1e-12), 1.0)
    Array(True, dtype=bool)

    """
    return _compare("ne", x, y)


def where(condition: ArrayLike, x: Operand, y: Operand, /) -> Pair:
    """Choose `x` where `condition` holds and `y` elsewhere (exact).

    Examples
    --------
    >>> from dwax import pair
    >>> import jax.numpy as jnp
    >>> x = pair.where(jnp.array([True, False]), pair.from_float(0.1), 0.0)
    >>> pair.to_numpy(x)
    array([0.1, 0. ])

    """
    a, b = _operands(x, y)
    return Pair(jnp.where(condition, a.hi, b.hi), jnp.where(condition, a.lo, b.lo))


# ---------------------------------------------------------------------------
# Elementary functions


def exp(x: Pair, /) -> Pair:
    """``exp(x)``, a few ``u**2``; ``lo`` underflows for very negative `x`.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.exp(pair.from_float(1.0))
    >>> round(float(pair.to_numpy(x)), 14)
    2.71828182845904

    """
    return _unary(transcendental.exp, x)


def expm1(x: Pair, /) -> Pair:
    """``exp(x) - 1``, accurate near zero.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.expm1(pair.from_float(1e-10))
    >>> float(pair.to_numpy(x))
    1.0000000000499996e-10

    """
    return _unary(transcendental.expm1, x)


def log(x: Pair, /) -> Pair:
    """Natural logarithm, a few ``u**2`` across the whole range.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.log(pair.from_float(10.0))
    >>> round(float(pair.to_numpy(x)), 14)
    2.30258509299405

    """
    return _unary(transcendental.log, x)


def log1p(x: Pair, /) -> Pair:
    """``log(1 + x)``, accurate near zero.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.log1p(pair.from_float(1e-10))
    >>> float(pair.to_numpy(x))
    9.999999999499997e-11

    """
    return _unary(transcendental.log1p, x)


def log2(x: Pair, /) -> Pair:
    """Base-2 logarithm, with ``1 / ln 2`` held to double-word precision.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.log2(pair.from_float(10.0))
    >>> round(float(pair.to_numpy(x)), 14)
    3.32192809488736

    """
    return _unary(transcendental.log2, x)


def logistic(x: Pair, /) -> Pair:
    """Return the logistic sigmoid ``1 / (1 + exp(-x))``, a few ``u**2``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.logistic(pair.from_float(-30.0))
    >>> f"{pair.to_numpy(x):.10e}"
    '9.3576229688e-14'

    """
    return _unary(transcendental.logistic, x)


def pow(x: Operand, y: Operand, /) -> Pair:  # mirrors lax.pow
    """``x ** y`` as ``exp(y log|x|)``, good to about ``(few + |y ln x|) u**2``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.pow(pair.from_float(2.0), 0.5)
    >>> round(float(pair.to_numpy(x)), 14)
    1.4142135623731

    """
    return _binary(transcendental.pow, x, y)


def sin(x: Pair, /) -> Pair:
    """``sin(x)``; plain component precision for ``|x| >= 2**(p-2)``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.sin(pair.from_float(1.0))
    >>> round(float(pair.to_numpy(x)), 14)
    0.8414709848079

    """
    return _unary(transcendental.sin, x)


def cos(x: Pair, /) -> Pair:
    """``cos(x)``; plain component precision for ``|x| >= 2**(p-2)``.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.cos(pair.from_float(1.0))
    >>> round(float(pair.to_numpy(x)), 14)
    0.54030230586814

    """
    return _unary(transcendental.cos, x)


def erf(x: Pair, /) -> Pair:
    """``erf(x)``, a few ``u**2`` relative, near zero included.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.erf(pair.from_float(1e-3))
    >>> float(pair.to_numpy(x))
    0.0011283787909692373

    """
    return _unary(transcendental.erf, x)


def erfc(x: Pair, /) -> Pair:
    """``erfc(x) = 1 - erf(x)``, a few ``u**2`` relative, the far tail included.

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.erfc(pair.from_float(5.0))
    >>> float(pair.to_numpy(x))
    1.5374597944280363e-12

    """
    return _unary(transcendental.erfc, x)


def floor(x: Pair, /) -> Pair:
    """``floor(x)`` (exact).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.floor(pair.from_float(2.5))
    >>> float(pair.to_numpy(x))
    2.0

    """
    return _unary(transcendental.floor, x)


def ceil(x: Pair, /) -> Pair:
    """``ceil(x)`` (exact).

    Examples
    --------
    >>> from dwax import pair
    >>> x = pair.ceil(pair.from_float(2.5))
    >>> float(pair.to_numpy(x))
    3.0

    """
    return _unary(lambda a: ops.neg(transcendental.floor(ops.neg(a))), x)


# ---------------------------------------------------------------------------
# Reductions


def sum(x: Pair, /, axis: int | Sequence[int] | None = None) -> Pair:
    """Sum over `axis` (all axes by default) with a pairwise double-word sum.

    The error grows like ``log2(n) u**2``. Uses dwax's Pallas kernel when the
    kernel mode (`dwax.set_kernel_mode`) selects it.

    Examples
    --------
    >>> from dwax import pair
    >>> import numpy as np
    >>> x = pair.from_float(np.full((2, 3), 0.1))
    >>> pair.to_numpy(pair.sum(x, axis=1))
    array([0.3, 0.3])

    """
    from .kernels.sum import row_sum  # noqa: PLC0415

    a = _operand(x, _dtype(x))
    ndim = a.ndim
    if axis is None:
        axes = tuple(range(ndim))
    else:
        axes = (axis,) if isinstance(axis, int) else tuple(axis)
        axes = tuple(sorted({ax % ndim if ndim else ax for ax in axes}))
    return fence(row_sum(a, axes, impl=resolve_impl()))


def dot_general(
    lhs: Operand,
    rhs: Operand,
    /,
    dimension_numbers: tuple[
        tuple[Sequence[int], Sequence[int]], tuple[Sequence[int], Sequence[int]]
    ],
) -> Pair:
    """`jax.lax.dot_general` with exact products and compensated sums.

    The output layout matches `jax.lax.dot_general` (batch, lhs free, rhs
    free). Uses dwax's Pallas kernel when the kernel mode selects it.

    Examples
    --------
    >>> from dwax import pair
    >>> import numpy as np
    >>> a = pair.from_float(np.full((2, 3), 0.1))
    >>> b = pair.from_float(np.full(3, 2.0))
    >>> dn = (((1,), (0,)), ((), ()))
    >>> pair.to_numpy(pair.dot_general(a, b, dn))
    array([0.6, 0.6])

    """
    from .kernels.matmul import batched_matmul  # noqa: PLC0415

    a, b = _operands(lhs, rhs)
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(a.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(b.ndim) if d not in rc and d not in rb]
    batch = tuple(a.shape[d] for d in lb)
    m_shape = tuple(a.shape[d] for d in lfree)
    n_shape = tuple(b.shape[d] for d in rfree)
    bsz, m, n = math.prod(batch), math.prod(m_shape), math.prod(n_shape)
    k = math.prod(a.shape[d] for d in lc)

    def canon(p: Pair, perm: list[int], shape: tuple[int, ...]) -> Pair:
        return Pair(*(jnp.transpose(v, perm).reshape(shape) for v in p))

    a = canon(a, [*lb, *lfree, *lc], (bsz, m, k))
    b = canon(b, [*rb, *rc, *rfree], (bsz, k, n))
    out = batched_matmul(a, b, impl=resolve_impl())
    shape = (*batch, *m_shape, *n_shape)
    return fence(Pair(out.hi.reshape(shape), out.lo.reshape(shape)))


def matmul(a: Operand, b: Operand, /) -> Pair:
    """Return ``a @ b`` for 1-D or 2-D operands, or stacks with equal batch shape.

    For other layouts use `dot_general`.

    Examples
    --------
    >>> from dwax import pair
    >>> import numpy as np
    >>> a = pair.from_float(np.eye(2))
    >>> pair.to_numpy(pair.matmul(a, np.array([0.1, 0.2])))
    array([0.1, 0.2])

    """
    sa = a.shape if isinstance(a, Pair) else jnp.shape(a)
    sb = b.shape if isinstance(b, Pair) else jnp.shape(b)
    na, nb = len(sa), len(sb)
    if na == 0 or nb == 0:
        msg = "matmul operands must have at least one dimension"
        raise ValueError(msg)
    if na > 2 or nb > 2:
        if na != nb or sa[:-2] != sb[:-2]:
            msg = f"matmul batch shapes must match, got {sa} and {sb}"
            raise ValueError(msg)
        batch = tuple(range(na - 2))
        return dot_general(a, b, (((na - 1,), (nb - 2,)), (batch, batch)))
    return dot_general(a, b, (((na - 1,), (builtins.max(nb - 2, 0),)), ((), ())))
