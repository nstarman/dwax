# Copyright (c) 2026, Nathaniel Starkman.
"""`quax` dispatch rules: `jax.lax` primitives onto the hijax primitives.

Each rule unwraps `DoubleWord` arguments to their hijax leaves, lifts plain
array operands to double-word (``lo = 0``), broadcasts scalars, binds the hijax
primitive, and wraps the result back up. Importing this module registers them.
"""

# One short rule per primitive: long, but flat.
# pylint: disable=too-many-lines

import importlib
import itertools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import quax
from jax import lax
from jax.core import Tracer
from jax.extend.core import Primitive
from jaxtyping import Array, ArrayLike

from . import intops, prims
from .convert import refuse_complex, split_plain as _split_plain
from .core import DoubleWord
from .dint import DoubleInt
from .fence import assert_plain
from .hitype import DW
from .scatter import negated, scatter_apply, scatter_combine

# `add_any`, used for cotangent accumulation; private, so look it up softly.
_add_any_p: Any = getattr(
    importlib.import_module("jax._src.ad_util"), "add_jaxvals_p", None
)

# quax's own rule for `lax.custom_linear_solve`; private too. Without it a solve
# fails, which is better than losing its derivative.
_linear_solve: Any = getattr(
    importlib.import_module("quax._primitives"), "linear_solve_quax", None
)

Operand = DoubleWord | ArrayLike


# ---------------------------------------------------------------------------
# Helpers


def _dtype_of(*xs: Operand) -> Any:
    """Return the widest component dtype among the `DoubleWord` operands."""
    dts = [x.component_dtype for x in xs if isinstance(x, DoubleWord)]
    return max(dts, key=lambda d: jnp.finfo(d).nmant)


def _lift(x: Operand, dtype: Any, shape: tuple[int, ...] | None = None) -> DW:
    """Make a hijax leaf for `x`, cast to `dtype` and broadcast to `shape`."""
    if isinstance(x, DoubleWord):
        leaf = prims.cast(x.leaf, dtype)
    else:
        if isinstance(x, Tracer) and jnp.issubdtype(x.dtype, jnp.floating):
            x = assert_plain(x)
        hi, lo = _split_plain(x, dtype)
        # Hide the parts from XLA's algebraic simplifier: with a constant
        # operand it folds TwoSum's `(s - a)` back to `b`, which zeroes the
        # error term (u / (1 + u) lost seven digits under jit without this).
        hi, lo = lax.optimization_barrier((hi, lo))
        leaf = prims.pack(hi, lo, normalize=False)
    ty = jax.typeof(leaf)
    if shape is not None and tuple(ty.shape) != tuple(shape):
        leaf = prims.linear(
            lax.broadcast_in_dim_p,
            leaf,
            shape=tuple(shape),
            broadcast_dimensions=tuple(range(len(shape) - len(ty.shape), len(shape))),
            sharding=None,
        )
    return leaf


def _lift_all(*xs: Operand) -> list[DW]:
    dtype = _dtype_of(*xs)
    shape = jnp.broadcast_shapes(*(jnp.shape(x) for x in xs))
    return [_lift(x, dtype, shape) for x in xs]


# ---------------------------------------------------------------------------
# Arithmetic and comparisons
#
# `**_` ignores the primitive params these do not use (`out_dtype`,
# `accuracy`, `out_sharding`, ...), as the rules did before `unwrap=`.


@quax.register(lax.add_p, unwrap=DoubleWord)
def add_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("add", x, y)


@quax.register(lax.sub_p, unwrap=DoubleWord)
def sub_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("sub", x, y)


@quax.register(lax.mul_p, unwrap=DoubleWord)
def mul_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("mul", x, y)


@quax.register(lax.div_p, unwrap=DoubleWord)
def div_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("div", x, y)


@quax.register(lax.pow_p, unwrap=DoubleWord)
def pow_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("pow", x, y)


@quax.register(lax.atan2_p, unwrap=DoubleWord)
def atan2_dw(y: DW, x: DW, /, **_: Any) -> DW:
    return prims.elementwise("atan2", y, x)


@quax.register(lax.rem_p, unwrap=DoubleWord)
def rem_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("rem", x, y)


@quax.register(lax.max_p, unwrap=DoubleWord)
def max_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("max", x, y)


@quax.register(lax.min_p, unwrap=DoubleWord)
def min_dw(x: DW, y: DW, /, **_: Any) -> DW:
    return prims.elementwise("min", x, y)


if _add_any_p is not None:  # cotangent accumulation
    quax.register(_add_any_p, unwrap=DoubleWord)(add_dw)


@quax.register(lax.lt_p, unwrap=DoubleWord)
def lt_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("lt", x, y)


@quax.register(lax.le_p, unwrap=DoubleWord)
def le_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("le", x, y)


@quax.register(lax.gt_p, unwrap=DoubleWord)
def gt_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("gt", x, y)


@quax.register(lax.ge_p, unwrap=DoubleWord)
def ge_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("ge", x, y)


@quax.register(lax.eq_p, unwrap=DoubleWord)
def eq_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("eq", x, y)


@quax.register(lax.ne_p, unwrap=DoubleWord)
def ne_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("ne", x, y)


# The total orders, which `jnp.searchsorted` compares with.
@quax.register(lax.lt_to_p, unwrap=DoubleWord)
def lt_to_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("lt_to", x, y)


@quax.register(lax.le_to_p, unwrap=DoubleWord)
def le_to_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("le_to", x, y)


@quax.register(lax.eq_to_p, unwrap=DoubleWord)
def eq_to_dw(x: DW, y: DW, /, **_: Any) -> Array:
    return prims.compare("eq_to", x, y)


@quax.register(lax.neg_p, unwrap=DoubleWord)
def neg_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("neg", x)


@quax.register(lax.abs_p, unwrap=DoubleWord)
def abs_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("abs", x)


@quax.register(lax.sign_p, unwrap=DoubleWord)
def sign_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("sign", x)


@quax.register(lax.sqrt_p, unwrap=DoubleWord)
def sqrt_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("sqrt", x)


@quax.register(lax.exp_p, unwrap=DoubleWord)
def exp_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("exp", x)


@quax.register(lax.expm1_p, unwrap=DoubleWord)
def expm1_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("expm1", x)


@quax.register(lax.log_p, unwrap=DoubleWord)
def log_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("log", x)


@quax.register(lax.log1p_p, unwrap=DoubleWord)
def log1p_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("log1p", x)


@quax.register(lax.logistic_p, unwrap=DoubleWord)
def logistic_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("logistic", x)


@quax.register(lax.sin_p, unwrap=DoubleWord)
def sin_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("sin", x)


@quax.register(lax.cos_p, unwrap=DoubleWord)
def cos_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("cos", x)


@quax.register(lax.tan_p, unwrap=DoubleWord)
def tan_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("tan", x)


@quax.register(lax.asin_p, unwrap=DoubleWord)
def asin_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("asin", x)


@quax.register(lax.acos_p, unwrap=DoubleWord)
def acos_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("acos", x)


@quax.register(lax.atan_p, unwrap=DoubleWord)
def atan_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("atan", x)


@quax.register(lax.sinh_p, unwrap=DoubleWord)
def sinh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("sinh", x)


@quax.register(lax.cosh_p, unwrap=DoubleWord)
def cosh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("cosh", x)


@quax.register(lax.tanh_p, unwrap=DoubleWord)
def tanh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("tanh", x)


@quax.register(lax.asinh_p, unwrap=DoubleWord)
def asinh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("asinh", x)


@quax.register(lax.acosh_p, unwrap=DoubleWord)
def acosh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("acosh", x)


@quax.register(lax.atanh_p, unwrap=DoubleWord)
def atanh_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("atanh", x)


@quax.register(lax.exp2_p, unwrap=DoubleWord)
def exp2_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("exp2", x)


@quax.register(lax.cbrt_p, unwrap=DoubleWord)
def cbrt_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("cbrt", x)


@quax.register(lax.rsqrt_p, unwrap=DoubleWord)
def rsqrt_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("rsqrt", x)


@quax.register(lax.round_p, unwrap=DoubleWord)
def round_dw(x: DW, /, *, rounding_method: Any, **_: Any) -> DW:
    even = rounding_method == lax.RoundingMethod.TO_NEAREST_EVEN
    return prims.elementwise("round_even" if even else "round_away", x)


@quax.register(lax.erf_p, unwrap=DoubleWord)
def erf_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("erf", x)


@quax.register(lax.erfc_p, unwrap=DoubleWord)
def erfc_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("erfc", x)


@quax.register(lax.erf_inv_p, unwrap=DoubleWord)
def erf_inv_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("erfinv", x)


@quax.register(lax.lgamma_p, unwrap=DoubleWord)
def lgamma_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("gammaln", x)


@quax.register(lax.digamma_p, unwrap=DoubleWord)
def digamma_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("digamma", x)


@quax.register(lax.polygamma_p)
def polygamma_dw(m: ArrayLike, x: DoubleWord, /, **_: Any) -> DoubleWord:
    # The derivative of `digamma` binds this with a constant `m = 1`.
    order = None if isinstance(m, Tracer) else np.unique(np.asarray(m))
    if order is None or order.size != 1 or order[0] not in {0, 1}:
        msg = "DoubleWord supports polygamma(m, x) only for a constant m of 0 or 1"
        raise NotImplementedError(msg)
    shape = jnp.broadcast_shapes(jnp.shape(m), x.shape)
    op = "trigamma" if order[0] else "digamma"
    return DoubleWord(prims.elementwise(op, _lift(x, x.component_dtype, shape)))


@quax.register(lax.floor_p, unwrap=DoubleWord)
def floor_dw(x: DW, /, **_: Any) -> DW:
    return prims.elementwise("floor", x)


_log2_p: Any = getattr(lax, "log2_p", None)  # a primitive of its own from JAX 0.12
if _log2_p is not None:

    @quax.register(_log2_p, unwrap=DoubleWord)
    def log2_dw(x: DW, /, **_: Any) -> DW:
        return prims.elementwise("log2", x)


@quax.register(lax.ceil_p, unwrap=DoubleWord)
def ceil_dw(x: DW, /, **_: Any) -> DW:
    return prims.neg(prims.elementwise("floor", prims.neg(x)))


@quax.register(lax.clamp_p, unwrap=DoubleWord)
def clamp_dw(lo: DW, x: DW, hi: DW, /, **_: Any) -> DW:
    return prims.elementwise("min", prims.elementwise("max", x, lo), hi)


if hasattr(lax, "square_p"):

    @quax.register(lax.square_p, unwrap=DoubleWord)
    def square_dw(x: DW, /, **_: Any) -> DW:
        return prims.mul(x, x)


# From JAX 0.12, in its derivatives of `tanh`, `asin`, `acos` and `atanh`.
_one_minus_square_p: Any = getattr(lax, "one_minus_square_p", None)
if _one_minus_square_p is not None:

    @quax.register(_one_minus_square_p, unwrap=DoubleWord)
    def one_minus_square_dw(x: DW, /, **_: Any) -> DW:
        return prims.one_minus_square(x)


# From JAX 0.12, in `jnp.polyval`; before, that is a multiply-add loop.
_polynomial_p: Any = getattr(lax, "polynomial_p", None)
if _polynomial_p is not None:

    @quax.register(_polynomial_p)
    def polynomial_dw(
        x: Operand, /, *coeffs: Operand, **params: Any
    ) -> DoubleWord | Array:
        """``sum_k coeffs[k] x**k`` by Horner's rule."""
        if not any(isinstance(v, DoubleWord) for v in (x, *coeffs)):
            return _polynomial_p.bind(x, *coeffs, **params)
        x_, *cs = _lift_all(x, *coeffs)
        out = cs[-1]
        for c in reversed(cs[:-1]):
            out = prims.add(prims.mul(out, x_), c)
        return DoubleWord(out)


@quax.register(lax.integer_pow_p, unwrap=DoubleWord)
def integer_pow_dw(x: DW, /, *, y: int, **_: Any) -> DW:
    return prims.integer_pow(x, y)


@quax.register(lax.is_finite_p)
def is_finite_dw(x: DoubleWord, /) -> Array:
    return jnp.isfinite(x.hi)


# ---------------------------------------------------------------------------
# Reductions and contractions


@quax.register(lax.reduce_sum_p, unwrap=DoubleWord)
def reduce_sum_dw(x: DW, /, *, axes: tuple[int, ...], **_: Any) -> DW:
    return prims.reduce_sum(x, tuple(axes))


def _reduce_extremum(op: str, x: DW, axes: tuple[int, ...]) -> DW:
    """Max or min over `axes` by a balanced tree of the exact elementwise op.

    Exact, NaN-propagating, and differentiable through the elementwise rule
    (a tie sends the whole tangent to one element, where JAX's own
    `reduce_max` splits it among the ties).
    """
    for axis in sorted(axes, reverse=True):
        n = jax.typeof(x).shape[axis]
        if n == 0:  # the identity of max (min): -inf (+inf)
            ty = jax.typeof(x)
            shape = tuple(s for d, s in enumerate(ty.shape) if d != axis)
            fill = jnp.full(shape, -jnp.inf if op == "max" else jnp.inf, ty.dtype)
            x = _lift(fill, ty.dtype)
            continue
        while n > 1:
            # Halves of ceil(n / 2): for odd n they share the middle element,
            # which meets itself (no concatenate, whose transpose needs split).
            c = n - n // 2
            a, b = _slice_along(x, axis, 0, c), _slice_along(x, axis, n - c, n)
            x, n = prims.elementwise(op, a, b), c
        x = prims.linear(lax.squeeze_p, x, dimensions=(axis,))
    return x


@quax.register(lax.reduce_max_p, unwrap=DoubleWord)
def reduce_max_dw(x: DW, /, *, axes: tuple[int, ...], **_: Any) -> DW:
    return _reduce_extremum("max", x, tuple(int(a) for a in axes))


@quax.register(lax.reduce_min_p, unwrap=DoubleWord)
def reduce_min_dw(x: DW, /, *, axes: tuple[int, ...], **_: Any) -> DW:
    return _reduce_extremum("min", x, tuple(int(a) for a in axes))


@quax.register(lax.reduce_prod_p, unwrap=DoubleWord)
def reduce_prod_dw(x: DW, /, *, axes: tuple[int, ...], **_: Any) -> DW:
    """Product over `axes` by a balanced tree of elementwise products."""
    one = _lift(jnp.ones((), jax.typeof(x).dtype), jax.typeof(x).dtype)
    for axis in sorted((int(a) for a in axes), reverse=True):
        n = jax.typeof(x).shape[axis]
        while n != 1:
            if n % 2 or n == 0:  # pad to an even length with a 1
                ndim = jax.typeof(x).ndim
                config = tuple((0, int(d == axis), 0) for d in range(ndim))
                x, n = prims.linear(lax.pad_p, x, one, padding_config=config), n + 1
                continue
            c = n // 2
            a, b = _slice_along(x, axis, 0, c), _slice_along(x, axis, c, n)
            x, n = prims.mul(a, b), c
        x = prims.linear(lax.squeeze_p, x, dimensions=(axis,))
    return x


def _arg_extremum(op: str, x: DW, axis: int, index_dtype: Any) -> Array:
    # The first element equal to the extremum, or the first NaN, as jnp does.
    m = _reduce_extremum(op, x, (axis,))
    ty = jax.typeof(x)
    kept = tuple(d for d in range(len(ty.shape)) if d != axis)
    mb = prims.linear(
        lax.broadcast_in_dim_p,
        m,
        shape=tuple(ty.shape),
        broadcast_dimensions=kept,
        sharding=None,
    )
    hi, _ = prims.unpack(x)
    hit = prims.compare("eq", x, mb) | jnp.isnan(hi)
    return jnp.argmax(hit, axis=axis).astype(index_dtype)


@quax.register(lax.argmax_p, unwrap=DoubleWord)
def argmax_dw(x: DW, /, *, axes: tuple[int, ...], index_dtype: Any) -> Array:
    return _arg_extremum("max", x, int(axes[0]), index_dtype)


@quax.register(lax.argmin_p, unwrap=DoubleWord)
def argmin_dw(x: DW, /, *, axes: tuple[int, ...], index_dtype: Any) -> Array:
    return _arg_extremum("min", x, int(axes[0]), index_dtype)


_CUMULATIVE = {  # op -> the identity it pads with
    "add": 0.0,
    "mul": 1.0,
    "max": -math.inf,
    "min": math.inf,
}


def _cumulative(op: str, x: DW, axis: int, *, reverse: bool) -> DW:
    """Inclusive scan along `axis`.

    The step-doubling scan of Hillis and Steele, "Data parallel algorithms",
    Communications of the ACM 29(12), 1986.

    ``ceil(log2(n))`` steps, each combining every element with the one ``d``
    before it (shifted in by a pad with the identity), ``d = 1, 2, 4, ...``.
    Each result is a balanced tree over its prefix, so a cumulative sum has
    the error of a pairwise sum, about ``log2(n) u**2``; max and min are
    exact. Built from `Linear` slices and pads and `Elementwise` ops, so it
    differentiates in either order.
    """
    ty = jax.typeof(x)
    n = ty.shape[axis]
    if reverse:
        x = prims.linear(lax.rev_p, x, dimensions=(axis,))
    pv = _lift(jnp.asarray(_CUMULATIVE[op], ty.dtype), ty.dtype)
    d = 1
    while d < n:
        config = tuple((d, 0, 0) if a == axis else (0, 0, 0) for a in range(ty.ndim))
        shifted = prims.linear(
            lax.pad_p, _slice_along(x, axis, 0, n - d), pv, padding_config=config
        )
        x = prims.elementwise(op, x, shifted)
        d *= 2
    if reverse:
        x = prims.linear(lax.rev_p, x, dimensions=(axis,))
    return x


@quax.register(lax.cumsum_p, unwrap=DoubleWord)
def cumsum_dw(x: DW, /, *, axis: int, reverse: bool, **_: Any) -> DW:
    return _cumulative("add", x, axis, reverse=reverse)


@quax.register(lax.cumprod_p, unwrap=DoubleWord)
def cumprod_dw(x: DW, /, *, axis: int, reverse: bool, **_: Any) -> DW:
    return _cumulative("mul", x, axis, reverse=reverse)


@quax.register(lax.cummax_p, unwrap=DoubleWord)
def cummax_dw(x: DW, /, *, axis: int, reverse: bool, **_: Any) -> DW:
    return _cumulative("max", x, axis, reverse=reverse)


@quax.register(lax.cummin_p, unwrap=DoubleWord)
def cummin_dw(x: DW, /, *, axis: int, reverse: bool, **_: Any) -> DW:
    return _cumulative("min", x, axis, reverse=reverse)


def _dot(lhs: Operand, rhs: Operand, dimension_numbers: Any) -> DoubleWord:
    """Canonicalise to ``(B, M, K) @ (B, K, N)`` and bind `Matmul`."""
    dtype = _dtype_of(lhs, rhs)
    a, b = _lift(lhs, dtype), _lift(rhs, dtype)
    ta, tb = jax.typeof(a), jax.typeof(b)
    (lc, rc), (lb, rb) = dimension_numbers
    lfree = [d for d in range(ta.ndim) if d not in lc and d not in lb]
    rfree = [d for d in range(tb.ndim) if d not in rc and d not in rb]
    batch = tuple(ta.shape[d] for d in lb)
    m_shape = tuple(ta.shape[d] for d in lfree)
    n_shape = tuple(tb.shape[d] for d in rfree)
    bsz, m, n = math.prod(batch), math.prod(m_shape), math.prod(n_shape)
    k = math.prod(ta.shape[d] for d in lc)

    def canon(x: DW, perm: list[int], shape: tuple[int, ...]) -> DW:
        if perm != list(range(len(perm))):
            x = prims.linear(lax.transpose_p, x, permutation=tuple(perm))
        return prims.reshape(x, shape)

    a = canon(a, [*lb, *lfree, *lc], (bsz, m, k))
    b = canon(b, [*rb, *rc, *rfree], (bsz, k, n))
    out = prims.reshape(prims.matmul(a, b), (*batch, *m_shape, *n_shape))
    return DoubleWord(out)


# Not `unwrap=`: `_dot` lifts each operand without broadcasting them together.
@quax.register(lax.dot_general_p)
def dot_general_dw_dw(
    lhs: DoubleWord, rhs: DoubleWord, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lhs, rhs, dimension_numbers)


@quax.register(lax.dot_general_p)
def dot_general_dw_array(
    lhs: DoubleWord, rhs: ArrayLike, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lhs, rhs, dimension_numbers)


@quax.register(lax.dot_general_p)
def dot_general_array_dw(
    lhs: ArrayLike, rhs: DoubleWord, /, *, dimension_numbers: Any, **params: Any
) -> DoubleWord:
    return _dot(lhs, rhs, dimension_numbers)


@quax.register(lax.conv_general_dilated_p)
def conv_general_dilated_dw(lhs: Operand, rhs: Operand, /, **params: Any) -> Any:
    prim = lax.conv_general_dilated_p
    if not (isinstance(lhs, DoubleWord) or isinstance(rhs, DoubleWord)):
        return prim.bind(lhs, rhs, **params)
    for name in ("preferred_element_type", "out_sharding"):
        if params.get(name) is not None:
            msg = f"a convolution of a DoubleWord does not support `{name}`"
            raise NotImplementedError(msg)
    plain = [jax.ShapeDtypeStruct(jnp.shape(x), jnp.float32) for x in (lhs, rhs)]
    shape = jax.eval_shape(lambda *xs: prim.bind(*xs, **params), *plain).shape
    # Lifted here, as `lhs` turns plain if there is no window to gather.
    rhs = DoubleWord(_lift(rhs, _dtype_of(lhs, rhs)))
    return _conv(lhs, rhs, shape, params)


@quax.quaxify
def _conv(lhs: Any, rhs: Any, shape: tuple[int, ...], params: dict[str, Any]) -> Any:
    """Convolve by gathering the windows of `lhs`, then one `dot_general`."""
    lhs_spec, rhs_spec, out_spec = params["dimension_numbers"]
    groups = max(params["feature_group_count"], params["batch_group_count"])
    batch, _, *outs = (shape[d] for d in out_spec)
    lhs, rhs = jnp.transpose(lhs, lhs_spec), jnp.transpose(rhs, rhs_spec)
    out_features, in_features, *widths = rhs.shape

    # To (group, batch, feature, *space) and (group, feature out, in, *window).
    if params["batch_group_count"] > 1:
        lhs = lhs.reshape(groups, batch, *lhs.shape[1:])
    else:
        lhs = lhs.reshape(batch, groups, in_features, *lhs.shape[2:])
        lhs = jnp.moveaxis(lhs, 1, 0)
    rhs = rhs.reshape(groups, out_features // groups, in_features, *widths)

    # Turn each space axis of `lhs` into two, (position, place in the window).
    for d, (n, width) in enumerate(zip(outs, widths, strict=True)):
        axis = 3 + 2 * d
        size, step = lhs.shape[axis], params["lhs_dilation"][d]
        start = params["window_strides"][d] * np.arange(n) - params["padding"][d][0]
        at = start[:, None] + params["rhs_dilation"][d] * np.arange(width)
        inside = (at >= 0) & (at < size * step) & (at % step == 0)
        # One more element, a zero, for the places outside `lhs`.
        lhs = jnp.pad(lhs, [(0, int(i == axis)) for i in range(lhs.ndim)])
        lhs = jnp.take(lhs, np.where(inside, at // step, size), axis, mode="clip")

    space = range(len(widths))
    out = lax.dot_general(
        lhs,
        rhs,
        (([2, *(4 + 2 * d for d in space)], [2, *(3 + d for d in space)]), ([0], [0])),
    )  # (group, batch, *position, feature out)
    out = jnp.moveaxis(out, 0, -2).reshape(batch, *outs, out_features)
    return jnp.transpose(jnp.moveaxis(out, -1, 1), np.argsort(out_spec).tolist())


# ---------------------------------------------------------------------------
# Linear algebra


@quax.register(lax.linalg.cholesky_p, unwrap=DoubleWord)
def cholesky_dw(x: DW, /, **params: Any) -> DW:
    return prims.linalg_bind(lax.linalg.cholesky_p, x, **params)


@quax.register(lax.linalg.eigh_p, unwrap=DoubleWord)
def eigh_dw(x: DW, /, **params: Any) -> list[DW]:
    return prims.linalg_bind(lax.linalg.eigh_p, x, **params)


@quax.register(lax.linalg.lu_p, unwrap=DoubleWord)
def lu_dw(x: DW, /, **params: Any) -> list[Any]:
    lu, pivots, perm = prims.linalg_bind(lax.linalg.lu_p, x, **params)
    # hijax gives the integers a tangent too, and `lu_pivots_to_permutation` has no
    # derivative rule. The derivative of `&` is zero, so that drops the tangent.
    return [lu, pivots & pivots, perm & perm]


@quax.register(lax.linalg.triangular_solve_p)
def triangular_solve_dw(a: Operand, b: Operand, /, **params: Any) -> DoubleWord | Array:
    prim = lax.linalg.triangular_solve_p
    if not (isinstance(a, DoubleWord) or isinstance(b, DoubleWord)):
        return prim.bind(a, b, **params)
    dtype = _dtype_of(a, b)
    return DoubleWord(
        prims.linalg_bind(prim, _lift(a, dtype), _lift(b, dtype), **params)
    )


@quax.register(lax.linear_solve_p)
def linear_solve_dw(*args: Operand, const_lengths: Any, jaxprs: Any) -> list[Any]:
    xs = _linear_solve(*args, const_lengths=const_lengths, jaxprs=jaxprs)
    # The constants of `matvec`, which come first, are the matrix.
    matrix = [
        a.leaf if isinstance(a, DoubleWord) else a
        for a in args[: const_lengths.matvec]
        if isinstance(a, DoubleWord) or jnp.issubdtype(jnp.result_type(a), jnp.floating)
    ]
    return [
        DoubleWord(prims.solution_of(x.leaf, *matrix))
        if isinstance(x, DoubleWord)
        else x
        for x in xs
    ]


# ---------------------------------------------------------------------------
# Rearrangements: one generic hijax primitive


def _linear(prim: Primitive, x: DW, params: dict[str, Any]) -> DW:
    return prims.linear(prim, x, **params)


@quax.register(lax.broadcast_in_dim_p, unwrap=DoubleWord)
def broadcast_in_dim_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.broadcast_in_dim_p, x, params)


@quax.register(lax.reshape_p, unwrap=DoubleWord)
def reshape_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.reshape_p, x, params)


@quax.register(lax.transpose_p, unwrap=DoubleWord)
def transpose_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.transpose_p, x, params)


@quax.register(lax.squeeze_p, unwrap=DoubleWord)
def squeeze_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.squeeze_p, x, params)


@quax.register(lax.slice_p, unwrap=DoubleWord)
def slice_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.slice_p, x, params)


@quax.register(lax.rev_p, unwrap=DoubleWord)
def rev_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.rev_p, x, params)


@quax.register(lax.copy_p, unwrap=DoubleWord)
def copy_dw(x: DW, /, **params: Any) -> DW:
    return _linear(lax.copy_p, x, params)


@quax.register(lax.device_put_p)
def device_put_dw(*xs: Operand, **params: Any) -> list[DoubleWord | Array]:
    # Each parameter has one entry per operand.
    out: list[DoubleWord | Array] = []
    for i, x in enumerate(xs):
        own = {k: v[i : i + 1] for k, v in params.items()}
        if isinstance(x, DoubleWord):
            out.append(DoubleWord(_linear(lax.device_put_p, x.leaf, own)))
        else:
            out.extend(lax.device_put_p.bind(x, **own))
    return out


@quax.register(lax.select_n_p)
def select_n_dw(which: ArrayLike, /, *cases: Operand) -> DoubleWord | Array:
    if not any(isinstance(c, DoubleWord) for c in cases):  # plum matches all-array
        return lax.select_n_p.bind(which, *cases)
    leaves = _lift_all(*cases)
    shape = jax.typeof(leaves[0]).shape
    which = jnp.broadcast_to(which, shape)
    return DoubleWord(prims.select(which, *leaves))


@quax.register(lax.concatenate_p)
def concatenate_dw(*xs: Operand, dimension: int) -> DoubleWord | Array:
    if not any(isinstance(x, DoubleWord) for x in xs):
        return lax.concatenate_p.bind(*xs, dimension=dimension)
    dtype = _dtype_of(*xs)
    leaves = [_lift(x, dtype) for x in xs]
    return DoubleWord(prims.linear(lax.concatenate_p, *leaves, dimension=dimension))


if hasattr(lax, "stack_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.stack_p)
    def stack_dw(*xs: Operand, axis: int) -> DoubleWord | Array:
        if not any(isinstance(x, DoubleWord) for x in xs):
            return lax.stack_p.bind(*xs, axis=axis)
        dtype = _dtype_of(*xs)
        leaves = [_lift(x, dtype) for x in xs]
        return DoubleWord(prims.linear(lax.stack_p, *leaves, axis=axis))


@quax.register(lax.sort_p)
def sort_dw(
    *operands: DoubleWord | DoubleInt | ArrayLike,
    dimension: int,
    is_stable: bool,
    num_keys: int,
) -> Any:
    # A normalised pair sorts as the keys (hi, lo). Sort positions with them,
    # then move whole double words, so that gradients follow the elements.
    if not any(isinstance(x, DoubleWord) for x in operands):
        return lax.sort_p.bind(
            *operands, dimension=dimension, is_stable=is_stable, num_keys=num_keys
        )
    keys: list[Any] = []
    for x in operands[:num_keys]:
        if isinstance(x, DoubleWord):
            keys.extend(map(lax.stop_gradient, prims.unpack(x.leaf)))
        elif isinstance(x, DoubleInt):
            keys.extend((x.hi, x.lo))
        else:
            keys.append(x)
    shape = jnp.shape(operands[0])
    pos = lax.broadcasted_iota(jnp.int32, shape, dimension)
    *_, order = lax.sort_p.bind(
        *keys, pos, dimension=dimension, is_stable=is_stable, num_keys=len(keys)
    )
    return [_take(x, order, dimension) for x in operands]


@quax.quaxify
def _take(x: Any, order: Array, axis: int) -> Any:
    """Return the elements of `x` at the distinct positions `order` along `axis`."""
    at = list(jnp.indices(order.shape, dtype=jnp.int32, sparse=True))
    at[axis] = order
    return x.at[tuple(at)].get(mode="clip", unique_indices=True)


@quax.register(lax.top_k_p)
def top_k_dw(
    x: DoubleWord, /, *, k: int, axis: int, **_: Any
) -> tuple[DoubleWord, Array]:
    # Sort by `lo`, so that JAX's own `top_k` of `hi`, which puts the first of two
    # equal values first, gives the order of both words.
    hi, lo = map(lax.stop_gradient, prims.unpack(x.leaf))
    order = jnp.argsort(-lo, axis=axis)
    top = lax.top_k(jnp.take_along_axis(hi, order, axis), k, axis=axis)[1]
    order = jnp.take_along_axis(order, top, axis).astype(top.dtype)
    return _take(x, order, axis), order


def _slice_along(x: DW, axis: int, start: int, stop: int) -> DW:
    shape = jax.typeof(x).shape
    starts = tuple(start if d == axis else 0 for d in range(len(shape)))
    limits = tuple(stop if d == axis else n for d, n in enumerate(shape))
    return prims.linear(
        lax.slice_p, x, start_indices=starts, limit_indices=limits, strides=None
    )


if hasattr(lax, "split_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.split_p)
    def split_dw(x: DoubleWord, /, *, sizes: Any, axis: int) -> list[DoubleWord]:
        # One slice per piece: `Linear` binds single-output primitives only.
        bounds = [0, *itertools.accumulate(int(s) for s in sizes)]
        return [
            DoubleWord(_slice_along(x.leaf, axis, a, b))
            for a, b in itertools.pairwise(bounds)
        ]


if hasattr(lax, "unstack_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.unstack_p)
    def unstack_dw(x: DoubleWord, /, *, axis: int) -> list[DoubleWord]:
        n = jax.typeof(x.leaf).shape[axis]
        return [
            DoubleWord(
                prims.linear(
                    lax.squeeze_p,
                    _slice_along(x.leaf, axis, i, i + 1),
                    dimensions=(axis,),
                )
            )
            for i in range(n)
        ]


@quax.register(lax.pad_p)
def pad_dw(
    x: DoubleWord, padding_value: Operand, /, *, padding_config: Any
) -> DoubleWord:
    pv = _lift(padding_value, x.component_dtype)
    config = tuple(tuple(int(i) for i in c) for c in padding_config)
    return DoubleWord(prims.linear(lax.pad_p, x.leaf, pv, padding_config=config))


if hasattr(lax, "stop_gradient_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.stop_gradient_p)
    def stop_gradient_dw(x: DoubleWord, /) -> DoubleWord:
        # Through the components, so no cotangent reaches either word.
        hi, lo = prims.unpack(x.leaf)
        return DoubleWord(
            prims.pack(lax.stop_gradient(hi), lax.stop_gradient(lo), normalize=False)
        )


def _index(i: "ArrayLike | DoubleInt") -> Any:
    # A `DoubleInt` index (the int64 stand-in) as a plain integer: indices fit.
    return intops.to_wide(i.pair(), i.dtype) if isinstance(i, DoubleInt) else i


@quax.register(lax.dynamic_slice_p)
def dynamic_slice_dw(
    x: DoubleWord, /, *indices: ArrayLike | DoubleInt, slice_sizes: Any
) -> DoubleWord:
    idx = [_index(i) for i in indices]
    return DoubleWord(
        prims.linear(lax.dynamic_slice_p, x.leaf, *idx, slice_sizes=slice_sizes)
    )


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_dw(
    x: DoubleWord, update: Operand, /, *indices: ArrayLike | DoubleInt
) -> DoubleWord:
    u = _lift(update, x.component_dtype)
    idx = [_index(i) for i in indices]
    return DoubleWord(prims.linear(lax.dynamic_update_slice_p, x.leaf, u, *idx))


@quax.register(lax.dynamic_update_slice_p)
def dynamic_update_slice_array_dw(
    x: ArrayLike, update: DoubleWord, /, *indices: ArrayLike | DoubleInt
) -> DoubleWord:
    # Into a plain array, as the transpose of `dynamic_slice` writes into zeros.
    xd = DoubleWord(_lift(x, update.component_dtype))
    return dynamic_update_slice_dw(xd, update, *indices)


# ---------------------------------------------------------------------------
# Indexing with arrays: gather and scatter


def _fill_mode(params: dict[str, Any]) -> bool:
    mode = lax.GatherScatterMode.from_any(params.get("mode"))
    return mode == lax.GatherScatterMode.FILL_OR_DROP


@quax.register(lax.gather_p)
def gather_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, /, *, fill_value: Any, **params: Any
) -> DoubleWord:
    # Both words gather with fill 0, so an out-of-bounds lo is 0; then the
    # fill (NaN by default, as jnp) goes into hi where a window was dropped.
    idx = _index(indices)
    out = prims.linear(lax.gather_p, x.leaf, idx, fill_value=0, **params)
    if not _fill_mode(params):
        return DoubleWord(out)
    ty = jax.typeof(x.leaf)
    inside = lax.gather_p.bind(
        jnp.ones(ty.shape, jnp.bool_), idx, fill_value=False, **params
    )
    fill = jnp.nan if fill_value is None else fill_value
    return DoubleWord(prims.select(inside, _lift(fill, ty.dtype, inside.shape), out))


def _scatter_operands(x: Operand, updates: Operand) -> tuple[DoubleWord, DoubleWord]:
    dtype = _dtype_of(x, updates)
    return DoubleWord(_lift(x, dtype)), DoubleWord(_lift(updates, dtype))


def _scatter_set(x: Operand, indices: Any, updates: Operand, **params: Any) -> Any:
    idx = _index(indices)
    xd, ud = _scatter_operands(x, updates)
    if params.get("unique_indices") or ud.size == 0:
        # Each element is replaced by at most one update: per word, exactly.
        return DoubleWord(prims.linear(lax.scatter_p, xd.leaf, idx, ud.leaf, **params))
    # With repeated indices XLA may pick a different winner for each word, so
    # scatter the updates' positions once and take both words from the winner.
    pos = jnp.arange(ud.size, dtype=jnp.int32).reshape(ud.shape)
    won = lax.scatter_p.bind(jnp.full(xd.shape, -1, jnp.int32), idx, pos, **params)
    take = won >= 0
    at = jnp.where(take, won, 0)

    @quax.quaxify
    def pick(x: Any, u: Any) -> Any:
        return jnp.where(take, u.ravel().at[at].get(mode="clip"), x)

    return pick(xd, ud)


@quax.register(lax.scatter_p)
def scatter_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    if params.get("update_jaxpr") is not None:  # `.at[].apply(f)`
        return scatter_apply(x, _index(indices), jnp.shape(updates), params)
    return _scatter_set(x, indices, updates, **params)


@quax.register(lax.scatter_p)
def scatter_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_set(x, indices, updates, **params)


def _scatter_combine(
    op: str, x: Operand, indices: Any, updates: Operand, params: dict[str, Any]
) -> Any:
    xd, ud = _scatter_operands(x, updates)
    dtype = xd.component_dtype
    init = DoubleWord(_lift(jnp.asarray(_CUMULATIVE[op], dtype), dtype))
    return scatter_combine(op, xd, _index(indices), ud, init, params)


@quax.register(lax.scatter_add_p)
def scatter_add_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    return _scatter_combine("add", x, indices, updates, params)


@quax.register(lax.scatter_add_p)
def scatter_add_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_combine("add", x, indices, updates, params)


@quax.register(lax.scatter_sub_p)
def scatter_sub_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    return _scatter_combine("add", x, indices, negated(updates), params)


@quax.register(lax.scatter_sub_p)
def scatter_sub_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_combine("add", x, indices, negated(updates), params)


@quax.register(lax.scatter_mul_p)
def scatter_mul_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    return _scatter_combine("mul", x, indices, updates, params)


@quax.register(lax.scatter_mul_p)
def scatter_mul_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_combine("mul", x, indices, updates, params)


@quax.register(lax.scatter_max_p)
def scatter_max_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    return _scatter_combine("max", x, indices, updates, params)


@quax.register(lax.scatter_max_p)
def scatter_max_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_combine("max", x, indices, updates, params)


@quax.register(lax.scatter_min_p)
def scatter_min_dw(
    x: DoubleWord, indices: ArrayLike | DoubleInt, updates: Operand, /, **params: Any
) -> Any:
    return _scatter_combine("min", x, indices, updates, params)


@quax.register(lax.scatter_min_p)
def scatter_min_array_dw(
    x: ArrayLike, indices: ArrayLike | DoubleInt, updates: DoubleWord, /, **params: Any
) -> Any:
    return _scatter_combine("min", x, indices, updates, params)


# ---------------------------------------------------------------------------
# Conversions


def _is_half(dtype: Any) -> bool:
    return jnp.dtype(dtype) in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))


@quax.register(lax.convert_element_type_p)
def convert_element_type_dw(
    x: DoubleWord, /, *, new_dtype: Any, **params: Any
) -> DoubleWord | Array:
    hi, lo = prims.unpack(x.leaf)
    if jnp.dtype(new_dtype) == x.dtype:
        return x  # `jnp` inserts no-op casts freely; stay a DoubleWord.
    refuse_complex(new_dtype)
    if jnp.dtype(new_dtype) == hi.dtype:  # presented wider: round to hi
        return hi
    # `jnp.sum`, `jnp.mean` and `jnp.var` of a half-precision array cast it to
    # float32, reduce, and cast back. Keep the pair through both casts, or the
    # second one would leave a plain array with `lo` dropped.
    from_half, to_half = _is_half(hi.dtype), _is_half(new_dtype)
    if to_half or (from_half and jnp.dtype(new_dtype) == jnp.float32):
        return DoubleWord(prims.cast(x.leaf, new_dtype))
    if jnp.issubdtype(new_dtype, jnp.floating) and (
        jnp.finfo(new_dtype).nmant > jnp.finfo(hi.dtype).nmant
    ):  # widening: the sum is (nearly) exact in the wider type
        return prims.to_float(x.leaf, new_dtype)
    if jnp.issubdtype(new_dtype, jnp.integer):
        # Truncate hi + lo toward zero. If hi is not an integer, |lo| is too
        # small to cross one; if it is, lo can push the value just below it.
        whole = jnp.trunc(hi)
        is_int = whole == hi
        step = jnp.where(
            is_int & (hi > 0) & (lo < 0),
            -1,
            jnp.where(is_int & (hi < 0) & (lo > 0), 1, 0),
        ).astype(hi.dtype)
        return lax.convert_element_type(whole + step, new_dtype)
    return lax.convert_element_type(hi, new_dtype)
