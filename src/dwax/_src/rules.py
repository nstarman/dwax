# Copyright (c) 2026, Nathaniel Starkman.
"""`quax` dispatch rules: `jax.lax` primitives onto the hijax primitives.

Each rule unwraps `DoubleWord` arguments to their hijax leaves, lifts plain
array operands to double-word (``lo = 0``), broadcasts scalars, binds the hijax
primitive, and wraps the result back up. Importing this module registers them.
"""

import importlib
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import quax
from jax import lax
from jax.extend.core import Primitive
from jaxtyping import Array, ArrayLike

from . import intops, prims
from .core import DoubleWord
from .dint import DoubleInt
from .hitype import DW

# `add_any`, used for cotangent accumulation; private, so look it up softly.
_add_any_p: Any = getattr(
    importlib.import_module("jax._src.ad_util"), "add_jaxvals_p", None
)

Operand = DoubleWord | ArrayLike


# ---------------------------------------------------------------------------
# Helpers


def _dtype_of(*xs: Operand) -> Any:
    """Return the widest component dtype among the `DoubleWord` operands."""
    dts = [x.component_dtype for x in xs if isinstance(x, DoubleWord)]
    return max(dts, key=lambda d: jnp.finfo(d).nmant)


def _split_plain(x: Any, dtype: Any) -> tuple[Any, Any]:
    """Split a plain value into component-dtype ``(hi, lo)``.

    A wider float keeps its extra bits in ``lo``. Concrete values are split in
    NumPy, so a kernel only ever sees component-dtype constants.
    """
    wide = jnp.issubdtype(jnp.result_type(x), jnp.floating) and (
        jnp.finfo(jnp.result_type(x)).nmant > jnp.finfo(dtype).nmant
    )
    try:
        arr = np.asarray(x)
    except jax.errors.TracerArrayConversionError:
        pass
    else:
        nhi = arr.astype(dtype)
        nlo = (
            (arr - nhi.astype(arr.dtype)).astype(dtype) if wide else np.zeros_like(nhi)
        )
        return jnp.asarray(nhi), jnp.asarray(nlo)
    hi = x.astype(dtype)
    if not wide:
        return hi, jnp.zeros_like(hi)
    # Barrier on `hi` first: XLA:GPU's excess precision otherwise drops the
    # `wide -> dtype -> wide` round trip and `lo` comes out as zero.
    hi = lax.optimization_barrier(hi)
    return hi, (x - hi.astype(x.dtype)).astype(dtype)


def _lift(x: Operand, dtype: Any, shape: tuple[int, ...] | None = None) -> DW:
    """Make a hijax leaf for `x`, cast to `dtype` and broadcast to `shape`."""
    if isinstance(x, DoubleWord) and x.component_dtype == jnp.dtype(dtype):
        leaf = x.leaf
    elif isinstance(x, DoubleWord) and jnp.finfo(x.component_dtype).nmant < (
        jnp.finfo(dtype).nmant
    ):  # narrower components: widen (exact) and renormalise
        hi, lo = prims.unpack(x.leaf)
        leaf = prims.pack(hi.astype(dtype), lo.astype(dtype), normalize=True)
    elif isinstance(x, DoubleWord):  # wider components: round to two words
        hi, lo = prims.unpack(x.leaf)
        h = hi.astype(dtype)
        # hi - h is exact in the wide dtype; add lo there, then split again.
        r = (hi - h.astype(hi.dtype)) + lo
        r = jnp.where(jnp.isfinite(h), r, jnp.zeros_like(r))  # out of range: +-inf
        leaf = prims.pack(h, r.astype(dtype), normalize=True)
    else:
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

for _prim, _op in [
    (lax.add_p, "add"),
    (lax.sub_p, "sub"),
    (lax.mul_p, "mul"),
    (lax.div_p, "div"),
    (lax.max_p, "max"),
    (lax.min_p, "min"),
]:
    quax.register(_prim, unwrap=DoubleWord)(
        lambda x, y, _op=_op, **_: prims.elementwise(_op, x, y)
    )

if _add_any_p is not None:
    quax.register(_add_any_p, unwrap=DoubleWord)(
        lambda x, y, **_: prims.elementwise("add", x, y)
    )

for _prim, _op in [
    (lax.lt_p, "lt"),
    (lax.le_p, "le"),
    (lax.gt_p, "gt"),
    (lax.ge_p, "ge"),
    (lax.eq_p, "eq"),
    (lax.ne_p, "ne"),
]:
    quax.register(_prim, unwrap=DoubleWord)(
        lambda x, y, _op=_op, **_: prims.compare(_op, x, y)
    )

for _prim, _op in [
    (lax.neg_p, "neg"),
    (lax.abs_p, "abs"),
    (lax.sign_p, "sign"),
    (lax.sqrt_p, "sqrt"),
    (lax.exp_p, "exp"),
    (lax.expm1_p, "expm1"),
    (lax.log_p, "log"),
    (lax.log1p_p, "log1p"),
    (lax.sin_p, "sin"),
    (lax.cos_p, "cos"),
    (lax.floor_p, "floor"),
]:
    quax.register(_prim, unwrap=DoubleWord)(
        lambda x, _op=_op, **_: prims.elementwise(_op, x)
    )

_log2_p: Any = getattr(lax, "log2_p", None)  # a primitive of its own from JAX 0.12
if _log2_p is not None:
    quax.register(_log2_p, unwrap=DoubleWord)(
        lambda x, **_: prims.elementwise("log2", x)
    )

quax.register(lax.ceil_p, unwrap=DoubleWord)(
    lambda x, **_: prims.neg(prims.elementwise("floor", prims.neg(x)))
)
quax.register(lax.clamp_p, unwrap=DoubleWord)(
    lambda lo, x, hi, **_: prims.elementwise("min", prims.elementwise("max", x, lo), hi)
)

if hasattr(lax, "square_p"):
    quax.register(lax.square_p, unwrap=DoubleWord)(lambda x, **_: prims.mul(x, x))


@quax.register(lax.integer_pow_p, unwrap=DoubleWord)
def integer_pow_dw(x: DW, /, *, y: int, **_: Any) -> DW:
    return prims.integer_pow(x, y)


@quax.register(lax.is_finite_p)
def _(x: DoubleWord, /) -> Array:
    return jnp.isfinite(x.hi)


# ---------------------------------------------------------------------------
# Reductions and contractions


@quax.register(lax.reduce_sum_p, unwrap=DoubleWord)
def reduce_sum_dw(x: DW, /, *, axes: tuple[int, ...], **_: Any) -> DW:
    return prims.reduce_sum(x, tuple(axes))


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


# ---------------------------------------------------------------------------
# Rearrangements: one generic hijax primitive


def _linear_unary(prim: Primitive) -> None:
    quax.register(prim, unwrap=DoubleWord)(
        lambda x, **params: prims.linear(prim, x, **params)
    )


for _prim in (
    lax.broadcast_in_dim_p,
    lax.reshape_p,
    lax.transpose_p,
    lax.squeeze_p,
    lax.slice_p,
    lax.rev_p,
    lax.copy_p,
):
    _linear_unary(_prim)


@quax.register(lax.select_n_p)
def _(which: ArrayLike, /, *cases: Operand) -> DoubleWord | Array:
    if not any(isinstance(c, DoubleWord) for c in cases):  # plum matches all-array
        return lax.select_n_p.bind(which, *cases)
    leaves = _lift_all(*cases)
    shape = jax.typeof(leaves[0]).shape
    which = jnp.broadcast_to(which, shape)
    return DoubleWord(prims.select(which, *leaves))


@quax.register(lax.concatenate_p)
def _(*xs: Operand, dimension: int) -> DoubleWord | Array:
    if not any(isinstance(x, DoubleWord) for x in xs):
        return lax.concatenate_p.bind(*xs, dimension=dimension)
    dtype = _dtype_of(*xs)
    leaves = [_lift(x, dtype) for x in xs]
    return DoubleWord(prims.linear(lax.concatenate_p, *leaves, dimension=dimension))


if hasattr(lax, "stack_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.stack_p)
    def _stack_rule(*xs: Operand, axis: int) -> DoubleWord | Array:
        if not any(isinstance(x, DoubleWord) for x in xs):
            return lax.stack_p.bind(*xs, axis=axis)
        dtype = _dtype_of(*xs)
        leaves = [_lift(x, dtype) for x in xs]
        return DoubleWord(prims.linear(lax.stack_p, *leaves, axis=axis))


@quax.register(lax.pad_p)
def _(x: DoubleWord, padding_value: Operand, /, *, padding_config: Any) -> DoubleWord:
    pv = _lift(padding_value, x.component_dtype)
    config = tuple(tuple(int(i) for i in c) for c in padding_config)
    return DoubleWord(prims.linear(lax.pad_p, x.leaf, pv, padding_config=config))


if hasattr(lax, "stop_gradient_p"):  # a primitive of its own in newer JAX

    @quax.register(lax.stop_gradient_p)
    def _stop_gradient_rule(x: DoubleWord, /) -> DoubleWord:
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


# ---------------------------------------------------------------------------
# Conversions


@quax.register(lax.convert_element_type_p)
def _(x: DoubleWord, /, *, new_dtype: Any, **params: Any) -> DoubleWord | Array:
    hi, lo = prims.unpack(x.leaf)
    if jnp.dtype(new_dtype) == x.dtype:
        return x  # `jnp` inserts no-op casts freely; stay a DoubleWord.
    if jnp.dtype(new_dtype) == hi.dtype:  # presented wider: round to hi
        return hi
    if jnp.issubdtype(new_dtype, jnp.floating) and (
        jnp.finfo(new_dtype).nmant > jnp.finfo(hi.dtype).nmant
    ):  # widening: the sum is (nearly) exact in the wider type
        return hi.astype(new_dtype) + lo.astype(new_dtype)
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
