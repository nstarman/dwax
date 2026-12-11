# Copyright (c) 2026, Nathaniel Starkman.
"""`quax` dispatch rules for `DoubleInt`: `jax.lax` integer primitives.

Rules registered with ``unwrap=DoubleInt`` receive every operand lifted to an
`IPair` of one component dtype and shape (a plain integer array becomes a pair
by sign or zero extension). Structural primitives act on ``hi`` and ``lo``
separately, which is exact. Importing this module registers the rules.
"""

import importlib
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import quax
from jax import lax
from jax.extend.core import Primitive
from jaxtyping import Array, ArrayLike

from . import intops
from .dint import DoubleInt, component_of, lift
from .intops import IPair

_add_any_p: Any = getattr(
    importlib.import_module("jax._src.ad_util"), "add_jaxvals_p", None
)

IOperand = DoubleInt | ArrayLike


def _width(d: Any) -> int:
    return jnp.dtype(d).itemsize


def _both(fn: Callable[[Any], Any], p: IPair) -> IPair:
    return IPair(fn(p.hi), fn(p.lo))


# ---------------------------------------------------------------------------
# Arithmetic


def _div(x: IPair, y: IPair, **_: Any) -> IPair:
    return intops.divrem(x, y)[0]


def _rem(x: IPair, y: IPair, **_: Any) -> IPair:
    return intops.divrem(x, y)[1]


_BINARY: list[tuple[Primitive, Callable[..., Any]]] = [
    (lax.add_p, lambda x, y, **_: intops.add(x, y)),
    (lax.sub_p, lambda x, y, **_: intops.sub(x, y)),
    (lax.mul_p, lambda x, y, **_: intops.mul(x, y)),
    (lax.div_p, _div),
    (lax.rem_p, _rem),
    (lax.max_p, lambda x, y, **_: intops.maximum(x, y)),
    (lax.min_p, lambda x, y, **_: intops.minimum(x, y)),
    (lax.and_p, lambda x, y, **_: IPair(x.hi & y.hi, x.lo & y.lo)),
    (lax.or_p, lambda x, y, **_: IPair(x.hi | y.hi, x.lo | y.lo)),
    (lax.xor_p, lambda x, y, **_: IPair(x.hi ^ y.hi, x.lo ^ y.lo)),
    (
        lax.shift_left_p,
        lambda x, y, **_: intops.shift("left", x, intops.shift_amount(y)),
    ),
    (
        lax.shift_right_arithmetic_p,
        lambda x, y, **_: intops.shift("right_a", x, intops.shift_amount(y)),
    ),
    (
        lax.shift_right_logical_p,
        lambda x, y, **_: intops.shift("right_l", x, intops.shift_amount(y)),
    ),
]
# Total-order comparisons (`jnp.searchsorted`, `jnp.digitize`): for integers,
# the ordinary order. Private, so looked up softly.
_lax_internal = importlib.import_module("jax._src.lax.lax")
_TOTAL_ORDER = [
    (getattr(_lax_internal, name, None), op)
    for name, op in [("lt_to_p", "lt"), ("le_to_p", "le"), ("eq_to_p", "eq")]
]

if _add_any_p is not None:
    _BINARY.append((_add_any_p, lambda x, y, **_: intops.add(x, y)))

for _prim, _fn in _BINARY:
    quax.register(_prim, unwrap=DoubleInt)(_fn)

for _prim, _op in [
    *((p, o) for p, o in _TOTAL_ORDER if p is not None),
    (lax.lt_p, "lt"),
    (lax.le_p, "le"),
    (lax.gt_p, "gt"),
    (lax.ge_p, "ge"),
    (lax.eq_p, "eq"),
    (lax.ne_p, "ne"),
]:
    quax.register(_prim, unwrap=DoubleInt)(
        lambda x, y, _op=_op, **_: intops.compare(_op, x, y)
    )

for _prim, _fn1 in [
    (lax.neg_p, intops.neg),
    (lax.abs_p, intops.abs),
    (lax.sign_p, intops.sign),
    (lax.not_p, lambda x: IPair(~x.hi, ~x.lo)),
    (lax.population_count_p, intops.popcount),
    (lax.clz_p, intops.clz),
]:
    quax.register(_prim, unwrap=DoubleInt)(lambda x, _fn1=_fn1, **_: _fn1(x))

if hasattr(lax, "square_p"):
    quax.register(lax.square_p, unwrap=DoubleInt)(lambda x, **_: intops.mul(x, x))

quax.register(lax.integer_pow_p, unwrap=DoubleInt)(
    lambda x, *, y, **_: intops.integer_pow(x, y)
)
quax.register(lax.clamp_p, unwrap=DoubleInt)(
    lambda lo, x, hi, **_: intops.minimum(intops.maximum(x, lo), hi)
)


# ---------------------------------------------------------------------------
# Reductions


def _reduce(
    x: IPair, axes: tuple[int, ...], fn: Callable[..., IPair], init: IPair
) -> IPair:
    def comb(a: tuple[Any, Any], b: tuple[Any, Any]) -> tuple[Any, Any]:
        return tuple(fn(IPair(*a), IPair(*b)))

    hi, lo = lax.reduce((x.hi, x.lo), tuple(init), comb, tuple(axes))
    return IPair(hi, lo)


def _scalar(v: int, x: IPair) -> IPair:
    n = x.bits
    mask = (1 << n) - 1
    h = (v >> n) & mask
    h = h - (1 << n) if h >> (n - 1) else h
    return IPair(np.array(h, x.hi.dtype), np.array(v & mask, x.lo.dtype))


def _min_value(x: IPair) -> IPair:
    return _scalar(-(1 << (2 * x.bits - 1)), x)


def _max_value(x: IPair) -> IPair:
    return _scalar((1 << (2 * x.bits - 1)) - 1, x)


quax.register(lax.reduce_sum_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(x, axes, intops.add, _scalar(0, x))
)
quax.register(lax.reduce_prod_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(x, axes, intops.mul, _scalar(1, x))
)
quax.register(lax.reduce_max_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(x, axes, intops.maximum, _min_value(x))
)
quax.register(lax.reduce_min_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(x, axes, intops.minimum, _max_value(x))
)
quax.register(lax.reduce_and_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(
        x, axes, lambda a, b: IPair(a.hi & b.hi, a.lo & b.lo), _scalar(-1, x)
    )
)
quax.register(lax.reduce_xor_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(
        x, axes, lambda a, b: IPair(a.hi ^ b.hi, a.lo ^ b.lo), _scalar(0, x)
    )
)
quax.register(lax.reduce_or_p, unwrap=DoubleInt)(
    lambda x, *, axes, **_: _reduce(
        x, axes, lambda a, b: IPair(a.hi | b.hi, a.lo | b.lo), _scalar(0, x)
    )
)


def _arg(x: IPair, axes: tuple[int, ...], index_dtype: Any, op: str) -> Array:
    (axis,) = axes
    idx = lax.broadcasted_iota(index_dtype, x.hi.shape, axis)
    better = "gt" if op == "max" else "lt"

    def comb(a: tuple[Any, ...], b: tuple[Any, ...]) -> tuple[Any, ...]:
        pa, pb = IPair(*a[:2]), IPair(*b[:2])
        take_b = intops.compare(better, pb, pa) | (
            intops.compare("eq", pa, pb) & (b[2] < a[2])
        )
        return (
            jnp.where(take_b, pb.hi, pa.hi),
            jnp.where(take_b, pb.lo, pa.lo),
            jnp.where(take_b, b[2], a[2]),
        )

    init = _min_value(x) if op == "max" else _max_value(x)
    big = np.array(np.iinfo(index_dtype).max, index_dtype)
    *_, out = lax.reduce((x.hi, x.lo, idx), (*init, big), comb, (axis,))
    return out


quax.register(lax.argmax_p, unwrap=DoubleInt)(
    lambda x, *, axes, index_dtype, **_: _arg(x, axes, index_dtype, "max")
)
quax.register(lax.argmin_p, unwrap=DoubleInt)(
    lambda x, *, axes, index_dtype, **_: _arg(x, axes, index_dtype, "min")
)


def _cumulative(fn: Callable[[IPair, IPair], IPair]) -> Callable[..., IPair]:
    def rule(x: IPair, *, axis: int, reverse: bool, **_: Any) -> IPair:
        out = lax.associative_scan(
            lambda a, b: tuple(fn(IPair(*a), IPair(*b))),
            (x.hi, x.lo),
            reverse=reverse,
            axis=axis,
        )
        return IPair(*out)

    return rule


for _prim, _fn2 in [
    (lax.cumsum_p, intops.add),
    (lax.cumprod_p, intops.mul),
    (lax.cummax_p, intops.maximum),
    (lax.cummin_p, intops.minimum),
]:
    quax.register(_prim, unwrap=DoubleInt)(_cumulative(_fn2))


# ---------------------------------------------------------------------------
# Contractions


def _dot(lhs: IOperand, rhs: IOperand, dimension_numbers: Any) -> DoubleInt:
    """Canonicalise to ``(B, M, K) @ (B, K, N)``; multiply and sum exactly.

    The products are formed by broadcasting, ``(B, M, K, N)`` of them at once,
    so memory grows with ``K``: fine for the index arithmetic this type is for,
    not for large matrix products.
    """
    dtype = component_of(lhs, rhs)
    for x in (lhs, rhs):  # dot_general allows mixed dtypes: fit the widest
        if not isinstance(x, DoubleInt):
            dtype = max(dtype, intops.component_for(jnp.result_type(x)), key=_width)
    a, b = lift(lhs, dtype), lift(rhs, dtype)
    (lc, rc), (lb, rb) = dimension_numbers
    na, nb = a.hi.ndim, b.hi.ndim
    lfree = [d for d in range(na) if d not in lc and d not in lb]
    rfree = [d for d in range(nb) if d not in rc and d not in rb]
    batch = tuple(a.hi.shape[d] for d in lb)
    m_shape = tuple(a.hi.shape[d] for d in lfree)
    n_shape = tuple(b.hi.shape[d] for d in rfree)
    bsz, m, n = math.prod(batch), math.prod(m_shape), math.prod(n_shape)
    k = math.prod(a.hi.shape[d] for d in lc)

    def canon(p: IPair, perm: list[int], shape: tuple[int, ...]) -> IPair:
        return _both(lambda v: jnp.transpose(v, perm).reshape(shape), p)

    a = canon(a, [*lb, *lfree, *lc], (bsz, m, k))
    b = canon(b, [*rb, *rc, *rfree], (bsz, k, n))
    prods = intops.mul(
        _both(lambda v: v[:, :, :, None], a), _both(lambda v: v[:, None, :, :], b)
    )
    out = _reduce(prods, (2,), intops.add, _scalar(0, prods))
    out = _both(lambda v: v.reshape((*batch, *m_shape, *n_shape)), out)
    return DoubleInt(*out)


def _dot_rule(lhs: Any, rhs: Any, dimension_numbers: Any, params: Any) -> Any:
    out = _dot(lhs, rhs, dimension_numbers)
    pref = params.get("preferred_element_type")
    if pref is not None and jnp.dtype(pref) != out.dtype:
        return _convert(out, pref)
    return out


@quax.register(lax.dot_general_p)
def _(lhs: DoubleInt, rhs: DoubleInt, /, *, dimension_numbers: Any, **kw: Any) -> Any:
    return _dot_rule(lhs, rhs, dimension_numbers, kw)


@quax.register(lax.dot_general_p)
def _(lhs: DoubleInt, rhs: ArrayLike, /, *, dimension_numbers: Any, **kw: Any) -> Any:
    return _dot_rule(lhs, rhs, dimension_numbers, kw)


@quax.register(lax.dot_general_p)
def _(lhs: ArrayLike, rhs: DoubleInt, /, *, dimension_numbers: Any, **kw: Any) -> Any:
    return _dot_rule(lhs, rhs, dimension_numbers, kw)


# ---------------------------------------------------------------------------
# Rearrangements: each word separately


def _componentwise_unary(prim: Primitive) -> None:
    quax.register(prim, unwrap=DoubleInt)(
        lambda x, **params: _both(lambda v: prim.bind(v, **params), x)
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
    _componentwise_unary(_prim)

if hasattr(lax, "stop_gradient_p"):
    _componentwise_unary(lax.stop_gradient_p)


# The variadic rules below also match all-plain operands, as `DoubleWord`'s do,
# and quax can dispatch those; `precedence=1` settles the tie (both fall back to
# the plain primitive).


def _any_dint(xs: Any) -> bool:
    return any(isinstance(x, DoubleInt) for x in xs)


@quax.register(lax.select_n_p, precedence=1)
def _(which: ArrayLike, /, *cases: IOperand) -> DoubleInt | Array:
    if not _any_dint(cases):
        return lax.select_n_p.bind(which, *cases)
    dtype = component_of(*cases)
    shape = jnp.broadcast_shapes(*(jnp.shape(c) for c in cases))
    ps = [lift(c, dtype, shape) for c in cases]
    which = jnp.broadcast_to(which, shape)
    return DoubleInt(
        lax.select_n(which, *(p.hi for p in ps)),
        lax.select_n(which, *(p.lo for p in ps)),
    )


@quax.register(lax.concatenate_p, precedence=1)
def _(*xs: IOperand, dimension: int) -> DoubleInt | Array:
    if not _any_dint(xs):
        return lax.concatenate_p.bind(*xs, dimension=dimension)
    dtype = component_of(*xs)
    ps = [lift(x, dtype) for x in xs]
    return DoubleInt(
        lax.concatenate([p.hi for p in ps], dimension),
        lax.concatenate([p.lo for p in ps], dimension),
    )


if hasattr(lax, "stack_p"):

    @quax.register(lax.stack_p, precedence=1)
    def _stack_rule(*xs: IOperand, axis: int) -> DoubleInt | Array:
        if not _any_dint(xs):
            return lax.stack_p.bind(*xs, axis=axis)
        dtype = component_of(*xs)
        ps = [lift(x, dtype) for x in xs]
        return DoubleInt(
            lax.stack_p.bind(*(p.hi for p in ps), axis=axis),
            lax.stack_p.bind(*(p.lo for p in ps), axis=axis),
        )


@quax.register(lax.pad_p)
def _(x: DoubleInt, padding_value: IOperand, /, *, padding_config: Any) -> DoubleInt:
    dtype = component_of(x, padding_value)
    p, pv = lift(x, dtype), lift(padding_value, dtype)
    return DoubleInt(
        lax.pad(p.hi, pv.hi, padding_config), lax.pad(p.lo, pv.lo, padding_config)
    )


# Indexing. Each rule takes any mix of plain and `DoubleInt` operands: a
# `DoubleInt` index becomes a plain integer of the type it reports (indices fit),
# and a plain operand or update meeting a `DoubleInt` one is lifted to a pair.


def _index(i: IOperand) -> Any:
    if isinstance(i, DoubleInt):
        return intops.to_wide(i.pair(), i.dtype)
    return i


def _values(*vs: IOperand) -> list[Any]:
    if not _any_dint(vs):
        return list(vs)
    dtype = component_of(*vs)
    return [v if isinstance(v, DoubleInt) else DoubleInt(*lift(v, dtype)) for v in vs]


@quax.register(lax.dynamic_slice_p)
def _(x: IOperand, /, *indices: IOperand, slice_sizes: Any) -> Any:
    idx = [_index(i) for i in indices]
    if not isinstance(x, DoubleInt):
        return lax.dynamic_slice_p.bind(x, *idx, slice_sizes=slice_sizes)
    return DoubleInt(
        lax.dynamic_slice_p.bind(x.hi, *idx, slice_sizes=slice_sizes),
        lax.dynamic_slice_p.bind(x.lo, *idx, slice_sizes=slice_sizes),
    )


@quax.register(lax.dynamic_update_slice_p)
def _(x: IOperand, update: IOperand, /, *indices: IOperand) -> Any:
    idx = [_index(i) for i in indices]
    x, update = _values(x, update)
    if not isinstance(x, DoubleInt):
        return lax.dynamic_update_slice_p.bind(x, update, *idx)
    dtype = component_of(x, update)
    p, u = lift(x, dtype), lift(update, dtype)
    return DoubleInt(
        lax.dynamic_update_slice_p.bind(p.hi, u.hi, *idx),
        lax.dynamic_update_slice_p.bind(p.lo, u.lo, *idx),
    )


@quax.register(lax.gather_p)
def _(x: IOperand, indices: IOperand, /, *, fill_value: Any, **params: Any) -> Any:
    indices = _index(indices)
    if not isinstance(x, DoubleInt):
        return lax.gather_p.bind(x, indices, fill_value=fill_value, **params)
    # A fill value (for out-of-bounds indices) is a wide integer: split it.
    # jnp's default fill is its reported dtype's min (or max); where that is
    # narrower than the pair (an int32-word pair with x64 off), use the pair's.
    p = x.pair()
    if fill_value is None:
        fh = fl = None
    else:
        v = int(fill_value)
        info = jnp.iinfo(x.dtype)
        if info.bits < 2 * p.bits and v in {info.min, info.max}:
            f = _min_value(p) if v == info.min else _max_value(p)
        else:
            f = _scalar(v, p)
        fh, fl = f.hi.item(), f.lo.item()
    return DoubleInt(
        lax.gather_p.bind(x.hi, indices, fill_value=fh, **params),
        lax.gather_p.bind(x.lo, indices, fill_value=fl, **params),
    )


@quax.register(lax.scatter_p)
def _(x: IOperand, indices: IOperand, updates: IOperand, /, **params: Any) -> Any:
    indices = _index(indices)
    x, updates = _values(x, updates)
    if not isinstance(x, DoubleInt):
        return lax.scatter_p.bind(x, indices, updates, **params)
    if params.get("update_jaxpr") is not None:  # `.at[].apply(f)`
        msg = "DoubleInt does not support .at[].apply; gather, apply, then .set"
        raise NotImplementedError(msg)
    dtype = component_of(x, updates)
    x, u = DoubleInt(*lift(x, dtype)), lift(updates, dtype)
    if params.get("unique_indices") or u.hi.size == 0:
        # Plain scatter replaces elements, so each word can scatter on its own.
        return DoubleInt(
            lax.scatter_p.bind(x.hi, indices, u.hi, **params),
            lax.scatter_p.bind(x.lo, indices, u.lo, **params),
        )
    # With repeated indices XLA may pick a different winner for each word, so
    # scatter the updates' positions once and take both words from the winner.
    pos = jnp.arange(u.hi.size, dtype=jnp.int32).reshape(u.hi.shape)
    won = lax.scatter_p.bind(
        jnp.full(x.hi.shape, -1, jnp.int32), indices, pos, **params
    )
    take = won >= 0
    at = jnp.where(take, won, 0)
    return DoubleInt(
        jnp.where(take, u.hi.ravel()[at], x.hi),
        jnp.where(take, u.lo.ravel()[at], x.lo),
    )


@quax.register(lax.sort_p, precedence=1)
def _(*operands: IOperand, dimension: int, is_stable: bool, num_keys: int) -> Any:
    # A pair sorts as the keys (hi, lo): signed hi first, then unsigned lo.
    if not _any_dint(operands):
        return lax.sort_p.bind(
            *operands, dimension=dimension, is_stable=is_stable, num_keys=num_keys
        )
    flat: list[Any] = []
    widths: list[int] = []
    keys = 0
    for i, x in enumerate(operands):
        parts = [x.hi, x.lo] if isinstance(x, DoubleInt) else [x]
        flat.extend(parts)
        widths.append(len(parts))
        if i < num_keys:
            keys += len(parts)
    out = lax.sort_p.bind(
        *flat, dimension=dimension, is_stable=is_stable, num_keys=keys
    )
    res, it = [], iter(out)
    for x, w in zip(operands, widths, strict=True):
        parts = [next(it) for _ in range(w)]
        res.append(DoubleInt(*parts) if isinstance(x, DoubleInt) else parts[0])
    return res


# ---------------------------------------------------------------------------
# Conversions


@quax.register(lax.convert_element_type_p)
def _(x: DoubleInt, /, *, new_dtype: Any, **params: Any) -> Any:
    del params
    return _convert(x, new_dtype)


def _convert(x: DoubleInt, new_dtype: Any) -> Any:
    new = jnp.dtype(new_dtype)
    if new == x.dtype:
        return x  # `jnp` inserts no-op casts freely; stay a DoubleInt.
    p = x.pair()
    if new == jnp.bool_:
        return ~intops.is_zero(p)
    if jnp.issubdtype(new, jnp.integer):
        return intops.to_wide(p, new)
    if jnp.issubdtype(new, jnp.floating):
        x64 = jax.config.read("jax_enable_x64")
        if not x64 and new == jnp.float32 and x.component_dtype.itemsize >= 4:
            # x64 off: the float stand-in for a wide integer is a DoubleWord.
            return x.to_doubleword(jnp.float32)
        # Float words wide enough to hold the value exactly where JAX has them
        # (float64 words hold 106 bits: any int64), then one correct rounding:
        # `hi` of a normalised pair is ``fl(hi + lo)`` at the words' precision,
        # and for a narrower target, rounding to odd first avoids rounding
        # twice. (int128 values beyond 106 bits are rounded once more.)
        comp = jnp.dtype(jnp.float64 if x64 else jnp.float32)
        dw = x.to_doubleword(comp)
        hi, lo = dw.hi, dw.lo
        if jnp.finfo(new).nmant + 2 <= jnp.finfo(comp).nmant:
            hi = intops.round_to_odd(hi, lo)
        return lax.convert_element_type(hi, new)
    msg = f"cannot convert a DoubleInt to {new}"
    raise TypeError(msg)
