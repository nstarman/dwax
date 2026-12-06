# Copyright (c) 2026, Nathaniel Starkman.
"""Rules that rearrange elements without arithmetic: apply them to both parts."""

from typing import Any

import jax.numpy as jnp
import quax
from jax import lax
from jax.extend.core import Primitive
from jaxtyping import Array, ArrayLike

from dwax._src.core import DoubleWord, lift


def _componentwise(prim: Primitive) -> None:
    @quax.register(prim)
    def _(x: DoubleWord, /, **params: Any) -> DoubleWord:
        return DoubleWord(prim.bind(x.hi, **params), prim.bind(x.lo, **params))


for _prim in (
    lax.broadcast_in_dim_p,
    lax.reshape_p,
    lax.transpose_p,
    lax.squeeze_p,
    lax.slice_p,
    lax.rev_p,
    lax.copy_p,
):
    _componentwise(_prim)


@quax.register(lax.dynamic_slice_p)
def _(x: DoubleWord, /, *indices: ArrayLike, **params: Any) -> DoubleWord:
    return DoubleWord(
        lax.dynamic_slice_p.bind(x.hi, *indices, **params),
        lax.dynamic_slice_p.bind(x.lo, *indices, **params),
    )


@quax.register(lax.dynamic_update_slice_p)
def _(
    x: DoubleWord, update: DoubleWord | ArrayLike, /, *indices: ArrayLike
) -> DoubleWord:
    u = lift(update, x.hi.dtype)
    return DoubleWord(
        lax.dynamic_update_slice_p.bind(x.hi, u.hi, *indices),
        lax.dynamic_update_slice_p.bind(x.lo, u.lo, *indices),
    )


@quax.register(lax.convert_element_type_p)
def _(x: DoubleWord, /, *, new_dtype: Any, **params: Any) -> DoubleWord | Array:
    if jnp.dtype(new_dtype) == x.hi.dtype:
        return x  # `jnp` inserts no-op casts freely; stay a DoubleWord.
    if jnp.issubdtype(new_dtype, jnp.floating) and (
        jnp.finfo(new_dtype).nmant > jnp.finfo(x.hi.dtype).nmant
    ):
        # Widening: the sum is (nearly) exact in the wider type.
        return x.hi.astype(new_dtype) + x.lo.astype(new_dtype)
    if jnp.issubdtype(new_dtype, jnp.integer):
        # Truncate hi + lo toward zero. If hi is not an integer, |lo| is too
        # small to cross one, so trunc(hi) is right. If hi is an integer, lo
        # can push the value just below it (toward zero).
        whole = jnp.trunc(x.hi)
        step = jnp.where(
            (whole == x.hi) & (x.hi > 0) & (x.lo < 0),
            -1,
            jnp.where((whole == x.hi) & (x.hi < 0) & (x.lo > 0), 1, 0),
        ).astype(x.hi.dtype)
        return lax.convert_element_type(whole + step, new_dtype)
    return lax.convert_element_type(x.hi, new_dtype)


@quax.register(lax.select_n_p)
def _(which: ArrayLike, /, *cases: DoubleWord | ArrayLike) -> DoubleWord | Array:
    dtype = next((c.hi.dtype for c in cases if isinstance(c, DoubleWord)), None)
    if dtype is None:  # plum also matches all-array calls; pass them through.
        return lax.select_n_p.bind(which, *cases)
    cs = [lift(c, dtype) for c in cases]
    return DoubleWord(
        lax.select_n(which, *[c.hi for c in cs]),
        lax.select_n(which, *[c.lo for c in cs]),
    )


@quax.register(lax.concatenate_p)
def _(*xs: DoubleWord | ArrayLike, dimension: int) -> DoubleWord | Array:
    dtype = next((c.hi.dtype for c in xs if isinstance(c, DoubleWord)), None)
    if dtype is None:  # plum also matches all-array calls; pass them through.
        return lax.concatenate_p.bind(*xs, dimension=dimension)
    ds = [lift(c, dtype) for c in xs]
    return DoubleWord(
        lax.concatenate([d.hi for d in ds], dimension),
        lax.concatenate([d.lo for d in ds], dimension),
    )
