# Copyright (c) 2026, Nathaniel Starkman.
"""Elementwise arithmetic rules."""

from typing import Any

import jax.numpy as jnp
import quax
from jax import lax
from jax._src.ad_util import add_jaxvals_p  # `add_any`; no public alias

from dwax._src import ops
from dwax._src.core import DoubleWord

from ._helpers import register_binary

register_binary(lax.add_p, ops.add)
register_binary(lax.sub_p, ops.sub)
register_binary(lax.mul_p, ops.mul)
register_binary(lax.div_p, ops.div)
# Cotangent accumulation in reverse mode, so `quaxify(grad(f))` keeps its
# tangents in double-word precision too.
register_binary(add_jaxvals_p, ops.add)


def _select_nan(x: DoubleWord, y: DoubleWord, take_x: jnp.ndarray) -> DoubleWord:
    # NaN in either operand propagates, as for `jnp.maximum`/`jnp.minimum`.
    nan = jnp.isnan(x.hi) | jnp.isnan(y.hi)
    nan_val = jnp.asarray(jnp.nan, x.hi.dtype)
    hi = jnp.where(nan, nan_val, jnp.where(take_x, x.hi, y.hi))
    lo = jnp.where(nan, jnp.zeros_like(x.lo), jnp.where(take_x, x.lo, y.lo))
    return DoubleWord(hi, lo)


def _max(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    take_x = (x.hi > y.hi) | ((x.hi == y.hi) & (x.lo >= y.lo))
    return _select_nan(x, y, take_x)


def _min(x: DoubleWord, y: DoubleWord) -> DoubleWord:
    take_x = (x.hi < y.hi) | ((x.hi == y.hi) & (x.lo <= y.lo))
    return _select_nan(x, y, take_x)


register_binary(lax.max_p, _max)
register_binary(lax.min_p, _min)


@quax.register(lax.neg_p)
def _(x: DoubleWord, /) -> DoubleWord:
    return ops.neg(x)


@quax.register(lax.abs_p)
def _(x: DoubleWord, /) -> DoubleWord:
    flip = x.hi < 0
    return DoubleWord(jnp.where(flip, -x.hi, x.hi), jnp.where(flip, -x.lo, x.lo))


@quax.register(lax.sign_p)
def _(x: DoubleWord, /) -> DoubleWord:
    return DoubleWord(jnp.sign(x.hi))


@quax.register(lax.sqrt_p)
def _(x: DoubleWord, /, **params: Any) -> DoubleWord:
    return ops.sqrt(x)


@quax.register(lax.integer_pow_p)
def _(x: DoubleWord, /, *, y: int) -> DoubleWord:
    return ops.integer_pow(x, y)
