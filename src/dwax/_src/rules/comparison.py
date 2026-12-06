# Copyright (c) 2026, Nathaniel Starkman.
"""Comparison rules.

A normalised pair compares lexicographically: ``hi`` decides unless the two
``hi`` are equal, in which case ``lo`` does.
"""

import jax.numpy as jnp
from jax import lax
from jax.extend.core import Primitive
from jaxtyping import Array

from dwax._src.core import DoubleWord

from ._helpers import register_binary


def _make(prim: Primitive) -> None:
    def cmp(x: DoubleWord, y: DoubleWord) -> Array:
        return jnp.where(x.hi == y.hi, prim.bind(x.lo, y.lo), prim.bind(x.hi, y.hi))

    register_binary(prim, cmp)


for _prim in (lax.lt_p, lax.le_p, lax.gt_p, lax.ge_p, lax.eq_p, lax.ne_p):
    _make(_prim)
