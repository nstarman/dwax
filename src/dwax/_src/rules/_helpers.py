# Copyright (c) 2026, Nathaniel Starkman.
"""Helpers for registering binary rules on every operand combination."""

__all__ = ("register_binary",)

from collections.abc import Callable
from typing import Any

import quax
from jax.extend.core import Primitive
from jaxtyping import ArrayLike

from dwax._src.core import DoubleWord, lift


def register_binary(
    prim: Primitive, fn: Callable[[DoubleWord, DoubleWord], Any]
) -> None:
    """Register `fn` for (DW, DW), (DW, array) and (array, DW) on `prim`.

    The array operand is lifted to a `DoubleWord` of the other operand's
    component dtype. `**params` absorbs primitive parameters such as the
    ``out_dtype`` that newer JAX versions add to ``mul_p``.
    """

    @quax.register(prim)
    def _(x: DoubleWord, y: DoubleWord, /, **params: Any) -> Any:
        return fn(x, lift(y, x.hi.dtype))

    @quax.register(prim)
    def _(x: DoubleWord, y: ArrayLike, /, **params: Any) -> Any:
        return fn(x, lift(y, x.hi.dtype))

    @quax.register(prim)
    def _(x: ArrayLike, y: DoubleWord, /, **params: Any) -> Any:
        return fn(lift(x, y.hi.dtype), y)
