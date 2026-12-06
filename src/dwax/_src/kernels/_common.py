# Copyright (c) 2026, Nathaniel Starkman.
"""Shared pieces for kernel bodies: double-word addition on component arrays.

Kernel bodies work on raw component arrays (refs), not `DoubleWord`s, so these
mirror `dwax._src.ops` on ``(hi, lo)`` tuples.
"""

__all__ = ("dw_add", "dw_mul", "pad_to")

import jax.numpy as jnp
from jaxtyping import Array

from dwax._src.eft import fast_two_sum, two_prod, two_sum


def dw_add(ah: Array, al: Array, bh: Array, bl: Array) -> tuple[Array, Array]:
    """AccurateDWPlusDW on component arrays."""
    s, e = two_sum(ah, bh)
    t, f = two_sum(al, bl)
    e = e + t
    s, e = fast_two_sum(s, e)
    e = e + f
    return fast_two_sum(s, e)


def dw_mul(ah: Array, al: Array, bh: Array, bl: Array) -> tuple[Array, Array]:
    """DWTimesDW (no FMA) on component arrays."""
    p, e = two_prod(ah, bh)
    e = e + (ah * bl + al * bh)
    return fast_two_sum(p, e)


def pad_to(x: Array, multiples: tuple[int, ...]) -> Array:
    """Zero-pad each axis of `x` up to a multiple of `multiples` (exact)."""
    pads = [(0, -n % m) for n, m in zip(x.shape, multiples, strict=True)]
    return jnp.pad(x, pads) if any(p for _, p in pads) else x
