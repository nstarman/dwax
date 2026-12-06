# Copyright (c) 2026, Nathaniel Starkman.
"""Error-free transformations on floating-point arrays.

These are the building blocks of float-float arithmetic. Each returns a pair
``(r, e)`` where ``r`` is the rounded float32 result and ``e`` is the exact
rounding error, so that ``r + e`` equals the true result exactly.

They work for any IEEE binary float dtype (bfloat16, float16, float32,
float64). They are exact only under round-to-nearest arithmetic with no
reassociation and no fused multiply-add contraction. See
[the sharp bits](../sharp-bits.md) for how `dwax` keeps XLA from contracting.
"""

__all__ = (
    "fast_two_sum",
    "rounded",
    "split",
    "splitter",
    "two_prod",
    "two_sum",
)

from ._src.eft import fast_two_sum, rounded, split, splitter, two_prod, two_sum
