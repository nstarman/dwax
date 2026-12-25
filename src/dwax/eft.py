# Copyright (c) 2026, Nathaniel Starkman.
"""Error-free transformations on floating-point arrays.

These are the building blocks of float-float arithmetic. Each returns a pair
``(r, e)`` with ``r + e`` equal to the true result. `two_sum`,
`fast_two_sum` and `two_prod_veltkamp` are exact (``r`` is the rounded result
and ``e`` its rounding error); the default `two_prod`, `two_prod_split`, is
accurate to ``2**(1 - 2p)`` relative, and immune to FMA contraction.

They work for any IEEE binary float dtype (bfloat16, float16, float32,
float64). They are exact only under round-to-nearest arithmetic with no
reassociation and no fused multiply-add contraction. See
[the sharp bits](../../explanation/sharp-bits.md) for how `dwax` keeps XLA from
contracting.

A ``(r, e)`` from `two_sum` or `two_prod` is a normalised double-word value:
``dwax.pair.Pair(r, e)`` takes it into the double-word arithmetic of
`dwax.pair`, which is built on these functions.
"""

__all__ = (
    "TwoProdAlgorithm",
    "fast_two_sum",
    "get_two_prod_algorithm",
    "rounded",
    "set_two_prod_algorithm",
    "split",
    "split_bits",
    "splitter",
    "two_prod",
    "two_prod_algorithm",
    "two_prod_fma",
    "two_prod_split",
    "two_prod_veltkamp",
    "two_sum",
)

from ._src.eft import (
    TwoProdAlgorithm,
    fast_two_sum,
    get_two_prod_algorithm,
    rounded,
    set_two_prod_algorithm,
    split,
    split_bits,
    splitter,
    two_prod,
    two_prod_algorithm,
    two_prod_fma,
    two_prod_split,
    two_prod_veltkamp,
    two_sum,
)
