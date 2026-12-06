# Copyright (c) 2026, Nathaniel Starkman.
"""Compensated double-word (float-float) arithmetic for JAX.

`dwax` stores each number as an unevaluated sum ``hi + lo`` of two floats of
the same dtype. Two float32s carry about 48 bits of significand (roughly 14
decimal digits); two float64s ("double-double") about 106 bits (roughly 32).
It is built on `quax`, so existing JAX code runs on it unchanged:

>>> import jax, jax.numpy as jnp, numpy as np, quax
>>> import dwax
>>> x = dwax.DoubleWord.from_numpy(np.array([1.0, 2.0, 3.0]) / 3)
>>> y = jax.jit(quax.quaxify(lambda x: jnp.sum(x * x)))(x)
>>> bool(abs(y.to_numpy() - 14 / 9) < 1e-13)
True

"""

__all__ = (
    "DoubleWord",
    "KernelMode",
    "eft",
    "get_kernel_mode",
    "kernel_mode",
    "set_kernel_mode",
)

from . import eft
from ._src import rules as _rules  # noqa: F401  # registers the quax rules
from ._src.core import DoubleWord
from ._src.kernels import KernelMode, get_kernel_mode, kernel_mode, set_kernel_mode
from ._version import version as __version__  # noqa: F401
