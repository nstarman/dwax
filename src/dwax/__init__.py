# Copyright (c) 2026, Nathaniel Starkman.
"""Compensated double-word (float-float) arithmetic for JAX.

`dwax` stores each number as an unevaluated sum ``hi + lo`` of two floats of
the same dtype. Two float32s carry about 48 bits of significand (roughly 14
decimal digits); two float64s ("double-double") about 106 bits (roughly 32).
It is built on `quax`, so existing JAX code runs on it unchanged:

>>> import jax, jax.numpy as jnp, numpy as np, quax
>>> import dwax
>>> x = dwax.dw32(np.array([1.0, 2.0, 3.0]) / 3)  # float64 -> two float32s
>>> y = jax.jit(quax.quaxify(lambda x: jnp.sum(x * x)))(x)
>>> bool(abs(y.to_numpy() - 14 / 9) < 1e-13)
True

"""

__all__ = (
    "DoubleInt",
    "DoubleWord",
    "dw32",
    "dw64",
    "MAPPED",
    "KernelMode",
    "eft",
    "get_kernel_mode",
    "kernel_mode",
    "set_kernel_mode",
)

import os as _os
import warnings as _warnings

from . import eft
from ._src import (
    int_rules as _int_rules,  # noqa: F401  # registers the rules
    rules as _rules,  # noqa: F401  # registers the quax rules
)
from ._src.constructors import dw32, dw64  # also registers the `from_` methods
from ._src.core import DoubleWord
from ._src.dint import DoubleInt
from ._src.hitype import DWSpec as _DWSpec
from ._src.kernels import KernelMode, get_kernel_mode, kernel_mode, set_kernel_mode
from ._version import version as __version__  # noqa: F401

MAPPED = _DWSpec()
"""`jax.vmap` axis spec for a `DoubleWord` mapped along its leading axis.

`vmap` *outside* `quax.quaxify` sees the double-word type itself, which must be
told how it is mapped: pass ``in_axes=dwax.MAPPED`` (and ``out_axes``). Inside
`quax.quaxify`, ordinary integer axes work.
"""

if "xla_cpu_enable_fast_math=true" in _os.environ.get("XLA_FLAGS", "").lower():
    _warnings.warn(
        "XLA_FLAGS enables xla_cpu_enable_fast_math, which lets XLA reassociate "
        "floating-point arithmetic. That breaks the error-free transformations "
        "dwax relies on: results will be no better than the component dtype.",
        RuntimeWarning,
        stacklevel=2,
    )
