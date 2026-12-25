# Copyright (c) 2026, Nathaniel Starkman.
"""Compensated double-word (float-float) arithmetic for JAX.

`dwax` stores each number as an unevaluated sum ``hi + lo`` of two floats of
the same dtype. Two float32s carry about 48 bits of significand (roughly 14
decimal digits); two float64s ("double-double") about 106 bits (roughly 32).
It is built on `quax`, so existing JAX code runs on it unchanged:

>>> import jax, jax.numpy as jnp, numpy as np, quax
>>> import dwax
>>> x = dwax.DoubleWord.from_(np.array([1.0, 2.0, 3.0]) / 3)  # f64 -> 2 x f32
>>> y = jax.jit(quax.quaxify(lambda x: jnp.sum(x * x)))(x)
>>> bool(abs(y.to_numpy() - 14 / 9) < 1e-13)
True

"""

__all__ = (
    "DoubleInt",
    "DoubleWord",
    "MAPPED",
    "KernelMode",
    "eft",
    "pair",
    "get_kernel_mode",
    "kernel_mode",
    "precision",
    "set_kernel_mode",
)

import os as _os
import warnings as _warnings
from typing import Any as _Any

from . import eft, pair
from ._src.kernels import KernelMode, get_kernel_mode, kernel_mode, set_kernel_mode
from ._src.ops import precision
from ._version import version as __version__  # noqa: F401

# The `DoubleWord` layer builds on quax and JAX's experimental hijax API. If
# either cannot be imported (a JAX release that changed hijax, say), `dwax.eft`
# and `dwax.pair` still work; the names below raise on use, with the reason.
_HIJAX_NAMES = ("DoubleInt", "DoubleWord", "MAPPED")
try:
    from ._src import (
        constructors as _constructors,  # noqa: F401  # registers `from_`
        int_rules as _int_rules,  # noqa: F401  # registers the rules
        loop_rules as _loop_rules,  # noqa: F401  # registers the loop rules
        rules as _rules,  # noqa: F401  # registers the quax rules
    )
    from ._src.core import DoubleWord
    from ._src.dint import DoubleInt
    from ._src.hitype import DWSpec as _DWSpec
except (ImportError, AttributeError) as _err:  # pragma: no cover  # see tests
    _HIJAX_ERROR: BaseException | None = _err
    _warnings.warn(
        f"dwax.DoubleWord is unavailable: importing its quax/hijax layer failed "
        f"({_err!r}). dwax.pair and dwax.eft still work.",
        ImportWarning,
        stacklevel=2,
    )

    def __getattr__(name: str) -> _Any:
        if name in _HIJAX_NAMES:
            msg = (
                f"dwax.{name} needs quax and jax.experimental.hijax, which failed "
                f"to import ({_HIJAX_ERROR!r}). Use dwax.pair instead."
            )
            raise ImportError(msg) from _HIJAX_ERROR
        msg = f"module 'dwax' has no attribute {name!r}"
        raise AttributeError(msg)

else:
    _HIJAX_ERROR = None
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
