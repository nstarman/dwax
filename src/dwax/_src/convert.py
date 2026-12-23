# Copyright (c) 2026, Nathaniel Starkman.
"""Splitting plain values into double-word components. Free of hijax and quax."""

__all__ = ("split_plain",)

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def split_plain(x: Any, dtype: Any, *, numpy_width: bool = False) -> tuple[Any, Any]:
    """Split a plain value into component-dtype ``(hi, lo)``.

    A wider float keeps its extra bits in ``lo``. Concrete values are split in
    NumPy, so a kernel only ever sees component-dtype constants. With
    `numpy_width`, a concrete value's width is its NumPy dtype's (so a Python
    float or a float64 array is wide even without ``jax_enable_x64``);
    otherwise it is the dtype JAX would give it.
    """
    try:
        arr = np.asarray(x)
    except jax.errors.TracerArrayConversionError:
        arr = None
    src = arr.dtype if numpy_width and arr is not None else jnp.result_type(x)
    wide = jnp.issubdtype(src, jnp.floating) and (
        jnp.finfo(src).nmant > jnp.finfo(dtype).nmant
    )
    if arr is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            nhi = arr.astype(dtype)
            nlo = (arr - nhi.astype(arr.dtype)).astype(dtype) if wide else None
        if nlo is None:
            nlo = np.zeros_like(nhi)
        else:  # out of range: (+-inf, 0), not (+-inf, -+inf)
            nlo = np.where(np.isfinite(nhi), nlo, np.zeros_like(nlo))
        return jnp.asarray(nhi), jnp.asarray(nlo)
    hi = x.astype(dtype)
    if not wide:
        return hi, jnp.zeros_like(hi)
    # Barrier on `hi` first: XLA:GPU's excess precision otherwise drops the
    # `wide -> dtype -> wide` round trip and `lo` comes out as zero.
    hi = lax.optimization_barrier(hi)
    lo = (x - hi.astype(x.dtype)).astype(dtype)
    return hi, jnp.where(jnp.isfinite(hi), lo, jnp.zeros_like(lo))
