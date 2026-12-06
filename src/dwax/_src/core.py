# Copyright (c) 2026, Nathaniel Starkman.
"""The `DoubleWord` array type."""

__all__ = ("DoubleWord",)

from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import quax
from jaxtyping import Array, ArrayLike


class DoubleWord(quax.ArrayValue):
    """An array of double-word numbers ``hi + lo``.

    Both components share one floating dtype, the *component dtype*, and the
    pair is kept normalised: ``hi == fl(hi + lo)``. A float32 pair carries about
    48 bits of significand, a float64 pair ("double-double") about 106. The
    exponent range is the component dtype's: this extends precision, not
    range.

    To JAX, a `DoubleWord` looks like an array of its component dtype and
    shape, so `quax.quaxify`-ed JAX code runs on it unchanged.

    `materialise` deliberately raises: any primitive without a `dwax` rule
    would otherwise silently round to the component dtype. Leave the type on
    purpose with `to_hi` or `to_numpy`.

    Parameters
    ----------
    hi, lo
        The leading and trailing components. They are broadcast together and
        cast to a common floating dtype. Pass `lo` only for an already
        normalised pair; use `from_parts` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_numpy(np.array([0.1, 0.2]))  # float32 components
    >>> x.dtype
    dtype('float32')
    >>> bool(np.all(np.abs(x.to_numpy() - [0.1, 0.2]) < 1e-15))
    True

    """

    hi: Array
    lo: Array

    def __init__(  # pylint: disable=super-init-not-called  # eqx.Module
        self, hi: ArrayLike, lo: ArrayLike | None = None
    ) -> None:
        hi = jnp.asarray(hi)
        if not jnp.issubdtype(hi.dtype, jnp.floating):
            hi = hi.astype(jnp.float32)
        lo = jnp.zeros_like(hi) if lo is None else jnp.asarray(lo, hi.dtype)
        self.hi, self.lo = jnp.broadcast_arrays(hi, lo)

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    def from_parts(cls, hi: ArrayLike, lo: ArrayLike) -> "DoubleWord":
        """Build from any two components, normalising them first."""
        from .eft import two_sum  # noqa: PLC0415

        out = cls(hi, lo)
        return cls(*two_sum(out.hi, out.lo))

    @classmethod
    def from_numpy(cls, x: Any, dtype: Any = jnp.float32) -> "DoubleWord":
        """Split a higher-precision host array into ``hi + lo`` of `dtype`.

        `x` is converted with NumPy in its own precision (float64, or
        ``np.longdouble`` for float64 components on platforms where that is
        wider), so the split is exact up to that precision.
        """
        x = np.asarray(x)
        if not np.issubdtype(x.dtype, np.floating):
            x = x.astype(np.float64)
        np_dtype = jnp.dtype(dtype)
        hi = x.astype(np_dtype)
        lo = (x - hi.astype(x.dtype)).astype(np_dtype)
        return cls(jnp.asarray(hi), jnp.asarray(lo))

    # ------------------------------------------------------------------
    # quax.ArrayValue API

    def aval(self) -> jax.core.ShapedArray:
        """Return the abstract value: an array of the component dtype."""
        return jax.core.ShapedArray(jnp.shape(self.hi), self.hi.dtype)

    def materialise(self) -> Array:
        """Refuse to round silently; see the class docstring."""
        msg = (
            "No dwax rule for this primitive, so the DoubleWord would be "
            "rounded to its component dtype. Register a rule, or leave the "
            "type explicitly with `.to_hi()`."
        )
        raise RuntimeError(msg)

    # ------------------------------------------------------------------
    # Leaving the type

    def to_hi(self) -> Array:
        """Round to the component dtype (this is just ``hi``)."""
        return self.hi

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        """Return ``hi + lo`` as a host NumPy array.

        By default the sum is formed in ``np.longdouble`` for float64
        components and in ``np.float64`` otherwise.
        """
        if dtype is None:
            dtype = np.longdouble if self.hi.dtype == jnp.float64 else np.float64
        hi = np.asarray(self.hi).astype(dtype)
        lo = np.asarray(self.lo).astype(dtype)
        return hi + lo


def lift(x: "ArrayLike | DoubleWord", dtype: Any) -> DoubleWord:
    """Convert an operand to a `DoubleWord` of component `dtype`.

    A wider float array is split (keeping its extra bits); anything else is
    cast and gets ``lo = 0``.
    """
    if isinstance(x, DoubleWord):
        if x.hi.dtype != dtype:
            msg = f"cannot mix DoubleWord[{x.hi.dtype}] with DoubleWord[{dtype}]"
            raise TypeError(msg)
        return x
    arr = jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.floating) and (
        jnp.finfo(arr.dtype).nmant > jnp.finfo(dtype).nmant
    ):
        hi = arr.astype(dtype)
        lo = (arr - hi.astype(arr.dtype)).astype(dtype)
        return DoubleWord(hi, lo)
    return DoubleWord(arr.astype(dtype))
