# Copyright (c) 2026, Nathaniel Starkman.
"""The user-facing `DoubleWord` array."""

__all__ = ("DoubleWord",)

from typing import Any

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike
from quax.experimental.hijax import HiValue

from .hitype import DW
from .prims import pack, unpack


class DoubleWord(HiValue):
    """An array of double-word numbers ``hi + lo``.

    Both components share one floating dtype, the *component dtype*, and the
    pair is kept normalised: ``hi == fl(hi + lo)``. A float32 pair carries about
    48 bits of significand, a float64 pair ("double-double") about 106. The
    exponent range is the component dtype's: this extends precision, not
    range.

    To JAX code, a `DoubleWord` looks like an array of its component dtype and
    shape, so `quax.quaxify`-ed JAX code runs on it unchanged. Underneath, it
    holds one hijax value whose type, ``dw32[...]`` or ``dw64[...]``, shows up
    in jaxprs, and whose tangents and cotangents are double-word numbers too.

    A primitive without a `dwax` rule raises rather than silently rounding to
    the component dtype. Leave the type on purpose with `to_hi` or `to_numpy`.

    Parameters
    ----------
    hi, lo
        The leading and trailing components, cast to a common floating dtype
        (integers become float32). Pass `lo` only for an already normalised
        pair; use `from_parts` otherwise.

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

    leaf: DW
    """The hijax value. Declaring its type lets `quax.register` recognise rules
    written against `DW` and unwrap `DoubleWord` operands."""

    @classmethod
    def unwrap_operands(cls, args: tuple[Any, ...], /) -> list[Any]:
        """Lift every operand to a `DW` leaf of one dtype and shape.

        Used by rules registered with ``quax.register(prim, unwrap=DoubleWord)``:
        a plain array becomes a double-word number (``lo = 0``, or the bits a
        wider float carries), and scalars are broadcast.
        """
        from .rules import _lift_all  # noqa: PLC0415  (rules imports core)

        return _lift_all(*args)

    def __init__(  # pylint: disable=super-init-not-called
        self, hi: Any, lo: ArrayLike | None = None
    ) -> None:
        if lo is None and isinstance(hi, DW):  # already a hijax value (or tracer)
            self.leaf = hi
            return
        hi = jnp.asarray(hi)
        if not jnp.issubdtype(hi.dtype, jnp.floating):
            hi = hi.astype(jnp.float32)
        lo = jnp.zeros_like(hi) if lo is None else jnp.asarray(lo, hi.dtype)
        hi, lo = jnp.broadcast_arrays(hi, lo)
        self.leaf = pack(hi, lo, normalize=False)

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    def from_parts(cls, hi: ArrayLike, lo: ArrayLike) -> "DoubleWord":
        """Build from any two components, normalising them first."""
        hi = jnp.asarray(hi)
        if not jnp.issubdtype(hi.dtype, jnp.floating):
            hi = hi.astype(jnp.float32)
        lo = jnp.asarray(lo, hi.dtype)
        hi, lo = jnp.broadcast_arrays(hi, lo)
        return cls(pack(hi, lo, normalize=True))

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
    # Components

    @property
    def hi(self) -> Array:
        """The leading component."""
        return unpack(self.leaf)[0]

    @property
    def lo(self) -> Array:
        """The trailing component."""
        return unpack(self.leaf)[1]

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
        hi, lo = unpack(self.leaf)
        if dtype is None:
            dtype = np.longdouble if hi.dtype == jnp.float64 else np.float64
        return np.asarray(hi).astype(dtype) + np.asarray(lo).astype(dtype)
