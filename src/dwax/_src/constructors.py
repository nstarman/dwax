# Copyright (c) 2026, Nathaniel Starkman.
"""The `from_` constructors of `DoubleWord` and `DoubleInt`.

Each class declares an abstract `plum` method ``from_``; the overloads live
here, after both classes and the lifting helpers in `rules` exist. Add an
overload with ``@DoubleWord.from_.dispatch`` (or ``DoubleInt``'s), its first
parameter annotated ``cls: type[DoubleWord]``, under a name of its own, as the
quax rules have.
"""

__all__ = ("dw32", "dw64")

from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import ArrayLike

from .core import DoubleWord
from .dint import DoubleInt
from .rules import _lift

HostLike = np.ndarray | np.generic | bool | int | float | list[Any] | tuple[Any, ...]
"""Values split on the host, in NumPy, at their full precision."""

# ---------------------------------------------------------------------------
# DoubleWord


@DoubleWord.from_.dispatch
def from_host_dw(
    cls: type[DoubleWord], x: HostLike, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    """Split a host value into ``hi + lo`` of component `dtype`, in NumPy.

    Examples
    --------
    >>> import numpy as np
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_(1 / 3)
    >>> float(x.hi), float(x.lo)
    (0.3333333432674408, -9.934107758624577e-09)
    >>> DoubleWord.from_([1, 2, 3]).shape
    (3,)

    """
    return cls.from_numpy(x, dtype)


@DoubleWord.from_.dispatch
def from_array_dw(
    cls: type[DoubleWord], x: jax.Array, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    """Split a JAX array into ``hi + lo`` of component `dtype`.

    A float wider than `dtype` keeps the bits ``hi`` cannot hold in ``lo``.
    Works on tracers, so inside `jax.jit` too.

    Examples
    --------
    >>> import jax, jax.numpy as jnp, numpy as np
    >>> from dwax import DoubleWord
    >>> with jax.enable_x64(True):
    ...     x = jax.jit(DoubleWord.from_)(jnp.array([0.1, 0.2]))
    ...     err = np.abs(x.to_numpy() - [0.1, 0.2])
    >>> x.component_dtype, bool(np.all(err < 1e-15))
    (dtype('float32'), True)

    """
    return cls(_lift(x, jnp.dtype(dtype)))


@DoubleWord.from_.dispatch
def from_parts_dw(cls: type[DoubleWord], hi: ArrayLike, lo: ArrayLike, /) -> DoubleWord:
    """Build from two components, normalising them (see `from_parts`).

    Examples
    --------
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_(1.0, 2.0**-30)
    >>> float(x.hi), float(x.lo)
    (1.0, 9.313225746154785e-10)

    """
    return cls.from_parts(hi, lo)


@DoubleWord.from_.dispatch
def from_doubleword_dw(
    cls: type[DoubleWord], x: DoubleWord, /, *, dtype: Any = None
) -> DoubleWord:
    """Return the same value, with components widened or rounded to `dtype`.

    Examples
    --------
    >>> import jax.numpy as jnp, numpy as np
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_(np.array([1 / 3]))
    >>> DoubleWord.from_(x) is x
    False
    >>> DoubleWord.from_(x, dtype=jnp.float16).component_dtype
    dtype('float16')

    """
    if dtype is None or jnp.dtype(dtype) == x.component_dtype:
        return cls(x.leaf)
    return cls(_lift(x, jnp.dtype(dtype)))


@DoubleWord.from_.dispatch
def from_doubleint_dw(
    cls: type[DoubleWord], x: DoubleInt, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    """Convert a `DoubleInt` to double-word accuracy (see `DoubleInt.to_doubleword`).

    Examples
    --------
    >>> import numpy as np
    >>> from dwax import DoubleInt, DoubleWord
    >>> i = DoubleInt.from_(np.array([2**40 + 1]))
    >>> DoubleWord.from_(i).to_numpy()
    array([1.09951163e+12])

    """
    return cls(x.to_doubleword(dtype).leaf)


# ---------------------------------------------------------------------------
# DoubleInt


@DoubleInt.from_.dispatch
def from_host_di(
    cls: type[DoubleInt], x: HostLike, /, *, dtype: Any = jnp.int32
) -> DoubleInt:
    """Split host integers into words of `dtype` (see `DoubleInt.from_numpy`)."""
    return cls.from_numpy(x, dtype)


@DoubleInt.from_.dispatch
def from_array_di(
    cls: type[DoubleInt], x: jax.Array, /, *, dtype: Any = jnp.int32
) -> DoubleInt:
    """Represent a JAX integer (or bool) array exactly (see `DoubleInt.from_int`)."""
    return cls.from_int(x, dtype)


@DoubleInt.from_.dispatch
def from_parts_di(cls: type[DoubleInt], hi: ArrayLike, lo: ArrayLike, /) -> DoubleInt:
    """Build from the signed high and the low word."""
    return cls(hi, lo)


@DoubleInt.from_.dispatch
def from_doubleint_di(
    cls: type[DoubleInt], x: DoubleInt, /, *, dtype: Any = None
) -> DoubleInt:
    """Return the same value; `dtype`, if given, must be its component dtype."""
    if dtype is not None and jnp.dtype(dtype) != x.component_dtype:
        msg = (
            f"cannot change a DoubleInt's components ({x.component_dtype}) to "
            f"{jnp.dtype(dtype)}"
        )
        raise TypeError(msg)
    return cls(x.hi, x.lo)


@DoubleInt.from_.dispatch
def from_doubleword_di(
    cls: type[DoubleInt],
    x: DoubleWord,
    /,
    *,
    dtype: Any = None,
    rounding: str = "trunc",
) -> DoubleInt:
    """Round a `DoubleWord` to an integer exactly (see `from_doubleword`)."""
    return cls.from_doubleword(x, dtype, rounding=rounding)


# ---------------------------------------------------------------------------
# Shorthands


def dw32(x: Any, /) -> DoubleWord:
    """Make a `DoubleWord` with float32 components ("double-float32").

    Shorthand for ``DoubleWord.from_(x, dtype=jnp.float32)``: a float64 value
    is split into two float32s that together keep about 48 of its 53 bits.

    Examples
    --------
    >>> import numpy as np
    >>> import dwax
    >>> x = dwax.dw32(np.array([0.1, 1 / 3]))
    >>> x.component_dtype
    dtype('float32')
    >>> bool(np.all(np.abs(x.to_numpy() - [0.1, 1 / 3]) < 1e-15))
    True

    """
    return cast("DoubleWord", DoubleWord.from_(x, dtype=jnp.float32))


def dw64(x: Any, /) -> DoubleWord:
    """Make a `DoubleWord` with float64 components ("double-double").

    Shorthand for ``DoubleWord.from_(x, dtype=jnp.float64)``; needs
    ``jax_enable_x64``. A float64 value fits in ``hi`` alone; an
    ``np.longdouble`` keeps its extra bits in ``lo``.
    """
    if not jax.config.read("jax_enable_x64"):
        msg = "dw64 needs jax_enable_x64 (JAX would truncate float64 to float32)"
        raise TypeError(msg)
    return cast("DoubleWord", DoubleWord.from_(x, dtype=jnp.float64))
