# Copyright (c) 2026, Nathaniel Starkman.
"""The `from_` constructors and `plum` conversions of `DoubleWord` and `DoubleInt`.

Each class declares an abstract `plum` method ``from_``; the overloads live
here, after both classes and the lifting helpers in `rules` exist. Add an
overload with ``@DoubleWord.from_.dispatch`` (or ``DoubleInt``'s), its first
parameter annotated ``cls: type[DoubleWord]``, under a name of its own, as the
quax rules have.

An overload under ``@_converts(source, cls)`` also serves ``plum.convert``. The
conversions back to arrays are at the end.
"""

__all__: tuple[str, ...] = ()

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from functools import partial
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jaxtyping import ArrayLike
from plum import add_conversion_method

from .core import DoubleWord
from .dint import DoubleInt
from .rules import _lift

HostLike = np.ndarray | np.generic | bool | int | float | list[Any] | tuple[Any, ...]
"""Values split on the host, in NumPy, at their full precision."""

# `plum.convert` looks at `type(x)`, and a tracer's is not a `jax.Array` subclass.
_JaxArray: Any = jax.Array | Tracer

F = TypeVar("F", bound=Callable[..., Any])


def _converts(source: Any, target: type) -> Callable[[F], F]:
    """Also use a `from_` overload for ``plum.convert(x: source, target)``.

    `plum.convert` then calls the overload's body itself, with its default
    keywords, and does not dispatch a second time through `from_`.
    """

    def register(f: F) -> F:
        add_conversion_method(source, target, partial(f, target))
        return f

    return register


# ---------------------------------------------------------------------------
# DoubleWord


def _round_fraction(cls: type[DoubleWord], x: Fraction, dtype: Any) -> DoubleWord:
    """Round `x` to ``hi + lo`` of `dtype`, forming the remainder exactly."""
    dtype = jnp.dtype(dtype)
    hi = np.asarray(float(x), dtype)
    lo = np.asarray(float(x - Fraction(float(hi))), dtype)
    return cls.from_parts(hi, lo)


@DoubleWord.from_.dispatch
@_converts(HostLike, DoubleWord)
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
@_converts(_JaxArray, DoubleWord)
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
def from_fraction_dw(
    cls: type[DoubleWord], x: Fraction, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    """Round an exact rational to two words of `dtype`.

    The remainder ``x - hi`` is formed exactly, so a float64 pair keeps the
    full ~106 bits, more than any float64 input to `from_numpy` can carry.

    Examples
    --------
    >>> from fractions import Fraction
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_(Fraction(1, 3))
    >>> float(x.hi), float(x.lo)
    (0.3333333432674408, -9.934107758624577e-09)

    """
    return _round_fraction(cls, x, dtype)


@DoubleWord.from_.dispatch
def from_decimal_dw(
    cls: type[DoubleWord], x: Decimal, /, *, dtype: Any = jnp.float32
) -> DoubleWord:
    """Round a decimal to two words of `dtype`, exactly (via `Fraction`).

    Non-finite values (``inf``, ``nan``) become ``hi`` with ``lo = 0``.

    Examples
    --------
    >>> from decimal import Decimal
    >>> from dwax import DoubleWord
    >>> x = DoubleWord.from_(Decimal("0.1"))
    >>> float(x.hi), float(x.lo)
    (0.10000000149011612, -1.4901161415892261e-09)

    """
    if not x.is_finite():
        hi = np.asarray(float(x), jnp.dtype(dtype))
        return cls(hi, np.zeros_like(hi))
    return _round_fraction(cls, Fraction(x), dtype)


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
@_converts(HostLike, DoubleInt)
def from_host_di(
    cls: type[DoubleInt], x: HostLike, /, *, dtype: Any = jnp.int32
) -> DoubleInt:
    """Split host integers into words of `dtype` (see `DoubleInt.from_numpy`)."""
    return cls.from_numpy(x, dtype)


@DoubleInt.from_.dispatch
@_converts(_JaxArray, DoubleInt)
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
# To arrays
#
# No `DoubleInt` to `jax.Array`: with x64 off, JAX has no integer to hold one.

add_conversion_method(DoubleWord, jax.Array, lambda obj: obj.to_array())
# `np.asarray`: for a scalar, `to_numpy` gives a `np.generic`.
add_conversion_method(DoubleWord, np.ndarray, lambda obj: np.asarray(obj.to_numpy()))
add_conversion_method(DoubleInt, np.ndarray, lambda obj: np.asarray(obj.to_numpy()))
