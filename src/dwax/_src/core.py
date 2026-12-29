# Copyright (c) 2026, Nathaniel Starkman.
"""The user-facing `DoubleWord` array."""

__all__ = ("DoubleWord",)

import operator
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import quax
from jax._src import core as jax_core
from jaxtyping import Array, ArrayLike
from plum import dispatch
from quax.experimental.hijax import HiValue

from .convert import dtypes_of, refuse_complex
from .hitype import DW
from .prims import pack, to_float, unpack


def _presented(component: Any) -> Any:
    """Return the dtype a `DoubleWord` of these components reports to JAX."""
    component = jnp.dtype(component)
    if component == jnp.float32 and jax.config.read("jax_enable_x64"):
        return jnp.dtype(jnp.float64)
    return component


def _binary(fn: Callable[[Any, Any], Any], *, reflected: bool = False) -> Any:
    """Make a dunder that runs `fn` through `quax.quaxify`.

    Other operand types get `NotImplemented`, so Python can try theirs.
    """
    q = quax.quaxify(fn)

    def method(self: "DoubleWord", other: Any) -> Any:
        if not isinstance(other, OperandLike):
            return NotImplemented
        return q(other, self) if reflected else q(self, other)

    return method


class DoubleWord(HiValue):
    """An array of double-word numbers ``hi + lo``.

    Both components share one floating dtype, the *component dtype*, and the
    pair is kept normalised: ``hi == fl(hi + lo)``. A float32 pair carries about
    48 bits of significand, a float64 pair ("double-double") about 106. The
    exponent range is the component dtype's: this extends precision, not
    range.

    To JAX code, a `DoubleWord` looks like an array of its shape and of its
    component dtype (float64 for float32 components when x64 is on; see
    `aval`), so `quax.quaxify`-ed JAX code runs on it unchanged. Underneath, it
    holds one hijax value whose type, ``dw32[...]`` or ``dw64[...]``, shows up
    in jaxprs, and whose tangents and cotangents are double-word numbers too.

    A primitive without a `dwax` rule raises rather than silently rounding to
    the component dtype. Leave the type on purpose with `to_hi`, `to_array` or
    `to_numpy`.

    The arithmetic and comparison operators work outside `quax.quaxify` too,
    with plain arrays and Python numbers as the other operand: ``0.5 * x``
    is ``quax.quaxify(operator.mul)(0.5, x)``. So code that only does
    arithmetic (an integrator's update step, say) needs no `quaxify`. ``==``
    and ``!=`` keep their Python (pytree) meaning; compare with
    ``quax.quaxify(jnp.equal)``.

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
    """The hijax value."""

    # NumPy defers to the operators below instead of looping over elements.
    __array_ufunc__ = None

    __add__ = _binary(operator.add)
    __radd__ = _binary(operator.add, reflected=True)
    __sub__ = _binary(operator.sub)
    __rsub__ = _binary(operator.sub, reflected=True)
    __mul__ = _binary(operator.mul)
    __rmul__ = _binary(operator.mul, reflected=True)
    __truediv__ = _binary(operator.truediv)
    __rtruediv__ = _binary(operator.truediv, reflected=True)
    __pow__ = _binary(operator.pow)
    __rpow__ = _binary(operator.pow, reflected=True)
    __matmul__ = _binary(operator.matmul)
    __rmatmul__ = _binary(operator.matmul, reflected=True)
    __lt__ = _binary(operator.lt)
    __le__ = _binary(operator.le)
    __gt__ = _binary(operator.gt)
    __ge__ = _binary(operator.ge)
    __neg__ = quax.quaxify(operator.neg)
    __pos__ = quax.quaxify(operator.pos)
    __abs__ = quax.quaxify(operator.abs)

    @classmethod
    def unwrap_operands(cls, args: tuple[Any, ...], /) -> list[Any]:
        """Lift every operand to a `DW` leaf of one dtype and shape.

        Used by rules registered with ``quax.register(prim, unwrap=DoubleWord)``:
        a plain array becomes a double-word number (``lo = 0``, or the bits a
        wider float carries), and scalars are broadcast. `quax.lift` uses it too,
        to start a loop carry that starts plain and becomes a `DoubleWord`.
        """
        from .rules import _lift_all  # noqa: PLC0415  (rules imports core)

        return _lift_all(*args)

    @classmethod
    def wrap_result(cls, args: tuple[Any, ...], out: Any, /) -> Any:
        """Wrap a `DW` result in a plain `DoubleWord`; return anything else as is.

        Not a copy of an operand (quax's default), so a subclass operand does not
        decide the result's type.
        """
        del args
        return DoubleWord(out) if isinstance(out, DW) else out

    def __init__(  # pylint: disable=super-init-not-called
        self, hi: Any, lo: ArrayLike | None = None
    ) -> None:
        if lo is None and isinstance(hi, DW):  # already a hijax value (or tracer)
            self.leaf = hi
            return
        hi = jnp.asarray(hi)
        refuse_complex(hi.dtype, *dtypes_of(lo))
        if not jnp.issubdtype(hi.dtype, jnp.floating):
            hi = hi.astype(jnp.float32)
        lo = jnp.zeros_like(hi) if lo is None else jnp.asarray(lo, hi.dtype)
        hi, lo = jnp.broadcast_arrays(hi, lo)
        self.leaf = pack(hi, lo, normalize=False)

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    @dispatch.abstract
    def from_(cls, *args: Any, **kwargs: Any) -> "DoubleWord":
        """Build a `DoubleWord` from anything that can be one.

        Multiple dispatch (`plum`) on the arguments picks the conversion;
        see ``DoubleWord.from_.methods`` for the full list. The rules are
        registered in ``dwax._src.constructors``.

        - ``from_(x, *, dtype=jnp.float32)``: split a plain value into ``hi +
          lo`` of component `dtype`. A wider float (a float64 array into
          float32 words) keeps the bits ``hi`` cannot hold in ``lo``. Host
          values (NumPy arrays, Python numbers, lists) are split in NumPy, as
          `from_numpy` does; JAX arrays are split on device, so this also
          works under `jax.jit`.
        - ``from_(q: Fraction | Decimal, *, dtype=jnp.float32)``: an exact
          rational or decimal, rounded to two words with no float64 step in
          between.
        - ``from_(hi, lo)``: two components, normalised as `from_parts` does.
        - ``from_(x: DoubleWord, *, dtype=None)``: the same value, with its
          components widened or rounded to `dtype` if given.
        - ``from_(x: DoubleInt, *, dtype=jnp.float32)``: an exact integer to
          double-word accuracy.

        Examples
        --------
        >>> import jax, jax.numpy as jnp, numpy as np
        >>> from dwax import DoubleWord
        >>> x = DoubleWord.from_(np.array([0.1, 0.2]))  # float64 -> float32 words
        >>> x.component_dtype
        dtype('float32')
        >>> bool(np.all(np.abs(x.to_numpy() - [0.1, 0.2]) < 1e-15))
        True
        >>> DoubleWord.from_(x, dtype=jnp.float16).component_dtype
        dtype('float16')

        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def from_parts(cls, hi: ArrayLike, lo: ArrayLike) -> "DoubleWord":
        """Build from any two components, normalising them first."""
        hi = jnp.asarray(hi)
        refuse_complex(hi.dtype, *dtypes_of(lo))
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

        Infinities, NaNs and values beyond `dtype`'s range get ``lo = 0``.
        """
        x = np.asarray(x)
        refuse_complex(x.dtype, dtype)
        if not np.issubdtype(x.dtype, np.floating):
            x = x.astype(np.float64)
        np_dtype = jnp.dtype(dtype)
        with np.errstate(over="ignore", invalid="ignore"):
            hi = x.astype(np_dtype)
            lo = (x - hi.astype(x.dtype)).astype(np_dtype)
        lo = np.where(np.isfinite(hi), lo, np.zeros_like(lo))  # inf: not inf - inf
        return cls(jnp.asarray(hi), jnp.asarray(lo))

    # ------------------------------------------------------------------
    # Type

    @property
    def component_dtype(self) -> Any:
        """The dtype of ``hi`` and ``lo``."""
        return jnp.dtype(jax.typeof(self.leaf).dtype)

    def aval(self) -> Any:
        """Return the array type JAX sees.

        With ``jax_enable_x64`` on, a float32 `DoubleWord` presents itself as
        float64: its precision is far closer to float64's than float32's, so
        Python constants and float64 arrays then reach dwax unrounded and are
        split into two words (about 49 bits), and ``jnp.finfo(x.dtype)``
        tolerances fit. Otherwise, and for other component dtypes, it reports
        its component dtype.
        """
        ty = jax.typeof(self.leaf)
        return jax_core.ShapedArray(ty.shape, _presented(ty.dtype))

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

    def to_array(self, dtype: Any = None) -> Array:
        """Return ``hi + lo`` as one JAX array of a floating `dtype`.

        Unlike `to_numpy`, this works under `jax.jit` and other transforms.
        `dtype` defaults to the dtype the `DoubleWord` presents (`aval`):
        float64 for float32 components when ``jax_enable_x64`` is on, where the
        sum loses only the bits beyond float64's 53. A `dtype` no wider than the
        components gets ``hi``, rounded to it.

        Examples
        --------
        >>> import jax, jax.numpy as jnp, numpy as np
        >>> from dwax import DoubleWord
        >>> x = DoubleWord.from_numpy(np.array([1 / 3]))
        >>> jax.jit(lambda x: x.to_array(jnp.float32))(x).dtype
        dtype('float32')

        """
        dtype = self.dtype if dtype is None else jnp.dtype(dtype)
        if not jnp.issubdtype(dtype, jnp.floating):
            msg = f"to_array needs a floating dtype, got {dtype}"
            raise TypeError(msg)
        # `to_float`, not `unpack` and a sum: that rounds cotangents (see `Cast`).
        wide = jnp.result_type(self.component_dtype, dtype)
        if wide == self.component_dtype:
            return self.hi.astype(dtype)
        return to_float(self.leaf, wide).astype(dtype)

    def to_numpy(self, dtype: Any = None) -> np.ndarray:
        """Return ``hi + lo`` as a host NumPy array.

        By default the sum is formed in ``np.longdouble`` for float64
        components and in ``np.float64`` otherwise.
        """
        hi, lo = unpack(self.leaf)
        if dtype is None:
            dtype = np.longdouble if hi.dtype == jnp.float64 else np.float64
        return np.asarray(hi).astype(dtype) + np.asarray(lo).astype(dtype)


OperandLike = DoubleWord | jax.Array | np.ndarray | np.generic | int | float
"""What a `DoubleWord` operator takes as its other operand."""
