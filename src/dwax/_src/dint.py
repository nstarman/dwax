# Copyright (c) 2026, Nathaniel Starkman.
"""The user-facing `DoubleInt` array: a double-word integer."""

__all__ = ("DoubleInt",)

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core
from jaxtyping import Array, ArrayLike
from plum import dispatch
from quax import ArrayValue

from . import intops
from .intops import IPair


def presented_int(component: Any) -> Any:
    """Return the dtype a `DoubleInt` of these components reports to JAX.

    The integer type of twice the width, where JAX has it: an int32 pair is
    an int64 when ``jax_enable_x64`` is on, and an int32 otherwise (JAX then
    has no 64-bit types). An int64 pair presents as int64.
    """
    component = jnp.dtype(component)
    wide = jnp.dtype(f"int{min(2 * component.itemsize * 8, 64)}")
    if wide.itemsize == 8 and not jax.config.read("jax_enable_x64"):
        return jnp.dtype(jnp.int32)
    return wide


def _check_x64(dtype: Any) -> None:
    """Refuse 64-bit words when JAX would silently cut them to 32 bits."""
    if (
        dtype is not None
        and jnp.dtype(dtype).itemsize == 8
        and not jax.config.read("jax_enable_x64")
    ):
        msg = "int64 words need jax_enable_x64 (JAX would truncate them to int32)"
        raise TypeError(msg)


_COMPONENTS = tuple(jnp.dtype(d) for d in ("int8", "int16", "int32", "int64"))


class DoubleInt(ArrayValue):
    """An array of double-word integers ``hi * 2**N + lo``.

    `hi` is a signed and `lo` an unsigned integer of the same width ``N``, the
    *component width*, so the pair is a two's-complement integer of width
    ``2N``. Two int32 words make an int64 that works with ``jax_enable_x64``
    off, and on hardware or compilers without 64-bit integers. Arithmetic wraps
    modulo ``2**(2N)``, like any fixed-width integer, and division and shifts
    follow `jax.lax` at the edges.

    To JAX code a `DoubleInt` looks like an integer array of its shape: int64
    for int32 components with ``jax_enable_x64`` on, int32 with it off (see
    `aval`), so `quax.quaxify`-ed integer code runs on it unchanged. Converting
    it to a float with x64 off gives a `DoubleWord`, the float64 stand-in;
    with x64 on, a float64.

    Unlike `DoubleWord`, `DoubleInt` is an ordinary pytree of its two arrays:
    integers have no derivatives, and their arithmetic is exact, so the hijax
    type and the fusion fences that `DoubleWord` needs buy nothing here.

    A primitive without a rule raises rather than silently truncating to the
    component width. Leave the type on purpose with `to_numpy`, or with
    `astype` to a dtype other than the one it reports.

    Parameters
    ----------
    hi, lo
        The signed high word and the low word (cast to the unsigned type of the
        same width). Use `from_numpy` or `from_int` to split a wide integer.

    Examples
    --------
    >>> import jax, jax.numpy as jnp, numpy as np, quax
    >>> from dwax import DoubleInt
    >>> x = DoubleInt.from_numpy(np.array([2**40, -3, 7]))  # int32 components
    >>> y = jax.jit(quax.quaxify(lambda x: x * 3 + 1))(x)
    >>> y.to_numpy()
    array([3298534883329,            -8,            22])

    """

    words: Array
    """Both words in one array, ``[..., 0]`` high and ``[..., 1]`` low.

    The low word is stored bit-cast to the signed type. One leaf, not two, so
    that a loop carry that starts as a plain integer and becomes a `DoubleInt`
    fails JAX's carry check (a shape mismatch) instead of being misread.
    """

    def __init__(  # pylint: disable=super-init-not-called
        self, hi: Any, lo: Any
    ) -> None:
        for w in (hi, lo):  # before jnp.asarray cuts 64-bit words to 32 bits
            if isinstance(w, np.ndarray | np.generic):
                _check_x64(w.dtype)
        lo_dtype = getattr(lo, "dtype", None)
        if (
            isinstance(hi, int)
            and lo_dtype is not None
            and jnp.issubdtype(lo_dtype, jnp.integer)
        ):  # a Python int high word: take the width from the low word
            hi = jnp.asarray(hi, intops.signed_of(lo_dtype))
        hi = jnp.asarray(hi)
        if hi.dtype not in _COMPONENTS:
            msg = f"DoubleInt components must be int8/16/32/64, got {hi.dtype}"
            raise TypeError(msg)
        lo = jnp.asarray(lo)
        u = intops.unsigned_of(hi.dtype)
        if lo.dtype != u:
            lo = (
                lo.view(u)
                if lo.dtype.itemsize == u.itemsize
                and jnp.issubdtype(lo.dtype, jnp.integer)
                else lo.astype(u)
            )
        hi, lo = jnp.broadcast_arrays(hi, lo)
        self.words = jnp.stack([hi, jax.lax.bitcast_convert_type(lo, hi.dtype)], -1)

    def _words(self) -> Array:
        w = self.words
        if w.ndim == 0 or w.shape[-1] != 2:  # e.g. vmap mapped the word axis
            msg = (
                f"DoubleInt words must end in an axis of 2, got {w.shape}: give "
                "jax.vmap axes below the DoubleInt's own rank"
            )
            raise ValueError(msg)
        return w

    @property
    def hi(self) -> Array:
        """The signed high word."""
        return self._words()[..., 0]

    @property
    def lo(self) -> Array:
        """The unsigned low word."""
        w = self._words()[..., 1]
        return jax.lax.bitcast_convert_type(w, intops.unsigned_of(w.dtype))

    # ------------------------------------------------------------------
    # Construction

    @classmethod
    @dispatch.abstract
    def from_(cls, *args: Any, **kwargs: Any) -> "DoubleInt":
        """Build a `DoubleInt` from anything that can be one.

        Multiple dispatch (`plum`) on the arguments picks the conversion;
        see ``DoubleInt.from_.methods`` for the full list. The rules are
        registered in ``dwax._src.constructors``.

        - ``from_(x, *, dtype=jnp.int32)``: split an integer value into words
          of `dtype`. Host values (NumPy arrays, Python ints, lists) go through
          `from_numpy`, JAX arrays through `from_int`.
        - ``from_(hi, lo)``: the two words, as the constructor takes them.
        - ``from_(x: DoubleInt, *, dtype=None)``: the same value.
        - ``from_(x: DoubleWord, *, dtype=None, rounding="trunc")``: round a
          float exactly, as `from_doubleword` does.

        Examples
        --------
        >>> import numpy as np
        >>> from dwax import DoubleInt
        >>> DoubleInt.from_(np.array([2**40, -3])).to_numpy()
        array([1099511627776,            -3])
        >>> int(DoubleInt.from_(1, 2).to_numpy())
        4294967298

        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def from_int(cls, x: ArrayLike, dtype: Any = jnp.int32) -> "DoubleInt":
        """Represent a plain JAX integer (or bool) array exactly.

        Values wider than the pair wrap, as an integer conversion would.
        """
        _check_x64(dtype)
        if isinstance(x, np.ndarray | np.generic | int | list | tuple):
            return cls.from_numpy(x, dtype)  # host values: split at full width
        return cls(*intops.from_plain(x, dtype))

    @classmethod
    def from_numpy(cls, x: Any, dtype: Any = jnp.int32) -> "DoubleInt":
        """Split a host integer array (or Python ints) into words of `dtype`.

        `x` may be any NumPy integer array, or an object array of Python ints
        for values wider than 64 bits (int64 components). Values outside the
        pair's range wrap.
        """
        s = jnp.dtype(dtype)
        _check_x64(s)
        n = s.itemsize * 8
        u = intops.unsigned_of(s)
        x = np.asarray(x)
        if x.dtype == np.bool_:
            x = x.astype(np.uint8)
        if x.dtype == object:
            if not all(isinstance(v, int | np.integer) for v in x.ravel()):
                msg = "from_numpy needs integers (an object array of Python ints)"
                raise TypeError(msg)
        elif not np.issubdtype(x.dtype, np.integer):
            msg = f"from_numpy needs integers, got {x.dtype}"
            raise TypeError(msg)
        if x.dtype == object or n >= 64:  # Python ints: no fixed width to overflow
            flat = [int(v) for v in x.ravel()]
            mask = (1 << n) - 1
            lo = np.array([v & mask for v in flat], dtype=u).reshape(x.shape)
            his = []
            for v in flat:
                h = (v >> n) & mask
                his.append(h - (1 << n) if h >> (n - 1) else h)
            hi = np.array(his, dtype=s).reshape(x.shape)
            return cls(hi, lo)
        wide = x.astype(np.int64) if x.dtype != np.uint64 else x
        lo = (wide & np.array((1 << n) - 1, wide.dtype)).astype(u)
        hi = (wide >> n).astype(s)  # astype wraps
        return cls(hi, lo)

    @classmethod
    def from_doubleword(
        cls, x: Any, dtype: Any = None, *, rounding: str = "trunc"
    ) -> "DoubleInt":
        """Round a `DoubleWord` to an integer exactly.

        `rounding` is ``"trunc"`` (toward zero, as ``astype`` does) or
        ``"floor"``. `dtype` defaults to components of the float's width (int32
        for float32 words). Out-of-range values are unspecified; non-finite
        values give 0.
        """
        from . import prims  # noqa: PLC0415
        from .core import DoubleWord  # noqa: PLC0415

        if not isinstance(x, DoubleWord):
            x = DoubleWord(x)
        comp = x.component_dtype
        s = jnp.dtype(f"int{comp.itemsize * 8}") if dtype is None else jnp.dtype(dtype)
        _check_x64(s)
        leaf = x.leaf
        if rounding == "trunc":
            # Toward zero: floor for x >= 0, -floor(-x) below. hi carries the sign.
            floored = prims.elementwise("floor", leaf)
            ceiled = prims.neg(prims.elementwise("floor", prims.neg(leaf)))
            hi0, _ = prims.unpack(leaf)
            fh, fl = prims.unpack(floored)
            ch, cl = prims.unpack(ceiled)
            neg_ = hi0 < 0
            hi, lo = jnp.where(neg_, ch, fh), jnp.where(neg_, cl, fl)
        elif rounding == "floor":
            hi, lo = prims.unpack(prims.elementwise("floor", leaf))
        else:
            msg = f"rounding must be 'trunc' or 'floor', got {rounding!r}"
            raise ValueError(msg)
        p = intops.add(intops.from_float(hi, s), intops.from_float(lo, s))
        return cls(*p)

    # ------------------------------------------------------------------
    # Type

    @property
    def component_dtype(self) -> Any:
        """The dtype of ``hi`` (``lo`` is its unsigned counterpart)."""
        return jnp.dtype(self.words.dtype)

    def aval(self) -> Any:
        """Return the array type JAX sees.

        An integer of twice the component width where JAX has one: int64 for
        int32 components with ``jax_enable_x64`` on. With x64 off JAX has no
        64-bit types, so an int32 pair reports int32, as a float32 `DoubleWord`
        reports float32.
        """
        return jax_core.ShapedArray(
            self._words().shape[:-1], presented_int(self.words.dtype)
        )

    def pair(self) -> IPair:
        """Return the components as an `IPair`."""
        return IPair(self.hi, self.lo)

    def materialise(self) -> Array:
        """Refuse to truncate silently; see the class docstring."""
        msg = (
            "No dwax rule for this primitive, so the DoubleInt would be "
            "truncated to its component width. Register a rule, or leave the "
            "type explicitly with `.to_numpy()`."
        )
        raise RuntimeError(msg)

    # ------------------------------------------------------------------
    # quax `unwrap=` protocol

    @classmethod
    def unwrap_operands(cls, args: tuple[Any, ...], /) -> list[IPair]:
        """Lift every operand to an `IPair` of one component dtype and shape."""
        return lift_all(*args)

    @classmethod
    def wrap_result(cls, args: tuple[Any, ...], out: Any, /) -> Any:
        """Wrap an `IPair` result in a `DoubleInt`; return anything else as is."""
        del args
        return DoubleInt(*out) if isinstance(out, IPair) else out

    # ------------------------------------------------------------------
    # Leaving the type

    def to_doubleword(self, dtype: Any = jnp.float32) -> Any:
        """Convert to a `DoubleWord` of component `dtype`, to double-word accuracy.

        Exact while the value fits in the double-word significand (``2p``
        bits: 48 for float32 words); otherwise rounded once more than the
        double-word sum of exact pieces.
        """
        from . import prims  # noqa: PLC0415
        from .core import DoubleWord  # noqa: PLC0415

        f = jnp.dtype(dtype)
        n = self.component_dtype.itemsize * 8
        half = n // 2
        if half > jnp.finfo(f).nmant + 1 or 2.0 ** (n + half) > float(jnp.finfo(f).max):
            msg = f"{f} words cannot hold the {half}-bit limbs of a {n}-bit pair"
            raise TypeError(msg)
        u = intops.unsigned_of(self.component_dtype)
        mask = np.array((1 << half) - 1, u)
        sh = np.array(half, u)
        uh = jax.lax.bitcast_convert_type(self.hi, u)
        # Limbs: hi = hh * 2**half + hl (hh signed), lo = lh * 2**half + ll.
        hh = jax.lax.shift_right_arithmetic(self.hi, np.array(half, self.hi.dtype))
        limbs = [
            (self.lo & mask, 0),
            (jax.lax.shift_right_logical(self.lo, sh), half),
            (uh & mask, n),
            (hh, n + half),
        ]
        total = None
        for limb, e in limbs:  # least significant first
            v = limb.astype(f) * np.array(2.0**e, f)  # exact
            v = jax.lax.optimization_barrier(v)  # no constant folding of TwoSum
            z = jnp.zeros_like(v)
            leaf = prims.pack(v, z, normalize=False)
            total = leaf if total is None else prims.add(total, leaf)
        return DoubleWord(total)

    def to_numpy(self) -> np.ndarray:
        """Return the values as a host array.

        int64 for components up to int32; an object array of Python ints for
        int64 components.
        """
        hi, lo = np.asarray(self.hi), np.asarray(self.lo)
        n = hi.dtype.itemsize * 8
        if n <= 32:
            return (hi.astype(np.int64) << n) | lo.astype(np.int64)
        out = np.empty(hi.shape, dtype=object)
        for idx in np.ndindex(hi.shape):
            out[idx] = (int(hi[idx]) << n) | int(lo[idx])
        return out


# ---------------------------------------------------------------------------
# Lifting operands


def component_of(*xs: Any) -> Any:
    """Return the widest component dtype among the `DoubleInt` operands."""
    dts = [x.component_dtype for x in xs if isinstance(x, DoubleInt)]
    return max(dts, key=lambda d: d.itemsize)


def lift(x: Any, dtype: Any, shape: tuple[int, ...] | None = None) -> IPair:
    """Lift `x` to an `IPair` with components `dtype`, broadcast to `shape`."""
    if isinstance(x, DoubleInt):
        p = intops.widen(x.pair(), dtype)
    else:
        p = intops.from_plain(x, dtype)
    if shape is not None and tuple(p.hi.shape) != tuple(shape):
        p = IPair(jnp.broadcast_to(p.hi, shape), jnp.broadcast_to(p.lo, shape))
    return p


def lift_all(*xs: Any) -> list[IPair]:
    """Lift operands to one component dtype and one broadcast shape."""
    dtype = component_of(*xs)
    shape = jnp.broadcast_shapes(*(jnp.shape(x) for x in xs))
    return [lift(x, dtype, shape) for x in xs]
