# Copyright (c) 2026, Nathaniel Starkman.
"""Double-word integer arithmetic on ``(hi, lo)`` component arrays.

A double-word integer of component width ``N`` is the two's-complement number
``hi * 2**N + lo`` of width ``2N``, with ``hi`` a signed ``N``-bit integer and
``lo`` an unsigned one: two int32-family words make an int64. All arithmetic
wraps modulo ``2**(2N)``, as fixed-width integers do.

Internally most functions work on the *unsigned* view of a pair, ``(uh, ul)``,
both unsigned: carries and borrows are plain unsigned comparisons, and unsigned
arithmetic wraps by definition in XLA. `IPair` converts at the boundary.

Everything here is exact integer arithmetic, so none of the compiler hazards
of the floating-point error-free transformations apply (see the sharp bits):
XLA's algebraic simplifier only applies identities that hold for wrapping
integers.
"""

__all__ = (
    "IPair",
    "abs",
    "add",
    "compare",
    "divrem",
    "from_plain",
    "maximum",
    "minimum",
    "mul",
    "neg",
    "shift",
    "sign",
    "sub",
    "unsigned_of",
    "widen",
)

from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import lax

# ---------------------------------------------------------------------------
# Types


def unsigned_of(dtype: Any) -> Any:
    """Return the unsigned dtype of the same width as the signed `dtype`."""
    return jnp.dtype(f"uint{jnp.dtype(dtype).itemsize * 8}")


def component_for(dtype: Any) -> Any:
    """Return the narrowest word dtype whose pair holds every value of `dtype`."""
    dtype = jnp.dtype(dtype)
    width = dtype.itemsize * 8
    if jnp.issubdtype(dtype, jnp.signedinteger):
        width //= 2  # int64 values fit int32 pairs
    # Unsigned (and bool) values need one bit more than half: whole words.
    return jnp.dtype(f"int{min(max(width, 8), 64)}")


def signed_of(dtype: Any) -> Any:
    """Return the signed dtype of the same width as `dtype`."""
    return jnp.dtype(f"int{jnp.dtype(dtype).itemsize * 8}")


class IPair(NamedTuple):
    """A double-word integer ``hi * 2**N + lo``: signed `hi`, unsigned `lo`."""

    hi: Any
    lo: Any

    @property
    def bits(self) -> int:
        """``N``, the component width."""
        return jnp.dtype(self.hi.dtype).itemsize * 8

    @property
    def udtype(self) -> Any:
        """The unsigned component dtype."""
        return unsigned_of(self.hi.dtype)

    def uh(self) -> Any:
        """`hi`, reinterpreted as unsigned."""
        return lax.bitcast_convert_type(self.hi, self.udtype)

    @classmethod
    def from_unsigned(cls, uh: Any, ul: Any) -> "IPair":
        """Build from the unsigned view."""
        return cls(lax.bitcast_convert_type(uh, signed_of(uh.dtype)), ul)


def _c(value: int, dtype: Any) -> Any:
    """Return a scalar constant of `dtype` (wrapping `value` into range)."""
    dtype = jnp.dtype(dtype)
    bits = dtype.itemsize * 8
    value %= 1 << bits
    if jnp.issubdtype(dtype, jnp.signedinteger) and value >= 1 << (bits - 1):
        value -= 1 << bits
    return np.array(value, dtype)


# ---------------------------------------------------------------------------
# Lifting plain integers


def from_plain(x: Any, dtype: Any) -> IPair:
    """Represent a plain integer (or bool) array with component dtype `dtype`.

    Values wider than ``2N`` bits wrap, as an integer conversion does.
    """
    s, u = jnp.dtype(dtype), unsigned_of(dtype)
    bits = s.itemsize * 8
    x = jnp.asarray(x)
    if x.dtype == jnp.bool_:
        x = x.astype(u)
    if not jnp.issubdtype(x.dtype, jnp.integer):
        msg = f"cannot represent {x.dtype} values as double-word integers"
        raise TypeError(msg)
    signed = jnp.issubdtype(x.dtype, jnp.signedinteger)
    width = x.dtype.itemsize * 8
    if width <= bits:  # widen exactly, then split off the sign
        if signed:
            xs = x.astype(s)
            return IPair(lax.shift_right_arithmetic(xs, _c(bits - 1, s)), xs.view(u))
        return IPair(jnp.zeros(x.shape, s), x.astype(u))
    # Wider: XLA's integer conversions keep the low bits.
    shifted = (
        lax.shift_right_arithmetic(x, _c(bits, x.dtype))
        if signed
        else lax.shift_right_logical(x, _c(bits, x.dtype))
    )
    return IPair(shifted.astype(s), x.astype(u))


def widen(p: IPair, dtype: Any) -> IPair:
    """Re-express `p` with a wider component dtype (exact)."""
    s, u = jnp.dtype(dtype), unsigned_of(dtype)
    if s == jnp.dtype(p.hi.dtype):
        return p
    n = p.bits
    if s.itemsize * 8 < 2 * n:
        msg = f"cannot widen {p.hi.dtype} pairs to {s} pairs"
        raise TypeError(msg)
    # The narrow pair's 2N bits fit in one wide word, sign-extended.
    whole = lax.shift_left(p.hi.astype(s), _c(n, s)) | p.lo.astype(s)
    hi = lax.shift_right_arithmetic(whole, _c(s.itemsize * 8 - 1, s))
    return IPair(hi, lax.bitcast_convert_type(whole, u))


# ---------------------------------------------------------------------------
# Unsigned building blocks


def _uadd(ah: Any, al: Any, bh: Any, bl: Any) -> tuple[Any, Any]:
    lo = al + bl
    carry = (lo < al).astype(al.dtype)
    return ah + bh + carry, lo


def _usub(ah: Any, al: Any, bh: Any, bl: Any) -> tuple[Any, Any]:
    borrow = (al < bl).astype(al.dtype)
    return ah - bh - borrow, al - bl


def _uneg(uh: Any, ul: Any) -> tuple[Any, Any]:
    lo = ~ul + _c(1, ul.dtype)
    carry = (lo == 0).astype(ul.dtype)
    return ~uh + carry, lo


def _ult(ah: Any, al: Any, bh: Any, bl: Any) -> Any:
    return (ah < bh) | ((ah == bh) & (al < bl))


def _mul_wide(a: Any, b: Any) -> tuple[Any, Any]:
    """Return the full ``2N``-bit product of two unsigned ``N``-bit arrays."""
    u = a.dtype
    half = u.itemsize * 4
    mask = _c((1 << half) - 1, u)
    sh = _c(half, u)
    a0, a1 = a & mask, lax.shift_right_logical(a, sh)
    b0, b1 = b & mask, lax.shift_right_logical(b, sh)
    t = a0 * b0  # each partial product fits in N bits
    mid1 = a1 * b0 + lax.shift_right_logical(t, sh)
    mid2 = a0 * b1 + (mid1 & mask)
    hi = a1 * b1 + lax.shift_right_logical(mid1, sh) + lax.shift_right_logical(mid2, sh)
    lo = lax.shift_left(mid2, sh) | (t & mask)
    return hi, lo


def _ushl1(uh: Any, ul: Any) -> tuple[Any, Any]:
    n = ul.dtype.itemsize * 8
    one = _c(1, ul.dtype)
    return (
        lax.shift_left(uh, one) | lax.shift_right_logical(ul, _c(n - 1, ul.dtype)),
        lax.shift_left(ul, one),
    )


# ---------------------------------------------------------------------------
# Arithmetic


def add(x: IPair, y: IPair) -> IPair:
    """``x + y``, wrapping."""
    return IPair.from_unsigned(*_uadd(x.uh(), x.lo, y.uh(), y.lo))


def sub(x: IPair, y: IPair) -> IPair:
    """``x - y``, wrapping."""
    return IPair.from_unsigned(*_usub(x.uh(), x.lo, y.uh(), y.lo))


def neg(x: IPair) -> IPair:
    """``-x``, wrapping (the minimum value is its own negation)."""
    return IPair.from_unsigned(*_uneg(x.uh(), x.lo))


def mul(x: IPair, y: IPair) -> IPair:
    """``x * y``, wrapping: the low ``2N`` bits of the product."""
    xh, yh = x.uh(), y.uh()
    ph, pl = _mul_wide(x.lo, y.lo)
    return IPair.from_unsigned(ph + xh * y.lo + x.lo * yh, pl)


def compare(op: str, x: IPair, y: IPair) -> Any:
    """``x <op> y`` for op in lt, le, gt, ge, eq, ne (signed order)."""
    eq_hi = x.hi == y.hi
    if op in {"eq", "ne"}:
        eq = eq_hi & (x.lo == y.lo)
        return eq if op == "eq" else eq ^ True
    if op in {"gt", "le"}:
        x, y = y, x
        op = "lt" if op == "gt" else "ge"
    lt = (x.hi < y.hi) | (eq_hi & (x.lo < y.lo))
    return lt if op == "lt" else lt ^ True


def select(which: Any, x: IPair, y: IPair) -> IPair:
    """``where(which, x, y)``."""
    return IPair(jnp.where(which, x.hi, y.hi), jnp.where(which, x.lo, y.lo))


def bitand(x: IPair, y: IPair) -> IPair:
    """``x & y``."""
    return IPair(x.hi & y.hi, x.lo & y.lo)


def bitor(x: IPair, y: IPair) -> IPair:
    """``x | y``."""
    return IPair(x.hi | y.hi, x.lo | y.lo)


def bitxor(x: IPair, y: IPair) -> IPair:
    """``x ^ y``."""
    return IPair(x.hi ^ y.hi, x.lo ^ y.lo)


def bitnot(x: IPair) -> IPair:
    """``~x``."""
    return IPair(~x.hi, ~x.lo)


def is_negative(x: IPair) -> Any:
    """``x < 0``."""
    return x.hi < 0


def is_zero(x: IPair) -> Any:
    """``x == 0``."""
    return (x.hi == 0) & (x.lo == 0)


def abs(x: IPair) -> IPair:
    """``|x|``, wrapping (the minimum value is its own absolute value)."""
    return select(is_negative(x), neg(x), x)


def sign(x: IPair) -> IPair:
    """``-1``, ``0`` or ``1``."""
    s, u = x.hi.dtype, x.lo.dtype
    neg_ = is_negative(x)
    hi = jnp.where(neg_, _c(-1, s), _c(0, s))
    lo = jnp.where(neg_, _c(-1, u), jnp.where(is_zero(x), _c(0, u), _c(1, u)))
    return IPair(hi, lo)


def maximum(x: IPair, y: IPair) -> IPair:
    """Elementwise maximum."""
    return select(compare("ge", x, y), x, y)


def minimum(x: IPair, y: IPair) -> IPair:
    """Elementwise minimum."""
    return select(compare("le", x, y), x, y)


def integer_pow(x: IPair, n: int) -> IPair:
    """``x ** n`` for a non-negative Python integer `n` (square and multiply)."""
    if n < 0:
        msg = "integers cannot be raised to negative powers"
        raise ValueError(msg)
    one = IPair(jnp.zeros_like(x.hi), jnp.ones_like(x.lo))
    acc, base = one, x
    while n:
        if n & 1:
            acc = mul(acc, base)
        n = n >> 1  # `>>=` would halve a caller's NumPy exponent in place
        if n:
            base = mul(base, base)
    return acc


# ---------------------------------------------------------------------------
# Division


def _udivrem(nh: Any, nl: Any, dh: Any, dl: Any) -> tuple[Any, Any, Any, Any]:
    """Unsigned ``2N``-bit long division: ``(qh, ql, rh, rl)``.

    One quotient bit per step, ``2N`` steps in a `lax.fori_loop`. The bits of
    the dividend are fed in from the top by shifting it left each step.
    """
    n = nl.dtype.itemsize * 8
    top = _c(n - 1, nl.dtype)
    zero = jnp.zeros_like(nl)

    def step(_: Any, state: tuple[Any, ...]) -> tuple[Any, ...]:
        qh, ql, rh, rl, xh, xl = state
        bit = lax.shift_right_logical(xh, top)
        xh, xl = _ushl1(xh, xl)
        rh, rl = _ushl1(rh, rl)
        rl = rl | bit
        ge = _ult(rh, rl, dh, dl) ^ True
        sh, sl = _usub(rh, rl, dh, dl)
        rh, rl = jnp.where(ge, sh, rh), jnp.where(ge, sl, rl)
        qh, ql = _ushl1(qh, ql)
        ql = ql | ge.astype(ql.dtype)
        return qh, ql, rh, rl, xh, xl

    init = (zero, zero, zero, zero, nh, nl)
    qh, ql, rh, rl, _, _ = lax.fori_loop(0, 2 * n, step, init)
    return qh, ql, rh, rl


def divrem(x: IPair, y: IPair) -> tuple[IPair, IPair]:
    """Quotient rounded toward zero, and remainder with the sign of `x`.

    Follows XLA (and so `jax.lax.div` / `jax.lax.rem`) at the edges: ``x / 0``
    is ``-1`` and ``x % 0`` is ``x``; ``min / -1`` wraps to ``min``, remainder
    ``0``.
    """
    nx, ny = is_negative(x), is_negative(y)
    ax, ay = abs(x), abs(y)  # the minimum value is right as unsigned 2**(2N-1)
    qh, ql, rh, rl = _udivrem(ax.uh(), ax.lo, ay.uh(), ay.lo)
    q = IPair.from_unsigned(qh, ql)
    r = IPair.from_unsigned(rh, rl)
    q = select(nx ^ ny, neg(q), q)
    r = select(nx, neg(r), r)
    by_zero = is_zero(y)
    minus_one = IPair(jnp.full_like(x.hi, -1), jnp.full_like(x.lo, _c(-1, x.lo.dtype)))
    return select(by_zero, minus_one, q), select(by_zero, x, r)


# ---------------------------------------------------------------------------
# Bits


def shift_amount(y: IPair) -> Any:
    """Return the shift amount `y` as an unsigned word, ``2N`` if out of range.

    XLA reads shift amounts as unsigned, so a negative amount is out of range.
    """
    n2 = 2 * y.bits
    ok = (y.hi == 0) & (y.lo < _c(n2, y.lo.dtype))
    return jnp.where(ok, y.lo, _c(n2, y.lo.dtype))


def shift(kind: str, x: IPair, s: Any) -> IPair:
    """Shift `x` by the unsigned amount `s`; kind is left, right_a or right_l.

    Amounts of ``2N`` or more give 0 (left, logical right) or the sign
    (arithmetic right), as XLA does for a single word.
    """
    n = x.bits
    u, sd = x.lo.dtype, x.hi.dtype
    uh, ul = x.uh(), x.lo
    big = s >= _c(n, u)  # crosses the word boundary
    out = s >= _c(2 * n, u)
    s_lo = jnp.where(big, s - _c(n, u), s)  # in [0, N) except when `out`
    s_lo = jnp.where(out, _c(0, u), s_lo)
    s_comp = _c(n, u) - s_lo  # in (0, N]; N means "no bits cross"
    s_zero = s_lo == 0
    zero = jnp.zeros_like(ul)

    def srl(v: Any, k: Any) -> Any:  # logical right; k may be N
        return jnp.where(k >= _c(n, u), zero, lax.shift_right_logical(v, k))

    if kind == "left":
        small = (
            lax.shift_left(uh, s_lo) | jnp.where(s_zero, zero, srl(ul, s_comp)),
            lax.shift_left(ul, s_lo),
        )
        large = (lax.shift_left(ul, s_lo), zero)
        rh = jnp.where(big, large[0], small[0])
        rl = jnp.where(big, large[1], small[1])
        rh, rl = jnp.where(out, zero, rh), jnp.where(out, zero, rl)
        return IPair.from_unsigned(rh, rl)
    if kind == "right_l":
        small = (
            lax.shift_right_logical(uh, s_lo),
            lax.shift_right_logical(ul, s_lo)
            | jnp.where(s_zero, zero, lax.shift_left(uh, s_comp % _c(n, u))),
        )
        large = (zero, lax.shift_right_logical(uh, s_lo))
        rh = jnp.where(big, large[0], small[0])
        rl = jnp.where(big, large[1], small[1])
        rh, rl = jnp.where(out, zero, rh), jnp.where(out, zero, rl)
        return IPair.from_unsigned(rh, rl)
    if kind == "right_a":
        fill = lax.shift_right_arithmetic(x.hi, _c(n - 1, sd))
        s_lo_s = s_lo.astype(sd)
        small_h = lax.shift_right_arithmetic(x.hi, s_lo_s)
        small_l = lax.shift_right_logical(ul, s_lo) | jnp.where(
            s_zero, zero, lax.shift_left(uh, s_comp % _c(n, u))
        )
        large_l = lax.bitcast_convert_type(lax.shift_right_arithmetic(x.hi, s_lo_s), u)
        rh = jnp.where(big | out, fill, small_h)
        rl = jnp.where(big, large_l, small_l)
        rl = jnp.where(out, lax.bitcast_convert_type(fill, u), rl)
        return IPair(rh, rl)
    raise ValueError(kind)


def popcount(x: IPair) -> IPair:
    """Count the set bits."""
    c = lax.population_count(x.uh()) + lax.population_count(x.lo)
    return IPair(jnp.zeros_like(x.hi), c)


def clz(x: IPair) -> IPair:
    """Count the leading zero bits."""
    n = x.bits
    c = jnp.where(
        x.hi == 0,
        _c(n, x.lo.dtype) + lax.clz(x.lo),
        lax.clz(x.uh()),
    )
    return IPair(jnp.zeros_like(x.hi), c)


# ---------------------------------------------------------------------------
# Conversions


def round_to_odd(hi: Any, lo: Any) -> Any:
    """Return `hi`, with its last bit forced on (toward `lo`) where `lo != 0`.

    ``hi + lo`` rounded to odd at `hi`'s precision: converting the result to
    a float at least two bits narrower then rounds ``hi + lo`` correctly, with
    no double rounding.
    """
    u = unsigned_of(jnp.dtype(f"int{hi.dtype.itemsize * 8}"))
    even = (lax.bitcast_convert_type(hi, u) & _c(1, u)) == 0
    toward = jnp.where(lo > 0, jnp.full_like(hi, jnp.inf), jnp.full_like(hi, -jnp.inf))
    return jnp.where((lo != 0) & even, jnp.nextafter(hi, toward), hi)


def to_wide(x: IPair, dtype: Any) -> Any:
    """Return the value as a plain integer of `dtype`, keeping its low bits."""
    dtype = jnp.dtype(dtype)
    n = x.bits
    if dtype.itemsize * 8 <= n:
        return x.lo.astype(dtype)  # integer conversion keeps the low bits
    w = x.hi.astype(dtype)  # sign-extends a signed `hi`
    return lax.shift_left(w, _c(n, dtype)) | x.lo.astype(dtype)


def from_float(f: Any, sdtype: Any) -> IPair:
    """Split an integer-valued float array into a pair (out of range: unspecified).

    The magnitude splits exactly as ``top * 2**N + rem``: if ``|f| >= 2**N``
    its last place is at least ``2**(N - p + 1)``, so ``rem`` fits in the
    float's ``p`` bits. Non-finite values give 0.
    """
    s, u = jnp.dtype(sdtype), unsigned_of(sdtype)
    n = s.itemsize * 8
    if jnp.finfo(f.dtype).bits < 32:  # float16 cannot hold 2**N: widen (exact)
        f = f.astype(jnp.float32)
    finite = jnp.isfinite(f)
    a = jnp.where(finite, jnp.abs(f), jnp.zeros_like(f))
    scale = np.array(2.0**n, f.dtype)
    top = jnp.floor(a / scale)
    rem = a - top * scale
    # Through the unsigned word, so a magnitude of 2**(2N-1) (top = 2**(N-1),
    # which a float holds exactly) wraps to the minimum value, as it should for
    # a negative f. Larger magnitudes saturate there.
    top = jnp.minimum(top, np.array(2.0 ** (n - 1), f.dtype))
    p = IPair(lax.bitcast_convert_type(top.astype(u), s), rem.astype(u))
    return select(f < 0, neg(p), p)
