# Copyright (c) 2026, Nathaniel Starkman.
"""Error-free transformations on floating-point arrays."""

__all__ = (
    "TwoProdAlgorithm",
    "fast_two_sum",
    "get_two_prod_algorithm",
    "rounded",
    "set_two_prod_algorithm",
    "split",
    "split_bits",
    "splitter",
    "two_prod",
    "two_prod_algorithm",
    "two_prod_split",
    "two_prod_veltkamp",
    "two_sum",
)

import contextlib
from collections.abc import Iterator
from typing import Any, Literal, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import config as jax_config
from jaxtyping import Array

TwoProdAlgorithm: TypeAlias = Literal["split", "veltkamp"]
# A JAX config state, so the choice is part of JAX's trace and jit cache keys:
# changing it re-traces, and the context manager is thread-local.
_ALGORITHM = jax_config.enum_state(
    "dwax_two_prod_algorithm",
    ["split", "veltkamp"],
    "split",
    "How dwax makes products error-free: 'split' (FMA-proof) or 'veltkamp'.",
    include_in_jit_key=True,
    include_in_trace_context=True,
)
_UINT = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}


def splitter(dtype: "jnp.dtype | type", /) -> float:
    """Veltkamp's splitting constant ``2**ceil(p / 2) + 1`` for `dtype`.

    ``p`` is the significand precision in bits, including the implicit bit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import splitter
    >>> [splitter(d) for d in (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64)]
    [17.0, 65.0, 4097.0, 134217729.0]

    """
    p = jnp.finfo(dtype).nmant + 1
    return float(2 ** ((p + 1) // 2) + 1)


def rounded(x: Array, /) -> Array:
    """Return `x`, forcing it to be rounded to its dtype before further use.

    XLA's fused CPU (and GPU) kernels are emitted with LLVM's ``contract``
    fast-math flag, so inside one `jax.jit` a rounded product that feeds an add
    or subtract can be fused into a single FMA. That silently breaks every
    error-free transformation, which needs the rounded product itself.

    `jax.lax.optimization_barrier`, `jax.lax.reduce_precision` and an int32
    bitcast round trip are all optimised away before LLVM sees them. A select on
    a data-dependent condition is not, so this wraps `x` in one. Its result is
    `x` bit for bit except for NaN payloads.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import rounded
    >>> rounded(jnp.array([1.0, 2.0]))
    Array([1., 2.], dtype=float32)

    """
    return jnp.where(jnp.isnan(x), jnp.asarray(jnp.nan, x.dtype), x)


def two_sum(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(s, e)`` with ``s = fl(a + b)`` and ``s + e == a + b`` exactly.

    Knuth's branch-free TwoSum: 6 flops, no condition on the inputs.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_sum
    >>> s, e = two_sum(jnp.float32(1.0), jnp.float32(1e-8))
    >>> float(s), float(e)
    (1.0, 9.99999993922529e-09)

    """
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def fast_two_sum(a: Array, b: Array, /) -> tuple[Array, Array]:
    """As `two_sum`, but only exact when ``|a| >= |b|`` (or ``a == 0``).

    Dekker's FastTwoSum: 3 flops.
    """
    s = a + b
    e = b - (s - a)
    return s, e


def split(a: Array, /) -> tuple[Array, Array]:
    """Split `a` into ``(hi, lo)`` with ``a == hi + lo`` and half-width halves.

    Veltkamp's splitting, which lets `two_prod` form exact partial products
    without an FMA. Works for any IEEE float dtype. Inputs large enough that
    ``splitter * a`` would overflow are scaled down by a power of two first and
    scaled back after, which is exact (as in the QD library).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import split
    >>> hi, lo = split(jnp.float32(3e38))  # would overflow without scaling
    >>> float(hi) + float(lo) == float(jnp.float32(3e38))
    True

    """
    c = splitter(a.dtype)
    half = (jnp.finfo(a.dtype).nmant + 2) // 2
    big = jnp.abs(a) > jnp.finfo(a.dtype).max / (2 * c)
    down = jnp.asarray(2.0 ** -(half + 1), a.dtype)
    up = jnp.asarray(2.0 ** (half + 1), a.dtype)
    a_s = jnp.where(big, a * down, a)
    t = rounded(jnp.asarray(c, a.dtype) * a_s)
    hi = t - (t - a_s)
    lo = a_s - hi
    return jnp.where(big, hi * up, hi), jnp.where(big, lo * up, lo)


def split_bits(a: Any, /) -> tuple[Any, Any]:
    """Split `a` into ``(hi, lo)``, ``a == hi + lo``, with short halves.

    ``hi`` is `a` rounded to its top ``p // 2`` significand bits (for float32,
    12 of 24) and ``lo = a - hi`` is exact. Because ``hi`` is rounded to
    nearest, ``|lo|`` is at most half a unit of ``hi``'s last bit and fits in
    ``p // 2`` bits too, for odd ``p`` as well as even. So every product of
    halves of two inputs has at most ``p`` bits and is exact. The rounding is
    integer arithmetic on the bits, so no compiler can fuse it into an FMA, and
    it cannot overflow: where rounding up would reach inf, ``hi`` is truncated
    instead (``lo`` then has one more bit). Under flush-to-zero, ``lo`` of an
    input below ``2**(p // 2)`` times the smallest normal is lost.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import split_bits
    >>> hi, lo = split_bits(jnp.float32(1 / 3))
    >>> bool(hi + lo == jnp.float32(1 / 3))
    True

    """
    concrete = isinstance(a, np.ndarray | np.generic)
    a = cast("Any", a if concrete else jnp.asarray(a))
    fi = jnp.finfo(a.dtype)
    p = fi.nmant + 1
    nclear = p - p // 2
    nbits = a.dtype.itemsize * 8
    mask = ((1 << nbits) - 1) ^ ((1 << nclear) - 1)
    half = 1 << (nclear - 1)
    expmask = ((1 << (nbits - 1)) - 1) ^ ((1 << fi.nmant) - 1)
    if a.dtype.itemsize not in _UINT:
        msg = f"split_bits does not support {a.dtype}"
        raise TypeError(msg)
    uint = _UINT[a.dtype.itemsize]
    # Truncate instead where rounding up would reach the inf/NaN exponent, and
    # for inf/NaN inputs.
    if concrete:
        un = np.dtype(uint)
        bits: Any = np.asarray(a).view(un)
        m, hf, em = un.type(mask), un.type(half), un.type(expmask)
        up = (bits + hf) & m
        trunc = ((up & em) == em) | ((bits & em) == em)
        h: Any = np.where(trunc, bits & m, up).view(a.dtype)[()]
        with np.errstate(invalid="ignore"):  # inf - inf: lo is NaN, as traced
            return h, a - h
    else:
        bits = lax.bitcast_convert_type(a, uint)
        m, hf, em = (jnp.asarray(v, uint) for v in (mask, half, expmask))
        up = (bits + hf) & m
        trunc = ((up & em) == em) | ((bits & em) == em)
        h = lax.bitcast_convert_type(jnp.where(trunc, bits & m, up), a.dtype)
    return h, a - h


def two_prod_split(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p + e`` equal to ``a * b`` to ``2**(1 - 2p)``.

    Built only from exact partial products of `split_bits` halves, summed with
    TwoSum: no rounded product ever enters an addition, so FMA contraction
    (LLVM on CPU, NVIDIA GPUs and Triton) or a fast-math compiler fusing a
    multiply into an add cannot change the result. The pair is normalised
    (``p == fl(p + e)``) and accurate rather than exact: ``e`` carries two
    roundings, so ``|p + e - a b| <= 2**(1 - 2p) |a b|``. About 24 flops, plus
    about 25 compares, selects and power-of-two multiplies for the rescaling
    below. This is the default.

    Operands are scaled by powers of two, exactly, where flush-to-zero or
    overflow would otherwise reach a partial product: an input too small for
    its split is scaled up and the other down; a product below
    ``2**(2p) * smallest_normal`` is computed scaled up and scaled back; and a
    product within a factor 8 of the largest finite value is computed scaled
    down by 4 and scaled back. In the normal range ``p`` is always
    ``fl(a * b)``, but below ``2**(2p) * smallest_normal`` (about 3e-24 for
    float32, 0.25 for float16) ``e`` is subnormal and is partly or wholly lost
    to flush-to-zero, so the bound and normalisation no longer hold there.
    Where the plain product is inf, NaN or zero, ``(fl(a * b), 0)`` is returned.

    For an even ``p`` (float32, bfloat16) the halves are truncated instead of
    rounded: no half then exceeds its operand, so products near the top of the
    range need no rescaling, and one scaling rule covers the bottom. That path
    costs about 55 operations instead of about 75, and in the normal range its
    ``p + e`` is ``a * b`` exactly.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_prod_split
    >>> a = jnp.float32(1 + 2**-20)
    >>> p, e = two_prod_split(a, a)
    >>> float(p) + float(e) == float(a) ** 2
    True

    """
    a, b = jnp.asarray(a), jnp.asarray(b)
    fi = jnp.finfo(a.dtype)
    if (fi.nmant + 1) % 2 == 0 and 2 * (fi.nmant + 1) <= int(fi.maxexp) - 1:
        return _two_prod_split_even(a, b)
    k = min(2 * (fi.nmant + 1), int(fi.maxexp) - 1)  # 2**k must be finite
    thr_f = float(fi.smallest_normal) * 2.0**k
    thr = jnp.asarray(thr_f, a.dtype)
    up, down = jnp.asarray(2.0**k, a.dtype), jnp.asarray(2.0**-k, a.dtype)
    one = jnp.ones_like(a)
    naive = a * b  # only compared and selected, never added
    q = jnp.abs(naive)
    # An operand whose halves would flush to zero: scale it up, the other down.
    sa = (jnp.abs(a) < thr) & (jnp.abs(b) >= thr)
    sb = (jnp.abs(b) < thr) & (jnp.abs(a) >= thr)
    a_s = jnp.where(sa, a * up, jnp.where(sb, a * down, a))
    b_s = jnp.where(sb, b * up, jnp.where(sa, b * down, b))
    # A product whose partial products would flush to zero: scale the smaller
    # operand up, and the result back down. A product near the top of the
    # range, where rounded halves could overflow: scale the larger one down.
    # (Narrow dtypes such as float16 have too little range for the full 2**k.)
    top = float(fi.max) / 8
    j = min(k, int(fi.maxexp) - 4 - int(fi.minexp) - k)  # 2**j * thr <= top
    pup, pdown = jnp.asarray(2.0**j, a.dtype), jnp.asarray(2.0**-j, a.dtype)
    small = q < thr
    big = q >= jnp.asarray(top, a.dtype)
    four, quarter = jnp.asarray(4.0, a.dtype), jnp.asarray(0.25, a.dtype)
    a_le = jnp.abs(a_s) <= jnp.abs(b_s)
    fa = jnp.where(small & a_le, pup, jnp.where(big & ~a_le, quarter, one))
    fb = jnp.where(small & ~a_le, pup, jnp.where(big & a_le, quarter, one))
    post = jnp.where(small, pdown, jnp.where(big, four, one))
    ah, al = split_bits(a_s * fa)
    bh, bl = split_bits(b_s * fb)
    m, me = two_sum(ah * bl, al * bh)
    p, pe = fast_two_sum(ah * bh, m)
    p, e = fast_two_sum(p, pe + (me + al * bl))
    p, e = p * post, e * post
    ok = jnp.isfinite(naive) & (naive != 0) & jnp.isfinite(p)
    return jnp.where(ok, p, naive), jnp.where(ok, e, jnp.zeros_like(e))


def _split_trunc(a: Any, /) -> tuple[Any, Any]:
    """Split `a` into its top ``p / 2`` significand bits and the rest (even ``p``).

    Truncated, so ``|hi| <= |a|`` and ``lo`` has the same sign as `a` and
    fits in the other ``p / 2`` bits.
    """
    uint = _UINT[a.dtype.itemsize]
    nbits = a.dtype.itemsize * 8
    keep = ((1 << nbits) - 1) ^ ((1 << ((jnp.finfo(a.dtype).nmant + 1) // 2)) - 1)
    bits = lax.bitcast_convert_type(a, uint) & jnp.asarray(keep, uint)
    h = lax.bitcast_convert_type(bits, a.dtype)
    return h, a - h


def _two_prod_split_even(a: Array, b: Array) -> tuple[Array, Array]:
    """`two_prod_split` for an even significand precision ``p`` (float32, bfloat16).

    Truncating splits keep every half at most its operand in magnitude, and of
    its operand's sign, so no partial product, nor their sum, exceeds
    ``|a b|``: products near the top of the range need no rescaling. Below,
    one rule covers both a tiny operand and a tiny product: the smaller operand
    is scaled up by ``2**k``, and either the larger one down (a tiny operand,
    the product unchanged) or the result back down (a tiny product).
    """
    fi = jnp.finfo(a.dtype)
    k = 2 * (fi.nmant + 1)
    thr = jnp.asarray(float(fi.smallest_normal) * 2.0**k, a.dtype)
    up, down = jnp.asarray(2.0**k, a.dtype), jnp.asarray(2.0**-k, a.dtype)
    one = jnp.ones_like(a)
    naive = a * b  # only compared and selected, never added
    aa, ab = jnp.abs(a), jnp.abs(b)
    q = jnp.abs(naive)
    tiny = q < thr
    need = jnp.minimum(jnp.minimum(aa, ab), q) < thr
    f_small = jnp.where(need, up, one)
    f_large = jnp.where(need & ~tiny, down, one)
    a_small = aa <= ab
    ah, al = _split_trunc(a * jnp.where(a_small, f_small, f_large))
    bh, bl = _split_trunc(b * jnp.where(a_small, f_large, f_small))
    m, me = two_sum(ah * bl, al * bh)
    p, pe = fast_two_sum(ah * bh, m)
    # Truncated halves make al * bl up to 2**(2 - p) |a b|, larger than pe:
    # add it error-free and fold it into p, so that the one rounding left is
    # of a term below ulp(p).
    t, te = two_sum(pe, al * bl)
    p, r = fast_two_sum(p, t)
    p, e = fast_two_sum(p, r + (te + me))
    post = jnp.where(tiny, down, one)
    p, e = p * post, e * post
    ok = jnp.isfinite(naive) & (naive != 0) & jnp.isfinite(p)
    return jnp.where(ok, p, naive), jnp.where(ok, e, jnp.zeros_like(e))


def two_prod_veltkamp(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p = fl(a * b)`` and ``p + e == a * b`` exactly.

    Dekker's TwoProduct with Veltkamp splitting: exact unless the product
    overflows or the error term underflows. It relies on `rounded` to stop FMA
    contraction, which is verified on XLA:CPU only. Opt in with
    ``set_two_prod_algorithm("veltkamp")`` on a backend you have checked.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_prod_veltkamp
    >>> a = jnp.float32(1 + 2**-20)
    >>> p, e = two_prod_veltkamp(a, a)
    >>> float(p) + float(e) == float(a) ** 2
    True

    """
    p = rounded(a * b)
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def two_prod(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p + e`` equal to ``a * b``.

    Uses the algorithm chosen with `set_two_prod_algorithm`: `two_prod_split`
    by default (FMA-proof, accurate to ``2**(1 - 2p)``), or
    `two_prod_veltkamp` (exact, needs a compiler that does not contract).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_prod
    >>> p, e = two_prod(jnp.float32(3.0), jnp.float32(1 / 3))
    >>> abs(float(p) + float(e) - 3 * float(jnp.float32(1 / 3))) < 1e-14
    True

    """
    if _ALGORITHM.value == "veltkamp":
        return two_prod_veltkamp(a, b)
    return two_prod_split(a, b)


def _check(algorithm: str) -> None:
    if algorithm not in ("split", "veltkamp"):
        msg = f"unknown two_prod algorithm {algorithm!r}"
        raise ValueError(msg)


def set_two_prod_algorithm(algorithm: TwoProdAlgorithm, /) -> None:
    """Choose how products are made exact: ``"split"`` or ``"veltkamp"``.

    The choice is part of JAX's cache keys, so jitted functions re-trace when
    it changes.
    """
    _check(algorithm)
    jax.config.update("dwax_two_prod_algorithm", algorithm)


def get_two_prod_algorithm() -> TwoProdAlgorithm:
    """Return the current `two_prod` algorithm."""
    return _ALGORITHM.value


@contextlib.contextmanager
def two_prod_algorithm(algorithm: TwoProdAlgorithm, /) -> Iterator[None]:
    """Use `algorithm` inside a ``with`` block (in this thread only)."""
    _check(algorithm)
    with _ALGORITHM(algorithm):
        yield
