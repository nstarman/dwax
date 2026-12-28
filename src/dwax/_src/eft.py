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
    "two_prod_p",
    "two_prod",
    "two_prod_algorithm",
    "two_prod_fma",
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
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir
from jaxtyping import Array

TwoProdAlgorithm: TypeAlias = Literal["split", "veltkamp", "fma"]
# A JAX config state, so the choice is part of JAX's trace and jit cache keys:
# changing it re-traces, and the context manager is thread-local.
_ALGORITHM = jax_config.enum_state(
    "dwax_two_prod_algorithm",
    ["split", "veltkamp", "fma"],
    "split",
    "How dwax makes products error-free: 'split' (FMA-proof), 'veltkamp' or 'fma'.",
    include_in_jit_key=True,
    include_in_trace_context=True,
)
# The `checks` setting of `dwax.precision`, a JAX config state like the one above.
_CHECKS = jax_config.enum_state(
    "dwax_checks",
    ["ieee", "none"],
    "ieee",
    "dwax special values: 'ieee' (inf/NaN/signed-zero fix-ups) or 'none' "
    "(finite inputs and results assumed; no fix-ups).",
    include_in_jit_key=True,
    include_in_trace_context=True,
)


_UINT = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}
_INT = {2: jnp.int16, 4: jnp.int32, 8: jnp.int64}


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

    Dekker's FastTwoSum: 3 flops. The order is not checked: with the smaller
    argument first, the error term can be silently wrong.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import fast_two_sum
    >>> big, small = jnp.float32(1.0), jnp.float32(1e-8)
    >>> s, e = fast_two_sum(big, small)
    >>> float(s), float(e)
    (1.0, 9.99999993922529e-09)

    In the wrong order the error is lost:

    >>> s, e = fast_two_sum(small, big)
    >>> float(s), float(e)
    (1.0, 0.0)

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
        # Signed, for the same bits: Mosaic GPU cannot take a constant above
        # the int64 maximum, which `mask` is for float64. So write it as -2**n.
        sint = _INT[a.dtype.itemsize]
        bits = lax.bitcast_convert_type(a, sint)
        m, hf, em = (jnp.asarray(v, sint) for v in (-(1 << nclear), half, expmask))
        up = (bits + hf) & m
        trunc = ((up & em) == em) | ((bits & em) == em)
        h = lax.bitcast_convert_type(jnp.where(trunc, bits & m, up), a.dtype)
    return h, a - h


def two_prod_split(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p + e`` equal to ``a * b`` to ``2**(1 - 2p)``.

    Built only from exact partial products of short halves (`split_bits`, or for
    an even ``p`` a truncating split, see below), summed with TwoSum: no rounded
    product ever enters an addition, so FMA contraction (LLVM on CPU, NVIDIA
    GPUs and Triton) or a fast-math compiler fusing a multiply into an add
    cannot change the result. The pair is normalised (``p == fl(p + e)``) and
    accurate rather than exact: ``e`` carries two roundings, so
    ``|p + e - a b| <= 2**(1 - 2p) |a b|``. About 24 flops (about 30 for an even
    ``p``), plus compares, selects and power-of-two multiplies for the rescaling
    below (about 25 of them for odd ``p``). This is the default.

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
    Under ``dwax.precision(checks="none")`` the rescaling and that fix-up are
    skipped (about 24 flops in all): inputs and product must then stay in the
    normal range, above ``2**(2p) * smallest_normal`` and below ``max / 8``.

    The rescaling of small operands and products above is for odd ``p``
    (float16, float64). For an even ``p`` (float32, bfloat16) the halves are
    truncated instead of rounded: no half then exceeds its operand, so one rule
    covers the bottom, and the top is scaled as above. On float32 that path
    costs about 65 operations instead of about 90, for the same results.
    ``checks="none"`` keeps the rounded split.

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
    if _CHECKS.value == "none":  # no rescaling: products in the normal range assumed
        ah, al = split_bits(a)
        bh, bl = split_bits(b)
        m, me = two_sum(ah * bl, al * bh)
        p, pe = fast_two_sum(ah * bh, m)
        return fast_two_sum(p, pe + (me + al * bl))
    fi = jnp.finfo(a.dtype)
    # No 8-bit types: `split_bits` rejects them on the path below.
    if a.dtype.itemsize in _INT and (fi.nmant + 1) % 2 == 0:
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
    a_gt = a_le ^ True  # not `~`: Mosaic GPU cannot lower it on booleans
    fa = jnp.where(small & a_le, pup, jnp.where(big & a_gt, quarter, one))
    fb = jnp.where(small & a_gt, pup, jnp.where(big & a_le, quarter, one))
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
    sint = _INT[a.dtype.itemsize]  # signed, for Mosaic GPU: see `split_bits`
    nclear = (jnp.finfo(a.dtype).nmant + 1) // 2
    bits = lax.bitcast_convert_type(a, sint) & jnp.asarray(-(1 << nclear), sint)
    h = lax.bitcast_convert_type(bits, a.dtype)
    return h, a - h


def _two_prod_split_even(a: Array, b: Array) -> tuple[Array, Array]:
    """`two_prod_split` for an even significand precision ``p`` (float32, bfloat16).

    Truncating splits keep every half at most its operand in magnitude, and of
    its operand's sign, so no partial product exceeds ``|a b|``. The top of the
    range is scaled as in `two_prod_split`: the rounded sum of the partial
    products can pass ``|a b|`` by an ulp, and tangents of the halves can
    overflow before they are added. Below, one rule covers both a tiny operand
    and a tiny product: the smaller operand is scaled up by ``2**k``, and either
    the larger one down (a tiny operand, the product unchanged) or the result
    back down (a tiny product).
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
    # A product this large has no operand small enough to need scaling.
    big = q >= jnp.asarray(float(fi.max) / 8, a.dtype)
    quarter, four = jnp.asarray(0.25, a.dtype), jnp.asarray(4.0, a.dtype)
    need = jnp.minimum(jnp.minimum(aa, ab), q) < thr
    f_small = jnp.where(need, up, one)
    # `^ True`, not `~`: Mosaic GPU cannot lower it on booleans.
    f_large = jnp.where(big, quarter, jnp.where(need & (tiny ^ True), down, one))
    a_small = aa <= ab
    ah, al = _split_trunc(a * jnp.where(a_small, f_small, f_large))
    bh, bl = _split_trunc(b * jnp.where(a_small, f_large, f_small))
    m, me = two_sum(ah * bl, al * bh)
    p, pe = fast_two_sum(ah * bh, m)
    # Truncated halves make al * bl up to 2**(2 - p) |a b|, larger than pe:
    # add it error-free and fold it into p, so that the one rounding left is
    # of a term below ulp(p).
    t, t_err = two_sum(pe, al * bl)
    p, r = fast_two_sum(p, t)
    p, e = fast_two_sum(p, r + (t_err + me))
    post = jnp.where(tiny, down, jnp.where(big, four, one))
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


def _two_prod_fallback(a: Array, b: Array, *, checks: str) -> list[Array]:
    with _CHECKS(checks):  # the setting at trace time, not at lowering
        return list(two_prod_split(a, b))


def _two_prod_abstract(a: Any, b: Any, **_: Any) -> list[Any]:
    aval = a.update(shape=jnp.broadcast_shapes(a.shape, b.shape))
    return [aval, aval]


two_prod_p = Primitive("dwax_two_prod")
"""``(fl(a * b), a * b - fl(a * b))``: in Pallas Triton kernels on CUDA one
rounded multiply and one fused multiply-add (PTX ``mul.rn`` and ``fma.rn``,
which the compiler neither contracts nor reorders), elsewhere `two_prod_split`
under the ``checks`` it was bound with."""
two_prod_p.multiple_results = True
two_prod_p.def_impl(_two_prod_fallback)
two_prod_p.def_abstract_eval(_two_prod_abstract)
mlir.register_lowering(
    two_prod_p, mlir.lower_fun(_two_prod_fallback, multiple_results=True)
)


def _two_prod_jvp(primals: Any, tangents: Any, *, checks: str) -> Any:
    a, b = primals
    da, db = (ad.instantiate_zeros(t) for t in tangents)
    p, e = two_prod_p.bind(a, b, checks=checks)
    dp = a * db + da * b
    return [p, e], [dp, jnp.zeros_like(dp)]


def _two_prod_batch(args: Any, dims: Any, **params: Any) -> Any:
    # Both operands batched along axis 0, so they keep one shape (the Triton
    # rule needs that).
    size = next(x.shape[d] for x, d in zip(args, dims, strict=True) if d is not None)
    a, b = (batching.bdim_at_front(x, d, size) for x, d in zip(args, dims, strict=True))
    return two_prod_p.bind(a, b, **params), (0, 0)


ad.primitive_jvps[two_prod_p] = _two_prod_jvp
batching.primitive_batchers[two_prod_p] = _two_prod_batch


def two_prod_fma(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p = fl(a * b)`` and ``p + e == a * b``.

    ``e = fma(a, b, -p)``. Inside a Pallas Triton kernel on an NVIDIA GPU
    (float32) that is two instructions and exact unless ``e`` underflows;
    there ``e`` is NaN where ``p`` is inf or NaN (`two_prod_split` gives 0).
    Elsewhere (XLA, which has no FMA operation, Mosaic kernels, ROCm, other
    dtypes) it is `two_prod_split`, as accurate as the default and at its cost.
    Opt in with ``set_two_prod_algorithm("fma")``. The tangent of ``p`` is the
    product's; ``e`` gets none, as `jax.grad` through a `Pair` treats the words
    apart.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_prod_fma
    >>> a = jnp.float32(1 + 2**-20)
    >>> p, e = two_prod_fma(a, a)
    >>> float(p) + float(e) == float(a) ** 2
    True

    """
    a, b = jnp.broadcast_arrays(jnp.asarray(a), jnp.asarray(b))
    p, e = two_prod_p.bind(a, b, checks=_CHECKS.value)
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
    if _ALGORITHM.value == "fma":
        return two_prod_fma(a, b)
    if _ALGORITHM.value == "veltkamp":
        return two_prod_veltkamp(a, b)
    return two_prod_split(a, b)


def _check(algorithm: str) -> None:
    if algorithm not in ("split", "veltkamp", "fma"):
        msg = f"unknown two_prod algorithm {algorithm!r}"
        raise ValueError(msg)


def set_two_prod_algorithm(algorithm: TwoProdAlgorithm, /) -> None:
    """Choose how products are made exact: ``"split"``, ``"veltkamp"`` or ``"fma"``.

    The choice is part of JAX's cache keys, so jitted functions re-trace when
    it changes. To change it for one block only, use `two_prod_algorithm`.

    Examples
    --------
    >>> from dwax.eft import get_two_prod_algorithm, set_two_prod_algorithm
    >>> previous = get_two_prod_algorithm()
    >>> set_two_prod_algorithm("veltkamp")
    >>> get_two_prod_algorithm()
    'veltkamp'

    >>> set_two_prod_algorithm(previous)  # put it back

    """
    _check(algorithm)
    jax.config.update("dwax_two_prod_algorithm", algorithm)


def get_two_prod_algorithm() -> TwoProdAlgorithm:
    """Return the current `two_prod` algorithm.

    Examples
    --------
    >>> from dwax.eft import get_two_prod_algorithm
    >>> get_two_prod_algorithm()
    'split'

    """
    return _ALGORITHM.value


@contextlib.contextmanager
def two_prod_algorithm(algorithm: TwoProdAlgorithm, /) -> Iterator[None]:
    """Use `algorithm` inside a ``with`` block (in this thread only).

    Examples
    --------
    >>> from dwax.eft import get_two_prod_algorithm, two_prod_algorithm
    >>> with two_prod_algorithm("veltkamp"):
    ...     get_two_prod_algorithm()
    'veltkamp'

    >>> get_two_prod_algorithm()
    'split'

    """
    _check(algorithm)
    with _ALGORITHM(algorithm):
        yield
