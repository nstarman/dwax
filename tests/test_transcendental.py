# Copyright (c) 2026, Nathaniel Starkman.
"""Elementary functions: exp, expm1, log, log1p, log2, sin, cos, erf, erfc, floor,
ceil, clip.
"""

import decimal
import functools
import math
import statistics
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord, pair
from dwax._src import transcendental
from dwax._src.fence import fence
from dwax._src.ops import Pair

from .conftest import max_rel_err, random_dw, to_dec

# The functions reach a few u**2; looser than arithmetic's TOL.
FTOL = {jnp.float32: 1e-13, jnp.float64: 1e-30}


def _sin_cos(x: Decimal) -> tuple[Decimal, Decimal]:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        pi = Decimal(
            "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899"
        )
        x = x - round(x / (2 * pi)) * 2 * pi
        s, c, term, n = Decimal(0), Decimal(0), Decimal(1), 0
        while True:  # term = x**n / n!
            if n % 4 == 0:
                c += term
            elif n % 4 == 1:
                s += term
            elif n % 4 == 2:
                c -= term
            else:
                s -= term
            n += 1
            term = term * x / n
            if abs(term) < Decimal("1e-70"):
                return +s, +c


REFS = {
    "exp": lambda d: d.exp(),
    "expm1": lambda d: d.exp() - 1,
    "log": lambda d: d.ln(),
    "log1p": lambda d: (1 + d).ln(),
    "sin": lambda d: _sin_cos(d)[0],
    "cos": lambda d: _sin_cos(d)[1],
    "logistic": lambda d: 1 / (1 + (-d).exp()),
}
FUNCS = {
    "exp": jnp.exp,
    "expm1": jnp.expm1,
    "log": jnp.log,
    "log1p": jnp.log1p,
    "sin": jnp.sin,
    "cos": jnp.cos,
    "logistic": jax.nn.sigmoid,
}
# Ranges that avoid the zeros of each function (relative error is undefined
# there) but cover argument reduction over several periods / binades.
RANGES = {
    "exp": [(-20.0, 20.0), (-1e-3, 1e-3)],
    "expm1": [(-5.0, 5.0), (1e-6, 1e-3)],
    "log": [(1e-3, 0.9), (1.1, 1e6)],
    "log1p": [(1e-6, 1e-3), (0.1, 1e3)],
    "sin": [(0.05, 3.0), (3.3, 6.0), (-3.0, -0.05)],
    "cos": [(-1.5, 1.5), (1.65, 4.6)],
    # both signs, and far tails where the result is tiny or within u of 1
    "logistic": [(-3.0, 3.0), (-60.0, -20.0), (20.0, 60.0)],
}


@pytest.mark.parametrize("name", list(FUNCS))
def test_accuracy(dtype, name):
    rng = np.random.default_rng(11)
    f = jax.jit(quax.quaxify(FUNCS[name]))
    for lo, hi in RANGES[name]:
        x = random_dw(rng, 64, dtype, lo, hi)
        ref = np.vectorize(REFS[name], otypes=[object])(to_dec(x))
        err = max_rel_err(f(x), ref)
        assert err < FTOL[dtype], (name, lo, hi, err)


SPECIAL = [math.inf, -math.inf, 1000.0, -1000.0, 0.0, -1.0, math.nan, -0.0, 1e-30]


@pytest.mark.parametrize(
    "f",
    [
        jnp.exp,
        jnp.expm1,
        jnp.log,
        jnp.log1p,
        jnp.sin,
        jnp.cos,
        jnp.floor,
        jnp.ceil,
        jax.nn.sigmoid,
        jax.scipy.special.erf,
        jax.scipy.special.erfc,
        jax.scipy.special.erfinv,
        jax.scipy.special.gammaln,
        jnp.exp2,
        jnp.tan,
        jnp.arcsin,
        jnp.arccos,
        jnp.arctan,
        jnp.sinh,
        jnp.cosh,
        jnp.tanh,
        jnp.arcsinh,
        jnp.arccosh,
        jnp.arctanh,
        jnp.cbrt,
        jax.lax.rsqrt,
        jnp.round,
    ],
    ids=lambda f: f.__name__,
)
def test_special_values_match_jax(f):
    x = jnp.asarray(SPECIAL, jnp.float32)
    with np.errstate(all="ignore"):
        got = np.asarray(jax.jit(quax.quaxify(f))(DoubleWord(x)).hi)
        want = np.asarray(f(x))
    # Non-finite results and zeros match bit for bit (with their sign). Other
    # finite results are the rounded double word, which can differ from the
    # platform's float32 libm by an ulp (macOS's sin(1000), for one).
    exact = ~np.isfinite(want) | (want == 0)
    np.testing.assert_array_equal(got[exact], want[exact])
    # IEEE 754 leaves the sign of a NaN unspecified, and XLA versions differ.
    signed = ~np.isnan(want)
    np.testing.assert_array_equal(np.signbit(got[signed]), np.signbit(want[signed]))
    np.testing.assert_allclose(got[~exact], want[~exact], rtol=3e-7)


def test_floor_ceil_exact(dtype):
    rng = np.random.default_rng(2)
    x = random_dw(rng, 64, dtype, -50.0, 50.0)
    d = to_dec(x)
    for f, op in ((jnp.floor, math.floor), (jnp.ceil, math.ceil)):
        got = to_dec(jax.jit(quax.quaxify(f))(x))
        want = np.vectorize(lambda v, op=op: Decimal(op(v)), otypes=[object])(d)
        assert (got == want).all()


def test_floor_sees_lo():
    # hi is an integer and lo is negative: the floor is hi - 1.
    x = DoubleWord.from_parts(jnp.float32(3.0), jnp.float32(-1e-9))
    assert float(quax.quaxify(jnp.floor)(x).hi) == 2.0


def test_clip(dtype):
    rng = np.random.default_rng(5)
    x = random_dw(rng, 64, dtype, 0.0, 3.0)
    got = jax.jit(quax.quaxify(lambda x: jnp.clip(x, 1.0, 2.0)))(x)
    d = to_dec(x)
    want = np.vectorize(lambda v: min(max(v, Decimal(1)), Decimal(2)), otypes=[object])(
        d
    )
    assert (to_dec(got) == want).all()


@pytest.mark.parametrize("name", list(FUNCS))
def test_grad(dtype, name):
    rng = np.random.default_rng(6)
    lo, hi = RANGES[name][0]
    x = random_dw(rng, 8, dtype, lo, hi)
    g = jax.jit(quax.quaxify(jax.vmap(jax.grad(FUNCS[name]))))(x)
    d = to_dec(x)
    one = Decimal(1)
    deriv = {
        "exp": lambda v: v.exp(),
        "expm1": lambda v: v.exp(),
        "log": lambda v: one / v,
        "log1p": lambda v: one / (one + v),
        "sin": lambda v: _sin_cos(v)[1],
        "cos": lambda v: -_sin_cos(v)[0],
        "logistic": lambda v: (-v).exp() / (1 + (-v).exp()) ** 2,
    }[name]
    ref = np.vectorize(deriv, otypes=[object])(d)
    assert max_rel_err(g, ref) < FTOL[dtype] * 10


def test_composed_under_jit_runs():
    # Regression: unfenced, XLA:CPU fused a slice (here, the sum's tree) into
    # the exp graph and its fusion emitter ran for minutes.
    x = DoubleWord.from_numpy(np.linspace(0.5, 2.0, 1024))
    f = jax.jit(quax.quaxify(lambda x: jnp.sum(jnp.exp(x) * jnp.sin(x) + jnp.log(x))))
    y = f(x)
    jax.block_until_ready((y.hi, y.lo))
    xs = np.linspace(0.5, 2.0, 1024)
    ref = math.fsum(np.exp(xs) * np.sin(xs) + np.log(xs))
    got = float(np.float64(y.hi) + np.float64(y.lo))
    assert abs(got - ref) < 1e-13 * abs(ref)


@pytest.mark.parametrize("first", [1.0, math.nan], ids=["plain", "nan-first"])
def test_fence_is_identity(first):
    # On CPU the fence is a conditional on ``hi[0]`` being NaN; both branches
    # must return the pair bit for bit, signed zeros and specials included.
    hi = jnp.asarray(
        [first, -0.0, 0.0, math.inf, -math.inf, math.nan, 1.0], jnp.float32
    )
    lo = jnp.asarray([0.0, 0.0, -0.0, 0.0, 0.0, 0.0, 2.0**-30], jnp.float32)
    out = jax.jit(lambda h, lo_: tuple(fence(Pair(h, lo_))))(hi, lo)
    for a, b in zip(out, (hi, lo), strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32)
        )


# ---------------------------------------------------------------------------
# Regions an independent audit found broken (each a regression test).


def _rel(out, ref_fn):
    ref = np.vectorize(ref_fn, otypes=[object])(to_dec(out[0]))
    return max_rel_err(out[1], ref)


@pytest.mark.parametrize(
    ("name", "f32_range", "f64_range"),
    [
        ("log", (1e30, 3e38), (1e300, 1e307)),  # exp(-x0) used to underflow
        ("log", (1e-37, 1e-30), (1e-300, 1e-290)),
        ("log", (0.999, 0.99999), (0.999, 0.99999)),  # near 1: relative error
        ("log", (1.00001, 1.001), (1.00001, 1.001)),
        ("expm1", (80.0, 88.6), (700.0, 709.7)),  # 2**k used to overflow
        ("expm1", (1e-30, 1e-20), (1e-300, 1e-200)),  # scaling flushed lo
        ("expm1", (-40.0, -10.0), (-700.0, -40.0)),
        ("log1p", (-0.9999999, -0.6), (-0.9999999, -0.6)),  # near -1
        ("log1p", (1.0, 1e30), (1.0, 1e300)),
        ("sin", (6.0, 1e6), (6.0, 1e15)),  # well inside 2**(p - 2)
        ("cos", (6.0, 1e6), (6.0, 1e15)),
    ],
)
def test_accuracy_wide(dtype, name, f32_range, f64_range):
    lo, hi = f32_range if dtype == jnp.float32 else f64_range
    rng = np.random.default_rng(12)
    # Log-uniform magnitudes, keeping the sign of the range.
    sgn = np.sign(lo)
    m0, m1 = sorted((abs(lo), abs(hi)))
    mags = np.exp(rng.uniform(np.log(m0), np.log(m1), 64))
    a = jnp.asarray(sgn * np.sort(mags), dtype)
    x = DoubleWord(a)  # lo = 0: exact references from the component values
    got = jax.jit(quax.quaxify(FUNCS[name]))(x)
    assert _rel((x, got), REFS[name]) < FTOL[dtype] * 10, name


@pytest.mark.parametrize("f", [jnp.sin, jnp.cos], ids=["sin", "cos"])
def test_trig_huge_arguments_stay_bounded(dtype, f):
    # Past 2**(p - 2) the result is the plain component value, never inf.
    a = jnp.asarray([1e10, 1e20, 1e30, 3e38], jnp.float32)
    if dtype == jnp.float64:
        a = jnp.asarray([1e17, 1e50, 1e200, 1e300], jnp.float64)
    got = jax.jit(quax.quaxify(f))(DoubleWord(a))
    np.testing.assert_array_equal(np.asarray(got.hi), np.asarray(f(a)))
    assert np.all(np.abs(np.asarray(got.hi)) <= 1)


def test_log1p_hi_minus_one():
    # hi = -1 but the value is -1 + 1e-9 > -1: finite, from lo.
    x = DoubleWord.from_parts(jnp.float32(-1.0), jnp.float32(1e-9))
    got = quax.quaxify(jnp.log1p)(x)
    ref = (to_dec(x)[()] + 1).ln()
    assert abs((to_dec(got)[()] - ref) / ref) < 1e-13


@pytest.mark.parametrize("f", [jnp.floor, jnp.ceil], ids=["floor", "ceil"])
def test_floor_ceil_of_inf_has_zero_lo(f):
    x = DoubleWord(jnp.asarray([math.nan, math.inf, -math.inf, 2.5], jnp.float32))
    got = jax.jit(quax.quaxify(f))(x)
    np.testing.assert_array_equal(np.asarray(got.lo), np.zeros(4, np.float32))
    np.testing.assert_array_equal(np.asarray(got.hi), np.asarray(f(x.hi)))


def test_expm1_gradient_for_negative_x():
    # d expm1 / dx = exp(x); `out + 1` cancelled for x << 0. (Inside
    # quaxify JAX's own rule, `expm1(x) + 1`, is used; see the sharp bits.)
    vals = [-5.0, -20.0, -40.0]
    x = DoubleWord(jnp.asarray(vals, jnp.float32))
    g = jax.grad(lambda x: quax.quaxify(lambda x: jnp.sum(jnp.expm1(x)))(x).hi)(x)
    ref = np.vectorize(lambda d: d.exp(), otypes=[object])(to_dec(x))
    assert max_rel_err(g, ref) < 1e-13


@pytest.mark.parametrize("name", ["exp", "expm1", "log", "log1p", "sin", "cos"])
def test_bfloat16_components(name):
    a = jnp.asarray(np.linspace(0.3, 1.4, 16), jnp.bfloat16)
    got = jax.jit(quax.quaxify(FUNCS[name]))(DoubleWord(a))
    ref = np.vectorize(REFS[name], otypes=[object])(to_dec(DoubleWord(a)))
    assert max_rel_err(got, ref) < 2**-14  # a few u**2 for p = 8


# ---------------------------------------------------------------------------
# The fence must be an identity for every pair, not only normalised ones.


def test_fence_identity_on_unusual_pairs():
    # hi[0] is NaN, so on CPU the renormalising branch runs; it must keep
    # subnormal parts too.
    hi = jnp.asarray([math.nan, 1.0, math.inf, math.inf, math.nan, 1 + 2**-23, 1e-40])
    lo = jnp.asarray([0.0, 1.0, 1e30, math.nan, 1.0, 2**-24, 1e-45])
    hi, lo = hi.astype(jnp.float32), lo.astype(jnp.float32)
    out = jax.jit(lambda h, lo_: tuple(fence(Pair(h, lo_))))(hi, lo)
    for a, b in zip(out, (hi, lo), strict=True):
        np.testing.assert_array_equal(
            np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32)
        )


def test_fence_transforms():
    from dwax._src.fence import fence_p  # noqa: PLC0415

    h, lo = jnp.arange(4.0), jnp.zeros(4)
    # Mixed batch dims under jit (the CPU branches must agree on shapes).
    f = jax.jit(jax.vmap(fence_p.bind, in_axes=(0, None)))
    out = f(jnp.ones((3, 4)), lo)
    assert [o.shape for o in out] == [(3, 4), (3, 4)]
    # Linear: a transpose rule exists.
    t = jax.linear_transpose(lambda a, b: tuple(fence_p.bind(a, b)), h, lo)
    ct = t((jnp.ones(4), jnp.zeros(4)))
    np.testing.assert_array_equal(np.asarray(ct[0]), np.ones(4))


def test_an_explicit_accuracy_hint_is_ignored():
    """`accuracy=` does not apply to double-word arithmetic, as before `unwrap=`."""
    x = DoubleWord(jnp.arange(4.0))
    out = quax.quaxify(lambda a: jax.lax.exp(a, accuracy=jax.lax.AccuracyMode.HIGHEST))(
        x
    )
    assert isinstance(out, DoubleWord)


def _log2_dw(x: DoubleWord) -> DoubleWord:
    """``log2`` through dwax's own rule, whatever JAX version is installed."""
    if hasattr(jax.lax, "log2_p"):  # JAX 0.12+: jnp.log2 binds it
        return quax.quaxify(jnp.log2)(x)
    # Older JAX builds jnp.log2 from log and a rounded constant: bind directly.
    from dwax._src import prims  # noqa: PLC0415

    return DoubleWord(prims.elementwise("log2", x.leaf))


def test_log2(dtype):
    rng = np.random.default_rng(12)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ln2 = Decimal(2).ln()
        for lo, hi in [(1e-3, 0.9), (1.1, 1e6)]:
            x = random_dw(rng, 64, dtype, lo, hi)
            got = jax.jit(_log2_dw)(x)
            ref = [d.ln() / ln2 for d in to_dec(x)]
            assert max_rel_err(got, ref) < FTOL[dtype]
    # Exact at powers of two; IEEE at the edges.
    p = DoubleWord(jnp.asarray([0.25, 1.0, 8.0, 2.0**20], dtype))
    np.testing.assert_array_equal(to_dec(_log2_dw(p)).astype(float), [-2, 0, 3, 20])
    edge = DoubleWord(jnp.asarray([0.0, -1.0, math.inf, math.nan], dtype))
    got = _log2_dw(edge)
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.log2(np.asarray(edge.hi))
    np.testing.assert_array_equal(np.asarray(got.hi), want)


def test_log2_gradient(dtype):
    x = random_dw(np.random.default_rng(13), 16, dtype, 0.5, 4.0)
    g = jax.grad(lambda x: _log2_dw(x).hi.sum())(x)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ln2 = Decimal(2).ln()
        ref = [1 / (d * ln2) for d in to_dec(x)]
    assert max_rel_err(g, ref) < FTOL[dtype]


# ---------------------------------------------------------------------------
# pow with a non-integer exponent


def _dpow(a: Decimal, b: Decimal) -> Decimal:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        if a < 0:  # integer b only
            return (-1 if int(b) % 2 else 1) * (b * (-a).ln()).exp()
        return (b * a.ln()).exp()


@pytest.mark.parametrize(
    ("lo", "hi", "b"), [(0.1, 10.0, -2.5), (0.5, 2.0, 1.37), (1.0, 1e3, 0.3333)]
)
def test_pow_scalar_exponent(dtype, lo, hi, b):
    # |b ln a| stays below ~3 here, so the error is a few u**2.
    x = random_dw(np.random.default_rng(20), 64, dtype, lo, hi)
    bw = DoubleWord.from_numpy(np.float64(b), dtype)
    out = jax.jit(quax.quaxify(lambda x, b: x**b))(x, bw)
    bd = to_dec(bw)[()]
    ref = np.vectorize(lambda v: _dpow(v, bd), otypes=[object])(to_dec(x))
    assert max_rel_err(out, ref) < FTOL[dtype] * 4


def test_pow_array_exponent_and_signs(dtype):
    rng = np.random.default_rng(21)
    b = random_dw(rng, 32, dtype, -3.0, 3.0)
    out = jax.jit(quax.quaxify(lambda b: jnp.power(2.5, b)))(b)
    ref = np.vectorize(lambda v: _dpow(Decimal("2.5"), v), otypes=[object])(to_dec(b))
    assert max_rel_err(out, ref) < FTOL[dtype] * 4
    # Negative bases with integral exponents take the parity's sign.
    x = DoubleWord.from_numpy(np.array([-1.5, -1.5, -0.75, 2.0]), dtype)
    y = DoubleWord.from_numpy(np.array([3.0, -2.0, 5.0, 0.5]), dtype)
    out = quax.quaxify(jax.lax.pow)(x, y)
    ref = [_dpow(a, b) for a, b in zip(to_dec(x), to_dec(y), strict=True)]
    assert max_rel_err(out, ref) < FTOL[dtype]


def test_pow_special_values_match_jax():
    a = jnp.asarray([0.0, 0.0, 0.0, -2.0, 1.0, math.nan, math.inf, 4.0], jnp.float32)
    b = jnp.asarray([2.5, -0.5, 0.0, 0.5, math.nan, 0.0, -0.5, math.inf], jnp.float32)
    with np.errstate(all="ignore"):
        got = np.asarray(quax.quaxify(jax.lax.pow)(DoubleWord(a), DoubleWord(b)).hi)
        want = np.asarray(jax.lax.pow(a, b))
    np.testing.assert_array_equal(got, want)


def test_pow_negative_base_edge_cases(dtype):
    # The exponent's fraction can sit in lo alone; an infinite one is not odd.
    tail = float(jnp.finfo(dtype).eps) / 8
    x = DoubleWord(jnp.asarray([-2.0, -2.0, -2.0, -1.0, -1.0, -2.0], dtype))
    hi = jnp.asarray([3.0, 2.0, 3.0, math.inf, -math.inf, math.inf], dtype)
    y = DoubleWord(hi, jnp.asarray([tail, tail, 0.0, 0.0, 0.0, 0.0], dtype))
    out = quax.quaxify(jax.lax.pow)(x, y)
    want = [math.nan, math.nan, -8.0, 1.0, 1.0, math.inf]
    np.testing.assert_array_equal(np.asarray(out.hi), want)


def test_pow_grad(dtype):
    rng = np.random.default_rng(22)
    x = random_dw(rng, 8, dtype, 0.5, 2.0)
    y = random_dw(rng, 8, dtype, -2.0, 2.0)
    dx, dy = to_dec(x), to_dec(y)
    ref_x = [b * _dpow(a, b - 1) for a, b in zip(dx, dy, strict=True)]
    ref_y = [_dpow(a, b) * a.ln() for a, b in zip(dx, dy, strict=True)]

    def f(x, y):
        return jnp.sum(x**y)

    inside = jax.jit(quax.quaxify(jax.grad(f, (0, 1))))(x, y)
    outside = jax.jit(jax.grad(lambda x, y: quax.quaxify(f)(x, y).hi, (0, 1)))(x, y)
    for gx, gy in (inside, outside):
        assert isinstance(gx, DoubleWord)
        assert max_rel_err(gx, ref_x) < FTOL[dtype] * 10
        assert max_rel_err(gy, ref_y) < FTOL[dtype] * 10


# ---------------------------------------------------------------------------
# erf and erfc


@functools.cache
def _pi(prec: int) -> Decimal:
    """pi to `prec` digits (the recipe in the `decimal` docs)."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 2
        three = Decimal(3)
        lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
        while s != lasts:
            lasts = s
            n, na = n + na, na + 8
            d, da = d + da, da + 32
            t = (t * n) / d
            s += t
        return +s


def _erf_erfc(x: Decimal) -> tuple[Decimal, Decimal]:
    """``(erf x, erfc x)`` to about 60 digits, erfc's far tail included.

    The all-positive series ``erf x = 2/sqrt(pi) exp(-x**2) sum_n 2**n x**(2n+1)
    / (1 3 ... (2n+1))`` (DLMF 7.6.2), carried with enough extra digits that
    ``1 - erf`` keeps 60 of them.
    """
    with decimal.localcontext() as ctx:
        ctx.prec = 70 + int(x * x / Decimal("2.3"))
        a = abs(x)
        s = term = a
        n = 0
        while term > s * Decimal(10) ** -ctx.prec:
            n += 1
            term = term * 2 * a * a / (2 * n + 1)
            s += term
        e = 2 / _pi(ctx.prec).sqrt() * (-a * a).exp() * s
        erf = e if x >= 0 else -e
        return +erf, +(1 - erf)


def _erf_grid(dtype, which):
    """A dense grid with genuinely non-zero `lo`, both signs, the tail and near 0."""
    rng = np.random.default_rng(30)
    # erfc keeps its u**2 accuracy until it nears tiny / u**2 (float32 words:
    # erfc(7) ~ 4e-23; float64: erfc(25) ~ 1e-273); past that lo underflows.
    top = 6.9 if dtype == jnp.float32 else 25.0
    tiny = 1e-20 if dtype == jnp.float32 else 1e-200
    near0 = np.geomspace(tiny, 0.6, 200)
    parts = [np.linspace(-6.0, top if which == "erfc" else 6.0, 1001), near0, -near0]
    a = np.concatenate(parts).astype(jnp.dtype(dtype))
    a = a[a != 0]  # erf(0) = 0: no relative error
    tail = rng.uniform(-0.5, 0.5, a.size) * np.spacing(a.astype(np.float64)) / 2
    return DoubleWord.from_parts(jnp.asarray(a), jnp.asarray(tail, dtype))


@pytest.mark.parametrize("which", ["erf", "erfc"])
def test_erf_erfc_accuracy(dtype, which):
    # A few u**2 relative on a dense grid: erf near 0, erfc in its tail.
    f = {"erf": jax.scipy.special.erf, "erfc": jax.scipy.special.erfc}[which]
    x = _erf_grid(dtype, which)
    got = jax.jit(quax.quaxify(f))(x)
    i = 0 if which == "erf" else 1
    ref = np.vectorize(lambda d: _erf_erfc(d)[i], otypes=[object])(to_dec(x))
    u2 = float(jnp.finfo(dtype).eps / 2) ** 2
    assert max_rel_err(got, ref) < 10 * u2


@pytest.mark.parametrize("which", ["erf", "erfc"])
def test_erf_erfc_lax_and_pair(dtype, which):
    # jax.lax.erf / erfc bind the same primitives; dwax.pair runs the same code.
    x = random_dw(np.random.default_rng(31), 32, dtype, -3.0, 3.0)
    via_lax = quax.quaxify(getattr(jax.lax, which))(x)
    via_scipy = quax.quaxify(getattr(jax.scipy.special, which))(x)
    via_pair = getattr(pair, which)(Pair(x.hi, x.lo))
    for out in (via_lax, via_pair):
        np.testing.assert_array_equal(np.asarray(out.hi), np.asarray(via_scipy.hi))
        np.testing.assert_array_equal(np.asarray(out.lo), np.asarray(via_scipy.lo))


@pytest.mark.parametrize("which", ["erf", "erfc"])
def test_erf_erfc_special_values_bitwise(dtype, which):
    # +-inf, NaN and +-0 (and far tails) match jax.lax bit for bit.
    f = getattr(jax.lax, which)
    a = jnp.asarray([math.inf, -math.inf, math.nan, 0.0, -0.0, 1e30, -1e30], dtype)
    got = jax.jit(quax.quaxify(f))(DoubleWord(a))
    want = np.asarray(f(a))
    hi, lo = np.asarray(got.hi), np.asarray(got.lo)
    np.testing.assert_array_equal(np.isnan(hi), np.isnan(want))
    ok = ~np.isnan(want)
    itype = {jnp.float32: np.uint32, jnp.float64: np.uint64}[dtype]
    np.testing.assert_array_equal(hi[ok].view(itype), want[ok].view(itype))
    np.testing.assert_array_equal(lo, np.zeros_like(lo))


def _erf_deriv_ref(which, d):
    g = 2 / _pi(80).sqrt() * (-d * d).exp()
    return g if which == "erf" else -g


@pytest.mark.parametrize("which", ["erf", "erfc"])
def test_erf_erfc_derivatives_both_orders(dtype, which):
    f = getattr(jax.scipy.special, which)
    x = random_dw(np.random.default_rng(32), 16, dtype, -4.0, 4.0)
    ref = [_erf_deriv_ref(which, d) for d in to_dec(x)]
    ones = DoubleWord(jnp.ones(16, dtype))

    def total(x):
        return jnp.sum(f(x))

    # Outside quaxify: dwax's rule, 2/sqrt(pi) exp(-x**2) to a few u**2.
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(total)(x).hi))(x)
    _, tangent = jax.jvp(quax.quaxify(f), (x,), (ones,))
    for g in (outside, tangent):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < FTOL[dtype]
    # Inside quaxify: JAX's own rule, whose 2/sqrt(pi) is rounded to the
    # component dtype, so about u (see the sharp bits in supported.md).
    # From JAX 0.12 that rule splits x by its bits, which a DoubleWord refuses.
    grad_inside = jax.jit(quax.quaxify(jax.grad(total)))
    jvp_inside = quax.quaxify(lambda x, t: jax.jvp(f, (x,), (t,)))
    if "bitcast_convert_type" in str(jax.make_jaxpr(jax.grad(f))(1.0)):
        with pytest.raises(RuntimeError, match="No dwax rule for this primitive"):
            grad_inside(x)
        with pytest.raises(RuntimeError, match="No dwax rule for this primitive"):
            jvp_inside(x, ones)
        return
    inside = grad_inside(x)
    _, tangent_in = jvp_inside(x, ones)
    rough = float(jnp.finfo(dtype).eps)
    for g in (inside, tangent_in):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < rough


def test_erf_second_derivative(dtype):
    # d2 erf / dx2 = -2x 2/sqrt(pi) exp(-x**2), through erf_deriv's own rule.
    x = random_dw(np.random.default_rng(33), 8, dtype, 0.2, 3.0)

    def h(x):
        return quax.quaxify(lambda x: jnp.sum(jax.scipy.special.erf(x)))(x).hi

    def g1(x):
        return jnp.sum(quax.quaxify(lambda g: g)(jax.grad(h)(x)).hi)

    g2 = jax.grad(g1)(x)
    ref = [-2 * d * _erf_deriv_ref("erf", d) for d in to_dec(x)]
    assert max_rel_err(g2, ref) < FTOL[dtype] * 10


def test_recipes_of_the_supported_page():
    # In place of JAX functions that run at component precision.
    erfc, erfinv, r2 = jax.scipy.special.erfc, jax.scipy.special.erfinv, math.sqrt(2)
    gammaln = jax.scipy.special.gammaln
    phi = np.vectorize(lambda v: math.erfc(-v / r2) / 2)
    xs = np.linspace(-4.9, 4.9, 24).astype(np.float32)  # no integers: zeros of sinc

    @quax.quaxify
    def recipes(x, two, one):
        r, pi = jnp.sqrt(two), 4 * jnp.arctan(one)
        below, above = jnp.log(erfc(-x / r) / 2), jnp.log1p(-erfc(x / r) / 2)
        return (
            erfc(-x / r) / 2,
            jnp.where(x < 0, below, above),
            x * erfc(-x / r) / 2,
            jnp.sin(pi * x) / (pi * x),
            r * erfinv(2 * (x + 6) / 16 - 1),
            x[0] + (x[1] - x[0]) * jnp.arange(9) / 8,
            gammaln(x + 6) + gammaln(two) - gammaln(x + 6 + two),
        )

    x = xs.astype(np.float64)
    want = (
        phi(x),
        np.where(x < 0, np.log(phi(x)), np.log1p(-phi(-x))),
        x * phi(x),
        np.sinc(x),
        [statistics.NormalDist().inv_cdf((v + 6) / 16) for v in x],
        np.linspace(x[0], x[1], 9),
        -np.log((x + 6) * (x + 7)),
    )
    got = jax.jit(recipes)(
        *map(DoubleWord, (jnp.asarray(xs), jnp.ones(()) * 2, jnp.ones(())))
    )
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g.to_numpy(), w, rtol=2e-13)


@pytest.mark.parametrize(
    ("name", "limit"), [("exp", 1800), ("sin", 1600), ("erf", 7500)]
)
def test_series_stay_small(name, limit):
    # Compile time follows the number of operations. A full double-word `mul`
    # and `add` (range scaling, special values) with a fence per series step
    # made these two to three times larger, and composed functions took
    # seconds to compile on CPU.
    x = Pair(jnp.ones(3, jnp.float32), jnp.zeros(3, jnp.float32))
    hlo = jax.jit(getattr(transcendental, name)).lower(x).as_text()
    assert hlo.count("stablehlo.") < limit
