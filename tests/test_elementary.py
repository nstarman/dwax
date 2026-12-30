# Copyright (c) 2026, Nathaniel Starkman.
"""Inverse and hyperbolic functions, tan, exp2, roots, rem, rounding and prod."""

import decimal
import functools
import math
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord, pair
from dwax._src import elementary, transcendental
from dwax._src.ops import Pair

from .conftest import max_rel_err, random_dw, to_dec
from .test_transcendental import _pi, _sin_cos

PREC = 80


def _prec80(f):
    @functools.wraps(f)
    def wrapped(*args):
        with decimal.localcontext() as ctx:
            ctx.prec = PREC
            return f(*args)

    return wrapped


@_prec80
def _atan(x: Decimal) -> Decimal:
    if x < 0:
        return -_atan(-x)
    if x > 1:
        return _pi(PREC) / 2 - _atan(1 / x)
    for _ in range(4):  # atan x = 2 atan(x / (1 + sqrt(1 + x**2)))
        x = x / (1 + (1 + x * x).sqrt())
    s, term, n = Decimal(0), x, 1
    while abs(term) > abs(x) * Decimal("1e-75"):
        s += term / n
        term, n = -term * x * x, n + 2
    return 16 * s


@_prec80
def _atan2(y: Decimal, x: Decimal) -> Decimal:
    if x > 0:
        return _atan(y / x)
    if x == 0:
        return (_pi(PREC) / 2).copy_sign(y)
    return _atan(y / x) + _pi(PREC).copy_sign(y)


@_prec80
def _sinh(x: Decimal) -> Decimal:
    if abs(x) > 1:
        return (x.exp() - (-x).exp()) / 2
    s, term, n = Decimal(0), x, 1
    while abs(term) > abs(x) * Decimal("1e-75"):
        s += term
        n += 2
        term = term * x * x / (n * (n - 1))
    return s


@_prec80
def _cosh(x: Decimal) -> Decimal:
    return (x.exp() + (-x).exp()) / 2


def _odd_log(f):
    """An odd inverse from ``f(|x|)``, with digits to spare for small `x`."""

    def wrapped(x):
        with decimal.localcontext() as ctx:
            ctx.prec = 250
            return +f(abs(x)).copy_sign(x)

    return wrapped


@_prec80
def _cbrt(x: Decimal) -> Decimal:
    return ((abs(x).ln() / 3).exp()).copy_sign(x)


# name -> (jax function, reference, derivative, ranges)
CASES = {
    "exp2": (
        jnp.exp2,
        _prec80(lambda d: (d * Decimal(2).ln()).exp()),
        _prec80(lambda d: Decimal(2).ln() * (d * Decimal(2).ln()).exp()),
        [(-3.0, 3.0), (-60.0, -20.0), (20.0, 120.0)],
    ),
    "tan": (
        jnp.tan,
        _prec80(lambda d: _sin_cos(d)[0] / _sin_cos(d)[1]),
        _prec80(lambda d: 1 / _sin_cos(d)[1] ** 2),
        [(-1.5, 1.5), (1.65, 4.6), (-1e-6, 1e-6)],
    ),
    "asin": (
        jnp.arcsin,
        _prec80(lambda d: _atan2(d, (1 - d * d).sqrt())),
        _prec80(lambda d: 1 / (1 - d * d).sqrt()),
        [(-0.9, 0.9), (0.999, 0.999999), (-1e-6, 1e-6)],
    ),
    "acos": (
        jnp.arccos,
        _prec80(lambda d: _atan2((1 - d * d).sqrt(), d)),
        _prec80(lambda d: -1 / (1 - d * d).sqrt()),
        [(-0.9, 0.9), (0.999, 0.999999), (-0.999999, -0.999)],
    ),
    "atan": (
        jnp.arctan,
        _atan,
        _prec80(lambda d: 1 / (1 + d * d)),
        [(-3.0, 3.0), (10.0, 1e6), (-1e-6, 1e-6)],
    ),
    "sinh": (
        jnp.sinh,
        _sinh,
        _cosh,
        [(-3.0, 3.0), (20.0, 88.0), (-1e-6, 1e-6)],
    ),
    "cosh": (jnp.cosh, _cosh, _sinh, [(-3.0, 3.0), (20.0, 88.0)]),
    "tanh": (
        jnp.tanh,
        _prec80(lambda d: _sinh(d) / _cosh(d)),
        _prec80(lambda d: 1 / _cosh(d) ** 2),
        [(-3.0, 3.0), (5.0, 40.0), (-1e-6, 1e-6)],
    ),
    "asinh": (
        jnp.arcsinh,
        _odd_log(lambda a: (a + (a * a + 1).sqrt()).ln()),
        _prec80(lambda d: 1 / (1 + d * d).sqrt()),
        [(-3.0, 3.0), (1e6, 1e12), (-1e-6, 1e-6)],
    ),
    "acosh": (
        jnp.arccosh,
        _odd_log(lambda a: (a + (a * a - 1).sqrt()).ln()),
        _prec80(lambda d: 1 / (d * d - 1).sqrt()),
        [(1.1, 4.0), (1e6, 1e12), (1.000001, 1.001)],
    ),
    "atanh": (
        jnp.arctanh,
        _odd_log(lambda a: ((1 + a) / (1 - a)).ln() / 2),
        _prec80(lambda d: 1 / (1 - d * d)),
        [(-0.9, 0.9), (0.999, 0.999999), (-1e-6, 1e-6)],
    ),
    "cbrt": (
        jnp.cbrt,
        _cbrt,
        _prec80(lambda d: _cbrt(d) / (3 * d)),
        [(0.5, 9.0), (-1e20, -1e10), (1e-12, 1e-6)],
    ),
    "rsqrt": (
        jax.lax.rsqrt,
        _prec80(lambda d: 1 / d.sqrt()),
        _prec80(lambda d: -1 / (2 * d * d.sqrt())),
        [(0.5, 9.0), (1e10, 1e30), (1e-12, 1e-6)],
    ),
}


def _u2(dtype):
    return float(jnp.finfo(dtype).eps / 2) ** 2


def _ref(f, *xs):
    return np.vectorize(f, otypes=[object])(*map(to_dec, xs))


def _points(name, dtype, n, *, first_only=False):
    rng = np.random.default_rng(40)
    ranges = CASES[name][3]
    parts = [
        random_dw(rng, n, dtype, lo, hi) for lo, hi in ranges[: 1 if first_only else 3]
    ]
    return DoubleWord(
        jnp.concat([p.hi for p in parts]), jnp.concat([p.lo for p in parts])
    )


@pytest.mark.parametrize("name", list(CASES))
def test_accuracy(dtype, name):
    f, ref, _, _ = CASES[name]
    x = _points(name, dtype, 200)
    got = jax.jit(quax.quaxify(f))(x)
    assert max_rel_err(got, _ref(ref, x)) < 10 * _u2(dtype)
    via_pair = getattr(pair, name)(Pair(x.hi, x.lo))
    assert max_rel_err(DoubleWord(*via_pair), _ref(ref, x)) < 10 * _u2(dtype)


# JAX's own rule for these multiplies by a constant (ln 2, 1/3) rounded to the
# dtype it sees, so the gradient taken inside `quaxify` is good to about `u`.
ROUNDED_RULE = {"exp2", "cbrt"}


@pytest.mark.parametrize("name", list(CASES))
def test_derivatives(dtype, name):
    f, _, deriv, _ = CASES[name]
    x = _points(name, dtype, 16, first_only=True)
    ref = _ref(deriv, x)

    def total(x):
        return jnp.sum(f(x))

    outside = jax.jit(jax.grad(lambda x: quax.quaxify(total)(x).hi))(x)
    ones = DoubleWord(jnp.ones(x.shape, dtype))
    _, tangent = jax.jvp(quax.quaxify(f), (x,), (ones,))
    for g in (outside, tangent):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < 40 * _u2(dtype)
    inside = jax.jit(quax.quaxify(jax.grad(total)))(x)
    assert isinstance(inside, DoubleWord)
    tol = float(jnp.finfo(dtype).eps) if name in ROUNDED_RULE else 1e3 * _u2(dtype)
    assert max_rel_err(inside, ref) < tol


@pytest.mark.parametrize("name", list(CASES))
def test_pair_gradients(dtype, name):
    # JAX differentiates the algorithm itself here, unused `where` branches too.
    x = _points(name, dtype, 16, first_only=True)
    f = getattr(pair, name)
    g = jax.jit(jax.grad(lambda p: f(p).hi.sum()))(Pair(x.hi, x.lo)).hi
    want = _ref(CASES[name][2], x).astype(np.float64)
    np.testing.assert_allclose(g, want, rtol=64 * jnp.finfo(dtype).eps)


@pytest.mark.parametrize(("name", "edge"), [("sinh", 1e3), ("atanh", 1.0)])
def test_pair_gradients_at_zero_and_infinity(dtype, name, edge):
    f = getattr(pair, name)
    x = jnp.asarray([0.0, edge, -edge], dtype)
    g = jax.jit(jax.grad(lambda x: f(Pair(x, 0 * x)).hi.sum()))(x)
    np.testing.assert_array_equal(g, [1, np.inf, np.inf])


def test_tanh_derivative_in_the_tail(dtype):
    # 1 - tanh**2 cancels to nothing here; dwax's rule is 1 / cosh**2.
    x = random_dw(np.random.default_rng(41), 16, dtype, 10.0, 30.0)
    g = jax.grad(lambda x: quax.quaxify(lambda x: jnp.sum(jnp.tanh(x)))(x).hi)(x)
    assert max_rel_err(g, _ref(CASES["tanh"][2], x)) < 40 * _u2(dtype)


# ---------------------------------------------------------------------------
# Domain edges, where the answer depends on `lo`


def test_domain_edges_see_lo(dtype):
    eps = float(jnp.finfo(dtype).eps)
    # Just inside 1 (hi = 1, lo < 0), exactly 1, and just outside.
    x = DoubleWord(jnp.ones(3, dtype), jnp.asarray([-(eps**2), 0.0, eps**2], dtype))
    atanh = np.asarray(quax.quaxify(jnp.arctanh)(x).hi)
    assert np.isfinite(atanh[0])
    assert np.isinf(atanh[1])
    assert np.isnan(atanh[2])
    acos = quax.quaxify(jnp.arccos)(x)
    assert float(acos.hi[0]) == pytest.approx(math.sqrt(2) * eps, rel=1e-6)
    assert float(acos.hi[1]) == 0
    assert np.isnan(np.asarray(acos.hi)[2])
    asin = quax.quaxify(jnp.arcsin)(x)
    half_pi = np.array([_pi(PREC) / 2])
    assert max_rel_err(asin_at_one := quax.quaxify(lambda v: v[1:2])(asin), half_pi) < (
        2 * _u2(dtype)
    )
    assert float(asin_at_one.lo[0]) != 0
    acosh = np.asarray(quax.quaxify(jnp.arccosh)(x).hi)
    assert np.isnan(acosh[0])
    assert acosh[1] == 0
    assert acosh[2] == pytest.approx(math.sqrt(2) * eps, rel=1e-6)


def test_sinh_cosh_near_overflow(dtype):
    # exp overflows past log(max); sinh and cosh go on for another ln 2.
    top = math.log(float(jnp.finfo(dtype).max))
    x = DoubleWord(jnp.asarray([top + 0.5, -top - 0.5, top + 1.0], dtype))
    for f, ref in ((jnp.sinh, _sinh), (jnp.cosh, _cosh)):
        got = jax.jit(quax.quaxify(f))(x)
        finite = quax.quaxify(lambda v: v[:2])(got)
        want = _ref(ref, quax.quaxify(lambda v: v[:2])(x))
        assert max_rel_err(finite, want) < 10 * _u2(dtype)
        assert np.isinf(float(got.hi[2]))
        assert float(got.lo[2]) == 0


def test_exp2_is_exact_for_integers(dtype):
    k = np.array([-20.0, -1.0, 0.0, 1.0, 7.0, 100.0])
    got = jax.jit(quax.quaxify(jnp.exp2))(DoubleWord(jnp.asarray(k, dtype)))
    np.testing.assert_array_equal(np.asarray(got.hi), 2.0**k)
    np.testing.assert_array_equal(np.asarray(got.lo), 0)


@pytest.mark.parametrize("name", list(CASES))
def test_bfloat16_components(name):
    f, ref, _, _ = CASES[name]
    lo, hi = (1.2, 3.0) if name == "acosh" else (0.2, 0.9)
    x = DoubleWord(jnp.asarray(np.linspace(lo, hi, 16), jnp.bfloat16))
    got = jax.jit(quax.quaxify(f))(x)
    assert max_rel_err(got, _ref(ref, x)) < 2**-12  # 16 u**2 for p = 8


# ---------------------------------------------------------------------------
# atan2


def test_atan2(dtype):
    rng = np.random.default_rng(42)
    t = rng.uniform(-math.pi, math.pi, 300)
    r = np.exp(rng.uniform(-20, 20, 300))
    y = DoubleWord.from_numpy(r * np.sin(t), dtype)
    x = DoubleWord.from_numpy(r * np.cos(t), dtype)
    got = jax.jit(quax.quaxify(jnp.arctan2))(y, x)
    assert max_rel_err(got, _ref(_atan2, y, x)) < 10 * _u2(dtype)


def test_atan2_of_very_different_magnitudes(dtype):
    big = float(jnp.finfo(dtype).max) / 4
    tiny = 1e-10
    y = DoubleWord(jnp.asarray([big, tiny, big, -tiny, tiny], dtype))
    x = DoubleWord(jnp.asarray([big, 1.0, tiny, -1.0, tiny], dtype))
    got = jax.jit(quax.quaxify(jnp.arctan2))(y, x)
    assert max_rel_err(got, _ref(_atan2, y, x)) < 10 * _u2(dtype)


def test_atan2_special_values(dtype):
    inf, nan = math.inf, math.nan
    v = [0.0, -0.0, 1.0, -1.0, inf, -inf, nan]
    y, x = (jnp.asarray(a.ravel(), dtype) for a in np.meshgrid(v, v))
    got = jax.jit(quax.quaxify(jnp.arctan2))(DoubleWord(y), DoubleWord(x))
    hi, want = np.asarray(got.hi), np.asarray(jnp.arctan2(y, x))
    np.testing.assert_allclose(hi, want, rtol=2 * float(jnp.finfo(dtype).eps))
    ok = ~np.isnan(want)
    np.testing.assert_array_equal(np.signbit(hi[ok]), np.signbit(want[ok]))
    # The finite ones are multiples of pi/4 to both words.
    d = to_dec(quax.quaxify(lambda g: g[np.flatnonzero(ok & (want != 0))])(got))
    quarter = _pi(PREC) / 4
    for g in d:
        k = round(g / quarter)
        assert abs(g / quarter - k) < 10 * _u2(dtype)


def test_atan2_grad(dtype):
    rng = np.random.default_rng(43)
    y, x = random_dw(rng, 8, dtype, -2.0, 2.0), random_dw(rng, 8, dtype, -2.0, 2.0)
    dy, dx = to_dec(y), to_dec(x)
    ref_y = [b / (a * a + b * b) for a, b in zip(dy, dx, strict=True)]
    ref_x = [-a / (a * a + b * b) for a, b in zip(dy, dx, strict=True)]

    def f(y, x):
        return jnp.sum(jnp.arctan2(y, x))

    inside = jax.jit(quax.quaxify(jax.grad(f, (0, 1))))(y, x)
    outside = jax.jit(jax.grad(lambda y, x: quax.quaxify(f)(y, x).hi, (0, 1)))(y, x)
    ones = DoubleWord(jnp.ones(8, dtype))
    _, tangent = jax.jvp(quax.quaxify(jnp.arctan2), (y, x), (ones, ones))
    for gy, gx in (inside, outside):
        assert max_rel_err(gy, ref_y) < 40 * _u2(dtype)
        assert max_rel_err(gx, ref_x) < 40 * _u2(dtype)
    err = np.max(np.abs(to_dec(tangent) - np.array(ref_y) - np.array(ref_x)))
    assert float(err) < 100 * _u2(dtype)


# ---------------------------------------------------------------------------
# rem


def _fmod(a: Decimal, b: Decimal) -> Decimal:
    return a - b * int(a / b)


def test_rem(dtype):
    rng = np.random.default_rng(44)
    x = random_dw(rng, 500, dtype, -1e5, 1e5)
    y = random_dw(rng, 500, dtype, 0.1, 50.0)
    got = to_dec(jax.jit(quax.quaxify(jnp.fmod))(x, y))
    dy = to_dec(y)
    err = np.abs(got - _ref(_fmod, x, y)) / dy
    assert float(err.max()) < 10 * _u2(dtype)
    # jnp.mod takes the sign of the divisor.
    got = to_dec(jax.jit(quax.quaxify(jnp.mod))(x, y))
    want = _ref(lambda a, b: (_fmod(a, b) + b) % b, x, y)
    assert float((np.abs(got - want) / dy).max()) < 10 * _u2(dtype)


def test_rem_quotient_decided_by_lo(dtype):
    eps = float(jnp.finfo(dtype).eps)
    # 6 - tiny is just below 2 * 3; 6 is exactly it; 6 + tiny just above.
    x = DoubleWord(jnp.full(3, 6.0, dtype), jnp.asarray([-eps, 0.0, eps], dtype))
    got = to_dec(quax.quaxify(lambda x: jnp.fmod(x, 3.0))(x))
    e = Decimal(eps)
    assert list(got) == [3 - e, 0, e]


def test_rem_edges(dtype):
    inf, nan = math.inf, math.nan
    a = jnp.asarray([5.0, -5.0, inf, 1.0, nan, -4.0, 0.0, 1e30], dtype)
    b = jnp.asarray([inf, -inf, 2.0, 0.0, 1.0, 2.0, 3.0, 7.0], dtype)
    got = quax.quaxify(jax.lax.rem)(DoubleWord(a), DoubleWord(b))
    want = np.asarray(jax.lax.rem(a, b))
    np.testing.assert_array_equal(np.asarray(got.hi), want)
    np.testing.assert_array_equal(np.asarray(got.lo), 0)
    ok = ~np.isnan(want)
    np.testing.assert_array_equal(
        np.signbit(np.asarray(got.hi)[ok]), np.signbit(want[ok])
    )


def test_rem_grad(dtype):
    x = DoubleWord.from_numpy(np.array([7.3, -7.3, 1.1]), dtype)
    y = DoubleWord.from_numpy(np.array([2.1, 2.1, 5.0]), dtype)

    def f(x, y):
        return jnp.sum(jnp.fmod(x, y))

    inside = quax.quaxify(jax.grad(f, (0, 1)))(x, y)
    outside = jax.grad(lambda x, y: quax.quaxify(f)(x, y).hi, (0, 1))(x, y)
    # JAX's rule makes the first gradient a plain array of ones.
    inside = (DoubleWord(jnp.asarray(inside[0])), inside[1])
    for gx, gy in (inside, outside):
        assert list(to_dec(gx)) == [1, 1, 1]
        assert list(to_dec(gy)) == [-3, 3, 0]
    zero = DoubleWord(jnp.zeros(3, dtype))
    ones = DoubleWord(jnp.ones(3, dtype))
    _, t = jax.jvp(quax.quaxify(jnp.fmod), (x, y), (zero, ones))
    assert list(to_dec(t)) == [-3, 3, 0]


# ---------------------------------------------------------------------------
# Rounding


def test_round(dtype):
    x = random_dw(np.random.default_rng(45), 200, dtype, -50.0, 50.0)
    got = to_dec(jax.jit(quax.quaxify(jnp.round))(x))
    want = _ref(lambda d: d.to_integral_value(decimal.ROUND_HALF_EVEN), x)
    assert (got == want).all()
    assert (to_dec(quax.quaxify(jnp.trunc)(x)) == _ref(int, x)).all()


def test_round_ties_are_decided_by_lo(dtype):
    e = float(jnp.finfo(dtype).eps) ** 2
    hi = jnp.asarray([2.5, 2.5, 2.5, 3.5, -2.5, -2.5, 0.5, -0.5], dtype)
    lo = jnp.asarray([-e, 0.0, e, 0.0, 0.0, -e, 0.0, 0.0], dtype)
    x = DoubleWord(hi, lo)
    even = quax.quaxify(jnp.round)(x)
    np.testing.assert_array_equal(np.asarray(even.hi), [2, 2, 3, 4, -2, -3, 0, 0])
    np.testing.assert_array_equal(np.signbit(np.asarray(even.hi))[-2:], [False, True])
    away = quax.quaxify(
        lambda x: jax.lax.round(x, jax.lax.RoundingMethod.AWAY_FROM_ZERO)
    )(x)
    np.testing.assert_array_equal(np.asarray(away.hi), [2, 3, 3, 4, -3, -3, 1, -1])


def test_round_has_zero_gradient(dtype):
    x = random_dw(np.random.default_rng(46), 4, dtype)
    g = jax.grad(lambda x: quax.quaxify(lambda x: jnp.sum(jnp.round(x)))(x).hi)(x)
    assert list(to_dec(g)) == [0] * 4


# ---------------------------------------------------------------------------
# prod


@pytest.mark.parametrize("shape", [(1,), (2,), (7,), (3, 5), (0,), (4, 0)])
@pytest.mark.parametrize("axis", [None, -1])
def test_prod(dtype, shape, axis):
    size = math.prod(shape)
    x = random_dw(np.random.default_rng(47), max(size, 1), dtype, 0.5, 2.0)
    x = quax.quaxify(lambda x: x[:size].reshape(shape))(x)
    got = quax.quaxify(lambda x: jnp.prod(x, axis=axis))(x)
    want = np.prod(to_dec(x), axis=axis, initial=Decimal(1))
    assert got.shape == np.shape(want)
    assert max_rel_err(got, want) < 40 * _u2(dtype)


def test_prod_grad(dtype):
    x = random_dw(np.random.default_rng(48), 5, dtype)
    d = to_dec(x)
    ref = [np.prod(d) / v for v in d]
    inside = jax.jit(quax.quaxify(jax.grad(jnp.prod)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(jnp.prod)(x).hi))(x)
    for g in (inside, outside):
        assert max_rel_err(g, ref) < 100 * _u2(dtype)


# ---------------------------------------------------------------------------
# Functions built on these, and compile size


@pytest.mark.parametrize(
    ("f", "ref"),
    [
        (jax.nn.softplus, lambda d: (1 + d.exp()).ln()),
        (jax.nn.silu, lambda d: d / (1 + (-d).exp())),
        (lambda x: jnp.hypot(x, 1.0), lambda d: (d * d + 1).sqrt()),
    ],
    ids=["softplus", "silu", "hypot"],
)
def test_composed(dtype, f, ref):
    x = random_dw(np.random.default_rng(49), 32, dtype, -4.0, 4.0)
    got = jax.jit(quax.quaxify(f))(x)
    assert max_rel_err(got, _ref(_prec80(ref), x)) < 100 * _u2(dtype)


@pytest.mark.skipif(
    not hasattr(jax.lax, "polynomial_p"),
    reason="a primitive from JAX 0.12; a scan before",
)
def test_polyval(dtype):
    # The coefficients or the argument may be plain.
    rng = np.random.default_rng(50)
    p, x = random_dw(rng, 4, dtype), random_dw(rng, 16, dtype)
    plain = jnp.asarray([3.0, -1.0, 0.5], dtype)

    def horner(cs, v):
        return functools.reduce(lambda acc, c: acc * v + c, cs, Decimal(0))

    cases = [(p, x), (plain, x), (p, plain)]
    for cs, v in cases:
        got = jax.jit(quax.quaxify(jnp.polyval))(cs, v)
        assert isinstance(got, DoubleWord)
        dc, dv = (
            to_dec(a if isinstance(a, DoubleWord) else DoubleWord(a)) for a in (cs, v)
        )
        ref = np.array([horner(dc, d) for d in dv])
        err = np.abs(to_dec(got) - ref)
        assert float(err.max()) < 500 * _u2(dtype)
    g = quax.quaxify(jax.grad(lambda x: jnp.sum(jnp.polyval(plain, x))))(x)
    assert max_rel_err(g, [6 * d - 1 for d in to_dec(x)]) < (100 * _u2(dtype))


@pytest.mark.parametrize(
    ("name", "limit"),
    [
        ("exp2", 1500),
        ("tan", 2500),
        ("tanh", 2500),
        ("sinh", 2500),
        ("atan", 3500),
        ("asinh", 4200),
    ],
)
def test_functions_stay_small(name, limit):
    # As `test_series_stay_small`: compile time follows the operation count.
    x = Pair(jnp.ones(3, jnp.float32), jnp.zeros(3, jnp.float32))
    f = getattr(elementary, name, None) or getattr(transcendental, name)
    hlo = jax.jit(f).lower(x).as_text()
    assert hlo.count("stablehlo.") < limit
