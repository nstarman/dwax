# Copyright (c) 2026, Nathaniel Starkman.
"""Elementary functions: exp, expm1, log, log1p, sin, cos, floor, ceil, clip."""

import decimal
import math
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord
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
}
FUNCS = {
    "exp": jnp.exp,
    "expm1": jnp.expm1,
    "log": jnp.log,
    "log1p": jnp.log1p,
    "sin": jnp.sin,
    "cos": jnp.cos,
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
    [jnp.exp, jnp.expm1, jnp.log, jnp.log1p, jnp.sin, jnp.cos, jnp.floor, jnp.ceil],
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
    np.testing.assert_array_equal(np.signbit(got), np.signbit(want))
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
