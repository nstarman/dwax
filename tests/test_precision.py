# Copyright (c) 2026, Nathaniel Starkman.
"""`dwax.precision` (checks, accuracy) and the mixed double-word / float ops.

Bounds are those of Joldes, Muller and Popescu, "Tight and rigorous error
bounds for basic building blocks of double-word arithmetic", ACM TOMS 44(2),
2017, in units of ``u**2`` of the component dtype, plus slack where dwax's
default `two_prod` ("split") rounds the product's error term twice.
"""

import decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl

import dwax
from dwax import pair
from dwax.eft import get_two_prod_algorithm
from dwax.pair import Pair

from .conftest import random_dw, to_dec

N = 2000


def _u2(dtype) -> float:
    return 2.0 ** (-2 * (jnp.finfo(dtype).nmant + 1))


def _operands(dtype, seed=0, *, signed=False):
    rng = np.random.default_rng(seed)
    x = random_dw(rng, N, dtype)
    x = Pair(x.hi, x.lo)
    y = rng.uniform(0.5, 2.0, N).astype(jnp.dtype(dtype))
    if signed:  # mixed signs: cancellation in x + y
        x = Pair(*(v * jnp.asarray(rng.choice([-1, 1], N), dtype) for v in x))
        y = y * rng.choice([-1, 1], N).astype(y.dtype)
    return x, jnp.asarray(y)


def _dec(y) -> np.ndarray:
    return np.array(
        [decimal.Decimal(float(v)) for v in np.asarray(y, np.float64)], object
    )


def _rel(out: Pair, ref: np.ndarray) -> np.ndarray:
    got = to_dec(out)
    return np.array([float(abs((g - r) / r)) for g, r in zip(got, ref)])


def _bits(p: Pair) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.asarray(v).view(f"u{np.asarray(v).itemsize}") for v in p)


# ---------------------------------------------------------------------------
# The context manager


def test_precision_sets_and_restores():
    from dwax._src.ops import _ACCURACY, _CHECKS  # noqa: PLC0415

    assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
        "ieee",
        "accurate",
        "split",
    )
    with dwax.precision(checks="none", accuracy="sloppy", two_prod="veltkamp"):
        assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
            "none",
            "sloppy",
            "veltkamp",
        )
        with dwax.precision(accuracy="accurate"):  # unset ones keep their value
            assert (_CHECKS.value, _ACCURACY.value) == ("none", "accurate")
        assert _ACCURACY.value == "sloppy"
    assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
        "ieee",
        "accurate",
        "split",
    )


@pytest.mark.parametrize(
    "kw", [{"checks": "fast"}, {"accuracy": "rough"}, {"two_prod": "dekker"}]
)
def test_precision_rejects_unknown(kw):
    with pytest.raises(ValueError, match="unknown"), dwax.precision(**kw):
        pass


def test_precision_retraces_jit():
    traces = []

    @jax.jit
    def f(x):
        traces.append(1)
        return pair.add(x, x)

    x = pair.from_float(np.float64(0.1))
    f(x)
    f(x)
    with dwax.precision(checks="none"):
        f(x)
    assert len(traces) == 2


def test_checks_none_drops_isfinite():
    x, y = _operands(jnp.float32)

    def prims(**kw):
        with dwax.precision(**kw):
            jaxpr = jax.make_jaxpr(lambda a, b: pair.mul(pair.add(a, b), a))(x, y)
        return [e.primitive.name for e in jaxpr.jaxpr.eqns]

    assert "is_finite" in prims()
    assert "is_finite" not in prims(checks="none")
    assert len(prims(checks="none")) < len(prims())


# ---------------------------------------------------------------------------
# Defaults unchanged; checks="none" the same on finite values


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div"])
def test_mixed_same_as_pair_path(dtype, name):
    """A plain operand of the component dtype gives the same words as ``(y, 0)``
    did (eager: no FMA contraction across operations)."""
    fn = getattr(pair, name)
    x, y = _operands(dtype, signed=True)
    with jax.disable_jit():
        new = fn(x, y), fn(y, x)
        old = fn(x, Pair(y, jnp.zeros_like(y))), fn(Pair(y, jnp.zeros_like(y)), x)
    for a, b in zip(new, old):
        np.testing.assert_array_equal(np.asarray(a.hi), np.asarray(b.hi))
        np.testing.assert_array_equal(np.asarray(a.lo), np.asarray(b.lo))  # -0 == +0


def test_mixed_wide_scalar_keeps_its_low_word():
    """0.1 is not a float32: it takes the full double-word path, as before."""
    x = pair.from_float(np.float64(1.0))
    np.testing.assert_array_equal(
        pair.to_numpy(pair.add(x, 0.1)),
        pair.to_numpy(pair.add(x, pair.from_float(0.1))),
    )
    assert abs(float(pair.to_numpy(pair.add(x, 0.1))) - 1.1) < 1e-14


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "sqrt", "log1p", "exp"])
def test_checks_none_bit_identical_on_finite(dtype, name):
    fn = getattr(pair, name)
    x, _ = _operands(dtype)
    z = Pair(*(v * 1.5 for v in x))
    args = (x,) if name in ("sqrt", "log1p", "exp") else (x, z)
    ref = jax.jit(fn)(*args)
    with dwax.precision(checks="none"):
        got = jax.jit(fn)(*args)
    if name in (
        "log1p",
        "exp",
    ):  # without the fix-ups' selects XLA fuses (and FMA-contracts) differently
        e = _rel(got, to_dec(ref))
        assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)
        return
    for a, b in zip(_bits(got), _bits(ref)):
        np.testing.assert_array_equal(a, b)


def test_checks_ieee_keeps_special_values():
    x = pair.from_float(np.array([np.inf, 1.0, np.nan], np.float32))
    y = jnp.asarray([1.0, np.inf, 1.0], jnp.float32)
    out = pair.to_numpy(pair.add(x, y))
    assert np.isinf(out[:2]).all()
    assert np.isnan(out[2])


# ---------------------------------------------------------------------------
# Error bounds (Joldes, Muller and Popescu 2017)


def test_add_fp_bound(dtype):  # Algorithm 4 (DWPlusFP): 2u^2
    x, y = _operands(dtype, signed=True)
    e = _rel(jax.jit(pair.add)(x, y), to_dec(x) + _dec(y))
    assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)


def test_sub_fp_bound(dtype):
    x, y = _operands(dtype, signed=True)
    e = _rel(jax.jit(pair.sub)(y, x), _dec(y) - to_dec(x))
    assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)


@pytest.mark.parametrize("alg", ["split", "fma"])
def test_mul_fp_bound(
    dtype, alg
):  # Algorithm 8 (DWTimesFP2): 3u^2; split two_prod: +2u^2
    x, y = _operands(dtype, signed=True)
    with dwax.precision(two_prod=alg):
        e = _rel(jax.jit(pair.mul)(x, y), to_dec(x) * _dec(y))
    assert e.max() <= 5 * _u2(dtype), e.max() / _u2(dtype)


@pytest.mark.parametrize("checks", ["ieee", "none"])
def test_div_fp_sloppy_bound(
    dtype, checks
):  # Algorithm 15 (DWDivFP3): 3u^2; split two_prod: +2u^2
    x, y = _operands(dtype, signed=True)
    with dwax.precision(checks=checks, accuracy="sloppy"):
        e = _rel(jax.jit(pair.div)(x, y), to_dec(x) / _dec(y))
    assert e.max() <= 5 * _u2(dtype), e.max() / _u2(dtype)


def test_div_sloppy_bound(dtype):  # Algorithm 17 (DWDivDW2): 15u^2 + 56u^3
    x, _ = _operands(dtype, seed=0, signed=True)
    y, _ = _operands(dtype, seed=1, signed=True)
    with dwax.precision(accuracy="sloppy"):
        e = _rel(jax.jit(pair.div)(x, y), to_dec(x) / to_dec(y))
    assert e.max() <= 16 * _u2(dtype), e.max() / _u2(dtype)


def test_add_sloppy_bound(
    dtype,
):  # Algorithm 5 (SloppyDWPlusDW): |err| <= ~3u^2 (|x| + |y|)
    x, _ = _operands(dtype, seed=0, signed=True)
    y, _ = _operands(dtype, seed=1, signed=True)
    with dwax.precision(accuracy="sloppy"):
        got = to_dec(jax.jit(pair.add)(x, y))
    dx, dy = to_dec(x), to_dec(y)
    e = np.array(
        [float(abs(g - (a + b)) / (abs(a) + abs(b))) for g, a, b in zip(got, dx, dy)]
    )
    assert e.max() <= 3.1 * _u2(dtype), e.max() / _u2(dtype)


# ---------------------------------------------------------------------------
# Inside a Pallas kernel (interpret mode off GPU)


def test_mixed_in_pallas_matches_xla():
    x, y = _operands(jnp.float32)
    x, y = Pair(x.hi[:128], x.lo[:128]), y[:128]

    def f(a, b):
        s = pair.add(a, b)
        return pair.div(pair.mul(pair.sub(s, 0.5), b), b)

    def kern(ah, al, b, o):
        out = f(Pair(ah[...], al[...]), b[...])
        o[0], o[1] = out.hi, out.lo

    with dwax.precision(checks="none", accuracy="sloppy"):
        got = pl.pallas_call(
            kern,
            out_shape=jax.ShapeDtypeStruct((2, 128), jnp.float32),
            interpret=jax.default_backend() != "gpu",
        )(x.hi, x.lo, y)
        ref = jax.jit(f)(x, y)
    np.testing.assert_allclose(
        np.asarray(got[0], np.float64) + np.asarray(got[1], np.float64),
        pair.to_numpy(ref),
        rtol=1e-13,
    )


def test_add_fp_sloppy_is_kahan():
    """Sloppy pair + float is Kahan's step: the same words as a Kahan sum."""
    rng = np.random.default_rng(3)
    inc = jnp.asarray(rng.uniform(-1e-3, 1e-3, (500, 64)), jnp.float32)

    def kahan(cr, i):
        s, c = cr
        y = i - c
        t = s + y
        return (t, (t - s) - y), None

    def dw(p, i):
        return pair.add(p, i), None

    one = jnp.ones(64, jnp.float32)
    (s, c), _ = jax.lax.scan(kahan, (one, 0 * one), inc)
    with dwax.precision(checks="none", accuracy="sloppy"):
        p, _ = jax.jit(lambda p: jax.lax.scan(dw, p, inc))(Pair(one, 0 * one))
    np.testing.assert_array_equal(np.asarray(p.hi), np.asarray(s))
    np.testing.assert_array_equal(np.asarray(p.lo), -np.asarray(c))
