# Copyright (c) 2026, Nathaniel Starkman.
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dwax
from dwax.eft import (
    fast_two_sum,
    get_two_prod_algorithm,
    split_bits,
    splitter,
    two_prod,
    two_prod_algorithm,
    two_prod_fma,
    two_prod_split,
    two_prod_veltkamp,
    two_sum,
)

DTYPES = [jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64]


@pytest.fixture(params=DTYPES, ids=lambda d: jnp.dtype(d).name)
def any_dtype(request):
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", request.param == jnp.float64)
    yield request.param
    jax.config.update("jax_enable_x64", old)


def _frac(a):
    return [Fraction(float(v)) for v in np.asarray(a, np.float64).ravel()]


def test_splitter():
    assert [splitter(d) for d in DTYPES] == [17.0, 65.0, 4097.0, 134217729.0]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("fn", "op"),
    [(two_sum, lambda a, b: a + b), (two_prod_veltkamp, lambda a, b: a * b)],
    ids=["two_sum", "two_prod_veltkamp"],
)
def test_exact(any_dtype, fn, op, jit):
    # Well-scaled inputs: for float16 the error term of a product underflows
    # once values get much below 1 (see the sharp bits).
    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.uniform(0.5, 2, 500), any_dtype)
    b = jnp.asarray(rng.uniform(0.5, 2, 500), any_dtype)
    r, e = (jax.jit(fn) if jit else fn)(a, b)
    lhs = [x + y for x, y in zip(_frac(r), _frac(e))]
    rhs = [op(x, y) for x, y in zip(_frac(a), _frac(b))]
    assert lhs == rhs


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_square_under_jit(jit):
    # `x * x` is where XLA's FMA contraction broke an early prototype.
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.uniform(0.5, 2, 2000), jnp.float32)
    for fn in (two_prod_split, two_prod_veltkamp, two_prod_fma):
        p, e = (jax.jit(fn) if jit else fn)(a, a)
        a64 = np.asarray(a, np.float64)
        rel = np.abs(np.float64(p) + np.float64(e) - a64 * a64) / (a64 * a64)
        assert rel.max() <= 2.0**-46, fn.__name__


def test_fast_two_sum():
    a, b = jnp.float32(1.0), jnp.float32(2.0**-30)
    s, e = fast_two_sum(a, b)
    assert float(s) == 1.0
    assert float(e) == 2.0**-30


def _bound(dtype):
    return Fraction(2) ** (1 - 2 * (jnp.finfo(dtype).nmant + 1))


def _sig_bits(v):
    """Significant bits of the nonzero rational `v` (a binary float)."""
    v = abs(v)
    while v.denominator != 1:
        v *= 2
    n = v.numerator
    return n.bit_length() - (n & -n).bit_length() + 1


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_accurate(any_dtype, jit):
    # FMA-proof product: p + e is a * b to 2**(1 - 2p), and normalised.
    rng = np.random.default_rng(2)
    # float16's error terms underflow below ~1 (see the sharp bits).
    lo, hi = {jnp.float16: (0, 2), jnp.bfloat16: (-2, 2)}.get(any_dtype, (-8, 8))
    n = 2000
    a = jnp.asarray(rng.uniform(1, 2, n) * 10.0 ** rng.integers(lo, hi, n), any_dtype)
    b = jnp.asarray(rng.uniform(0.5, 2, n) * rng.choice([-1, 1], n), any_dtype)
    p, e = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    assert np.array_equal(np.asarray(p + e), np.asarray(p))  # normalised
    for x, y, r, f in zip(_frac(a), _frac(b), _frac(p), _frac(e), strict=True):
        assert abs(r + f - x * y) <= _bound(any_dtype) * abs(x * y)


def test_two_prod_split_float16_exhaustive():
    # Every pair of float16 significands: the case (odd p) where truncating
    # splits left a rounded `lo * lo` and broke the bound.
    a = np.arange(1, 2, 2.0**-10).astype(np.float16)
    x, y = (v.ravel() for v in np.meshgrid(a, a))
    p, e = two_prod_split(jnp.asarray(x), jnp.asarray(y))
    exact = x.astype(np.float64) * y.astype(np.float64)  # 22 bits: exact
    got = np.asarray(p, np.float64) + np.asarray(e, np.float64)
    assert np.max(np.abs(got - exact) / exact) <= 2.0 ** (1 - 22)


def test_two_prod_split_float64_counterexample():
    # Found by an audit: 1.31x the old bound with truncating splits.
    jax.config.update("jax_enable_x64", True)
    try:
        a = float.fromhex("0x1.04137dfd49625p+0")
        b = float.fromhex("0x1.816da47f5fbb6p+0")
        p, e = jax.jit(two_prod_split)(jnp.float64(a), jnp.float64(b))
        err = abs(Fraction(float(p)) + Fraction(float(e)) - Fraction(a) * Fraction(b))
        assert err <= _bound(jnp.float64) * Fraction(a) * Fraction(b)
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_tiny_operand(jit):
    # Flush-to-zero would erase the split of a tiny operand; it is rescaled.
    a, b = jnp.float32(2.414e-35), jnp.float32(1.56e22)
    p, e = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    exact = Fraction(float(a)) * Fraction(float(b))
    err = abs(Fraction(float(p)) + Fraction(float(e)) - exact)
    assert err <= _bound(jnp.float32) * exact


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_near_max(any_dtype, jit):
    # Found by an audit: rounded halves can exceed the operands, so the
    # partial product of the high halves overflowed for a finite product.
    rng = np.random.default_rng(5)
    fi = jnp.finfo(any_dtype)
    n = 4000
    q = float(fi.max) * 2.0 ** rng.uniform(-4, 0, n)
    a = np.sqrt(q) * 2.0 ** rng.uniform(-3, 3, n)
    a, b = jnp.asarray(a, any_dtype), jnp.asarray(q / a, any_dtype)
    p, e = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    naive = np.asarray(a * b)
    fin = np.isfinite(naive)
    assert fin.sum() > n // 2
    assert np.isfinite(np.asarray(p)[fin]).all()
    assert np.isfinite(np.asarray(e)[fin]).all()
    pick = np.flatnonzero(fin)[:300]
    for x, y, r, f in zip(*(_frac(v[pick]) for v in (a, b, p, e)), strict=True):
        assert abs(r + f - x * y) <= _bound(any_dtype) * abs(x * y)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_small_product(jit):
    # Products too small for the partial products (but not for the result):
    # computed scaled up, so p is still the rounded product.
    rng = np.random.default_rng(6)
    fi = jnp.finfo(jnp.float32)
    n = 4000
    q = float(fi.smallest_normal) * 2.0 ** rng.uniform(24, 48, n)
    a = np.sqrt(q) * 2.0 ** rng.uniform(-8, 8, n)
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(q / a, jnp.float32)
    p, _ = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    assert np.array_equal(np.asarray(p), np.asarray(a * b))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_special_values(jit):
    f = jax.jit(two_prod_split) if jit else two_prod_split
    a = jnp.asarray([np.inf, -np.inf, np.nan, -0.0, 3e38, 1e-30], jnp.float32)
    b = jnp.asarray([2.0, 2.0, 1.0, 3.0, 10.0, 1e-30], jnp.float32)
    p, e = f(a, b)
    with np.errstate(over="ignore"):
        want = np.asarray(a) * np.asarray(b)
    np.testing.assert_array_equal(np.asarray(p), want)
    np.testing.assert_array_equal(np.signbit(np.asarray(p)), np.signbit(want))
    np.testing.assert_array_equal(np.asarray(e), np.zeros(6, np.float32))


def test_split_bits(any_dtype):
    rng = np.random.default_rng(3)
    a = jnp.asarray(rng.normal(size=2000), any_dtype)
    h, low = split_bits(a)
    assert [x + y for x, y in zip(_frac(h), _frac(low), strict=True)] == _frac(a)
    keep = (jnp.finfo(any_dtype).nmant + 1) // 2
    # Both halves fit in p // 2 bits, so every product of halves is exact.
    assert max(_sig_bits(v) for v in _frac(h) if v) <= keep
    assert max(_sig_bits(v) for v in _frac(low) if v) <= keep


def test_two_prod_split_rejects_8_bit_dtypes():
    x = jnp.ones(2, jnp.float8_e4m3fn)  # even precision, but split_bits has no rule
    with pytest.raises(TypeError, match="split_bits does not support"):
        two_prod_split(x, x)


def test_split_bits_near_max_does_not_overflow():
    big = jnp.asarray(jnp.finfo(jnp.float32).max)
    h, low = split_bits(big)
    assert np.isfinite(float(h))
    assert Fraction(float(h)) + Fraction(float(low)) == Fraction(float(big))


def test_split_bits_numpy_constant():
    h, low = split_bits(np.float32(0.1))
    assert isinstance(h, np.floating)
    assert float(h) + float(low) == float(np.float32(0.1))


def test_two_prod_algorithm_switch():
    assert get_two_prod_algorithm() == "split"
    a = jnp.float32(1 / 3)
    with two_prod_algorithm("veltkamp"):
        p, e = two_prod(a, a)
        assert get_two_prod_algorithm() == "veltkamp"
    assert get_two_prod_algorithm() == "split"
    a64 = float(a)
    assert float(p) + float(e) == a64 * a64
    with pytest.raises(ValueError, match="unknown"), two_prod_algorithm("dekker"):  # type: ignore[arg-type]
        pass


def test_two_prod_algorithm_retraces_jit():
    # The choice is part of JAX's cache keys: an already-jitted function
    # follows it (the split algorithm is the one with a bit mask).
    a = jnp.ones(4, jnp.float32)
    f = jax.jit(two_prod)
    assert "stablehlo.and" in f.lower(a, a).as_text()
    with two_prod_algorithm("veltkamp"):
        assert "stablehlo.and" not in f.lower(a, a).as_text()
        assert "stablehlo.and" not in jax.jit(two_prod).lower(a, a).as_text()
    assert "stablehlo.and" in f.lower(a, a).as_text()


def test_two_prod_algorithm_is_thread_local():
    import threading  # noqa: PLC0415

    seen = []
    with two_prod_algorithm("veltkamp"):
        t = threading.Thread(target=lambda: seen.append(get_two_prod_algorithm()))
        t.start()
        t.join()
    assert seen == ["split"]


def test_two_prod_fma_grad_and_vmap():
    # Off Triton the error term is two_prod_split's; jvp and vmap go through.
    a = jnp.asarray([1 / 3, 3.0], jnp.float32)
    p, e = jax.vmap(two_prod_fma)(a, a)
    assert np.all(np.float64(p) + np.float64(e) == np.float64(a) ** 2)
    g = jax.grad(lambda x: sum(two_prod_fma(x, x)))(jnp.float32(1.5))
    assert float(g) == 3.0


def test_two_prod_fma_vmap_unbatched_operand():
    # One operand unbatched: both are batched before the primitive sees them.
    a = jnp.asarray([1 / 3, 3.0, 7.0], jnp.float32)
    b = a * jnp.asarray([[1.1], [0.7]], jnp.float32)
    p, e = jax.jit(jax.vmap(two_prod_fma, in_axes=(None, 0)))(a, b)
    assert p.shape == e.shape == b.shape
    want = np.float64(a) * np.float64(b)
    assert np.all(np.float64(p) + np.float64(e) == want)


def test_two_prod_fma_keeps_checks_of_its_trace():
    # `checks` is bound when traced, so lowering outside the block keeps it.
    s = jax.ShapeDtypeStruct((4,), jnp.float32)
    f = jax.jit(two_prod_fma)
    with dwax.precision(checks="none"):
        traced = f.trace(s, s)
        want = traced.lower().as_text()
    assert traced.lower().as_text() == want
    assert f.trace(s, s).lower().as_text() != want


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=["f32", "bf16"])
def test_two_prod_split_even_precision_is_exact(dtype, jit):
    # Truncated halves (even p): from 2**(2p) * smallest_normal up, p == fl(a b)
    # and p + e == a b exactly.
    rng = np.random.default_rng(8)
    n = 20000
    a = rng.uniform(1, 2, n) * 2.0 ** rng.integers(-60, 60, n)
    b = rng.uniform(1, 2, n) * rng.choice([-1, 1], n) * 2.0 ** rng.integers(-60, 60, n)
    a, b = jnp.asarray(a, dtype), jnp.asarray(b, dtype)
    p, e = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ab = a64 * b64  # exact: at most 2 * 24 bits
    fi = jnp.finfo(dtype)
    ok = np.abs(ab) >= float(fi.smallest_normal) * 2.0 ** (2 * (fi.nmant + 1))
    np.testing.assert_array_equal(np.asarray(p)[ok], np.asarray(a * b)[ok])
    got = np.asarray(p, np.float64) - ab + np.asarray(e, np.float64)
    assert np.all(got[ok] == 0)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_keeps_the_error_term_next_to_overflow(jit):
    # ah*bl + al*bh rounds up here: ah*bh plus it is max, and al*bl on top is inf.
    a = jnp.float32(float.fromhex("0x1.0036480000000p+63"))
    b = jnp.float32(float.fromhex("0x1.ff93860000000p+64"))
    f = jax.jit(two_prod_split) if jit else two_prod_split
    for x, y in ((a, b), (-a, b), (b, -a)):
        p, e = f(x, y)
        assert np.float64(p) + np.float64(e) == np.float64(x) * np.float64(y)
