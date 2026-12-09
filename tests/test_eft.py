# Copyright (c) 2026, Nathaniel Starkman.
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dwax.eft import (
    fast_two_sum,
    get_two_prod_algorithm,
    split_bits,
    splitter,
    two_prod,
    two_prod_algorithm,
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
    for fn in (two_prod_split, two_prod_veltkamp):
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
    return Fraction(2) ** (2 - 2 * (jnp.finfo(dtype).nmant + 1))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_two_prod_split_accurate(any_dtype, jit):
    # FMA-proof product: p + e is a * b to 2**(2 - 2p), across 16 decades.
    rng = np.random.default_rng(2)
    # float16's error terms underflow below ~1 (see the sharp bits).
    lo, hi = {jnp.float16: (0, 2), jnp.bfloat16: (-2, 2)}.get(any_dtype, (-8, 8))
    a = jnp.asarray(
        rng.uniform(1, 2, 500) * 10.0 ** rng.integers(lo, hi, 500), any_dtype
    )
    b = jnp.asarray(rng.uniform(0.5, 2, 500) * rng.choice([-1, 1], 500), any_dtype)
    p, e = (jax.jit(two_prod_split) if jit else two_prod_split)(a, b)
    for x, y, r, f in zip(_frac(a), _frac(b), _frac(p), _frac(e)):
        assert abs(r + f - x * y) <= _bound(any_dtype) * abs(x * y)


def test_split_bits(any_dtype):
    rng = np.random.default_rng(3)
    a = jnp.asarray(rng.normal(size=200), any_dtype)
    h, low = split_bits(a)
    assert [x + y for x, y in zip(_frac(h), _frac(low))] == _frac(a)
    nmant = jnp.finfo(any_dtype).nmant
    keep = (nmant + 1) // 2  # significand bits in hi, implicit bit included
    for v in _frac(h):  # hi has at most `keep` significant bits
        if v:
            m = abs(v) / Fraction(2) ** (
                abs(v).numerator.bit_length() - abs(v).denominator.bit_length()
            )
            assert (m * 2 ** (keep + 1)).denominator == 1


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
    with pytest.raises(ValueError, match="unknown"), two_prod_algorithm("fma"):  # type: ignore[arg-type]
        pass
