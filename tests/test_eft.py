# Copyright (c) 2026, Nathaniel Starkman.
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dwax.eft import fast_two_sum, splitter, two_prod, two_sum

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
    [(two_sum, lambda a, b: a + b), (two_prod, lambda a, b: a * b)],
    ids=["two_sum", "two_prod"],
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
    p, e = (jax.jit(two_prod) if jit else two_prod)(a, a)
    a64 = np.asarray(a, np.float64)
    assert np.array_equal(np.float64(p) + np.float64(e), a64 * a64)


def test_fast_two_sum():
    a, b = jnp.float32(1.0), jnp.float32(2.0**-30)
    s, e = fast_two_sum(a, b)
    assert float(s) == 1.0
    assert float(e) == 2.0**-30
