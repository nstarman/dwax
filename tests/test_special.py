# Copyright (c) 2026, Nathaniel Starkman.
"""Special values: inf, overflow, NaN, signed zero, integer casts."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

INF = math.inf

CASES = [
    ("inf+1", lambda x, y: x + y, INF, 1.0, INF),
    ("-inf+1", lambda x, y: x + y, -INF, 1.0, -INF),
    ("inf*2", lambda x, y: x * y, INF, 2.0, INF),
    ("1/0", lambda x, y: x / y, 1.0, 0.0, INF),
    ("big*small", lambda x, y: x * y, 1e36, 1e-30, None),
    ("3e38/2", lambda x, y: x / y, 3e38, 2.0, None),
    ("3e38*1", lambda x, y: x * y, 3e38, 1.0, None),
    ("overflow", lambda x, y: x * y, 3e38, 10.0, INF),
    ("sqrt(inf)", lambda x, y: jnp.sqrt(x), INF, 1.0, INF),
    ("-0+-0", lambda x, y: x + y, -0.0, -0.0, -0.0),
    ("-0*1", lambda x, y: x * y, -0.0, 1.0, -0.0),
    ("max(nan,1)", jnp.maximum, math.nan, 1.0, math.nan),
]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("name", "fn", "a", "b", "expected"), CASES, ids=[c[0] for c in CASES]
)
def test_special(name, fn, a, b, expected, jit):  # noqa: PLR0917
    f = quax.quaxify(fn)
    out = (jax.jit(f) if jit else f)(
        DoubleWord(jnp.float32(a)), DoubleWord(jnp.float32(b))
    )
    hi, lo = float(out.hi), float(out.lo)
    if expected is None:  # finite: compare with float64 of the float32 inputs
        exact = float(fn(np.float64(np.float32(a)), np.float64(np.float32(b))))
        assert math.isclose(hi + lo, exact, rel_tol=1e-13)
    elif math.isnan(expected):
        assert math.isnan(hi)
    else:
        assert hi == expected
        assert math.copysign(1, hi) == math.copysign(1, expected)
        assert lo == 0


@pytest.mark.parametrize(
    ("hi", "lo", "expected"),
    [(3.0, -1e-9, 2), (3.0, 1e-9, 3), (-3.0, 1e-9, -2), (2.5, 0, 2)],
)
def test_astype_int_truncates_the_sum(hi, lo, expected):
    x = DoubleWord(jnp.float32(hi), jnp.float32(lo))
    assert int(quax.quaxify(lambda x: x.astype(jnp.int32))(x)) == expected


def test_large_contraction_memory():
    # The reference matmul blocks over K: a 512x512x512 product would need
    # ~1 GB per component unblocked.
    rng = np.random.default_rng(0)
    a = DoubleWord.from_numpy(rng.standard_normal((512, 512)))
    out = jax.jit(quax.quaxify(lambda a: a @ a))(a)
    ref = a.to_numpy() @ a.to_numpy()
    assert np.max(np.abs(out.to_numpy() - ref)) < 1e-10


def test_zero_size():
    a = DoubleWord(jnp.zeros((0, 3), jnp.float32))
    b = DoubleWord(jnp.zeros((3, 4), jnp.float32))
    assert quax.quaxify(lambda a, b: a @ b)(a, b).shape == (0, 4)
    c = DoubleWord(jnp.zeros((2, 0), jnp.float32))
    assert float(quax.quaxify(jnp.sum)(quax.quaxify(lambda c: c @ c.T)(c)).hi) == 0
