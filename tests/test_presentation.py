# Copyright (c) 2026, Nathaniel Starkman.
"""Under x64, a float32 DoubleWord presents itself to JAX as float64."""

from collections.abc import Iterator
from decimal import Decimal
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import max_rel_err, random_dw, to_dec


@pytest.fixture
def x64() -> Iterator[None]:
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


def test_reports_component_dtype_without_x64():
    x = DoubleWord(jnp.ones(3, jnp.float32))
    assert x.dtype == jnp.float32
    assert x.component_dtype == jnp.float32


@pytest.mark.usefixtures("x64")
def test_reports_float64_with_x64():
    x = DoubleWord(jnp.ones(3, jnp.float32))
    assert x.dtype == jnp.float64
    assert x.component_dtype == jnp.float32
    assert DoubleWord(jnp.ones(3, jnp.float64)).dtype == jnp.float64


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_python_constants_keep_float64_precision(jit):
    x = DoubleWord(jnp.ones(4, jnp.float32))
    f = quax.quaxify(lambda x: x * 0.1 + 1 / 3)
    y = (jax.jit(f) if jit else f)(x)
    tenth = float(np.float64("0.1"))
    ref = Decimal(tenth) + Decimal(1 / 3)  # the float64 constants, exactly
    assert max_rel_err(y, [ref] * 4) < 1e-14


@pytest.mark.usefixtures("x64")
def test_casts():
    x = random_dw(np.random.default_rng(0), 8, jnp.float32)
    same = quax.quaxify(lambda x: x.astype(jnp.float64))(x)
    assert isinstance(same, DoubleWord)
    down = quax.quaxify(lambda x: x.astype(jnp.float32))(x)
    assert not isinstance(down, DoubleWord)
    np.testing.assert_array_equal(np.asarray(down), np.asarray(x.hi))


@pytest.mark.usefixtures("x64")
def test_finfo_tolerance_is_float64():
    x = DoubleWord(jnp.ones(2, jnp.float32))
    eps = quax.quaxify(lambda x: jnp.finfo(x.dtype).eps * x)(x)
    assert float(eps.hi[0]) + float(eps.lo[0]) == float(np.finfo(np.float64).eps)


@pytest.mark.usefixtures("x64")
def test_float32_array_enters_exactly():
    x = random_dw(np.random.default_rng(1), 8, jnp.float32)
    c = np.random.default_rng(2).uniform(1, 2, 8).astype(np.float32)
    y = quax.quaxify(lambda x, c: x + c)(x, jnp.asarray(c))
    ref = [a + Decimal(float(b)) for a, b in zip(to_dec(x), c)]
    assert max_rel_err(y, ref) < 1e-14


@pytest.mark.usefixtures("x64")
def test_grad_both_orders():
    x = random_dw(np.random.default_rng(3), 16, jnp.float32)

    def f(x):
        return jnp.sum(x**3 + 0.1 * x)

    ref = [3 * v * v + Decimal(float(np.float64("0.1"))) for v in to_dec(x)]
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < 1e-13


_STRUCTURAL = {
    "slice": lambda x: x[1:],
    "stride": lambda x: x[::2],
    "index": lambda x: x[3],
    "reshape": lambda x: x.reshape(3, 4),
    "transpose": lambda x: x.reshape(3, 4).T,
    "pad": lambda x: jnp.pad(x, 2),
    "broadcast": lambda x: jnp.broadcast_to(x, (2, 12)),
    "where": lambda x: jnp.where(jnp.arange(12) > 4, x, 0.0),
    "sum_axis": lambda x: jnp.sum(x.reshape(3, 4), axis=0),
    "flip": lambda x: x[::-1],
}


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("op", list(_STRUCTURAL), ids=list(_STRUCTURAL))
def test_grad_through_structural_ops(op):
    # Found by an audit: the transpose was traced at the component dtype while
    # the cotangent presents float64.
    f = _STRUCTURAL[op]
    h = jnp.arange(12, dtype=jnp.float32)

    def loss(h):
        return quax.quaxify(lambda x: jnp.sum(f(x) * 2.0))(DoubleWord(h)).hi

    want = jax.grad(lambda h: jnp.sum(f(h) * 2.0))(h)
    np.testing.assert_array_equal(jax.jit(jax.grad(loss))(h), want)


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("val", [1e300, -1e300, 1e-300])
def test_out_of_range_wider_doubleword_lifts_to_inf_or_zero(val):
    # Found by an audit: narrowing gave (nan, nan) instead of (+-inf, 0).
    x32 = DoubleWord(jnp.zeros(3, jnp.float32))
    v = DoubleWord(jnp.float64(val), jnp.float64(0.0))
    y = quax.quaxify(lambda a, c: jnp.pad(a, 1, constant_values=c))(x32, v)
    assert y.component_dtype == jnp.float32
    with np.errstate(over="ignore"):
        want = float(np.float32(val))
    assert float(y.hi[0]) == want
    assert float(y.lo[0]) == 0.0


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_to_float_widens_under_jit(jit):
    x = random_dw(np.random.default_rng(1), 64, jnp.float32)
    f = jax.jit(DoubleWord.to_float) if jit else DoubleWord.to_float
    y = f(x)
    assert y.dtype == jnp.float64
    # The same float64 sum as to_numpy, but traceable.
    np.testing.assert_array_equal(np.asarray(y), x.to_numpy())


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_to_float_narrow_rounds(jit):
    x = random_dw(np.random.default_rng(2), 64, jnp.float32)
    f = partial(DoubleWord.to_float, dtype=jnp.float16)
    y = (jax.jit(f) if jit else f)(x)
    assert y.dtype == jnp.float16
    np.testing.assert_array_equal(np.asarray(y), np.asarray(x.hi).astype(np.float16))
    assert x.to_float().dtype == jnp.float32  # no x64: the presented dtype


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("to", [jnp.float16, jnp.float32, jnp.float64])
def test_to_float_gradient(to):
    # The value is hi + lo, but each word must not get the whole cotangent.
    x = DoubleWord.from_numpy(np.array([1.5, -2.0]))
    g = jax.grad(lambda x: jnp.sum(x.to_float(to) ** 2))(x)
    np.testing.assert_array_equal(g.to_numpy(), [3.0, -4.0])


def test_to_float_bfloat16_beyond_float16():
    # float16 has more bits than bfloat16 but less range.
    x = DoubleWord(jnp.array([-1e30], jnp.bfloat16), jnp.array([1e26], jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(x.to_float(jnp.float16)), [-np.inf])


def test_to_float_rejects_integers():
    with pytest.raises(TypeError, match="floating"):
        DoubleWord(jnp.ones(2, jnp.float32)).to_float(jnp.int32)
