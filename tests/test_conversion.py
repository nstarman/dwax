# Copyright (c) 2026, Nathaniel Starkman.
"""Conversions between component dtypes, and the reductions that rely on them."""

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

import dwax
from dwax import DoubleWord

HALF = [jnp.float16, jnp.bfloat16]


@pytest.fixture(params=[False, True], ids=["x32", "x64"])
def x64(request: pytest.FixtureRequest) -> Iterator[bool]:
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", request.param)
    try:
        yield request.param
    finally:
        jax.config.update("jax_enable_x64", old)


def _u2(dtype):
    return (float(jnp.finfo(dtype).eps) / 2) ** 2


def _dw(dtype, shape=(3, 5), seed=0):
    values = np.random.default_rng(seed).uniform(0.5, 2, shape)
    return DoubleWord.from_numpy(values, dtype)


@pytest.mark.parametrize("half", HALF)
@pytest.mark.parametrize("name", ["sum", "mean", "var"])
@pytest.mark.parametrize("axis", [None, 1])
def test_half_precision_reductions_keep_lo(half, name, axis, x64):
    # `jnp` casts half-precision input to float32 to reduce it, then casts back.
    x = _dw(half)
    out = jax.jit(quax.quaxify(lambda x: getattr(jnp, name)(x, axis=axis)))(x)
    assert isinstance(out, DoubleWord)
    assert out.component_dtype == half
    ref = getattr(np, name)(x.to_numpy(), axis=axis)
    np.testing.assert_allclose(out.to_numpy(), ref, rtol=4 * _u2(half), atol=0)


@pytest.mark.parametrize("half", HALF)
def test_half_precision_mean_does_not_overflow(half):
    # The sum is past float16's range; the mean is not.
    x = DoubleWord(jnp.full(100, 2.0**14, half))
    assert float(quax.quaxify(jnp.mean)(x).hi) == 2.0**14


@pytest.mark.parametrize("half", HALF)
def test_half_precision_mean_grad(half, x64):
    x = _dw(half)
    f = quax.quaxify(lambda x: jnp.mean(x * x))
    g = jax.grad(lambda x: f(x).hi)(x)
    assert isinstance(g, DoubleWord)
    np.testing.assert_allclose(
        g.to_numpy(), 2 * x.to_numpy() / 15, rtol=16 * _u2(half), atol=0
    )


@pytest.mark.parametrize(
    ("src", "dst"),
    [
        (jnp.float16, jnp.float32),
        (jnp.float16, jnp.float64),
        (jnp.float32, jnp.float16),
        (jnp.float64, jnp.float16),
        (jnp.float64, jnp.bfloat16),
    ],
)
def test_astype_derivatives_are_one(src, dst):
    # Each conversion used to double the cotangent.
    with jax.enable_x64(True):
        x, t = _dw(src, 4), DoubleWord(jnp.ones(4, src))

        def f(x):
            out = quax.quaxify(lambda x: x.astype(dst))(x)
            return out.hi if isinstance(out, DoubleWord) else out

        _, tangent = jax.jvp(f, (x,), (t,))
        np.testing.assert_array_equal(tangent, 1)
        g = jax.grad(lambda x: f(x).sum())(x)
        np.testing.assert_array_equal(g.to_numpy(), 1)


@pytest.mark.parametrize(
    ("narrow", "wide"), [(jnp.float32, jnp.float64), (jnp.float16, jnp.float32)]
)
def test_mixed_component_dtypes_grad(narrow, wide):
    with jax.enable_x64(True):
        x, y = DoubleWord(jnp.asarray(2, narrow)), DoubleWord(jnp.asarray(3, wide))
        f = quax.quaxify(lambda x, y: x * y)
        gx, gy = jax.grad(lambda x, y: f(x, y).hi, argnums=(0, 1))(x, y)
        assert (gx.component_dtype, gy.component_dtype) == (narrow, wide)
        assert (float(gx.hi), float(gy.hi)) == (3, 2)


@pytest.mark.parametrize("dst", [jnp.float16, jnp.float64])
def test_astype_vmap(dst):
    with jax.enable_x64(True):
        x = _dw(jnp.float32)
        f = quax.quaxify(lambda x: x.astype(jnp.float16).astype(dst))
        plain = dst == jnp.float64
        out_axes = 0 if plain else dwax.MAPPED
        out = jax.vmap(f, in_axes=dwax.MAPPED, out_axes=out_axes, axis_size=3)(x)
        want = f(x)
        if not plain:
            out, want = out.to_numpy(), want.to_numpy()
        np.testing.assert_array_equal(out, want)


def test_astype_out_of_range_is_inf():
    x = DoubleWord(jnp.asarray([1e6, -1e6, 1.0], jnp.float32))
    out = quax.quaxify(lambda x: x.astype(jnp.float16))(x)
    np.testing.assert_array_equal(out.hi, [np.inf, -np.inf, 1])
    np.testing.assert_array_equal(out.lo, 0)


COMPLEX = "no complex double-word type"


@pytest.mark.parametrize(
    "f",
    [
        lambda x: x.astype(complex),
        lambda x: x * 1j,
        lambda x: jnp.array([1j, 2.0]) + x,
        jax.scipy.linalg.sqrtm,
    ],
)
def test_complex_raises(f, x64):
    # From JAX 0.12, `* 1j` binds `lax.complex`, which has no rule.
    x = _dw(jnp.float32, (2, 2))
    with pytest.raises((TypeError, RuntimeError), match=f"{COMPLEX}|No dwax rule"):
        quax.quaxify(f)(x)


@pytest.mark.parametrize(
    "f",
    [
        lambda x, c: x @ c,
        lambda x, c: jnp.einsum("ij,j->i", c, x[0]),
        jnp.linalg.solve,
        lambda _, c: DoubleWord(c),
        lambda _, c: DoubleWord(1.0, c),
        lambda _, c: DoubleWord([1.0], [c[0, 0]]),
        lambda _, c: DoubleWord.from_parts(c, 0.0),
        lambda _, c: DoubleWord.from_parts(1.0, c),
        lambda _, c: DoubleWord.from_(c),
        lambda _, c: DoubleWord.from_(c.real, dtype=complex),
        lambda *_: DoubleWord.from_(DoubleWord(1.0), dtype=complex),
        lambda *_: DoubleWord.from_numpy(np.array([1j])),
        lambda *_: DoubleWord.from_numpy(1.0, complex),
        lambda _, c: dwax.pair.from_float(c),
        lambda _, c: dwax.pair.abs(dwax.pair.Pair(c.real, c)),
    ],
)
def test_complex_operand_raises(f, x64):
    x, c = _dw(jnp.float32, (2, 2)), jnp.array([[1j, 2], [3, 4 - 1j]])
    with pytest.raises(TypeError, match=COMPLEX):
        jax.jit(quax.quaxify(f))(x, c)


@pytest.mark.parametrize("make", [DoubleWord, DoubleWord.from_parts])
def test_lo_that_is_not_an_array(make, x64):
    assert float(make(2.0**126, 2**70).lo) == 2**70  # wider than a JAX integer
    x = jax.jit(lambda h, t: make([h, h], [t, t]))(jnp.float32(1), jnp.float32(1e-9))
    np.testing.assert_array_equal(x.lo, np.float32([1e-9, 1e-9]))
