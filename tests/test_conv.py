# Copyright (c) 2026, Nathaniel Starkman.
"""`lax.conv_general_dilated`, and the functions built on it."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import TOL, random_dw, to_dec


def _close(got, want, dtype):
    """Compare to a tolerance relative to the largest element."""
    want = np.asarray(want)
    assert isinstance(got, DoubleWord)
    assert got.shape == want.shape
    err = max(abs(to_dec(got) - want).ravel())
    assert float(err / max(abs(want).ravel())) < 10 * TOL[dtype]


@pytest.mark.parametrize("mode", ["full", "same", "valid"])
@pytest.mark.parametrize("name", ["convolve", "correlate"])
def test_convolve_and_correlate(name, mode, dtype):
    rng = np.random.default_rng(0)
    x, y = random_dw(rng, 11, dtype), random_dw(rng, 4, dtype)
    f = functools.partial(getattr(jnp, name), mode=mode)
    want = getattr(np, name)(to_dec(x), to_dec(y), mode=mode)
    _close(jax.jit(quax.quaxify(f))(x, y), want, dtype)
    # One plain operand.
    want = getattr(np, name)(to_dec(x), to_dec(DoubleWord(y.hi)), mode=mode)
    _close(quax.quaxify(f)(x, y.hi), want, dtype)


def test_convolve_gradient(dtype):
    rng = np.random.default_rng(1)
    x, y, w = (random_dw(rng, n, dtype) for n in (7, 3, 9))

    def f(x, y, w):
        return jnp.sum(jnp.convolve(x, y) * w)

    dx, dy, dw = map(to_dec, (x, y, w))
    want = np.correlate(dw, dy, "valid"), np.correlate(dw, dx, "valid")
    inside = jax.jit(quax.quaxify(jax.grad(f, (0, 1))))(x, y, w)
    outside = jax.jit(jax.grad(lambda x, y: quax.quaxify(f)(x, y, w).hi, (0, 1)))(x, y)
    for got in (inside, outside):
        for g, d in zip(got, want, strict=True):
            _close(g, d, dtype)


def test_toeplitz_is_exact(dtype):
    rng = np.random.default_rng(2)
    c, r = random_dw(rng, 4, dtype), random_dw(rng, 5, dtype)
    got = jax.jit(quax.quaxify(jax.scipy.linalg.toeplitz))(c, r)
    dc, dr = to_dec(c), to_dec(r)
    want = [[dc[i - j] if i >= j else dr[j - i] for j in range(5)] for i in range(4)]
    np.testing.assert_array_equal(to_dec(got), want)


@pytest.mark.parametrize(
    ("lhs", "rhs", "kwargs"),
    [
        ((2, 3, 7, 6), (4, 3, 3, 2), {}),
        ((2, 3, 7, 6), (4, 3, 3, 2), {"window_strides": (2, 3)}),
        ((2, 3, 7, 6), (4, 3, 3, 2), {"padding": [(2, 1), (-1, 3)]}),
        ((2, 3, 7, 6), (4, 3, 3, 2), {"lhs_dilation": (2, 3)}),
        ((2, 3, 7, 6), (4, 3, 3, 2), {"rhs_dilation": (3, 2)}),
        ((2, 6, 7, 6), (4, 3, 3, 2), {"feature_group_count": 2}),
        ((4, 3, 7, 6), (6, 3, 3, 2), {"batch_group_count": 2}),
        (
            (2, 7, 6, 3),
            (3, 2, 3, 4),
            {"dimension_numbers": ("NHWC", "HWIO", "NHWC"), "padding": "SAME"},
        ),
        ((2, 3, 1, 6), (4, 3, 3, 2), {}),  # no position to put the window
        ((2, 3), (4, 3), {"window_strides": (), "padding": []}),
    ],
)
def test_conv_general_dilated(lhs, rhs, kwargs):
    # Small integers, so that JAX's own result is exact.
    rng = np.random.default_rng(3)
    lhs, rhs = (jnp.asarray(rng.integers(-9, 10, s), jnp.float32) for s in (lhs, rhs))
    kwargs = {"window_strides": (1, 1), "padding": [(0, 0)] * 2} | kwargs
    f = functools.partial(jax.lax.conv_general_dilated, **kwargs)

    def loss(x, y):
        return jnp.sum(f(x, y) ** 2)

    args = DoubleWord(lhs), DoubleWord(rhs)
    got = (quax.quaxify(f)(*args), *quax.quaxify(jax.grad(loss, (0, 1)))(*args))
    want = (f(lhs, rhs), *jax.grad(loss, (0, 1))(lhs, rhs))
    assert isinstance(quax.quaxify(f)(args[0], rhs), DoubleWord)
    # The kernel's gradient of an empty result is a plain array.
    for g, w in zip(map(DoubleWord.from_, got), want, strict=True):
        np.testing.assert_array_equal(g.hi, w)
        np.testing.assert_array_equal(g.lo, 0)


def test_vmap(dtype):
    rng = np.random.default_rng(4)
    x, y = random_dw(rng, 12, dtype), random_dw(rng, 6, dtype)

    def f(x, y):
        return jax.vmap(jnp.convolve)(x.reshape(2, 6), y.reshape(2, 3))

    dx, dy = to_dec(x).reshape(2, 6), to_dec(y).reshape(2, 3)
    want = [np.convolve(a, b) for a, b in zip(dx, dy, strict=True)]
    _close(quax.quaxify(f)(x, y), want, dtype)


def test_unsupported_option_raises():
    x = DoubleWord(jnp.ones(4))
    f = functools.partial(jnp.convolve, preferred_element_type=jnp.float32)
    with pytest.raises(NotImplementedError, match="preferred_element_type"):
        quax.quaxify(f)(x, x)
