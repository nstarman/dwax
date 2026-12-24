# Copyright (c) 2026, Nathaniel Starkman.
"""Sorting `DoubleWord`s: the order is that of ``hi + lo``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleInt, DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec


def _close_together(dtype, n=60):
    """Values that share a few `hi`, so that `lo` decides much of the order."""
    rng = np.random.default_rng(60)
    hi = jnp.asarray(rng.integers(1, 5, n), dtype)
    lo = rng.integers(-4, 5, n) * float(jnp.finfo(dtype).eps) ** 2
    return DoubleWord(hi, jnp.asarray(lo, dtype))


@pytest.mark.parametrize("descending", [False, True])
def test_sort_and_argsort(dtype, descending):
    x = _close_together(dtype)
    d = list(to_dec(x))

    @jax.jit
    @quax.quaxify
    def f(x):
        return (
            jnp.sort(x, descending=descending),
            jnp.argsort(x, descending=descending),
        )

    s, i = f(x)
    assert isinstance(s, DoubleWord)
    assert list(to_dec(s)) == sorted(d, reverse=descending)
    # Python's sort is stable, as jnp.argsort is.
    assert list(np.asarray(i)) == sorted(
        range(len(d)), key=d.__getitem__, reverse=descending
    )


@pytest.mark.parametrize("axis", [0, 1, -1, None])
def test_sort_axis(dtype, axis):
    x = quax.quaxify(lambda x: x.reshape(12, 5))(_close_together(dtype))
    s = jax.jit(quax.quaxify(lambda x: jnp.sort(x, axis=axis)))(x)
    want = to_dec(x).ravel() if axis is None else to_dec(x)
    np.testing.assert_array_equal(to_dec(s), np.sort(want, axis=axis or 0))


def test_sort_special_values_and_empty():
    x = jnp.asarray([2.0, np.nan, -np.inf, 0.0, -0.0, np.inf, -1.0], jnp.float32)
    for f in (jnp.sort, jnp.argsort):
        got = quax.quaxify(f)(DoubleWord(x))
        got = got.hi if isinstance(got, DoubleWord) else got
        np.testing.assert_array_equal(np.asarray(got), np.asarray(f(x)))
    empty = quax.quaxify(jnp.sort)(DoubleWord(jnp.zeros((0,), jnp.float32)))
    assert empty.shape == (0,)


def test_sort_several_operands(dtype):
    x = _close_together(dtype, 12)
    d = to_dec(x)
    ints = [2**40 + int(k) for k in np.random.default_rng(61).integers(0, 3, 12)]
    with jax.enable_x64(True):
        n = DoubleInt.from_numpy(np.array(ints))
        carried = quax.quaxify(lambda k, v: jax.lax.sort((k, v), num_keys=1))(x, n)
        keyed = quax.quaxify(lambda k, v: jax.lax.sort((v, k), num_keys=2))(x, n)
    order = sorted(range(12), key=d.__getitem__)
    assert list(to_dec(carried[0])) == [d[i] for i in order]
    assert [int(v) for v in carried[1].to_numpy()] == [ints[i] for i in order]
    order = sorted(range(12), key=lambda i: (ints[i], d[i]))
    assert [int(v) for v in keyed[0].to_numpy()] == [ints[i] for i in order]
    assert list(to_dec(keyed[1])) == [d[i] for i in order]


def test_sort_grad_and_vmap(dtype):
    x = random_dw(np.random.default_rng(62), 12, dtype)
    w = random_dw(np.random.default_rng(63), 12, dtype)

    def f(x, w):
        s = jax.vmap(jnp.sort)(x.reshape(3, 4))
        return jnp.sum(s.ravel() * w)

    order = np.argsort(to_dec(x).reshape(3, 4), axis=1)
    want = np.empty((3, 4), dtype=object)
    np.put_along_axis(want, order, to_dec(w).reshape(3, 4), axis=1)
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x, w)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x, w).hi))(x)
    for g in (inside, outside):
        assert list(to_dec(g)) == list(want.ravel())


def test_median_and_quantile(dtype):
    x = random_dw(np.random.default_rng(64), 9, dtype)
    d = np.sort(to_dec(x))
    f = quax.quaxify(lambda x: (jnp.median(x), jnp.quantile(x, 0.25)))
    for got, want in zip(f(x), (d[4], d[2]), strict=True):
        assert isinstance(got, DoubleWord)
        assert max_rel_err(got, np.array([want])) < TOL[dtype]
