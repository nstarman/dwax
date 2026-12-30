# Copyright (c) 2026, Nathaniel Starkman.
"""The total-order comparisons, and the `jnp` functions that search with them."""

import functools
import itertools
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import TOL, random_dw, to_dec


def _close(dtype):
    """Sorted values, most of which differ only in `lo`, and their Decimals."""
    u = float(jnp.finfo(dtype).eps) / 2
    hi = jnp.array([-2, 1, 1, 1, 1, 1, 3], dtype)
    lo = jnp.array([0, -0.4, -0.2, 0, 0, 0.4, 0], dtype) * u
    x = DoubleWord(hi, lo)
    return x, to_dec(x)


@pytest.mark.parametrize("jit", [jax.jit, lambda f: f], ids=["jit", "eager"])
@pytest.mark.parametrize("name", ["lt_to", "le_to", "eq_to"])
def test_total_order(name, jit, dtype):
    prim = getattr(jax.lax, f"{name}_p")
    f = jit(quax.quaxify(prim.bind))

    # Of values with `lo = 0`, the order of the floats. A zero `lo` has no sign.
    nan = jnp.array(jnp.nan, dtype)
    v = jnp.stack([-nan, *jnp.array([-jnp.inf, -1, -0.0, 0, 1, jnp.inf], dtype), nan])
    x, y = (a.ravel() for a in jnp.meshgrid(v, v))
    got = f(DoubleWord(x, jnp.zeros_like(x)), DoubleWord(y, -jnp.zeros_like(y)))
    np.testing.assert_array_equal(got, prim.bind(x, y))

    # Of finite values, the order of the sums.
    x, dec = _close(dtype)
    got = f(*(quax.quaxify(jnp.expand_dims)(x, axis=a) for a in (0, 1)))
    want = {"lt_to": dec < dec[:, None], "le_to": dec <= dec[:, None]}
    np.testing.assert_array_equal(got, want.get(name, dec == dec[:, None]))


@pytest.mark.parametrize("method", ["scan", "compare_all"])
@pytest.mark.parametrize("side", ["left", "right"])
def test_searchsorted(method, side, dtype):
    x, dec = _close(dtype)
    search = functools.partial(jnp.searchsorted, side=side, method=method)
    want = np.searchsorted(dec, dec, side=side)
    np.testing.assert_array_equal(jax.jit(quax.quaxify(search))(x, x), want)

    # NaNs come last and are equal, and so are the two zeros, as in JAX.
    a = jnp.array([-jnp.inf, -1, -0.0, 0, 0, 2, jnp.inf, jnp.nan, jnp.nan], dtype)
    v = jnp.array([-jnp.inf, -0.0, 0, 1, jnp.inf, jnp.nan, -jnp.nan], dtype)
    got = quax.quaxify(search)(DoubleWord(a), DoubleWord(v))
    np.testing.assert_array_equal(got, search(a, v))


def test_digitize_and_histogram(dtype):
    edges, dec = _close(dtype)
    x = random_dw(np.random.default_rng(0), 50, dtype)
    x = quax.quaxify(lambda *a: jnp.concat(a))(x, edges)
    values = to_dec(x)
    f = jax.jit(quax.quaxify(lambda x, e: (jnp.digitize(x, e), jnp.histogram(x, e)[0])))
    index, count = f(x, edges)
    np.testing.assert_array_equal(index, np.searchsorted(dec, values, side="right"))
    want = [sum(a <= v < b for v in values) for a, b in itertools.pairwise(dec)]
    want[-1] += 1  # the last bin has both its edges
    np.testing.assert_array_equal(count, want)


def test_histogram_with_the_edges_of_the_supported_page(dtype):
    u = jnp.finfo(dtype).eps / 2
    x = DoubleWord(jnp.ones(3, dtype), jnp.array([-0.4, 0, 0.4], dtype) * u)

    def f(x, n=3):
        a, b = jnp.min(x), jnp.max(x)
        edges = jnp.append(a + (b - a) * jnp.arange(n) / n, b)
        return jnp.histogram(x, edges)[0]

    np.testing.assert_array_equal(jax.jit(quax.quaxify(f))(x), [1, 1, 1])


def test_interp(dtype):
    rng = np.random.default_rng(1)
    x, xp, fp = (random_dw(rng, n, dtype) for n in (40, 8, 8))
    xp = quax.quaxify(jnp.sort)(xp)
    dx, dxp, dfp = map(to_dec, (x, xp, fp))
    end = np.searchsorted(dxp, dx, side="right").clip(1, 7)
    slope = (np.diff(dfp) / np.diff(dxp))[end - 1]
    inside = (dx >= dxp[0]) & (dx <= dxp[-1])
    # Constant beyond the ends.
    want = dfp[end - 1] + slope * (np.clip(dx, dxp[0], dxp[-1]) - dxp[end - 1])

    def close(got, want):
        err = max(abs(to_dec(got) - want))
        assert err < Decimal(TOL[dtype]) * 10 * max(abs(want))

    close(jax.jit(quax.quaxify(jnp.interp))(x, xp, fp), want)

    def loss(x, xp, fp):
        return jnp.sum(jnp.interp(x, xp, fp))

    close(jax.jit(quax.quaxify(jax.grad(loss)))(x, xp, fp), slope * inside)
    outside = jax.grad(lambda x: quax.quaxify(loss)(x, xp, fp).hi)
    close(jax.jit(outside)(x), slope * inside)
