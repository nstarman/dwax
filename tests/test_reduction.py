# Copyright (c) 2026, Nathaniel Starkman.
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec


@pytest.mark.parametrize("n", [1, 2, 7, 1000, 1025])
def test_sum(dtype, n):
    x = random_dw(np.random.default_rng(0), n, dtype, lo=-1, hi=1000)
    out = jax.jit(quax.quaxify(jnp.sum))(x)
    assert max_rel_err(out, [sum(to_dec(x))]) < TOL[dtype]


def test_sum_axes_and_mean(dtype):
    x = random_dw(np.random.default_rng(1), 60, dtype)
    shape = (3, 4, 5)
    out = jax.jit(quax.quaxify(lambda x: jnp.reshape(x, shape).sum(axis=(0, 2))))(x)
    d = to_dec(x).reshape(shape)
    assert max_rel_err(out, d.sum(axis=(0, 2))) < TOL[dtype]
    out = jax.jit(quax.quaxify(jnp.mean))(x)
    assert max_rel_err(out, [sum(to_dec(x)) / 60]) < TOL[dtype]


@pytest.mark.parametrize(
    ("expr", "lshape", "rshape"),
    [
        ("ij,jk->ik", (4, 7), (7, 3)),
        ("j,j->", (9,), (9,)),
        ("bij,bjk->bik", (2, 3, 5), (2, 5, 4)),
        ("ij,kj->ki", (3, 6), (2, 6)),
    ],
)
def test_einsum(dtype, expr, lshape, rshape):
    rng = np.random.default_rng(2)
    a = random_dw(rng, int(np.prod(lshape)), dtype, lo=-1, hi=1)
    b = random_dw(rng, int(np.prod(rshape)), dtype, lo=-1, hi=1)
    f = quax.quaxify(
        lambda a, b: jnp.einsum(expr, a.reshape(lshape), b.reshape(rshape))
    )
    out = jax.jit(f)(a, b)
    ref = np.einsum(expr, to_dec(a).reshape(lshape), to_dec(b).reshape(rshape))
    # Absolute error against the sum of |terms| (dot products can cancel).
    absref = np.einsum(
        expr, np.abs(to_dec(a).reshape(lshape)), np.abs(to_dec(b).reshape(rshape))
    )
    got = to_dec(out)
    err = max(
        float(abs(g - r) / s)
        for g, r, s in zip(np.ravel(got), np.ravel(ref), np.ravel(absref))
    )
    assert err < TOL[dtype]


def test_matmul_operator(dtype):
    rng = np.random.default_rng(3)
    x = random_dw(rng, 12, dtype)
    out = jax.jit(quax.quaxify(lambda x: x.reshape(3, 4) @ x.reshape(4, 3)))(x)
    d = to_dec(x)
    ref = d.reshape(3, 4) @ d.reshape(4, 3)
    assert max_rel_err(out, ref) < TOL[dtype]


@pytest.mark.parametrize("n", [1, 2, 7, 1000, 1025])
def test_max_min_are_exact(dtype, n):
    x = random_dw(np.random.default_rng(6), n, dtype, lo=-1, hi=1)
    d = list(to_dec(x))
    f = jax.jit(quax.quaxify(lambda x: (jnp.max(x), jnp.min(x))))
    hi, lo = f(x)
    assert to_dec(hi)[()] == max(d)
    assert to_dec(lo)[()] == min(d)
    i, j = jax.jit(quax.quaxify(lambda x: (jnp.argmax(x), jnp.argmin(x))))(x)
    assert int(i) == d.index(max(d))
    assert int(j) == d.index(min(d))


def test_max_tells_words_apart(dtype):
    # Equal hi, different lo: only the low word decides.
    one = jnp.ones(3, dtype)
    lo = jnp.asarray([0.0, 1.0, -1.0], dtype) * jnp.finfo(dtype).eps / 4
    x = DoubleWord.from_parts(one, lo)
    f = quax.quaxify(lambda x: (jnp.max(x), jnp.argmax(x), jnp.argmin(x)))
    m, i, j = f(x)
    assert float(m.lo) == float(lo[1])
    assert (int(i), int(j)) == (1, 2)


def test_max_axes_nan_and_grad(dtype):
    x = random_dw(np.random.default_rng(7), 60, dtype, lo=-1, hi=1)
    shape = (3, 4, 5)
    d = to_dec(x).reshape(shape)
    out = jax.jit(quax.quaxify(lambda x: jnp.max(x.reshape(shape), axis=(0, 2))))(x)
    assert np.array_equal(to_dec(out), d.max(axis=(0, 2)))
    am = quax.quaxify(lambda x: jnp.argmax(x.reshape(shape), axis=1))(x)
    assert np.array_equal(np.asarray(am), np.argmax(d, axis=1))
    # NaN propagates, and argmax points at the first NaN, as in jnp.
    y = quax.quaxify(lambda x: jnp.where(jnp.arange(60) == 3, jnp.nan, x))
    nan = quax.quaxify(lambda x: (jnp.max(y(x)), jnp.argmax(y(x))))(x)
    assert np.isnan(float(nan[0].hi))
    assert int(nan[1]) == 3
    # The gradient goes to the largest element, in double words either order.
    k = list(d.ravel()).index(max(d.ravel()))
    inside = jax.jit(quax.quaxify(jax.grad(lambda x: jnp.max(x) ** 2)))(x)
    outside = jax.jit(
        jax.grad(lambda x: quax.quaxify(lambda x: jnp.max(x) ** 2)(x).hi)
    )(x)
    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        got = to_dec(g)
        assert all(v == 0 for i, v in enumerate(got) if i != k)
        assert abs((got[k] - 2 * d.ravel()[k]) / got[k]) < TOL[dtype]


def _prefix(values, fn):
    out, acc = [], None
    for v in values:
        acc = v if acc is None else fn(acc, v)
        out.append(acc)
    return out


@pytest.mark.parametrize("n", [1, 2, 7, 1000, 1025])
def test_cumsum(dtype, n):
    x = random_dw(np.random.default_rng(8), n, dtype, lo=-1, hi=1000)
    d = list(to_dec(x))
    out = jax.jit(quax.quaxify(jnp.cumsum))(x)
    assert isinstance(out, DoubleWord)
    assert max_rel_err(out, _prefix(d, lambda a, b: a + b)) < TOL[dtype]


def test_cumulative_axes_reverse_and_exactness(dtype):
    x = random_dw(np.random.default_rng(9), 60, dtype, lo=-2, hi=2)
    d = to_dec(x).reshape(3, 4, 5)

    @jax.jit
    @quax.quaxify
    def f(x):
        x = x.reshape(3, 4, 5)
        return (
            jax.lax.cumsum(x, axis=1, reverse=True),
            jax.lax.cumprod(x, axis=2),
            jax.lax.cummax(x, axis=0),
            jax.lax.cummin(x, axis=2, reverse=True),
        )

    s, p, mx, mn = f(x)
    rev = lambda v, fn: _prefix(v[::-1], fn)[::-1]  # noqa: E731
    ref_s = np.array(
        [
            [rev(list(d[i, :, k]), lambda a, b: a + b) for k in range(5)]
            for i in range(3)
        ]
    ).transpose(0, 2, 1)
    ref_p = np.array(
        [
            [_prefix(list(d[i, j]), lambda a, b: a * b) for j in range(4)]
            for i in range(3)
        ]
    )
    ref_mx = np.array(
        [_prefix(list(d[:, j, k]), max) for j in range(4) for k in range(5)]
    ).T.reshape(3, 4, 5)
    ref_mn = np.array([[rev(list(d[i, j]), min) for j in range(4)] for i in range(3)])
    assert max_rel_err(s, ref_s) < TOL[dtype]
    assert max_rel_err(p, ref_p) < TOL[dtype]
    assert np.array_equal(to_dec(mx), ref_mx)
    assert np.array_equal(to_dec(mn), ref_mn)


def test_cumulative_grad(dtype):
    x = random_dw(np.random.default_rng(10), 9, dtype, lo=0.5, hi=2)
    d = list(to_dec(x))
    w = jnp.arange(1.0, 10.0, dtype=dtype)

    def f(x):
        return jnp.sum(w * jnp.cumsum(x))

    # d/dx_i sum_j w_j cumsum_j = sum_{j >= i} w_j
    ref = [sum(range(i + 1, 10)) for i in range(9)]
    # Inside quaxify the gradient does not depend on x: a plain array.
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x)
    assert np.array_equal(np.asarray(inside), ref)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    assert isinstance(outside, DoubleWord)
    assert max_rel_err(outside, ref) < TOL[dtype]

    # cummax: each output's tangent comes from its running maximum.
    def h(x):
        return jnp.sum(w * jax.lax.cummax(x))

    g = jax.jit(jax.grad(lambda x: quax.quaxify(h)(x).hi))(x)
    best = [max(range(j + 1), key=lambda i: d[i]) for j in range(9)]
    ref = [sum(j + 1 for j in range(9) if best[j] == i) for i in range(9)]
    assert [int(v) for v in to_dec(g)] == ref
