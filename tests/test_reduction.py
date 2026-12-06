# Copyright (c) 2026, Nathaniel Starkman.
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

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
