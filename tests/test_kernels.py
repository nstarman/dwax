# Copyright (c) 2026, Nathaniel Starkman.
"""Pallas kernels, run on CPU through Pallas's interpreter.

Every test runs the same computation under the reference implementation and
under ``kernel_mode("pallas")`` and checks both against exact references.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

import dwax
from dwax import DoubleWord

from .conftest import max_rel_err, random_dw, to_dec

# Sequential accumulation in the kernels: bound grows like n * u**2.
KTOL = {jnp.float32: 1e-12, jnp.float64: 1e-29}


@pytest.fixture(params=["reference", "pallas"])
def mode(request):
    with dwax.kernel_mode(request.param):
        yield request.param


def _rs(x, shape):
    return DoubleWord(x.hi.reshape(shape), x.lo.reshape(shape))


def _abs_err(out, ref, absref):
    got = np.ravel(to_dec(out))
    return max(
        float(abs(g - r) / s)
        for g, r, s in zip(got, np.ravel(ref), np.ravel(absref), strict=True)
    )


@pytest.mark.parametrize(
    ("expr", "lshape", "rshape"),
    [
        ("ij,jk->ik", (5, 7), (7, 3)),  # smaller than one block: padding
        ("ij,jk->ik", (130, 140), (140, 9)),  # more than one block on M and K
        ("bij,bjk->bik", (2, 3, 5), (2, 5, 4)),  # batch dimension
        ("ij,kj->ki", (3, 6), (2, 6)),  # transposed operand, swapped output
        ("j,j->", (9,), (9,)),  # dot product
    ],
)
def test_matmul(dtype, mode, expr, lshape, rshape):
    rng = np.random.default_rng(0)
    a = _rs(random_dw(rng, int(np.prod(lshape)), dtype, lo=-1, hi=1), lshape)
    b = _rs(random_dw(rng, int(np.prod(rshape)), dtype, lo=-1, hi=1), rshape)
    out = jax.jit(quax.quaxify(lambda a, b: jnp.einsum(expr, a, b)))(a, b)
    assert isinstance(out, DoubleWord)
    da, db = to_dec(a), to_dec(b)
    ref = np.einsum(expr, da, db)
    absref = np.einsum(expr, np.abs(da), np.abs(db))
    assert _abs_err(out, ref, absref) < KTOL[dtype]


@pytest.mark.parametrize(
    ("shape", "axes"), [((1000,), (0,)), ((3, 300), (1,)), ((4, 5, 6), (0, 2))]
)
def test_sum(dtype, mode, shape, axes):
    x = random_dw(np.random.default_rng(1), int(np.prod(shape)), dtype, lo=-1, hi=10)
    x = _rs(x, shape)
    out = jax.jit(quax.quaxify(lambda x: jnp.sum(x, axis=axes)))(x)
    d = to_dec(x)
    assert max_rel_err(out, d.sum(axis=axes)) < KTOL[dtype]


def test_vmap_over_kernel(dtype, mode):
    rng = np.random.default_rng(2)
    a = _rs(random_dw(rng, 3 * 4 * 5, dtype), (3, 4, 5))
    b = _rs(random_dw(rng, 5 * 2, dtype), (5, 2))
    ref = np.einsum("bij,jk->bik", to_dec(a), to_dec(b))
    out = jax.vmap(
        quax.quaxify(lambda a, b: a @ b),
        in_axes=(dwax.MAPPED, None),
        out_axes=dwax.MAPPED,
        axis_size=3,
    )(a, b)
    assert max_rel_err(out, ref) < KTOL[dtype]
    out = quax.quaxify(jax.vmap(lambda a, b: a @ b, in_axes=(0, None)))(a, b)
    assert max_rel_err(out, ref) < KTOL[dtype]


def test_grad_quaxify_outside(dtype, mode):
    # grad inside quaxify: tangents are DoubleWords.
    rng = np.random.default_rng(3)
    a = _rs(random_dw(rng, 12, dtype), (3, 4))
    b = _rs(random_dw(rng, 8, dtype), (4, 2))
    g = jax.jit(quax.quaxify(jax.grad(lambda a, b: jnp.sum(a @ b))))(a, b)
    ref = np.broadcast_to(to_dec(b).sum(axis=1), (3, 4))
    assert max_rel_err(g, ref) < KTOL[dtype]


def test_grad_quaxify_inside(dtype, mode):
    # grad outside quaxify: the kernel's VJP runs in double words too.
    rng = np.random.default_rng(4)
    a = _rs(random_dw(rng, 12, dtype), (3, 4))
    b = _rs(random_dw(rng, 8, dtype), (4, 2))

    def loss(a, b):
        return quax.quaxify(lambda a, b: jnp.sum(a @ b))(a, b).hi

    g = jax.jit(jax.grad(loss))(a, b)
    assert isinstance(g, DoubleWord)
    ref = np.broadcast_to(to_dec(b).sum(axis=1), (3, 4))
    assert max_rel_err(g, ref) < KTOL[dtype]


def test_mode_validation():
    with pytest.raises(ValueError, match="unknown kernel mode"):
        dwax.set_kernel_mode("cuda")  # type: ignore[arg-type]
    assert dwax.get_kernel_mode() == "auto"
