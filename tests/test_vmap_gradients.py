# Copyright (c) 2026, Nathaniel Starkman.
"""Derivatives through a `jax.vmap` that is outside `quaxify`."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

import dwax
from dwax import DoubleWord

from .conftest import TOL, to_dec

INDEX = jnp.array([2, 0, 2])

# Functions of a 3-vector: one per rearranging primitive, and some whose
# batching rule or derivative goes through one.
OPS = {
    "index": lambda x: x[0],
    "slice": lambda x: x[0:2],
    "reshape": lambda x: x.reshape(3, 1),
    "transpose": lambda x: (x[:, None] * x).T,
    "broadcast": lambda x: x * jnp.ones((2, 3)),
    "rev": lambda x: x[::-1],
    "concat": lambda x: jnp.concat([x, 2 * x]),
    "stack": lambda x: jnp.stack([x, x * x]),
    "pad": lambda x: jax.lax.pad(x, x[1], [(1, 0, 1)]),
    "where": lambda x: jnp.where(x > 1, x, x * x),
    "dynamic_slice": lambda x: jax.lax.dynamic_index_in_dim(x, jnp.argmax(x)),
    "dynamic_update": lambda x: jax.lax.dynamic_update_slice(x, x[:1] * x[1], (2,)),
    "gather": lambda x: x[INDEX],
    "scatter_set": lambda x: x.at[INDEX].set(x[1]),
    "scatter_add": lambda x: x.at[INDEX].add(x),
    "sort": jnp.sort,
    "cumsum": jnp.cumsum,
    "max": jnp.max,
    "matmul": lambda x: (x[:, None] * x) @ x,
    "cholesky": lambda x: jnp.linalg.cholesky(jnp.diag(x) + 4 * np.eye(3) + 1),
    "det": lambda x: jnp.linalg.det(jnp.diag(x) + 4 * np.eye(3) + 1),
    # Squared, because `_loss` of the eigenvectors themselves is constant.
    "eigh": lambda x: jnp.linalg.eigh(jnp.diag(x) + 1)[1] ** 2,
    "eigvalsh": lambda x: jnp.linalg.eigvalsh(jnp.diag(x) + 1),
}

TRANSFORMS = {
    "grad_of_vmap": lambda f: jax.grad(lambda x: jnp.sum(jax.vmap(f)(x))),
    "vmap_of_grad": lambda f: jax.vmap(jax.grad(f)),
    "in_axes": lambda f: (
        lambda x: jax.grad(lambda y: jnp.sum(jax.vmap(f, in_axes=1)(y)))(x.T)
    ),
    "jacrev": lambda f: jax.jacrev(jax.vmap(f)),
    "jvp": lambda f: lambda x: jax.jvp(jax.vmap(f), (x,), (x[::-1],))[1],
    "nested": lambda f: jax.grad(
        lambda x: jnp.sum(jax.vmap(jax.vmap(f))(jnp.stack([x, x / 2])))
    ),
    "checkpoint": lambda f: jax.grad(lambda x: jnp.sum(jax.vmap(jax.checkpoint(f))(x))),
    "second": lambda f: jax.grad(
        lambda x: jnp.sum(jax.vmap(jax.grad(f))(x) * jnp.arange(3.0))
    ),
}


def _loss(op):
    """A nonlinear scalar function of `op`'s result, weighting each element."""

    def f(x):
        y = OPS[op](x)
        return jnp.sum(y * y * jnp.arange(1.0, 1 + y.size).reshape(y.shape))

    return f


# Float32 words present float64 when x64 is on, so they take their own path.
@pytest.mark.parametrize(
    ("op", "dtype"),
    [*((op, jnp.float64) for op in OPS), ("concat", jnp.float32), ("max", jnp.float32)],
)
def test_same_as_vmap_inside(op, dtype):
    # To double-word accuracy: batching must not round a cotangent to one word.
    f = _loss(op)
    axes = {"in_axes": dwax.MAPPED, "out_axes": dwax.MAPPED, "axis_size": 4}

    def total(x):
        return quax.quaxify(jnp.sum)(jax.vmap(quax.quaxify(f), **axes)(x)).hi

    rng = np.random.default_rng(4)
    hi = rng.uniform(0.5, 2.0, (4, 3)).astype(dtype)
    lo = rng.uniform(-0.2, 0.2, (4, 3)) * jnp.finfo(dtype).eps * hi
    with jax.enable_x64(True):
        x = DoubleWord.from_parts(hi, lo)
        got = to_dec(jax.jit(jax.grad(total))(x))
        want = to_dec(jax.jit(quax.quaxify(jax.vmap(jax.grad(f))))(x))
    assert np.abs(got - want).max() < 30 * TOL[dtype] * float(np.abs(want).max())


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("op", ["concat", "matmul"])
def test_same_as_plain_jax(op, transform):
    f, t = _loss(op), TRANSFORMS[transform]
    x = jnp.asarray(np.random.default_rng(2).uniform(0.5, 2.0, (2, 3)), jnp.float32)
    got = jax.jit(t(lambda x: quax.quaxify(f)(DoubleWord(x, 1e-9 * x)).hi))(x)
    np.testing.assert_allclose(got, jax.jit(t(f))(x), rtol=1e-5)


@pytest.mark.parametrize("axes", [(0, 1), (None, 1), (0, None)])
def test_mapped_and_unmapped_operands(axes):
    def f(x, m):
        return jnp.sum(jnp.where(m, x, x[0]) ** 2)

    x = jnp.arange(1.0, 7).reshape(2, 3) if axes[0] == 0 else jnp.arange(1.0, 4)
    m = jnp.array([[True, False], [False, True], [True, True]])
    m = m if axes[1] == 1 else m[:, 0]

    def total(f):
        return jax.grad(lambda x: jnp.sum(jax.vmap(f, axes)(x, m)))(x)

    got = total(lambda x, m: quax.quaxify(f)(DoubleWord(x), m).hi)
    np.testing.assert_allclose(got, total(f), rtol=1e-6)


@pytest.mark.parametrize(
    "join", [lambda y: y.hi + y.lo, lambda y: DoubleWord(y.hi, y.lo).hi]
)
def test_words_taken_apart_and_joined(join):
    # `hi` carries the whole derivative, and `lo` none, as in forward mode.
    x = jnp.array([0.3, 0.7])

    def f(x):
        return join(quax.quaxify(jnp.sin)(DoubleWord(x)))

    np.testing.assert_allclose(jax.grad(lambda x: f(x).sum())(x), jnp.cos(x), rtol=1e-6)
    np.testing.assert_allclose(jax.jvp(f, (x,), (x,))[1], x * jnp.cos(x), rtol=1e-6)
