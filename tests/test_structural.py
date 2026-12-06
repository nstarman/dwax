# Copyright (c) 2026, Nathaniel Starkman.
import jax
import jax.numpy as jnp
import numpy as np
import quax

from dwax import DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec


def test_shape_ops_are_exact(dtype):
    x = random_dw(np.random.default_rng(0), 24, dtype)
    d = to_dec(x)

    @jax.jit
    @quax.quaxify
    def f(x):
        y = x.reshape(2, 3, 4).transpose(2, 0, 1)[::-1, :, 1:]
        y = jnp.broadcast_to(y[:, None], (4, 5, 2, 2))
        return jnp.concatenate([y, y[:1]], axis=0).squeeze()

    out = f(x)
    y = d.reshape(2, 3, 4).transpose(2, 0, 1)[::-1, :, 1:]
    y = np.broadcast_to(y[:, None], (4, 5, 2, 2))
    ref = np.concatenate([y, y[:1]], axis=0).squeeze()
    assert isinstance(out, DoubleWord)
    assert np.array_equal(to_dec(out), ref)


def test_where(dtype):
    rng = np.random.default_rng(1)
    x = random_dw(rng, 50, dtype, lo=-1, hi=1)
    out = jax.jit(quax.quaxify(lambda x: jnp.where(x > 0, x, -2 * x)))(x)
    ref = [v if v > 0 else -2 * v for v in to_dec(x)]
    assert list(to_dec(out)) == ref


def test_dynamic_slice_and_update(dtype):
    x = random_dw(np.random.default_rng(2), 10, dtype)
    d = to_dec(x)

    @jax.jit
    @quax.quaxify
    def f(x, i):
        return jax.lax.dynamic_update_slice(
            x, jax.lax.dynamic_slice(x, (i,), (3,)), (0,)
        )

    out = f(x, 5)
    assert list(to_dec(out)) == [*d[5:8], *d[3:]]


def test_astype(dtype):
    x = random_dw(np.random.default_rng(3), 5, dtype)
    same = quax.quaxify(lambda x: x.astype(dtype))(x)
    assert isinstance(same, DoubleWord)
    as_int = quax.quaxify(lambda x: x.astype(jnp.int32))(x)
    assert np.array_equal(np.asarray(as_int), np.asarray(x.hi).astype(np.int32))


def test_stack(dtype):
    x = random_dw(np.random.default_rng(11), 8, dtype)
    out = quax.quaxify(lambda x: jnp.stack([x, 2 * x], axis=1))(x)
    assert isinstance(out, DoubleWord)
    assert out.shape == (8, 2)
    d = to_dec(x)
    ref = [[v, 2 * v] for v in d]
    assert max_rel_err(out, ref) < TOL[dtype]


def test_stop_gradient(dtype):
    x = random_dw(np.random.default_rng(12), 8, dtype)

    def f(x):
        return jnp.sum(x * jax.lax.stop_gradient(x))

    g = quax.quaxify(jax.grad(f))(x)
    assert max_rel_err(g, to_dec(x)) < TOL[dtype]
    g = jax.grad(lambda x: quax.quaxify(f)(x).hi)(x)
    assert max_rel_err(g, to_dec(x)) < TOL[dtype]
