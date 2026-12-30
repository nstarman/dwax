# Copyright (c) 2026, Nathaniel Starkman.
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
        return jnp.concat([y, y[:1]], axis=0).squeeze()

    out = f(x)
    y = d.reshape(2, 3, 4).transpose(2, 0, 1)[::-1, :, 1:]
    y = np.broadcast_to(y[:, None], (4, 5, 2, 2))
    ref = np.concatenate([y, y[:1]], axis=0).squeeze()
    assert isinstance(out, DoubleWord)
    assert np.array_equal(to_dec(out), ref)


def test_device_put(dtype):
    x = random_dw(np.random.default_rng(2), 5, dtype)
    n = jnp.arange(3)

    # One primitive with an operand per leaf, each with its own target.
    def f(x):
        d = jax.devices()[0]
        return jax.device_put((x, n, n), (d, d, None))

    for g in (quax.quaxify(f), jax.jit(quax.quaxify(f))):
        moved, *rest = g(x)
        assert list(to_dec(moved)) == list(to_dec(x))
        np.testing.assert_array_equal(rest, [n, n])
    moved, *rest = quax.quaxify(f)(x)
    committed = [v.committed for v in (moved.hi, moved.lo, *rest)]
    assert committed == [True, True, True, False]

    def loss(x):
        return jnp.sum(jax.device_put(x) ** 2)

    want = [2 * v for v in to_dec(x)]
    assert list(to_dec(quax.quaxify(jax.grad(loss))(x))) == want
    assert list(to_dec(jax.grad(lambda x: quax.quaxify(loss)(x).hi)(x))) == want
    out = quax.quaxify(jax.vmap(jax.device_put))(x)
    assert list(to_dec(out)) == list(to_dec(x))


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


def test_split_and_unstack(dtype):
    x = random_dw(np.random.default_rng(13), 24, dtype)
    d = to_dec(x).reshape(4, 6)

    @jax.jit
    @quax.quaxify
    def f(x):
        x = x.reshape(4, 6)
        return (*jnp.split(x, [1, 4], axis=1), *jnp.unstack(x, axis=0))

    out = f(x)
    ref = [d[:, :1], d[:, 1:4], d[:, 4:], *d]
    assert all(isinstance(o, DoubleWord) for o in out)
    assert all(np.array_equal(to_dec(o), r) for o, r in zip(out, ref, strict=True))


def test_grad_through_split_and_unstack(dtype):
    x = random_dw(np.random.default_rng(14), 6, dtype)

    def f(x):
        a, b = jnp.split(x, [2])
        u, v = jnp.unstack(b.reshape(2, 2), axis=1)
        return jnp.sum(a * a) + jnp.sum(u * v)

    d = to_dec(x)
    ref = [2 * d[0], 2 * d[1], d[3], d[2], d[5], d[4]]
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < TOL[dtype]


# ---------------------------------------------------------------------------
# Indexing with arrays: gather, scatter, scatter-add


def test_gather_is_exact(dtype):
    x = random_dw(np.random.default_rng(15), 24, dtype)
    d = to_dec(x).reshape(4, 6)
    i = jnp.asarray([3, 0, 0, -1])

    @jax.jit
    @quax.quaxify
    def f(x):
        x = x.reshape(4, 6)
        return x[i], x[:, i], x[i, i]

    for out, ref in zip(f(x), (d[i], d[:, i], d[i, i]), strict=True):
        assert isinstance(out, DoubleWord)
        assert np.array_equal(to_dec(out), ref)


def test_gather_fill(dtype):
    x = random_dw(np.random.default_rng(16), 5, dtype)
    i = jnp.asarray([1, 7])
    out = quax.quaxify(lambda x: x.at[i].get(mode="fill", fill_value=2.5))(x)
    assert list(to_dec(out)) == [to_dec(x)[1], Decimal("2.5")]
    nan = quax.quaxify(lambda x: x.at[i].get(mode="fill"))(x)
    assert np.isnan(float(nan.hi[1]))
    assert float(nan.lo[1]) == 0


def test_scatter_set(dtype):
    x = random_dw(np.random.default_rng(17), 6, dtype)
    d = to_dec(x)
    out = jax.jit(quax.quaxify(lambda x: x.at[jnp.asarray([4, 1])].set(x[:2])))(x)
    assert list(to_dec(out)) == [d[0], d[1], d[2], d[3], d[0], d[5]]
    # Repeated indices: both words come from the same update.
    dup = quax.quaxify(lambda x: jnp.zeros(2).at[jnp.asarray([1, 1, 1])].set(x[:3]))
    got = to_dec(dup(x))
    assert got[0] == 0
    assert got[1] in set(d[:3])


@pytest.mark.parametrize("unique", [False, True])
def test_scatter_add_and_segment_sum(dtype, unique):
    rng = np.random.default_rng(18)
    n, k = 1000, 7
    x = random_dw(rng, n, dtype, lo=-1e4, hi=1e4)
    seg = rng.integers(0, k, n) if not unique else rng.permutation(n)[:k]
    d = to_dec(x)
    if unique:
        out = jax.jit(quax.quaxify(lambda x: (2 * x).at[seg].add(x[:k])))(x)
        ref = 2 * d
        ref[seg] += d[:k]
    else:
        out = jax.jit(quax.quaxify(lambda x: jax.ops.segment_sum(x, seg, k)))(x)
        ref = [sum(d[seg == j]) for j in range(k)]
    assert isinstance(out, DoubleWord)
    assert max_rel_err(out, ref) < TOL[dtype] * 10


def test_scatter_add_drops_out_of_bounds(dtype):
    x = random_dw(np.random.default_rng(19), 4, dtype)
    d = to_dec(x)
    seg = jnp.asarray([0, 5, 0, 1])
    out = quax.quaxify(lambda x: jnp.zeros(2).at[seg].add(x, mode="drop"))(x)
    assert max_rel_err(out, [d[0] + d[2], d[3]]) < TOL[dtype]


def test_grad_through_indexing(dtype):
    x = random_dw(np.random.default_rng(20), 8, dtype)
    d = to_dec(x)
    seg = jnp.asarray([0, 1, 1, 2, 2, 2, 0, 1])
    pick = jnp.asarray([3, 3, 5])
    w = jnp.arange(1.0, 4.0, dtype=dtype)

    def f(x):
        return jnp.sum(w * jax.ops.segment_sum(x * x, seg, 3)) + jnp.sum(x[pick] ** 2)

    ref = [2 * v * (int(s) + 1) for v, s in zip(d, seg, strict=True)]
    ref[3] += 4 * d[3]
    ref[5] += 2 * d[5]
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < TOL[dtype]


def test_grad_of_out_of_bounds_index_matches_jax(dtype):
    # x[i] clamps an out-of-bounds index, and its gradient drops it.
    i = jnp.asarray([1, 7, -1, 1])

    def f(x):
        return jnp.sum(x[i] * x[i] * jnp.arange(1.0, 5.0, dtype=dtype))

    a = jnp.arange(4.0, dtype=dtype)
    want = np.asarray(jax.grad(f)(a))
    inside = quax.quaxify(jax.grad(f))(DoubleWord(a))
    outside = jax.grad(lambda x: quax.quaxify(f)(x).hi)(DoubleWord(a))
    for g in (inside, outside):
        np.testing.assert_array_equal(np.asarray(g.hi), want)


def test_grad_through_dynamic_slice_and_joins(dtype):
    x = random_dw(np.random.default_rng(22), 6, dtype)
    i = jnp.asarray(2)

    def f(x):
        a = jax.lax.dynamic_slice(x, (i,), (3,))
        b = jnp.concat([jnp.roll(x, 1), x[:2]])
        return jnp.sum(a * a) + x[i] * x[i] + jnp.sum(b * b)

    ref = [k * v for k, v in zip([4, 4, 6, 4, 4, 2], to_dec(x), strict=True)]
    inside = jax.jit(quax.quaxify(jax.grad(f)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < TOL[dtype]


def test_vmap_segment_sum(dtype):
    x = random_dw(np.random.default_rng(21), 12, dtype)
    d = to_dec(x).reshape(3, 4)
    seg = jnp.asarray([0, 1, 1, 0])
    f = jax.vmap(lambda r: jax.ops.segment_sum(r, seg, 2))
    out = jax.jit(quax.quaxify(lambda x: f(x.reshape(3, 4))))(x)
    ref = [[r[0] + r[3], r[1] + r[2]] for r in d]
    assert max_rel_err(out, ref) < TOL[dtype]
