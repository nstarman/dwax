# Copyright (c) 2026, Nathaniel Starkman.
"""Scatter with a combiner on both types: ``.at[].add``, ``.mul``, ``.max``, ..."""

import operator
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleInt, DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec

# method of `x.at[i]`, the operation, and whether it is exact on a DoubleWord
OPS = {
    "add": (operator.add, False),
    "subtract": (operator.sub, False),
    "multiply": (operator.mul, False),
    "max": (max, True),
    "min": (min, True),
}
INDEX = [2, 0, 2, 5, 2, 0]  # repeats, and rows 1, 3 and 4 untouched


def _apply(ref, idx, upd, fn):
    ref = ref.copy()
    for i, u in zip(idx, upd, strict=True):
        if 0 <= i < len(ref):
            ref[i] = fn(ref[i], u)
    return ref


@pytest.mark.parametrize("method", list(OPS))
@pytest.mark.parametrize("unique", [False, True])
def test_doubleword(dtype, method, unique):
    fn, exact = OPS[method]
    idx = [4, 1, 0] if unique else INDEX
    rng = np.random.default_rng(1)
    x = random_dw(rng, 6, dtype, -2.0, 2.0)
    u = random_dw(rng, len(idx), dtype, -2.0, 2.0)

    @jax.jit
    @quax.quaxify
    def f(x, u):
        return getattr(x.at[jnp.asarray(idx)], method)(u, unique_indices=unique)

    out = f(x, u)
    assert isinstance(out, DoubleWord)
    ref = _apply(to_dec(x), idx, to_dec(u), fn)
    if exact:
        assert list(to_dec(out)) == list(ref)
    else:
        assert max_rel_err(out, ref) < TOL[dtype] * 10
    untouched = sorted(set(range(6)) - set(idx))
    assert list(to_dec(out)[untouched]) == list(to_dec(x)[untouched])


@pytest.mark.parametrize("method", list(OPS))
def test_doubleword_mixed_operands(dtype, method):
    # A plain operand or a plain update, a scalar index, windows, and drops.
    fn, _ = OPS[method]
    x = random_dw(np.random.default_rng(2), 6, dtype)
    d = to_dec(x)
    plain = jnp.asarray([1.0, 3.0, 0.5, 0.25, 1.5, 2.0], dtype)
    p = to_dec(DoubleWord(plain))

    @quax.quaxify
    def f(x):
        return (
            getattr(plain.at[jnp.asarray(INDEX)], method)(x),
            getattr(x.at[jnp.asarray(INDEX)], method)(plain),
            getattr(x.at[1], method)(3.0),
            getattr(x.reshape(3, 2).at[jnp.asarray([1, 1])], method)(x[:2]),
            getattr(x.at[jnp.asarray([7, 0])], method)(x[:2], mode="drop"),
        )

    outs = f(x)
    row = d.reshape(3, 2).copy()
    for _ in range(2):
        row[1] = [fn(a, b) for a, b in zip(row[1], d[:2], strict=True)]
    refs = [
        _apply(p, INDEX, d, fn),
        _apply(d, INDEX, p, fn),
        _apply(d, [1], [3], fn),
        row,
        _apply(d, [7, 0], d[:2], fn),
    ]
    for out, ref in zip(outs, refs, strict=True):
        assert isinstance(out, DoubleWord)
        err = np.abs(to_dec(out).ravel() - np.asarray(ref, dtype=object).ravel())
        assert float(err.max()) < TOL[dtype] * 10


def test_doubleword_special_values():
    inf, nan = np.inf, np.nan
    x = jnp.asarray([1.0, inf, -inf, nan, 2.0], jnp.float32)
    u = jnp.asarray([nan, 1.0, 5.0, 1.0, inf], jnp.float32)
    i = jnp.arange(5)
    for method in OPS:

        def f(x, u, method=method):
            return getattr(x.at[i], method)(u)

        got = quax.quaxify(f)(DoubleWord(x), DoubleWord(u))
        np.testing.assert_array_equal(np.asarray(got.hi), np.asarray(f(x, u)))
        np.testing.assert_array_equal(np.asarray(got.lo), 0)


def test_doubleword_segment_reductions(dtype):
    rng = np.random.default_rng(3)
    x = random_dw(rng, 200, dtype, 0.8, 1.25)
    seg = rng.integers(0, 5, 200)
    d = to_dec(x)
    for f, ref in (
        (jax.ops.segment_prod, np.prod),
        (jax.ops.segment_max, np.max),
        (jax.ops.segment_min, np.min),
    ):
        out = jax.jit(quax.quaxify(lambda x, f=f: f(x, jnp.asarray(seg), 5)))(x)
        assert max_rel_err(out, [ref(d[seg == j]) for j in range(5)]) < TOL[dtype] * 50


@pytest.mark.parametrize("method", ["multiply", "max", "min", "subtract"])
def test_doubleword_grad(dtype, method):
    # Distinct indices, where JAX defines every one of these gradients.
    x = DoubleWord.from_numpy(np.array([1.1, 2.2, 3.3]), dtype)
    u = DoubleWord.from_numpy(np.array([2.7, 0.4]), dtype)
    i = jnp.asarray([0, 2])

    def f(x, u):
        w = jnp.asarray([1.0, 2.0, 4.0], dtype)
        return jnp.sum(w * getattr(x.at[i], method)(u, unique_indices=True))

    dx, du = to_dec(x), to_dec(u)
    want_x, want_u = {
        "multiply": ([du[0], 2, 4 * du[1]], [dx[0], 4 * dx[2]]),
        "max": ([0, 2, 4], [1, 0]),
        "min": ([1, 2, 0], [0, 4]),
        "subtract": ([1, 2, 4], [-1, -4]),
    }[method]
    inside = jax.jit(quax.quaxify(jax.grad(f, (0, 1))))(x, u)
    outside = jax.jit(jax.grad(lambda x, u: quax.quaxify(f)(x, u).hi, (0, 1)))(x, u)
    for gx, gu in (inside, outside):
        for g, want in ((gx, want_x), (gu, want_u)):
            if method == "multiply":
                assert isinstance(g, DoubleWord)
            else:  # does not depend on x or u, so JAX's rules keep it plain
                g = g if isinstance(g, DoubleWord) else DoubleWord(g)  # noqa: PLW2901
            err = np.abs(to_dec(g) - np.asarray(want, dtype=object))
            assert float(err.max()) < TOL[dtype]


def test_doubleword_vmap(dtype):
    x = random_dw(np.random.default_rng(4), 12, dtype)
    d = to_dec(x).reshape(3, 4)
    i = jnp.asarray([1, 1, 3, 0])

    @jax.jit
    @quax.quaxify
    def f(x):
        x = x.reshape(3, 4)
        return jax.vmap(lambda r: r.at[i].multiply(r))(x)

    ref = [_apply(r, [1, 1, 3, 0], r, operator.mul) for r in d]
    assert max_rel_err(f(x), ref) < TOL[dtype]


# ---------------------------------------------------------------------------
# DoubleInt


def _wrap(v, bits):
    return (v + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))


@pytest.mark.parametrize("comp", ["int8", "int16", "int32"])
@pytest.mark.parametrize("method", list(OPS))
@pytest.mark.parametrize("unique", [False, True])
@pytest.mark.parametrize("x64", [False, True])
def test_doubleint(comp, method, unique, x64):
    fn, _ = OPS[method]
    bits = 2 * jnp.dtype(comp).itemsize * 8
    top = 1 << (bits - 1)
    idx = [4, 1, 0] if unique else INDEX
    rng = np.random.default_rng(5)
    a = np.array(rng.integers(-top, top - 1, 6), dtype=object)
    b = np.array(rng.integers(-top, top - 1, len(idx)), dtype=object)

    def wrapped(p, q):
        return _wrap(fn(int(p), int(q)), bits)

    with jax.enable_x64(x64):
        x, u = (DoubleInt.from_numpy(v, jnp.dtype(comp)) for v in (a, b))

        @jax.jit
        @quax.quaxify
        def f(x, u):
            return getattr(x.at[jnp.asarray(idx)], method)(u, unique_indices=unique)

        out = f(x, u)
        assert isinstance(out, DoubleInt)
        assert [int(v) for v in out.to_numpy()] == list(_apply(a, idx, b, wrapped))


def test_doubleint_mixed_operands():
    big = 2**40 + 3
    x = DoubleInt.from_numpy(np.array([big, -big, 7]))
    i = DoubleInt.from_numpy(np.array([1, 1, 2]))

    @quax.quaxify
    def f(x, i):
        plain = jnp.asarray([1, 2, 3], x.dtype)
        return (
            x.at[0].add(1),
            plain.at[i].add(x),  # a DoubleInt index as well
            x.at[i].multiply(plain),
            plain.at[i].max(plain),  # only the index is a DoubleInt
            jax.ops.segment_sum(x, jnp.asarray([0, 1, 0]), 2),
        )

    a, b, c, d, e = f(x, i)
    assert list(a.to_numpy()) == [big + 1, -big, 7]
    assert list(b.to_numpy()) == [1, 2, 10]
    assert list(c.to_numpy()) == [big, -2 * big, 21]
    assert list(np.asarray(d)) == [1, 2, 3]
    assert list(e.to_numpy()) == [big + 7, -big]


def test_doubleint_matches_int64_with_windows():
    rng = np.random.default_rng(6)
    a = rng.integers(-(2**62), 2**62, (5, 3))
    b = rng.integers(-(2**62), 2**62, (4, 3))
    idx = np.array([3, 3, 9, 0])  # 9 is out of bounds: dropped

    def f(x, u):
        return x.at[idx].add(u, mode="drop")

    with jax.enable_x64(True):
        want = np.asarray(f(jnp.asarray(a), jnp.asarray(b)))
    got = quax.quaxify(f)(DoubleInt.from_numpy(a), DoubleInt.from_numpy(b))
    np.testing.assert_array_equal(got.to_numpy(), want)


# ---------------------------------------------------------------------------
# .at[].apply


@pytest.mark.parametrize(
    "idx",
    [1, slice(1, 4), [4, 0], [1, 3, 1, 1, 0], [-1, 9]],
    ids=["scalar", "slice", "distinct", "repeated", "out-of-bounds"],
)
def test_apply(dtype, idx):
    x = random_dw(np.random.default_rng(7), 6, dtype)
    at = jnp.asarray(idx) if isinstance(idx, list) else idx

    def f(v):
        return v * v + 0.25

    got = jax.jit(quax.quaxify(lambda x: x.at[at].apply(f)))(x)
    assert isinstance(got, DoubleWord)
    # An index that appears n times has `f` applied n times, as in JAX.
    want = to_dec(x)
    if idx == [-1, 9]:
        idx = [5]
    for i in np.atleast_1d(np.arange(6)[idx]):
        want[i] = want[i] * want[i] + Decimal("0.25")
    assert max_rel_err(got, want) < TOL[dtype]
    plain = x.hi.at[at].apply(f)
    np.testing.assert_allclose(np.asarray(got.hi), np.asarray(plain), rtol=1e-6)


def test_apply_windows_and_constant_result(dtype):
    x = random_dw(np.random.default_rng(8), 6, dtype)
    d = to_dec(x).reshape(2, 3)

    @quax.quaxify
    def f(x):
        x = x.reshape(2, 3)
        rows = jnp.asarray([1, 1])
        return (
            x.at[rows].apply(lambda v: 2 * v),
            x.at[rows, 0].apply(jnp.zeros_like),
            x.at[jnp.zeros(0, jnp.int32)].apply(jnp.exp),
        )

    twice, zeroed, same = f(x)
    assert list(to_dec(twice).ravel()) == [*d[0], *(4 * d[1])]
    assert list(to_dec(zeroed).ravel()) == [*d[0], 0, *d[1, 1:]]
    assert list(to_dec(same).ravel()) == list(d.ravel())


def test_apply_grad_and_vmap(dtype):
    x = random_dw(np.random.default_rng(9), 4, dtype)
    d = to_dec(x)

    def total(x):
        return jnp.sum(x.at[1:3].apply(jnp.square))

    # JAX itself has no derivative for `.apply`; dwax's outside `quaxify` does.
    g = jax.grad(lambda x: quax.quaxify(total)(x).hi)(x)
    assert max_rel_err(g, [1, 2 * d[1], 2 * d[2], 1]) < TOL[dtype]
    with pytest.raises(NotImplementedError, match="scatter_apply"):
        quax.quaxify(jax.grad(total))(x)

    def each(x, i):
        return x.at[i].apply(jnp.square)

    rows = quax.quaxify(jax.vmap(each, (None, 0)))(x, jnp.arange(4))
    want = [[v * v if i == j else v for i, v in enumerate(d)] for j in range(4)]
    assert max_rel_err(rows, np.array(want, dtype=object)) < TOL[dtype]


def test_doubleint_apply():
    big = 2**40 + 3
    x = DoubleInt.from_numpy(np.array([big, -big, 7]))

    @quax.quaxify
    def f(x):
        return (
            x.at[0].apply(lambda v: v + 1),
            x.at[jnp.asarray([1, 1, 2])].apply(lambda v: 3 * v - 1),
        )

    a, b = f(x)
    assert list(a.to_numpy()) == [big + 1, -big, 7]
    assert list(b.to_numpy()) == [big, 3 * (-3 * big - 1) - 1, 20]
