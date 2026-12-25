# Copyright (c) 2026, Nathaniel Starkman.
"""Python operators on a `DoubleWord` outside `quax.quaxify`."""

import operator
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import max_rel_err, random_dw, to_dec

BINARY = [operator.add, operator.sub, operator.mul, operator.truediv]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("op", BINARY, ids=lambda f: f.__name__)
def test_binary_matches_quaxify(op, jit):
    rng = np.random.default_rng(0)
    x, y = random_dw(rng, 64, jnp.float32), random_dw(rng, 64, jnp.float32)
    f = jax.jit(op) if jit else op
    got = f(x, y)
    want = quax.quaxify(op)(x, y)
    assert isinstance(got, DoubleWord)
    np.testing.assert_array_equal(np.asarray(got.hi), np.asarray(want.hi))
    np.testing.assert_array_equal(np.asarray(got.lo), np.asarray(want.lo))


@pytest.mark.parametrize(
    "other",
    [3, 0.25, np.float32(0.25), np.ones(8, np.float32), jnp.ones(8, jnp.float32)],
    ids=["int", "float", "np-scalar", "np-array", "jax-array"],
)
@pytest.mark.parametrize("op", BINARY, ids=lambda f: f.__name__)
def test_mixed_operands_both_sides(op, other):
    x = random_dw(np.random.default_rng(1), 8, jnp.float32)
    xs = to_dec(x)
    o = [Decimal(float(v)) for v in np.broadcast_to(np.asarray(other, np.float64), 8)]
    for got, want in (
        (op(x, other), [op(a, b) for a, b in zip(xs, o, strict=True)]),
        (op(other, x), [op(b, a) for a, b in zip(xs, o, strict=True)]),
    ):
        assert isinstance(got, DoubleWord)
        assert max_rel_err(got, want) < 1e-13


def test_unary_power_matmul_and_comparisons():
    rng = np.random.default_rng(2)
    x = random_dw(rng, 8, jnp.float32)
    for got, f in ((-x, operator.neg), (+x, operator.pos), (abs(x), abs)):
        assert max_rel_err(got, [f(v) for v in to_dec(x)]) == 0
    assert max_rel_err(x**3, [v**3 for v in to_dec(x)]) < 1e-13
    assert max_rel_err(x @ x, [sum(v * v for v in to_dec(x))]) < 1e-13
    lt = x < 0.0
    assert isinstance(lt, jax.Array)
    np.testing.assert_array_equal(np.asarray(lt), [v < 0 for v in to_dec(x)])
    ge = x >= x  # noqa: PLR0124
    np.testing.assert_array_equal(np.asarray(ge), np.ones(8, bool))


def test_unsupported_operand_raises_type_error():
    x = DoubleWord(jnp.ones(2, jnp.float32))
    with pytest.raises(TypeError):
        x + "a"


@pytest.mark.parametrize("wrap", [lambda f: f, jax.jit, jax.vmap])
@pytest.mark.parametrize("op", [*BINARY, operator.lt, operator.ge])
def test_closure_inside_quaxify_raises(op, wrap):
    # The tracer hides a DoubleWord, lifted as if it were a plain array. The
    # comparisons used to go through, without its `lo`.
    one = jnp.ones(2, jnp.float32)
    x, y = DoubleWord(one, 1e-9 * one), DoubleWord(one[0], 2e-9 * one[0])
    for f in (lambda x: op(x, y), lambda x: op(y, x)):
        g = wrap(f)
        if wrap is jax.jit:
            g(one)  # now `quaxify` meets a cached jaxpr
        with pytest.raises(RuntimeError, match="No dwax rule"):
            quax.quaxify(g)(x)


def test_compare_built_inside_quaxify_raises():
    one = jnp.ones(2, jnp.float32)
    x, y = DoubleWord(one, 1e-9 * one), DoubleWord(one, 2e-9 * one)
    with pytest.raises(RuntimeError, match="No dwax rule"):
        quax.quaxify(lambda x: DoubleWord(x) < y)(x)


def test_closure_with_wider_components_raises():
    # Under x64 a hidden float64 pair used to be split like a plain float64.
    jax.config.update("jax_enable_x64", True)
    try:
        x, y = (DoubleWord(jnp.ones(2, t)) for t in (jnp.float64, jnp.float32))
        with pytest.raises(RuntimeError, match="No dwax rule"):
            quax.quaxify(lambda x: x * y)(x)
    finally:
        jax.config.update("jax_enable_x64", False)


def test_loop_without_quaxify():
    # An update step written with operators, carried through `scan`. Under
    # x64, so the Python constants reach dwax unrounded.
    def step(c, _):
        x, v = c
        v = v + (-0.5 * 1e-3) * x
        return (x + 1e-3 * v, v), None

    x0 = np.linspace(0.5, 1.5, 4)
    v0 = np.zeros(4)
    jax.config.update("jax_enable_x64", True)
    try:
        w = jax.jit(lambda x, v: jax.lax.scan(step, (x, v), length=100)[0][0])
        got = w(DoubleWord.from_numpy(x0), DoubleWord.from_numpy(v0))
        ref = np.asarray(w(jnp.asarray(x0), jnp.asarray(v0)))
    finally:
        jax.config.update("jax_enable_x64", False)
    assert isinstance(got, DoubleWord)
    assert np.max(np.abs(got.to_numpy() - ref) / np.abs(ref)) < 1e-13
