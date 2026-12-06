# Copyright (c) 2026, Nathaniel Starkman.
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

from dwax import DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec


def test_vmap(dtype):
    rng = np.random.default_rng(0)
    x, y = random_dw(rng, 64, dtype), random_dw(rng, 64, dtype)
    out = jax.vmap(quax.quaxify(lambda a, b: a * b + a))(x, y)
    ref = [a * b + a for a, b in zip(to_dec(x), to_dec(y))]
    assert max_rel_err(out, ref) < TOL[dtype]


def test_grad_in_double_word(dtype):
    x = random_dw(np.random.default_rng(1), 64, dtype)
    g = jax.jit(quax.quaxify(jax.grad(lambda x: jnp.sum(x**3 + 2 * x * x))))(x)
    assert isinstance(g, DoubleWord)
    ref = [3 * v * v + 4 * v for v in to_dec(x)]
    assert max_rel_err(g, ref) < TOL[dtype]


def test_scan(dtype):
    x = random_dw(np.random.default_rng(2), 32, dtype)

    @jax.jit
    @quax.quaxify
    def cumsum(x):
        def body(c, v):
            c = c + v
            return c, c

        return jax.lax.scan(body, x[0] * 0, x)[1]

    d = to_dec(x)
    ref = np.cumsum(d)
    assert max_rel_err(cumsum(x), ref) < TOL[dtype]


def test_unsupported_primitive_raises(dtype):
    x = random_dw(np.random.default_rng(3), 4, dtype)
    with pytest.raises(RuntimeError, match="No dwax rule"):
        quax.quaxify(jnp.exp)(x)


def test_mixed_component_dtypes_promote():
    # Like JAX: float32 parts meet float64 parts, the float32 side widens.
    jax.config.update("jax_enable_x64", True)
    try:
        a = DoubleWord(jnp.ones(3, jnp.float32))
        b = DoubleWord(jnp.ones(3, jnp.float64))
        out = quax.quaxify(lambda a, b: a + b)(a, b)
        assert isinstance(out, DoubleWord)
        assert out.dtype == jnp.float64
    finally:
        jax.config.update("jax_enable_x64", False)
