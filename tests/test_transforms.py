# Copyright (c) 2026, Nathaniel Starkman.
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

import dwax
from dwax import DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec


def test_vmap(dtype):
    rng = np.random.default_rng(0)
    x, y = random_dw(rng, 64, dtype), random_dw(rng, 64, dtype)
    ref = [a * b + a for a, b in zip(to_dec(x), to_dec(y))]

    def f(a, b):
        return a * b + a

    # vmap outside quaxify sees the double-word type: give it its mapping spec.
    out = jax.vmap(
        quax.quaxify(f), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=64
    )(x, y)
    assert max_rel_err(out, ref) < TOL[dtype]
    # vmap inside quaxify: ordinary axes.
    out = quax.quaxify(jax.vmap(f))(x, y)
    assert max_rel_err(out, ref) < TOL[dtype]


def test_grad_in_double_word(dtype):
    x = random_dw(np.random.default_rng(1), 64, dtype)
    g = jax.jit(quax.quaxify(jax.grad(lambda x: jnp.sum(x**3 + 2 * x * x))))(x)
    assert isinstance(g, DoubleWord)
    ref = [3 * v * v + 4 * v for v in to_dec(x)]
    assert max_rel_err(g, ref) < TOL[dtype]


@pytest.mark.xfail(
    reason=(
        "quax's scan rule traces the body on ShapeDtypeStruct slices of xs, which "
        "drops the double-word type; needs the quax fix that slices hijax types "
        "with their own leading-axis spec."
    ),
    strict=False,
)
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


def _cubic(x):
    return jnp.sum(x**3 + 2 * x * x)


def test_grad_both_orders_agree(dtype):
    # Gradients are double words either way, and taking grad outside quaxify
    # must not double-count the low word.
    x = random_dw(np.random.default_rng(4), 64, dtype)
    ref = [3 * v * v + 4 * v for v in to_dec(x)]

    inside = jax.jit(quax.quaxify(jax.grad(_cubic)))(x)
    outside = jax.jit(jax.grad(lambda x: quax.quaxify(_cubic)(x).hi))(x)

    for g in (inside, outside):
        assert isinstance(g, DoubleWord)
        assert max_rel_err(g, ref) < TOL[dtype]


def test_grad_through_matmul(dtype):
    rng = np.random.default_rng(5)
    a = quax.quaxify(jnp.reshape)(random_dw(rng, 12, dtype), (3, 4))
    b = quax.quaxify(jnp.reshape)(random_dw(rng, 8, dtype), (4, 2))
    ref = np.broadcast_to(to_dec(b).sum(axis=1), (3, 4))

    inside = quax.quaxify(jax.grad(lambda a, b: jnp.sum(a @ b)))(a, b)
    outside = jax.grad(lambda a, b: quax.quaxify(lambda a, b: jnp.sum(a @ b))(a, b).hi)(
        a, b
    )
    for g in (inside, outside):
        assert max_rel_err(g, ref) < TOL[dtype]


def test_jvp(dtype):
    rng = np.random.default_rng(6)
    x, t = random_dw(rng, 32, dtype), random_dw(rng, 32, dtype)

    primal, tangent = jax.jvp(quax.quaxify(lambda x: x * x * x), (x,), (t,))

    dx, dt = to_dec(x), to_dec(t)
    assert max_rel_err(primal, [v**3 for v in dx]) < TOL[dtype]
    assert max_rel_err(tangent, [3 * v * v * w for v, w in zip(dx, dt)]) < TOL[dtype]


def test_scan_carry(dtype):
    # A double-word carry, no scanned-over inputs: Horner's rule.
    x = random_dw(np.random.default_rng(7), 16, dtype)
    coeffs = (3, -2, 5, 1)

    @jax.jit
    @quax.quaxify
    def horner(x):
        def body(acc, c):
            return acc * x + c, None

        return jax.lax.scan(body, x * 0, jnp.asarray(coeffs, x.dtype))[0]

    ref = [((3 * v - 2) * v + 5) * v + 1 for v in to_dec(x)]
    assert max_rel_err(horner(x), ref) < TOL[dtype]
