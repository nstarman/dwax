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
        quax.quaxify(jnp.tanh)(x)


def test_mixed_component_dtypes_promote():
    # Like JAX: float32 parts meet float64 parts, the float32 side widens.
    jax.config.update("jax_enable_x64", True)
    try:
        a = DoubleWord(jnp.ones(3, jnp.float32))
        b = DoubleWord(jnp.ones(3, jnp.float64))
        out = quax.quaxify(lambda a, b: a + b)(a, b)
        assert isinstance(out, DoubleWord)
        assert out.component_dtype == jnp.float64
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


def test_jvp_of_a_jit_with_a_constant(dtype):
    # The tangent of a constant is a symbolic zero; JAX makes it a value with
    # the type's `vspace_zero`, which must be traced, not a `DW` of tracers.
    rng = np.random.default_rng(16)
    x, t = random_dw(rng, 9, dtype), random_dw(rng, 9, dtype)

    @jax.jit
    def f(x):
        return jnp.tril(x.reshape(3, 3)) * 2.0 + 1.0

    primal, tangent = jax.jvp(quax.quaxify(f), (x,), (t,))
    dx, dt = to_dec(x).reshape(3, 3), to_dec(t).reshape(3, 3)
    keep = np.tril(np.ones((3, 3), bool))
    assert max_rel_err(primal, np.where(keep, 2 * dx + 1, 1)) < TOL[dtype]
    got = to_dec(tangent)  # exact: 2 t, and 0 above the diagonal
    assert (got[~keep] == 0).all()
    assert all(g == 2 * r for g, r in zip(got[keep], dt[keep], strict=True))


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


def test_vmap_scan_carry(dtype):
    # `vmap` of a `scan` whose carry is a double word, both orders. The scan's
    # batching rule wants the carry mapped along axis 0 and compares it with
    # the carry's own spec (a `DWSpec`).
    x = random_dw(np.random.default_rng(8), 16, dtype)
    coeffs = (3, -2, 5, 1)

    def horner(x):
        def body(acc, c):
            return acc * x + c, None

        return jax.lax.scan(body, x * 0, jnp.asarray(coeffs, x.dtype))[0]

    ref = [((3 * v - 2) * v + 5) * v + 1 for v in to_dec(x)]

    outside = jax.vmap(
        quax.quaxify(horner), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=16
    )(x)
    assert max_rel_err(outside, ref) < TOL[dtype]
    inside = quax.quaxify(jax.vmap(horner))(x)
    assert max_rel_err(inside, ref) < TOL[dtype]


def test_vmap_scan_carry_from_plain_input():
    # A double word built from a mapped float32 input inside `quaxify`: the
    # scan's carry starts unmapped and becomes mapped.
    x = jnp.asarray(np.linspace(0.1, 0.9, 8), jnp.float32)
    zero = DoubleWord.from_numpy(np.float32(0))

    def f(v, zero):
        v = v + zero

        def body(acc, c):
            return acc * v + c, None

        return jax.lax.scan(body, v * 0, jnp.asarray([3, -2, 5, 1], jnp.float32))[0]

    out = jax.vmap(quax.quaxify(f), in_axes=(0, None), out_axes=dwax.MAPPED)(x, zero)
    xd = np.asarray(x, np.float64)
    np.testing.assert_allclose(
        out.to_numpy(np.float64), ((3 * xd - 2) * xd + 5) * xd + 1, rtol=1e-13
    )


def _ints(g):
    # quaxify(grad) of a sum of max is JAX's own rule: plain 0/1 arrays.
    return [int(v) for v in (to_dec(g) if isinstance(g, DoubleWord) else g)]


def test_max_min_derivatives_follow_the_winner(dtype):
    rng = np.random.default_rng(9)
    x = random_dw(rng, 32, dtype, lo=-1, hi=1)
    y = random_dw(rng, 32, dtype, lo=-1, hi=1)
    dx, dy = to_dec(x), to_dec(y)
    for fn, pick in ((jnp.maximum, max), (jnp.minimum, min)):
        ref_x = [1 if pick(a, b) == a else 0 for a, b in zip(dx, dy, strict=True)]

        def f(x, y, fn=fn):
            return jnp.sum(fn(x, y))

        outside = jax.grad(lambda x, y, f=f: quax.quaxify(f)(x, y).hi, (0, 1))(x, y)
        inside = quax.quaxify(jax.grad(f, (0, 1)))(x, y)
        _, tangent = jax.jvp(
            quax.quaxify(fn),
            (x, y),
            (DoubleWord(jnp.ones(32, dtype)), DoubleWord(jnp.zeros(32, dtype))),
        )
        for gx, gy in (outside, inside):
            assert _ints(gx) == ref_x
            assert _ints(gy) == [1 - r for r in ref_x]
        assert _ints(tangent) == ref_x
