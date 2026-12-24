# Copyright (c) 2026, Nathaniel Starkman.
import equinox as eqx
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
        quax.quaxify(jax.scipy.special.i0e)(x)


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


def _plain_start_loops():
    """Loops that sum `x` from a plain zero, and one that nests two."""

    def add(c, v):
        return c + v, None

    def nested(x):
        def outer(c, _):
            return jax.lax.scan(add, c, x)[0], None

        return jax.lax.scan(outer, 0.0, length=1)[0]

    def swapped(x):  # `a` turns double-word only once `b` has
        def body(ab, v):
            a, b = ab
            return (b, a + v), None

        a, b = jax.lax.scan(body, (0.0, 0.0), x)[0]
        return a + b

    return {
        "scan": lambda x: jax.lax.scan(add, jnp.zeros((), x.dtype), x)[0],
        "scan-ys": lambda x: jax.lax.scan(lambda c, v: (c + v, c + v), 0.0, x)[1][-1],
        "scan-const": lambda x: jnp.sum(
            jax.lax.scan(lambda c, _: (c + x, None), jnp.zeros_like(x), length=1)[0]
        ),
        "scan-nested": nested,
        "scan-swapped": swapped,
        "fori": lambda x: jax.lax.fori_loop(0, x.size, lambda i, c: c + x[i], 0.0),
        "while": lambda x: jax.lax.while_loop(
            lambda s: s[0] < x.size, lambda s: (s[0] + 1, s[1] + x[s[0]]), (0, 0.0)
        )[1],
    }


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("name", _plain_start_loops())
def test_loop_carry_that_starts_plain(dtype, name, jit):
    # The carry is one array going in and two coming out. This gave float32
    # accuracy, with `hi` and `lo` of different shapes.
    x = random_dw(np.random.default_rng(30), 6, dtype)
    f = quax.quaxify(_plain_start_loops()[name])
    out = (jax.jit(f) if jit else f)(x)
    assert isinstance(out, DoubleWord)
    assert out.hi.shape == out.lo.shape == ()
    assert max_rel_err(out, [sum(to_dec(x))]) < TOL[dtype]


def test_loop_carry_widens_with_the_body():
    # float32 words come back first, float64 words once the other carry has.
    with jax.enable_x64(True):
        x = DoubleWord.from_numpy(np.float64(0.1), jnp.float32)
        y = DoubleWord.from_numpy(np.float64(0.2), jnp.float64)

        out = quax.quaxify(
            lambda x, y: jax.lax.scan(
                lambda ab, _: ((x + ab[1], y + 0 * ab[1]), None), (0.0, 0.0), length=3
            )[0][0]
        )(x, y)
        assert out.component_dtype == jnp.float64
        assert max_rel_err(out, [to_dec(x).item() + to_dec(y).item()]) < 1e-30


def test_loop_carry_that_stays_plain():
    x = random_dw(np.random.default_rng(31), 5, jnp.float32)

    def step(c, v):
        return (c[0] + 1.0, c[1] + v), None

    count, total = quax.quaxify(lambda x: jax.lax.scan(step, (0.0, 0.0), x)[0])(x)
    assert isinstance(count, jax.Array)
    assert count == 5
    assert isinstance(total, DoubleWord)


def test_vmap_of_a_loop_carry_that_starts_plain(dtype):
    x = random_dw(np.random.default_rng(32), 12, dtype)
    ref = to_dec(x).reshape(3, 4).sum(axis=1)

    def f(x):
        return jax.vmap(_plain_start_loops()["scan"])(x.reshape(3, 4))

    assert max_rel_err(quax.quaxify(f)(x), ref) < TOL[dtype]
    outside = jax.vmap(
        quax.quaxify(_plain_start_loops()["fori"]),
        in_axes=dwax.MAPPED,
        out_axes=dwax.MAPPED,
        axis_size=3,
    )(quax.quaxify(lambda x: x.reshape(3, 4))(x))
    assert max_rel_err(outside, ref) < TOL[dtype]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_grad_through_a_loop(dtype, jit):
    # JAX starts the cotangents of a scan from plain zeros.
    x = random_dw(np.random.default_rng(33), 5, dtype)
    d = to_dec(x)
    prod = np.prod(d)

    def product(x):
        return jax.lax.scan(lambda c, v: (c * v, None), x[0] * 0 + 1, x)[0]

    def squares(x):
        return jax.lax.scan(lambda c, v: (c + v * v, None), 0.0, x)[0]

    def closed_over(x):
        return jax.lax.fori_loop(0, 3, lambda i, c: c * x[i], x[4] * 1)

    p3 = d[0] * d[1] * d[2]
    refs = {
        product: [prod / v for v in d],
        squares: [2 * v for v in d],
        closed_over: [*(d[4] * p3 / v for v in d[:3]), None, p3],
    }
    for f, ref in refs.items():
        g = quax.quaxify(jax.grad(f))
        out = to_dec((jax.jit(g) if jit else g)(x))
        for got, want in zip(out, ref, strict=True):
            if want is None:
                assert got == 0
            else:
                assert abs((got - want) / want) < TOL[dtype]


def _many_ops(x):
    """Reach the transpose of every kind of linear step in a tangent program."""
    m = jnp.reshape(x, (2, 3))
    y = jnp.where(x > 1, x * x, jnp.sin(x)) - x / (1 + x)
    y = y.at[jnp.array([0, 0])].add(-x[:2])
    return jnp.sum((m @ m.T) ** 2) + jnp.sum(jnp.cumsum(y) * x[::-1]) + x[1] ** 3


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_checkpoint(dtype, jit):
    # `jax.checkpoint` transposes the tangent program itself, not by our vjp rules.
    x = random_dw(np.random.default_rng(40), 6, dtype)
    ref = to_dec(quax.quaxify(jax.grad(_many_ops))(x))
    remat = jax.checkpoint(_many_ops)

    inside = quax.quaxify(jax.grad(remat))
    outside = jax.grad(lambda x: quax.quaxify(remat)(x).hi)
    for g in (inside, outside):
        out = (jax.jit(g) if jit else g)(x)
        assert isinstance(out, DoubleWord)
        assert max_rel_err(out, ref) < TOL[dtype]


@pytest.mark.skipif(
    jax.__version_info__ < (0, 12, 1),
    reason="before 0.12.1, jax.checkpoint itself drops a hijax type",
)
def test_checkpoint_outside_quaxify(dtype):
    x = random_dw(np.random.default_rng(41), 6, dtype)
    ref = to_dec(quax.quaxify(jax.grad(_many_ops))(x))
    f = jax.checkpoint(lambda x: quax.quaxify(_many_ops)(x).hi)
    for g in (jax.grad(f), jax.jit(jax.grad(f))):
        assert max_rel_err(g(x), ref) < TOL[dtype]


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
def test_jacobian_inside_quaxify(dtype, jac, remat):
    x = random_dw(np.random.default_rng(42), 5, dtype)

    def f(x):
        return x**2 * x[0]

    out = jax.jit(quax.quaxify(jac(jax.checkpoint(f) if remat else f)))(x)
    d = to_dec(x)
    ref = np.diag(2 * d * d[0])
    ref[:, 0] += d**2
    assert out.shape == (5, 5)
    err = np.abs(to_dec(out) - ref)
    assert np.max(err) < 10 * TOL[dtype]


def test_hessian_inside_quaxify(dtype):
    x = random_dw(np.random.default_rng(43), 5, dtype)
    out = quax.quaxify(jax.hessian(lambda x: jnp.sum(x) ** 3))(x)
    assert out.shape == (5, 5)
    assert max_rel_err(out, np.full((5, 5), 6 * sum(to_dec(x)))) < TOL[dtype]


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
@pytest.mark.parametrize("transform", [jax.jacfwd, jax.jacrev, jax.hessian])
def test_jacobian_of_a_function_that_uses_a_doubleword(transform, remat):
    if transform is not jax.jacrev and jax.__version_info__ < (0, 12, 2):
        pytest.skip("before 0.12.2, jacfwd rejects a hijax primitive's primal output")
    # Plain arrays in and out, double words in between.
    x = random_dw(np.random.default_rng(44), 6, jnp.float32).hi

    def f(v):
        return quax.quaxify(_many_ops)(DoubleWord(v)).hi

    out = jax.jit(transform(jax.checkpoint(f) if remat else f))(x)
    ref = transform(_many_ops)(x)
    np.testing.assert_allclose(out, ref, rtol=5e-5, atol=1e-4)


def test_jacobian_keeps_precision_with_a_doubleword_seed(dtype):
    # jacfwd's tangents are plain arrays until they meet a DoubleWord, so
    # `mean` rounds 1/n to the component dtype unless `one` lifts them first.
    x = random_dw(np.random.default_rng(45), 6, dtype)
    one = DoubleWord(jnp.ones((), dtype))
    out = quax.quaxify(lambda x, one: jax.jacfwd(lambda x: jnp.mean(x * one) ** 2)(x))(
        x, one
    )
    d = to_dec(x)
    assert max_rel_err(out, [2 * (sum(d) / 6) / 6] * 6) < TOL[dtype]


def test_grad_of_cond_outside_quaxify(dtype):
    # JAX fills the residuals of the branch not taken with empty values.
    x = random_dw(np.random.default_rng(46), 4, dtype)

    def f(x):
        return jax.lax.cond(x[0] > 0, lambda x: jnp.sum(x**2), jnp.sum, x)

    out = jax.jit(jax.grad(lambda x: quax.quaxify(f)(x).hi))(x)
    assert max_rel_err(out, 2 * to_dec(x)) < TOL[dtype]


def test_filter_jit(dtype):
    x = random_dw(np.random.default_rng(47), 4, dtype)
    ref = to_dec(x) ** 2
    traces = []

    @quax.quaxify
    @eqx.filter_jit
    def f(x):
        traces.append(None)
        return x * x

    assert max_rel_err(f(x), ref) < TOL[dtype]
    assert max_rel_err(f(x), ref) < TOL[dtype]
    assert len(traces) == 1  # compiled once: `x` is not static


def test_filter_jit_outside_quaxify_says_what_to_do():
    x = DoubleWord(jnp.ones(3, jnp.float32))
    with pytest.raises(ValueError, match=r"quaxify\(eqx.filter_jit\(f\)\)"):
        eqx.filter_jit(quax.quaxify(lambda x: x * x))(x)


def test_vmap_of_a_result_that_does_not_depend_on_the_mapped_input(dtype):
    x = random_dw(np.random.default_rng(48), 4, dtype)
    c = DoubleWord(jnp.ones((), dtype))

    def scan(v, c):
        return jax.lax.scan(lambda _a, _b: (c * 2, None), v, length=3)[0]

    for f in (lambda v, c: c * 2, scan):
        out = jax.vmap(
            quax.quaxify(f),
            in_axes=(dwax.MAPPED, None),
            out_axes=dwax.MAPPED,
            axis_size=4,
        )(x, c)
        assert _ints(out) == [2] * 4


@pytest.mark.parametrize("jac", [jax.jacfwd, jax.jacrev])
def test_jacobian_of_a_loop(dtype, jac):
    x = random_dw(np.random.default_rng(50), 4, dtype)

    def f(x):
        return jax.lax.scan(lambda c, v: (c + x * v, None), jnp.zeros_like(x), x)[0]

    out = jax.jit(quax.quaxify(jac(f)))(x)  # f(x) = x * sum(x)
    d = to_dec(x)
    ref = d[:, None] + np.diag([sum(d)] * 4)
    assert max_rel_err(out, ref) < TOL[dtype]
