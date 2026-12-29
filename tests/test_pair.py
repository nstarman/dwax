# Copyright (c) 2026, Nathaniel Starkman.
"""`dwax.pair`: the hijax-free functional API on ``(hi, lo)`` pairs."""

import decimal
import functools as ft
import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from jax.experimental import pallas as pl

import dwax
from dwax import pair
from dwax.eft import two_prod_algorithm
from dwax.pair import Pair

from .conftest import TOL, max_rel_err, random_dw, to_dec

BL = 128


def _rand(rng, n, dtype, lo=0.5, hi=2.0):
    x = random_dw(rng, n, dtype, lo, hi)
    return Pair(x.hi, x.lo), x


def _same(p, x):
    """`p` (a Pair) and `x` (a DoubleWord) agree bit for bit."""
    for u, v in ((p.hi, x.hi), (p.lo, x.lo)):
        a, b = np.asarray(u), np.asarray(v)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(
            a.view(f"u{a.itemsize}"), b.view(f"u{b.itemsize}")
        )


# ---------------------------------------------------------------------------
# Same algorithms as DoubleWord, bit for bit

_BINARY = {
    "add": (pair.add, jnp.add),
    "sub": (pair.sub, jnp.subtract),
    "mul": (pair.mul, jnp.multiply),
    "div": (pair.div, jnp.divide),
    "maximum": (pair.maximum, jnp.maximum),
    "minimum": (pair.minimum, jnp.minimum),
    "pow": (pair.pow, jnp.power),
}
_UNARY = {
    "neg": (pair.neg, jnp.negative),
    "abs": (pair.abs, jnp.abs),
    "sign": (pair.sign, jnp.sign),
    "sqrt": (pair.sqrt, jnp.sqrt),
    "square": (pair.square, jnp.square),
    "cube": (lambda p: pair.integer_pow(p, 3), lambda x: x**3),
    "inverse": (lambda p: pair.integer_pow(p, -2), lambda x: x**-2),
    "exp": (pair.exp, jnp.exp),
    "expm1": (pair.expm1, jnp.expm1),
    "log": (pair.log, jnp.log),
    "log1p": (pair.log1p, jnp.log1p),
    "sin": (pair.sin, jnp.sin),
    "cos": (pair.cos, jnp.cos),
    "logistic": (pair.logistic, jax.nn.sigmoid),
    "erf": (pair.erf, jax.scipy.special.erf),
    "erfc": (pair.erfc, jax.scipy.special.erfc),
    "gammaln": (pair.gammaln, jax.scipy.special.gammaln),
    "digamma": (pair.digamma, jax.scipy.special.digamma),
    "floor": (pair.floor, jnp.floor),
    "ceil": (pair.ceil, jnp.ceil),
}


@pytest.mark.parametrize("op", list(_BINARY), ids=list(_BINARY))
def test_binary_matches_doubleword(dtype, op):
    rng = np.random.default_rng(0)
    (pa, xa), (pb, xb) = _rand(rng, 64, dtype, -3, 3), _rand(rng, 64, dtype, 0.5, 2)
    fp, fj = _BINARY[op]
    _same(jax.jit(fp)(pa, pb), jax.jit(quax.quaxify(fj))(xa, xb))


@pytest.mark.parametrize("op", list(_UNARY), ids=list(_UNARY))
def test_unary_matches_doubleword(dtype, op):
    rng = np.random.default_rng(1)
    p, x = _rand(rng, 64, dtype, 0.1, 6)
    fp, fj = _UNARY[op]
    _same(jax.jit(fp)(p), jax.jit(quax.quaxify(fj))(x))


def test_log2_is_double_word(dtype):
    # jnp.log2 on a DoubleWord divides by a rounded log(2) before JAX 0.12;
    # pair.log2 holds 1 / ln 2 to double-word precision.
    p, x = _rand(np.random.default_rng(8), 64, dtype, 0.1, 6)
    ln2 = decimal.Decimal(2).ln()
    ref = [v.ln() / ln2 for v in to_dec(x)]
    tol = {jnp.float32: 2e-13, jnp.float64: 2e-30}[dtype]
    assert max_rel_err(dwax.DoubleWord(*jax.jit(pair.log2)(p)), ref) < tol


@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge", "eq", "ne"])
def test_comparisons_are_exact(op):
    one = Pair(jnp.ones(3), jnp.zeros(3))
    x = Pair(jnp.ones(3), jnp.asarray([-(2.0**-30), 0.0, 2.0**-30]))
    want = {
        "lt": [True, False, False],
        "le": [True, True, False],
        "gt": [False, False, True],
        "ge": [False, True, True],
        "eq": [False, True, False],
        "ne": [True, False, True],
    }[op]
    np.testing.assert_array_equal(getattr(pair, op)(x, one), want)


def test_where():
    x = Pair(jnp.ones(3), jnp.full(3, 2.0**-30))
    out = pair.where(jnp.asarray([True, False, True]), x, 0.5)
    np.testing.assert_array_equal(out.hi, [1, 0.5, 1])
    np.testing.assert_array_equal(out.lo, [2.0**-30, 0, 2.0**-30])


# ---------------------------------------------------------------------------
# Reductions


@pytest.mark.parametrize("axis", [None, 0, 1, -1, (0, 2)])
def test_sum(dtype, axis):
    rng = np.random.default_rng(2)
    x = random_dw(rng, 2 * 3 * 4, dtype)
    p = Pair(x.hi.reshape(2, 3, 4), x.lo.reshape(2, 3, 4))
    got = jax.jit(ft.partial(pair.sum, axis=axis))(p)
    want = quax.quaxify(ft.partial(jnp.sum, axis=axis))(dwax.DoubleWord(p.hi, p.lo))
    _same(got, want)


def test_matmul_and_dot_general(dtype):
    rng = np.random.default_rng(3)
    a = random_dw(rng, 6 * 5, dtype)
    b = random_dw(rng, 5 * 4, dtype)
    pa = Pair(a.hi.reshape(6, 5), a.lo.reshape(6, 5))
    pb = Pair(b.hi.reshape(5, 4), b.lo.reshape(5, 4))
    want = quax.quaxify(jnp.matmul)(dwax.DoubleWord(*pa), dwax.DoubleWord(*pb))
    _same(jax.jit(pair.matmul)(pa, pb), want)
    dn = (((0,), (1,)), ((), ()))  # b.T @ a.T, contracted on the shared axis
    got = pair.dot_general(pb, pa, dn)
    assert got.shape == (4, 6)
    # Same sums, operands of each product swapped: equal to a few u**2.
    got_t = dwax.DoubleWord(got.hi.T, got.lo.T)
    assert max_rel_err(got_t, to_dec(want)) < TOL[dtype]
    v = Pair(pb.hi[:, 0], pb.lo[:, 0])
    assert pair.matmul(pa, v).shape == (6,)
    assert pair.matmul(v, Pair(pb.hi, pb.lo)).shape == (4,)


def test_linalg_matches_doubleword(dtype):
    rng = np.random.default_rng(5)
    (a, _), (b, _) = _rand(rng, 9, dtype), _rand(rng, 9, dtype)
    # Only the lower triangle is read, and the diagonal makes it positive definite.
    a = Pair(a.hi.reshape(3, 3) + 8 * jnp.eye(3, dtype=dtype), a.lo.reshape(3, 3))
    b = Pair(b.hi.reshape(3, 3), b.lo.reshape(3, 3))
    chol = ft.partial(jax.lax.linalg.cholesky, symmetrize_input=False)
    da, db = dwax.DoubleWord(*a), dwax.DoubleWord(*b)
    _same(jax.jit(pair.cholesky)(a), jax.jit(quax.quaxify(chol))(da))
    _same(jax.jit(pair.lu)(a)[0], jax.jit(quax.quaxify(jax.lax.linalg.lu))(da)[0])
    eigh = ft.partial(jax.lax.linalg.eigh, symmetrize_input=False)
    vectors, values = jax.jit(quax.quaxify(eigh))(da)
    w, v = jax.jit(pair.eigh)(a)
    _same(w, values)
    _same(v, vectors)
    options = "left_side", "lower", "transpose_a", "unit_diagonal"
    # No two options are on in the same cases, so mixing them up shows.
    for on in (options[:2], options[1:3], options[3:]):
        opts = dict.fromkeys(on, True)
        got = jax.jit(ft.partial(pair.triangular_solve, **opts))(a, b)
        solve = ft.partial(jax.lax.linalg.triangular_solve, **opts)
        _same(got, jax.jit(quax.quaxify(solve))(da, db))


def test_linalg_checks_shapes():
    # Without the checks, some of these broadcast and give a wrong answer.
    a, one = pair.from_float(jnp.eye(3)), pair.from_float(jnp.ones((1, 3, 3)))
    bad = (a, (1, 3)), (a, (3,)), (a, (2, 3, 1)), (one, (3, 3)), (one, (2, 3, 1))
    for a_, shape in bad:
        with pytest.raises(ValueError, match="triangular_solve got"):
            pair.triangular_solve(a_, jnp.ones(shape), left_side=True)
    solve = jax.jit(quax.quaxify(jax.lax.linalg.triangular_solve))
    with pytest.raises(ValueError, match="triangular_solve got"):
        solve(dwax.DoubleWord(*one), jnp.ones((2, 1, 3)))
    with pytest.raises(ValueError, match="square"):
        pair.cholesky(pair.from_float(jnp.eye(3, 4)))
    with pytest.raises(ValueError, match="square"):
        pair.eigh(pair.from_float(jnp.eye(3, 4)))


def test_batched_matmul():
    rng = np.random.default_rng(4)
    a = Pair(*(jnp.asarray(rng.normal(size=(3, 4, 5)), jnp.float32) for _ in "hl"))
    a = pair.add(a, Pair(jnp.zeros_like(a.hi), jnp.zeros_like(a.hi)))  # normalise
    b = Pair(*(jnp.asarray(rng.normal(size=(3, 5, 2)), jnp.float32) for _ in "hl"))
    b = pair.add(b, 0.0)
    out = pair.matmul(a, b)
    ref = np.einsum("bmk,bkn->bmn", pair.to_numpy(a), pair.to_numpy(b))
    np.testing.assert_allclose(pair.to_numpy(out), ref, rtol=1e-12)
    with pytest.raises(ValueError, match="batch shapes"):
        pair.matmul(a, Pair(b.hi[:2], b.lo[:2]))


def test_kernel_mode_pallas_sum_and_matmul():
    rng = np.random.default_rng(5)
    x = random_dw(rng, 8 * BL, jnp.float32)
    p = Pair(x.hi.reshape(8, BL), x.lo.reshape(8, BL))
    ref = pair.sum(p, axis=1)
    with dwax.kernel_mode("pallas"):
        got = jax.jit(ft.partial(pair.sum, axis=1))(p)
        mm = jax.jit(pair.matmul)(p, Pair(p.hi.T, p.lo.T))
    np.testing.assert_allclose(pair.to_numpy(got), pair.to_numpy(ref), rtol=1e-13)
    want = pair.matmul(p, Pair(p.hi.T, p.lo.T))
    np.testing.assert_allclose(pair.to_numpy(mm), pair.to_numpy(want), rtol=1e-13)


# ---------------------------------------------------------------------------
# Operands and conversions


def test_from_float_keeps_float64_bits_without_x64():
    assert not jax.config.jax_enable_x64
    v = np.array([1.0, 2.0, 3.0]) / 3
    p = pair.from_float(v)
    assert p.hi.dtype == jnp.float32
    assert np.all(np.asarray(p.lo)[:2] != 0)  # 1/3 and 2/3 need it; 1 does not
    np.testing.assert_allclose(pair.to_numpy(p), v, rtol=2.0**-48)
    # The same holds for a Python float or a float64 array as an operand.
    one = pair.from_float(np.ones(3))
    np.testing.assert_allclose(pair.to_numpy(pair.mul(one, 0.1)), 0.1, rtol=2.0**-48)


def test_from_float_out_of_range_and_specials():
    with np.errstate(over="ignore"):
        p = pair.from_float(np.array([1e300, -1e300, np.inf, np.nan, 1e-300]))
    np.testing.assert_array_equal(p.hi, [np.inf, -np.inf, np.inf, np.nan, 0])
    np.testing.assert_array_equal(p.lo, [0, 0, 0, 0, 0])


def test_from_float_traced(dtype):
    if dtype == jnp.float64:
        pytest.skip("needs a float wider than float64")
    jax.config.update("jax_enable_x64", True)
    try:
        v = jnp.asarray(np.array([1.0, 2.0]) / 3)
        p = jax.jit(pair.from_float)(v)
        np.testing.assert_allclose(pair.to_numpy(p), np.asarray(v), rtol=2.0**-48)
    finally:
        jax.config.update("jax_enable_x64", False)


def test_from_float_rejects_integer_dtype():
    with pytest.raises(TypeError, match="float dtype"):
        pair.from_float(1.0, jnp.int32)


def test_mixed_component_dtypes_raise():
    jax.config.update("jax_enable_x64", True)
    try:
        a = pair.from_float(1.0, jnp.float32)
        b = pair.from_float(1.0, jnp.float64)
        with pytest.raises(TypeError, match="share a component dtype"):
            pair.add(a, b)
    finally:
        jax.config.update("jax_enable_x64", False)


def test_needs_a_pair_operand():
    with pytest.raises(TypeError, match="must be a Pair"):
        pair.add(1.0, 2.0)


def test_doubleword_round_trip():
    p = pair.from_float(np.array([0.1, 0.2]))
    x = dwax.DoubleWord(p.hi, p.lo)
    _same(Pair(x.hi, x.lo), x)
    np.testing.assert_array_equal(pair.to_numpy(p), x.to_numpy())


# ---------------------------------------------------------------------------
# Compiler safety


def test_constants_survive_jit():
    # A Pair built inside jit, or captured, is a constant to XLA; its
    # simplifier must not fold (c + t) - c, which would zero TwoSum's error.
    tiny = 2.0**-30
    captured = pair.from_float(1.0)

    @jax.jit
    def f():
        built = pair.from_float(np.float64(1.0))
        a = pair.sub(pair.add(built, tiny), built)
        b = pair.sub(pair.add(captured, tiny), captured)
        return a, b

    for out in f():
        assert pair.to_numpy(out) == tiny


# ---------------------------------------------------------------------------
# Transformations: Pair is an ordinary pytree


def test_vmap_and_scan():
    rng = np.random.default_rng(6)
    p, _ = _rand(rng, 12, jnp.float32)
    p = Pair(p.hi.reshape(3, 4), p.lo.reshape(3, 4))
    _same(jax.vmap(pair.exp)(p), pair.exp(p))
    _same(jax.vmap(pair.mul, in_axes=(0, None))(p, 0.1), pair.mul(p, 0.1))

    def step(acc, row):
        return pair.add(acc, row), None

    zero = pair.from_float(np.zeros(4))
    total, _ = jax.lax.scan(step, zero, p)
    np.testing.assert_allclose(
        pair.to_numpy(total), pair.to_numpy(pair.sum(p, axis=0)), rtol=1e-13
    )


@pytest.mark.parametrize("a", ["dense", "diagonal", "repeated"])
def test_eigh_derivative(a):
    # A diagonal matrix needs no rotation, but its eigenvectors have a derivative.
    x = np.random.default_rng(0).normal(size=(3, 3))
    known = {"dense": x + x.T, "diagonal": np.diag([1.0, 2.0, 4.0])}
    m = jnp.asarray(known.get(a, np.eye(3)), jnp.float32)
    t = 5 - 4 * jnp.tril(jnp.ones_like(m))  # only the lower triangle is read

    def loss(w, v):  # the same for either sign of an eigenvector
        vectors = 0 if a == "repeated" else v[..., 0, 0] * v[..., 1, 0]
        return jnp.sum(w**3) + jnp.sum(vectors)

    def f(m):
        w, v = pair.eigh(Pair(m, jnp.zeros_like(m)))
        return loss(w.hi, v.hi)

    ones = jnp.ones_like(m)
    ref = jax.jvp(lambda m: loss(*jnp.linalg.eigh(m)), (m,), (ones,))[1]
    np.testing.assert_allclose(jax.jvp(f, (m,), (t,))[1], ref, rtol=1e-5)
    np.testing.assert_allclose(jnp.sum(jax.grad(f)(m) * t), ref, rtol=1e-5)
    two = jnp.stack([m, 2 * m])
    each = jnp.stack([jax.grad(f)(x) for x in two])
    summed = jax.grad(lambda x: jnp.sum(jax.vmap(f)(x)))(two)
    for got in (jax.vmap(jax.grad(f))(two), summed, jax.grad(f)(two)):
        np.testing.assert_allclose(got, each, rtol=1e-5, atol=1e-4)


def test_eigh_derivative_reads_lo():
    # Only `lo` tells these eigenvalues apart: d(v00 v10) = -d(a10) / gap.
    gap = 2.0**-30
    a = Pair(jnp.eye(2), jnp.diag(jnp.asarray([0, gap], jnp.float32)))

    def f(a):
        v = pair.eigh(a)[1].hi
        return v[0, 0] * v[1, 0]

    for g in jax.grad(f)(a):
        np.testing.assert_allclose(g[1, 0], -1 / gap, rtol=1e-6)


def test_grad_is_component_precision():
    # grad differentiates hi and lo as two floats: the derivative is right to
    # component precision (DoubleWord gives double-word derivatives).
    def f(h):
        return pair.sin(Pair(h, jnp.zeros_like(h))).hi

    h = jnp.linspace(0.1, 1.0, 5)
    np.testing.assert_allclose(jax.vmap(jax.grad(f))(h), jnp.cos(h), rtol=1e-6)


# ---------------------------------------------------------------------------
# Inside a Pallas kernel


def _mix(x):
    y = pair.add(pair.mul(pair.mul(x, x), x), pair.div(x, pair.add(x, 1.0)))
    y = pair.sub(pair.add(y, pair.sqrt(x)), 0.5)
    y = pair.add(y, pair.mul(pair.exp(pair.div(x, 4.0)), pair.sin(x)))
    y = pair.add(y, pair.mul(pair.cos(x), pair.expm1(pair.div(x, 8.0))))
    y = pair.add(y, pair.mul(pair.log(x), pair.log1p(x)))
    y = pair.add(y, pair.floor(pair.mul(x, 3.0)))
    return pair.where(pair.lt(x, 1.0), y, pair.mul(pair.maximum(y, x), 2.0))


def _mix_jnp(x):
    y = x * x * x + x / (x + 1) + jnp.sqrt(x) - 0.5
    y = y + jnp.exp(x / 4) * jnp.sin(x) + jnp.cos(x) * jnp.expm1(x / 8)
    y = y + jnp.log(x) * jnp.log1p(x) + jnp.floor(x * 3)
    return jnp.where(x < 1, y, jnp.maximum(y, x) * 2)


def _kernel(h_ref, l_ref, oh_ref, ol_ref):
    y = _mix(Pair(h_ref[...], l_ref[...]))
    oh_ref[...] = y.hi
    ol_ref[...] = y.lo


def _call(p, **kw):
    out = (jax.ShapeDtypeStruct(p.hi.shape, p.hi.dtype),) * 2
    return pl.pallas_call(_kernel, out_shape=out, **kw)(p.hi, p.lo)


def _kernel_input(shape=(BL,)):
    x = random_dw(np.random.default_rng(7), int(np.prod(shape)), jnp.float32)
    return Pair(x.hi.reshape(shape), x.lo.reshape(shape))


def test_kernel_interpret_matches_doubleword():
    p = _kernel_input()
    got = Pair(*_call(p, interpret=True))
    x = dwax.DoubleWord(p.hi, p.lo)
    want = quax.quaxify(_mix_jnp)(x)
    assert max_rel_err(dwax.DoubleWord(*got), to_dec(want)) < 1e-13
    _same(got, jax.jit(_mix)(p))


def test_eigh_in_a_kernel():
    x = np.random.default_rng(1).normal(size=(4, 4))
    a = pair.from_float(x + x.T, jnp.float32)

    def body(hi, lo, out_hi, out_lo):
        out_hi[...], out_lo[...] = pair.eigh(Pair(hi[...], lo[...]))[1]

    got = pl.pallas_call(body, out_shape=(a.hi, a.lo), interpret=True)(*a)
    _same(Pair(*got), jax.jit(pair.eigh)(a)[1])


ELEMENTARY = [
    "exp2",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "cbrt",
    "rsqrt",
    "rint",
    "atan2",
    "rem",
    "gammaln",
    "digamma",
]


@pytest.mark.filterwarnings("ignore:The Pallas Triton backend is deprecated")
@pytest.mark.parametrize("platform", ["cuda", "tpu"])
@pytest.mark.parametrize("name", ELEMENTARY)
def test_function_lowers_in_kernels(monkeypatch, name, platform):
    # Neither compiler has every elementary function, so dwax must not lean on
    # one that is missing.
    kw, shape = {}, (8, BL)
    if platform == "cuda":
        tr = pytest.importorskip("jax.experimental.pallas.triton")
        kw, shape = {"compiler_params": tr.CompilerParams()}, (BL,)
        try:
            from jax._src import gpu_info  # noqa: PLC0415
        except ImportError:
            pass
        else:
            monkeypatch.setattr(gpu_info, "get_device_kind", lambda: "NVIDIA H100")
    f = getattr(pair, name)

    def kernel(hi, lo, out_hi, out_lo):
        x = Pair(hi[...], lo[...])
        y = f(x, x) if name in {"atan2", "rem"} else f(x)
        out_hi[...], out_lo[...] = y

    s = jax.ShapeDtypeStruct(shape, jnp.float32)
    call = jax.jit(pl.pallas_call(kernel, out_shape=(s, s), **kw))
    call.trace(s, s).lower(lowering_platforms=(platform,))


@pytest.mark.filterwarnings("ignore:The Pallas Triton backend is deprecated")
def test_kernel_lowers_to_triton(monkeypatch):
    tr = pytest.importorskip("jax.experimental.pallas.triton")
    try:  # JAX >= 0.11 reads the target GPU from the device; name one.
        from jax._src import gpu_info  # noqa: PLC0415
    except ImportError:
        pass
    else:
        monkeypatch.setattr(gpu_info, "get_device_kind", lambda: "NVIDIA H100")
    p = _kernel_input()
    call = ft.partial(_call, compiler_params=tr.CompilerParams())
    text = jax.jit(call).trace(p).lower(lowering_platforms=("cuda",)).as_text()
    assert "triton" in text


def test_kernel_interpret_fma_algorithm():
    # The "fma" products keep double-word accuracy in a kernel (interpreted
    # here, so with two_prod_split's error terms; series take another path).
    p = _kernel_input()
    with two_prod_algorithm("fma"):
        got = Pair(*_call(p, interpret=True))
    want = quax.quaxify(_mix_jnp)(dwax.DoubleWord(p.hi, p.lo))
    assert max_rel_err(dwax.DoubleWord(*got), to_dec(want)) < 1e-13


@pytest.mark.filterwarnings("ignore:The Pallas Triton backend is deprecated")
def test_fma_lowers_to_triton_fma(monkeypatch):
    tr = pytest.importorskip("jax.experimental.pallas.triton")
    try:
        from jax._src import gpu_info  # noqa: PLC0415
    except ImportError:
        pass
    else:
        monkeypatch.setattr(gpu_info, "get_device_kind", lambda: "NVIDIA H100")

    def kern(h_ref, l_ref, oh_ref, ol_ref):
        y = pair.mul(Pair(h_ref[...], l_ref[...]), Pair(l_ref[...], h_ref[...]))
        z = pair.mul(
            Pair(h_ref[0], l_ref[0]), Pair(h_ref[1], l_ref[1])
        )  # 0-d: scalars in Triton
        oh_ref[...], ol_ref[...] = y.hi + z.hi, y.lo + z.lo

    p = _kernel_input()
    out = (jax.ShapeDtypeStruct(p.hi.shape, p.hi.dtype),) * 2
    call = pl.pallas_call(kern, out_shape=out, compiler_params=tr.CompilerParams())
    with two_prod_algorithm("fma"):
        text = (
            jax.jit(call)
            .trace(p.hi, p.lo)
            .lower(lowering_platforms=("cuda",))
            .as_text()
        )
    assert "fma.rn.f32" in text
    with two_prod_algorithm("fma"):  # PTX is NVIDIA's: two_prod_split on ROCm
        text = jax.jit(call).trace(p.hi, p.lo).lower(lowering_platforms=("rocm",))
    assert "fma.rn" not in text.as_text()


def test_kernel_lowers_to_mosaic_tpu():
    p = _kernel_input((8, BL))
    text = jax.jit(_call).trace(p).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text
    with two_prod_algorithm("fma"):  # two_prod_split there
        text = jax.jit(_call).trace(p).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text


# ---------------------------------------------------------------------------
# Without hijax or quax


def test_works_without_quax():
    # Block quax (and so hijax) entirely: dwax.pair and dwax.eft still work,
    # and DoubleWord says why it is missing.
    code = textwrap.dedent(
        """
        import sys, warnings
        sys.modules["quax"] = None
        import numpy as np
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import dwax
        assert any("DoubleWord is unavailable" in str(x.message) for x in w)
        from dwax import eft, pair
        x = pair.from_float(np.array([1.0, 2.0, 3.0]) / 3)
        y = pair.sum(pair.mul(x, x))
        assert abs(pair.to_numpy(y) - 14 / 9) < 1e-14
        assert not any(m.startswith("quax") and sys.modules[m] for m in sys.modules)
        try:
            dwax.DoubleWord
        except ImportError as e:
            assert "dwax.pair" in str(e)
        else:
            raise AssertionError("DoubleWord should be unavailable")
        print("ok")
        """
    )
    env = {**os.environ, "PYTHONWARNINGS": "default"}
    out = subprocess.run(  # noqa: S603  # our own interpreter and code
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")
