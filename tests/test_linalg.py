# Copyright (c) 2026, Nathaniel Starkman.
"""Dense linear algebra, against exact (Decimal) references."""

import decimal
from fractions import Fraction

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np
import pytest
import quax
from jax import lax

import dwax
from dwax import DoubleWord

from .conftest import TOL, to_dec

D = decimal.Decimal
# Unit roundoff squared of each component dtype.
U2 = {jnp.float32: 2.0**-48, jnp.float64: 2.0**-106}
# The bound on backward errors that the docs state is ``8 n u**2``.
C = 8


def _jit(f):
    return jax.jit(quax.quaxify(f))


def _chol(x):
    return lax.linalg.cholesky(x, symmetrize_input=False)


def _dw(x, dtype, rng=None):
    """`x` in words of `dtype`; float64 words get a random ``lo`` from `rng`."""
    x = np.asarray(x, np.float64)
    if rng is None or dtype == jnp.float32:  # the bits below float32's fill `lo`
        return DoubleWord.from_numpy(x, dtype)
    tail = rng.uniform(-0.25, 0.25, x.shape) * np.spacing(np.abs(x))
    return DoubleWord.from_parts(jnp.asarray(x), jnp.asarray(tail))


def _spd(rng, shape, cond):
    """Symmetric positive definite matrices of condition number `cond`."""
    q, _ = np.linalg.qr(rng.normal(size=shape))
    w = np.geomspace(1.0, 1.0 / cond, shape[-1])
    a = (q * w) @ np.matrix_transpose(q)
    return (a + np.matrix_transpose(a)) / 2


def _hilbert(n, dtype):
    rows = [
        [DoubleWord.from_(Fraction(1, i + j + 1), dtype=dtype) for j in range(n)]
        for i in range(n)
    ]
    return DoubleWord(
        jnp.asarray([[x.hi for x in r] for r in rows]),
        jnp.asarray([[x.lo for x in r] for r in rows]),
    )


def _mT(x):  # noqa: N802
    return np.swapaxes(x, -1, -2)


def _matmul(a, b):
    return np.einsum("...ij,...jk->...ik", a, b, optimize=False)


def _dec_solve(t, b, *, lower=True):
    """Solve a triangular Decimal system with one matrix right-hand side."""
    n = len(t)
    x = np.full(b.shape, D(0), dtype=object)
    for i in range(n) if lower else reversed(range(n)):
        known = slice(0, i) if lower else slice(i + 1, n)
        x[i] = (b[i] - t[i, known] @ x[known]) / t[i, i] if n > 1 else b[i] / t[i, i]
    return x


def _dec_cholesky(a):
    n = len(a)
    low = np.full((n, n), D(0), dtype=object)
    for j in range(n):
        for i in range(j, n):
            s = a[i, j] - sum((low[i, k] * low[j, k] for k in range(j)), D(0))
            low[i, j] = s.sqrt() if i == j else s / low[j, j]
    return low


def _assert_small(residual, scale, bound):
    """``|residual| <= bound * scale``, elementwise and exactly."""
    residual, scale = np.broadcast_arrays(residual, scale)
    for r, s in zip(residual.ravel(), scale.ravel(), strict=True):
        assert abs(r) <= D(bound) * s, (float(r), float(s))


# ---------------------------------------------------------------------------
# Values


@pytest.mark.parametrize("n", [1, 7])
def test_cholesky_backward_error(dtype, n):
    # In plain float32 these fail: the smallest eigenvalue is below its rounding.
    rng = np.random.default_rng(n)
    a = _dw(_spd(rng, (3, n, n), 1e10), dtype, rng)
    low = to_dec(_jit(_chol)(a))
    keep = np.tril(np.ones((n, n), bool))
    assert (low[:, ~keep] == 0).all()
    resid = np.where(keep, to_dec(a) - _matmul(low, _mT(low)), D(0))
    _assert_small(resid, _matmul(abs(low), abs(_mT(low))), C * n * U2[dtype])


def test_cholesky_solve_ill_conditioned(dtype):
    # The Hilbert matrix, with condition number 1e10 (n = 8) or 1e18 (n = 13).
    n, cond = (8, 1.6e10) if dtype == jnp.float32 else (13, 1.8e18)
    a = _hilbert(n, dtype)
    b = _dw(np.ones((n, 1)), dtype)
    low, x = _jit(lambda a, b: (_chol(a), jsl.cho_solve((_chol(a), True), b)))(a, b)
    ref_low = _dec_cholesky(to_dec(a))
    ref_x = _dec_solve(_mT(ref_low), _dec_solve(ref_low, to_dec(b)), lower=False)
    for got, ref in ((low, ref_low), (x, ref_x)):
        _assert_small(to_dec(got) - ref, abs(ref).max(), C * n * cond * U2[dtype])


def test_cholesky_reads_the_lower_triangle(dtype):
    a = _spd(np.random.default_rng(3), (4, 4), 10.0)
    junk = np.where(np.triu(np.ones((4, 4)), 1) > 0, np.nan, a)
    got, ref = (_jit(_chol)(_dw(x, dtype)) for x in (junk, a))
    assert (to_dec(got) == to_dec(ref)).all()


def test_cholesky_not_positive_definite_is_nan(dtype):
    a = np.array(
        [
            [[4.0, 2.0], [2.0, 1.0]],  # singular
            [[1.0, 0.0], [0.0, -1.0]],
            [[-1.0, 0.0], [0.0, 1.0]],
            [[np.nan, 0.0], [0.0, 1.0]],
            [[4.0, 0.0], [0.0, 9.0]],
        ]
    )
    out = _jit(jnp.linalg.cholesky)(_dw(a, dtype))
    np.testing.assert_array_equal(out.hi, jnp.linalg.cholesky(jnp.asarray(a, dtype)))
    assert not np.any(out.lo)


@pytest.mark.parametrize("left_side", [True, False])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("unit_diagonal", [False, True])
def test_triangular_solve_variants(left_side, lower, transpose_a, unit_diagonal):
    dtype = jnp.float32
    rng = np.random.default_rng(5)
    n, m = 5, 3
    keep = np.tri(n, k=-int(unit_diagonal), dtype=bool)
    keep = keep if lower else keep.T
    # The rest of the matrix is not to be read: make it NaN.
    t = np.where(keep, rng.normal(size=(2, n, n)), np.nan)
    td = _dw(t, dtype, rng)
    bd = _dw(rng.normal(size=(2, n, m) if left_side else (2, m, n)), dtype, rng)
    params = {
        "left_side": left_side,
        "lower": lower,
        "transpose_a": transpose_a,
        "unit_diagonal": unit_diagonal,
    }
    x = to_dec(_jit(lambda t, b: lax.linalg.triangular_solve(t, b, **params))(td, bd))
    op = np.where(keep, to_dec(td), D(0))
    if unit_diagonal:
        op += np.eye(n, dtype=int)
    op = _mT(op) if transpose_a else op
    lhs = (op, x) if left_side else (x, op)
    _assert_small(
        to_dec(bd) - _matmul(*lhs), _matmul(*map(abs, lhs)), C * n * U2[dtype]
    )


def test_triangular_solve_mixed_operands(dtype):
    # A plain matrix or right-hand side is exact: the same bits as with `lo = 0`.
    t = jnp.asarray([[3.0, 0.0], [1.0, 7.0]], dtype)
    b = jnp.asarray([[1.0], [2.0]], dtype)

    def f(t, b):
        return jsl.solve_triangular(t, b, lower=True)

    ref = to_dec(_jit(f)(DoubleWord(t), DoubleWord(b)))
    assert (to_dec(_jit(f)(t, DoubleWord(b))) == ref).all()
    assert (to_dec(_jit(f)(DoubleWord(t), b)) == ref).all()
    assert abs(ref[0, 0] - D(1) / D(3)) < D(U2[dtype])


def test_triangular_solve_singular(dtype):
    # A zero on the diagonal divides by zero, as in JAX, without raising.
    t = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    b = np.array([[2.0], [3.0], [4.0]])

    def f(t, b):
        return jsl.solve_triangular(t, b, lower=True)

    out = _jit(f)(_dw(t, dtype), _dw(b, dtype))
    np.testing.assert_array_equal(
        out.hi, f(jnp.asarray(t, dtype), jnp.asarray(b, dtype))
    )
    assert not np.any(out.lo)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3, 3), (2, 0, 0)])
def test_empty(dtype, shape):
    a = DoubleWord(jnp.zeros(shape, dtype))
    assert _jit(jnp.linalg.cholesky)(a).shape == shape
    for m in (0, 2):
        b = DoubleWord(jnp.zeros((*shape[:-1], m), dtype))
        out = _jit(lambda a, b: jsl.solve_triangular(a, b, lower=True))(a, b)
        assert out.shape == b.shape


# ---------------------------------------------------------------------------
# Derivatives, against exact difference quotients


def _solves(a, b):
    """The factor of `a`, ``a^-1 b`` and ``b^T L^-T``: every rule, on both sides."""
    low = jnp.linalg.cholesky(a)
    right = lax.linalg.triangular_solve(low, b.T, lower=True, transpose_a=True)
    return low, jsl.cho_solve((low, True), b), right


def _dec_solves(a, b):
    low = _dec_cholesky((a + a.T) / 2)  # as `jnp.linalg.cholesky` symmetrises
    y = _dec_solve(low, b)
    return low, _dec_solve(low.T, y, lower=False), y.T


_H = D(10) ** -200


def _quotient(f, args, dirs):
    """The derivative of `f` along `dirs`, to hundreds of digits."""
    moved = [a + _H * d for a, d in zip(args, dirs, strict=True)]
    return [(p - q) / _H for p, q in zip(f(*moved), f(*args), strict=True)]


def _derivative_args(dtype):
    """A matrix and a right-hand side, then a direction for each."""
    rng = np.random.default_rng(7)
    arrays = _spd(rng, (3, 3), 10.0), *(rng.normal(size=(3, n)) for n in (2, 3, 2))
    a, b, da, db = (_dw(x, dtype, rng) for x in arrays)
    return (a, b), (da, db)


def test_jvp(dtype):
    args, dirs = _derivative_args(dtype)

    @jax.jit
    def both(args, dirs):
        inside = quax.quaxify(lambda x, d: jax.jvp(_solves, x, d))(args, dirs)
        return inside[1], jax.jvp(quax.quaxify(_solves), args, dirs)[1]

    ref = _quotient(_dec_solves, [*map(to_dec, args)], [*map(to_dec, dirs)])
    for got in both(args, dirs):
        for g, r in zip(got, ref, strict=True):
            _assert_small(to_dec(g) - r, abs(r).max(), TOL[dtype])


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
def test_grad(dtype, remat):
    args, _ = _derivative_args(dtype)

    def loss(*args):
        return sum(jnp.sum(x**2) for x in _solves(*args))

    def dec_loss(*args):
        return [sum((x**2).sum() for x in _dec_solves(*args))]

    inner = jax.checkpoint(loss) if remat else loss

    @jax.jit
    def both(args):
        inside = quax.quaxify(jax.grad(inner, (0, 1)))(*args)
        return inside, jax.grad(lambda *x: quax.quaxify(inner)(*x).hi, (0, 1))(*args)

    dec, refs = [*map(to_dec, args)], []
    for k, x in enumerate(dec):
        ref = np.empty(x.shape, object)
        for at in np.ndindex(x.shape):
            dirs = [np.zeros(x.shape, int).astype(object) for x in dec]
            dirs[k][at] = D(1)
            (ref[at],) = _quotient(dec_loss, dec, dirs)
        refs.append(ref)
    for got in both(args):
        for g, ref in zip(got, refs, strict=True):
            _assert_small(to_dec(g) - ref, abs(ref).max(), TOL[dtype])


def test_second_derivative():
    dtype = jnp.float32
    args, dirs = _derivative_args(dtype)

    @quax.quaxify
    def along(args, dirs):  # reverse over forward
        def slope(args):
            return sum(jnp.sum(t) for t in jax.jvp(_solves, args, dirs)[1])

        grads = jax.grad(slope)(args)
        return sum(jnp.sum(g * d) for g, d in zip(grads, dirs, strict=True))

    dec, dec_dirs = [*map(to_dec, args)], [*map(to_dec, dirs)]
    (ref,) = _quotient(
        lambda *x: [sum(t.sum() for t in _quotient(_dec_solves, x, dec_dirs))],
        dec,
        dec_dirs,
    )
    _assert_small(to_dec(jax.jit(along)(args, dirs)) - ref, abs(ref), 10 * TOL[dtype])


def test_float32_words_under_x64():
    # They report float64 to JAX, which the derivative rules must allow for.
    with jax.enable_x64(True):
        a = _spd(np.random.default_rng(8), (3, 3), 10.0)

        def loss(x):
            return jnp.sum(jnp.linalg.cholesky(x))

        ref = jax.grad(loss)(jnp.asarray(a))
        dw = _dw(a, jnp.float32)
        for g in (
            _jit(jax.grad(loss))(dw),
            jax.jit(jax.grad(lambda x: quax.quaxify(loss)(x).hi))(dw),
        ):
            assert g.component_dtype == jnp.float32
            np.testing.assert_allclose(g.to_numpy(), ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Batching


def test_vmap(dtype):
    rng = np.random.default_rng(9)
    a = _dw(_spd(rng, (4, 3, 3), 10.0), dtype, rng)
    b = _dw(rng.normal(size=(4, 3, 2)), dtype, rng)

    def f(a, b):
        return jsl.cho_solve((jnp.linalg.cholesky(a), True), b)

    axes = {"out_axes": dwax.MAPPED, "axis_size": 4}
    outside = jax.vmap(quax.quaxify(f), in_axes=dwax.MAPPED, **axes)
    one_a = jax.vmap(quax.quaxify(f), in_axes=(None, dwax.MAPPED), **axes)
    a0 = DoubleWord(a.hi[0], a.lo[0])

    @jax.jit
    def run(a, b, a0):
        stacked = quax.quaxify(f)(a, b)
        return stacked, quax.quaxify(jax.vmap(f))(a, b), outside(a, b), one_a(a0, b)

    ref, inside, out, half = map(to_dec, run(a, b, a0))
    assert (inside == ref).all()
    assert (out == ref).all()
    assert (half[0] == ref[0]).all()


# ---------------------------------------------------------------------------
# Functions that need no rule of their own


def test_norm_cross_block_diag(dtype):
    rng = np.random.default_rng(10)
    v = _dw(rng.normal(size=(2, 3)), dtype, rng)
    m = _dw(rng.normal(size=(3, 3)), dtype, rng)
    dv, dm = to_dec(v), to_dec(m)

    @_jit
    def f(v, m):
        norm = jnp.linalg.norm
        norms = norm(v, axis=-1), norm(m), norm(m, ord=1), norm(v, ord=jnp.inf, axis=-1)
        return norms, jnp.cross(v[0], v[1]), jsl.block_diag(m, v)

    norms, cross, diag = f(v, m)
    refs = (
        [(row**2).sum().sqrt() for row in dv],
        [(dm**2).sum().sqrt()],
        [abs(dm).sum(0).max()],
        abs(dv).max(1),
    )
    tol = 8 * U2[dtype]
    for got, ref in zip(norms, refs, strict=True):
        want = np.array(ref, dtype=object)
        _assert_small(to_dec(got).ravel() - want, want, tol)
    a, b = dv
    fwd, bwd = np.roll(a, -1) * np.roll(b, -2), np.roll(a, -2) * np.roll(b, -1)
    _assert_small(to_dec(cross) - (fwd - bwd), abs(fwd) + abs(bwd), tol)
    ref = np.zeros((5, 6), int).astype(object)
    ref[:3, :3], ref[3:, 3:] = dm, dv
    assert (to_dec(diag) == ref).all()
