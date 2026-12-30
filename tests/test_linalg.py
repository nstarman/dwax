# Copyright (c) 2026, Nathaniel Starkman.
"""Dense linear algebra, against exact (Decimal) references."""

import decimal
import functools as ft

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


_solve_lower = ft.partial(jsl.solve_triangular, lower=True)


def _jit(f):
    return jax.jit(quax.quaxify(f))


def _chol(x):
    return lax.linalg.cholesky(x, symmetrize_input=False)


def _dw(x, dtype, rng=None):
    """`x` in words of `dtype`; float64 words get a random ``lo`` from `rng`."""
    x = np.asarray(x, np.float64)
    if rng is None or dtype == jnp.float32:  # the bits below float32's fill `lo`
        return DoubleWord.from_numpy(x, dtype)
    tail = x * rng.uniform(-1, 1, x.shape) * 2.0**-54
    return DoubleWord.from_parts(jnp.asarray(x), jnp.asarray(tail))


def _spd(rng, shape, cond):
    """Symmetric positive definite matrices of condition number `cond`."""
    q, _ = np.linalg.qr(rng.normal(size=shape))
    w = np.geomspace(1.0, 1.0 / cond, shape[-1])
    a = (q * w) @ q.mT
    return (a + a.mT) / 2


def _dec_solve(t, b, *, lower=True):
    """Solve a triangular Decimal system with one matrix right-hand side."""
    n = len(t)
    x = np.full(b.shape, D(0), dtype=object)
    for i in range(n) if lower else reversed(range(n)):
        known = slice(0, i) if lower else slice(i + 1, n)
        x[i] = (b[i] - t[i, known] @ x[known]) / t[i, i]
    return x


def _dec_cholesky(a):
    n = len(a)
    low = np.full((n, n), D(0), dtype=object)
    for j in range(n):
        for i in range(j, n):
            s = a[i, j] - sum((low[i, k] * low[j, k] for k in range(j)), D(0))
            low[i, j] = s.sqrt() if i == j else s / low[j, j]
    return low


def _dec_lu_solve(a, b):
    """The packed factors, ``a^-1 b`` and ``det(a)``, with partial pivoting."""
    ab, n, det = np.hstack([a, b]), len(a), D(1)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(ab[i, k]))
        if p != k:
            ab[[k, p]], det = ab[[p, k]], -det
        det *= ab[k, k]
        for i in range(k + 1, n):
            ab[i, k] /= ab[k, k]
            ab[i, k + 1 :] -= ab[i, k] * ab[k, k + 1 :]
    packed = ab[:, :n]
    return packed, _dec_solve(packed, ab[:, n:], lower=False), np.array([det])


def _dec_eigh(a):
    """Eigenvalues, ascending, and eigenvectors by Jacobi rotations."""
    n = len(a)
    a, v = (a + a.T) / 2, np.eye(n, dtype=int) * D(1)
    for _ in range(12):  # each sweep about doubles the digits
        for p, q in zip(*np.triu_indices(n, 1), strict=True):
            if a[p, q]:
                d = a[q, q] - a[p, p]
                t = 2 * a[p, q] / (abs(d) + (d**2 + 4 * a[p, q] ** 2).sqrt())
                t = -t if d < 0 else t
                c = 1 / (1 + t**2).sqrt()
                turn = np.eye(n, dtype=int) * D(1)
                turn[[p, q], [p, q]], turn[p, q], turn[q, p] = c, t * c, -t * c
                a, v = turn.T @ a @ turn, v @ turn
    order = np.argsort(np.diag(a))
    return np.diag(a)[order], v[:, order]


def _assert_small(residual, scale, bound):
    """``|residual| <= bound * scale``, elementwise and exactly."""
    residual, scale = np.broadcast_arrays(residual, scale)
    for r, s in zip(residual.ravel(), scale.ravel(), strict=True):
        assert abs(r) <= D(bound) * s, (float(r), float(s))


# ---------------------------------------------------------------------------
# Values


@pytest.mark.parametrize("n", [1, 7])
def test_cholesky_backward_error(dtype, n):
    # Plain float32 fails for n = 7: the smallest eigenvalue is below its rounding.
    rng = np.random.default_rng(n)
    keep = np.tri(n, dtype=bool)
    # The upper triangle is not to be read: make it NaN.
    a = _dw(np.where(keep, _spd(rng, (3, n, n), 1e10), np.nan), dtype, rng)
    low = to_dec(_jit(_chol)(a))
    assert (low[:, ~keep] == 0).all()
    resid = np.where(keep, to_dec(a) - low @ low.mT, D(0))
    _assert_small(resid, abs(low) @ abs(low.mT), C * n * U2[dtype])


def test_cholesky_solve_ill_conditioned(dtype):
    # The Hilbert matrix, with condition number 1e10 (n = 8) or 1e18 (n = 13).
    n, cond = (8, 1.6e10) if dtype == jnp.float32 else (13, 1.8e18)
    i = np.arange(n)
    a = 1 / DoubleWord(jnp.asarray(np.add.outer(i, i) + 1, dtype))
    b = _dw(np.ones((n, 1)), dtype)
    # `solve` is `cho_factor` then `cho_solve`.
    low, x = _jit(lambda a, b: (_chol(a), jsl.solve(a, b, assume_a="pos")))(a, b)
    ref_low = _dec_cholesky(to_dec(a))
    ref_x = _dec_solve(ref_low.mT, _dec_solve(ref_low, to_dec(b)), lower=False)
    for got, ref in ((low, ref_low), (x, ref_x)):
        _assert_small(to_dec(got) - ref, abs(ref).max(), C * n * cond * U2[dtype])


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
def test_triangular_solve_variants(dtype, left_side, lower, transpose_a):
    unit_diagonal = left_side ^ lower ^ transpose_a  # each option with and without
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
    op = op.mT if transpose_a else op
    lhs = (op, x) if left_side else (x, op)
    _assert_small(
        to_dec(bd) - lhs[0] @ lhs[1], abs(lhs[0]) @ abs(lhs[1]), C * n * U2[dtype]
    )


def test_triangular_solve_mixed_operands(dtype):
    # A plain matrix or right-hand side is exact: the same bits as with `lo = 0`.
    t = jnp.asarray([[3.0, 0.0], [1.0, 7.0]], dtype)
    b = jnp.asarray([[1.0], [2.0]], dtype)

    ref = to_dec(_jit(_solve_lower)(DoubleWord(t), DoubleWord(b)))
    assert (to_dec(_jit(_solve_lower)(t, DoubleWord(b))) == ref).all()
    assert (to_dec(_jit(_solve_lower)(DoubleWord(t), b)) == ref).all()
    # Two plain operands, next to a `DoubleWord`: JAX's own solve.
    plain = ft.partial(lax.linalg.triangular_solve, left_side=True, lower=True)
    out = _jit(lambda t, b, one: plain(t, b) * one)(t, b, DoubleWord(b / b))
    np.testing.assert_array_equal(out.hi, plain(t, b))


def test_triangular_solve_mixed_component_dtypes():
    t, b = [[3.0, 0.0], [1.0, 7.0]], [[1.0], [2.0]]
    with jax.enable_x64(True):
        f32, f64 = (
            [DoubleWord(jnp.asarray(x, d)) for x in (t, b)]
            for d in (jnp.float32, jnp.float64)
        )
        ref = _jit(_solve_lower)(*f64)
        for args in ((f32[0], f64[1]), (f64[0], f32[1])):
            out = _jit(_solve_lower)(*args)
            assert out.component_dtype == jnp.float64
            assert (to_dec(out) == to_dec(ref)).all()


def test_triangular_solve_singular(dtype):
    # A zero on the diagonal divides by zero, as in JAX, without raising.
    t = np.array([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    b = np.array([[2.0], [3.0], [4.0]])

    out = _jit(_solve_lower)(_dw(t, dtype), _dw(b, dtype))
    np.testing.assert_array_equal(
        out.hi, _solve_lower(jnp.asarray(t, dtype), jnp.asarray(b, dtype))
    )
    assert not np.any(out.lo)


@pytest.mark.parametrize("shape", [(1, 1), (3, 6, 6), (4, 6), (6, 4)])
def test_lu_backward_error(dtype, shape):
    rng = np.random.default_rng(sum(shape))
    a = _dw(rng.normal(size=shape), dtype, rng)
    packed, pivots, perm = _jit(lax.linalg.lu)(a)
    _, ref_pivots, ref_perm = lax.linalg.lu(a.hi)
    np.testing.assert_array_equal(pivots, ref_pivots)
    np.testing.assert_array_equal(perm, ref_perm)
    (*_, m, n), k = shape, min(shape[-2:])
    dp = to_dec(packed)
    low = np.where(np.tri(m, k, -1, dtype=bool), dp[..., :k], np.eye(m, k, dtype=int))
    up = np.where(~np.tri(k, n, -1, dtype=bool), dp[..., :k, :], D(0))
    pa = np.take_along_axis(to_dec(a), np.asarray(perm)[..., None], -2)
    scale = abs(low) @ abs(up)
    _assert_small(pa - low @ up, scale, C * k * U2[dtype])


def test_solve_inv_det_ill_conditioned(dtype):
    # The Hilbert matrix with its rows moved, so that LU swaps an odd number of them.
    n, cond = (8, 1.6e10) if dtype == jnp.float32 else (13, 1.8e18)
    i = np.arange(n)
    a = 1 / DoubleWord(jnp.asarray(np.add.outer(np.r_[i[:1:-1], i[:2]], i) + 1, dtype))
    b = _dw(np.ones((n, 1)), dtype)

    @_jit
    def f(a, b):
        return jnp.linalg.solve(a, b), jnp.linalg.inv(a), jnp.linalg.det(a)

    rhs = np.hstack([to_dec(b), np.eye(n, dtype=int) * D(1)])
    _, x, det = _dec_lu_solve(to_dec(a), rhs)
    for got, ref in zip(f(a, b), (x[:, :1], x[:, 1:], det), strict=True):
        _assert_small(to_dec(got) - ref, abs(ref).max(), C * n * cond * U2[dtype])


def test_lu_singular(dtype):
    # A zero pivot leaves its column of L zero, as in JAX, and det is 0.
    a = np.zeros((2, 4, 4))
    a[0, :3, :3] = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]]
    plain = jnp.asarray(a, dtype)
    packed, _, perm = _jit(lax.linalg.lu)(_dw(a, dtype))
    np.testing.assert_array_equal(packed.hi, lax.linalg.lu(plain)[0])
    np.testing.assert_array_equal(perm, lax.linalg.lu(plain)[2])
    assert (to_dec(_jit(jnp.linalg.det)(_dw(a, dtype))) == 0).all()
    x = _jit(jnp.linalg.solve)(_dw(a[0], dtype), _dw(np.ones(4), dtype))
    assert not np.isfinite(x.hi).any()


def _check_eigh(a, dtype):
    """``A V = V Λ`` and ``V^T V = I`` to the documented bounds, and the order."""
    w, v = map(to_dec, _jit(jnp.linalg.eigh)(a))
    da, n = to_dec(a), a.shape[-1]
    da, bound = (da + da.mT) / 2, C * n * U2[dtype]
    norm = abs(w).max(-1)[:, None, None]
    _assert_small(da @ v - v * w[:, None, :], norm, bound)
    _assert_small(v.mT @ v - np.eye(n, dtype=int), D(1), 2 * bound)
    assert (np.diff(w) >= 0).all()


def test_eigh_backward_error(dtype):
    rng = np.random.default_rng(5)
    w = np.array(
        [
            [-3.0, -1.0, 0.5, 2.0, 4.0],
            [-1.0, 2.0, 2.0, 2.0, 5.0],  # repeated
            [1.0, 1.0 + 1e-12, 1.0 + 2e-12, 3.0, 3.0 + 1e-9],  # clustered
            [1e-12, 1e-8, 1e-4, 1.0, 1e4],  # graded
            [-3e30, 1e30, 2e30, 3e30, 4e30],  # squares overflow in float32
        ]
    )
    q = np.linalg.qr(rng.normal(size=(5, 5, 5)))[0]
    x = (q * w[:, None]) @ q.mT
    _check_eigh(_dw((x + x.mT) / 2, dtype, rng), dtype)


def test_eigh_many_sweeps(dtype):
    # Repeated and clustered eigenvalues, and rows that grow, converge slowly.
    # The norm of the last one, a Hadamard matrix, is four times its entries.
    rng, n = np.random.default_rng(8), 16
    q = np.linalg.qr(rng.normal(size=(2, n, n)))[0]
    w = np.where(np.arange(n) % 2, 1.0, [[-1.0], [1.0 + 1e-9]])
    grow = np.geomspace(1e-10, 1.0, n)
    x = rng.normal(size=(n, n)) * grow * grow[:, None]
    hadamard = ft.reduce(np.kron, [np.array([[1, 1], [1, -1]])] * 4)
    x = np.stack([*((q * w[:, None]) @ q.mT), x, hadamard])
    _check_eigh(_dw((x + x.mT) / 2, dtype, rng), dtype)


def test_eigh_nearly_diagonal():
    # The squares of these entries off the diagonal lose their `lo` to underflow.
    c, e = 0.9829526543617249, 1.5684483389007252e-14
    _check_eigh(_dw(np.array([[[c, e], [e, c]]]), jnp.float32), jnp.float32)


def test_eigh_not_converged(monkeypatch):
    monkeypatch.setattr("dwax._src.linalg._MAX_SWEEPS", 2)
    x = np.random.default_rng(9).normal(size=(8, 8))
    w, v = _jit(jnp.linalg.eigh)(_dw(np.stack([x + x.T, np.eye(8)]), jnp.float32))
    for y in (w, v):
        assert np.isnan(y.hi[0]).all()
        assert np.isfinite(y.hi[1]).all()


@pytest.mark.parametrize("lower", [True, False])
def test_eigh_options(dtype, lower):
    # The other triangle is not read, and a subset is a slice of the whole.
    rng = np.random.default_rng(6)
    x = rng.normal(size=(4, 4))
    keep = np.tri(4, dtype=bool) if lower else ~np.tri(4, k=-1, dtype=bool)
    a, half = _dw(x + x.T, dtype), _dw(np.where(keep, x + x.T, np.nan), dtype)

    @_jit
    def f(a, half):
        # The order without sorting is up to dwax, which sorts all the same.
        eigh = lax.linalg.eigh
        kw = {"lower": lower, "symmetrize_input": False, "sort_eigenvalues": False}
        return eigh(a), eigh(half, **kw), eigh(half, subset_by_index=(1, 3), **kw)

    full, got, part = (list(map(to_dec, out)) for out in f(a, half))
    for x, y, z in zip(full, got, part, strict=True):
        _assert_small(x - y, abs(x).max(), TOL[dtype])
        _assert_small(y[..., 1:3] - z, abs(x).max(), TOL[dtype])


def test_eigh_not_finite(dtype):
    a = np.stack([np.eye(3)] * 3)
    a[0, 1, 1], a[1, 2, 0], a[1, 0, 2] = np.nan, np.inf, np.inf
    w, v = _jit(jnp.linalg.eigh)(_dw(a, dtype))
    for x in (w, v):
        assert np.isnan(x.hi[:2]).all()
        assert (x.lo == 0).all()
    assert (w.hi[2] == 1).all()


def test_eigh_overflow(dtype):
    # The entries are finite, and the larger eigenvalue is not.
    big = jnp.full((2, 2), 0.9 * jnp.finfo(dtype).max, dtype)
    a = dwax.pair.Pair(big, big * jnp.finfo(dtype).eps / 8)
    w, _ = jax.jit(dwax.pair.eigh)(a)
    assert w.hi[1] == jnp.inf
    assert w.lo[1] == 0


def test_svd_hermitian(dtype):
    # It runs through `eigh`: the one way to get an `svd` so far.
    x = np.random.default_rng(13).normal(size=(4, 4))
    a = _dw(x + x.T, dtype)
    svd = ft.partial(jnp.linalg.svd, hermitian=True)
    u, s, vh = map(to_dec, _jit(svd)(a))
    _assert_small(u * s @ vh - to_dec(a), s.max(), C * 4 * U2[dtype])


def test_eigh_one_by_one():
    _check_eigh(_dw(np.array([[[-3.0]]]), jnp.float32), jnp.float32)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3, 3), (2, 0, 0)])
def test_empty(shape):
    a = DoubleWord(jnp.zeros(shape, jnp.float32))
    assert _jit(jnp.linalg.cholesky)(a).shape == shape
    got = _jit(lax.linalg.lu)(a)
    assert [x.shape for x in got] == [x.shape for x in lax.linalg.lu(a.hi)]
    got = _jit(jnp.linalg.eigh)(a)
    assert [x.shape for x in got] == [x.shape for x in jnp.linalg.eigh(a.hi)]
    for m in (0, 2):
        b = DoubleWord(jnp.zeros((*shape[:-1], m), jnp.float32))
        assert _jit(_solve_lower)(a, b).shape == b.shape


# ---------------------------------------------------------------------------
# Derivatives, against exact difference quotients


def _solves(a, b):
    """The factor of `a`, ``a^-1 b``, and ``b^T U^-T`` for the unit upper `U` of `a`."""
    low = jnp.linalg.cholesky(a)
    opts = {"lower": False, "transpose_a": True, "unit_diagonal": True}
    right = lax.linalg.triangular_solve(a, b.T, **opts)
    return low, jsl.cho_solve((low, True), b), right


def _dec_solves(a, b):
    low = _dec_cholesky((a + a.T) / 2)  # as `jnp.linalg.cholesky` symmetrises
    up = np.triu(a, 1) + np.eye(len(a), dtype=int)
    x = _dec_solve(low.T, _dec_solve(low, b), lower=False)
    return low, x, _dec_solve(up, b, lower=False).T


def _lu_solve(a, b):
    factors = jsl.lu_factor(a)
    return factors[0], jsl.lu_solve(factors, b), jnp.linalg.det(a)


def _eigh_square(a, b):  # squared, as the sign of an eigenvector is free
    w, v = jnp.linalg.eigh(a)
    return w, (v.mT @ b) ** 2


def _dec_eigh_square(a, b):
    w, v = _dec_eigh(a)
    return w, (v.T @ b) ** 2


_CASES = {
    "cholesky": (_solves, _dec_solves),
    "lu": (_lu_solve, _dec_lu_solve),
    "eigh": (_eigh_square, _dec_eigh_square),
}
_H = D(10) ** -200


def _quotient(f, args, dirs):
    """The derivative of `f` along `dirs`, to hundreds of digits."""
    moved = [a + _H * d for a, d in zip(args, dirs, strict=True)]
    return [(p - q) / _H for p, q in zip(f(*moved), f(*args), strict=True)]


def _derivative_args(dtype):
    """A matrix and a right-hand side, then a direction for each."""
    rng = np.random.default_rng(7)
    # `jnp.linalg.det` goes through LU only for matrices larger than 3x3.
    arrays = _spd(rng, (4, 4), 10.0), *(rng.normal(size=(4, n)) for n in (2, 4, 2))
    a, b, da, db = (_dw(x, dtype, rng) for x in arrays)
    return (a, b), (da, db)


@pytest.mark.parametrize("case", _CASES)
def test_jvp(dtype, case):
    f, dec_f = _CASES[case]
    args, dirs = _derivative_args(dtype)

    @jax.jit
    def both(args, dirs):
        inside = quax.quaxify(lambda x, d: jax.jvp(f, x, d))(args, dirs)
        return inside[1], jax.jvp(quax.quaxify(f), args, dirs)[1]

    ref = _quotient(dec_f, [*map(to_dec, args)], [*map(to_dec, dirs)])
    for got in both(args, dirs):
        for g, r in zip(got, ref, strict=True):
            _assert_small(to_dec(g) - r, abs(r).max(), TOL[dtype])


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
@pytest.mark.parametrize("case", _CASES)
def test_grad(dtype, case, remat):
    f, dec_f = _CASES[case]
    args, _ = _derivative_args(dtype)

    def loss(*args):
        return sum(jnp.sum(x**2) for x in f(*args))

    def dec_loss(*args):
        return [sum((x**2).sum() for x in dec_f(*args))]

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


@pytest.mark.parametrize(
    "f",
    [lambda a: lax.linalg.triangular_solve(a, a), lambda a: lax.linalg.lu(a)[0]],
    ids=["triangular_solve", "lu"],
)
def test_grad_stopped(f):
    # A backward rule that returns None reaches ours as a symbolic zero.
    stop = jax.custom_vjp(lambda x: x)
    stop.defvjp(lambda x: (x, None), lambda _, g: (None,))
    (a, _), _ = _derivative_args(jnp.float32)

    def loss(a):
        out = stop(quax.quaxify(f)(a))
        return quax.quaxify(lambda x, y: jnp.sum(x) + jnp.sum(y))(out, a).hi

    assert (to_dec(jax.grad(loss)(a)) == 1).all()


def test_linear_in_b(dtype):
    (a, b), (_, y) = _derivative_args(dtype)
    solve = quax.quaxify(_solve_lower)
    low = np.tril(to_dec(a))
    _, tangent = jax.jvp(ft.partial(solve, a), (b,), (y,))  # `a` has no tangent
    ref = _dec_solve(low, to_dec(y))
    _assert_small(to_dec(tangent) - ref, abs(ref).max(), TOL[dtype])
    # <y, a^-1 b> = <a^-T y, b>. `jax.checkpoint` on newer JAX goes this way.
    (got,) = jax.linear_transpose(ft.partial(solve, a), b)(y)
    ref = _dec_solve(low.T, to_dec(y), lower=False)
    _assert_small(to_dec(got) - ref, abs(ref).max(), TOL[dtype])


def test_grad_repeated_eigenvalues(dtype):
    # The eigenvectors' derivative is infinite here, but nothing uses it.
    def f(a):
        return jnp.sum(jnp.linalg.eigvalsh(a) ** 3)

    a = _dw(np.eye(3) * 2, dtype)
    inside = _jit(jax.grad(f))(a)
    outside = jax.jit(jax.grad(lambda a: quax.quaxify(f)(a).hi))(a)
    for g in (inside, outside):
        _assert_small(to_dec(g) - np.eye(3, dtype=int) * 12, D(12), TOL[dtype])


@pytest.mark.parametrize("case", _CASES)
def test_second_derivative(case):
    f, dec_f = _CASES[case]
    dtype = jnp.float32
    args, dirs = _derivative_args(dtype)

    @quax.quaxify
    def total(xs):
        return sum(jnp.sum(x) for x in xs)

    def along(args, dirs):  # reverse over forward, both outside `quaxify`
        def slope(*args):
            return total(jax.jvp(quax.quaxify(f), args, dirs)[1]).hi

        grads = jax.grad(slope, (0, 1))(*args)
        return quax.quaxify(lambda g, d: total([*map(jnp.multiply, g, d)]))(grads, dirs)

    dec, dec_dirs = [*map(to_dec, args)], [*map(to_dec, dirs)]
    (ref,) = _quotient(
        lambda *x: [sum(t.sum() for t in _quotient(dec_f, x, dec_dirs))],
        dec,
        dec_dirs,
    )
    _assert_small(to_dec(jax.jit(along)(args, dirs)) - ref, abs(ref), 10 * TOL[dtype])


def test_solve_inv_derivatives(dtype):
    args, dirs = _derivative_args(dtype)

    def total(a, b):
        return jnp.sum(jnp.linalg.solve(a, b)) + jnp.sum(jnp.linalg.inv(a))

    def dec_total(a, b):
        eye = np.eye(len(a), dtype=int) * D(1)
        return [_dec_lu_solve(a, np.hstack([b, eye]))[1].sum()]

    def along(args, dirs):  # the second derivative is reverse over forward
        def slope(*args):
            return jax.jvp(total, args, dirs)[1]

        grads = [jax.grad(f, (0, 1))(*args) for f in (total, slope)]
        return [jnp.sum(a * dirs[0]) + jnp.sum(b * dirs[1]) for a, b in grads]

    dec, dec_dirs = [*map(to_dec, args)], [*map(to_dec, dirs)]
    first = _quotient(dec_total, dec, dec_dirs)
    second = _quotient(lambda *x: _quotient(dec_total, x, dec_dirs), dec, dec_dirs)
    got = _jit(along)(args, dirs)
    for g, ref in zip(got, first + second, strict=True):
        _assert_small(to_dec(g) - ref, abs(ref), 10 * TOL[dtype])
    # Outside `quaxify`, quax's rule for the solve subtracts tangents, which raises.
    with pytest.raises(AttributeError, match="_sub"):
        jax.jvp(quax.quaxify(total), args, dirs)


def test_slogdet_derivatives(dtype):
    (a, _), (v, _) = _derivative_args(dtype)

    def logdet(a):
        return jnp.linalg.slogdet(a)[1]

    def inside(a, v):
        slope, bend = jax.jvp(jax.grad(logdet), (a,), (v,))
        return jnp.sum(slope * v), jnp.sum(bend * v)

    @jax.jit
    def along(a, v):
        slope = jax.grad(lambda a: quax.quaxify(logdet)(a).hi)(a)
        outside = quax.quaxify(lambda g, v: jnp.sum(g * v))(slope, v)
        return *quax.quaxify(inside)(a, v), outside

    y = _dec_lu_solve(to_dec(a), to_dec(v))[1]  # a^-1 v
    first, second = y.trace(), -(y @ y).trace()
    for got, ref in zip(along(a, v), (first, second, first), strict=True):
        _assert_small(to_dec(got) - ref, abs(ref), 10 * TOL[dtype])


def test_slogdet_second_derivatives_outside():
    # quax's rule for the solve would give zeros here, so ours raises.
    (a, _), (v, _) = _derivative_args(jnp.float32)
    c = DoubleWord(jnp.float32(3.0))
    scaled = quax.quaxify(lambda a, c: c * jnp.linalg.slogdet(a)[1])
    slope = jax.grad(lambda a, c: scaled(a, c).hi)
    total = quax.quaxify(lambda g, v: jnp.sum(g * v))

    def along(a, c):
        return total(slope(a, c), v).hi

    for run in (along, jax.jit(along)):
        with pytest.raises(NotImplementedError, match="Outside `quaxify`"):
            jax.grad(run)(a, c)
        with pytest.raises(NotImplementedError, match="Outside `quaxify`"):
            jax.jvp(ft.partial(run, c=c), (a,), (v,))
    # The slope is linear in `c`, and a derivative in `c` alone still works.
    ref = _dec_lu_solve(to_dec(a), to_dec(v))[1].trace()
    forward = jax.jvp(ft.partial(slope, a), (c,), (DoubleWord(jnp.float32(1.0)),))[1]
    for got in (jax.grad(along, 1)(a, c), total(forward, v)):
        _assert_small(to_dec(got) - ref, abs(ref), 10 * TOL[jnp.float32])


def test_float32_words_under_x64():
    # They report float64 to JAX, which the derivative rules must allow for.
    with jax.enable_x64(True):
        a = _spd(np.random.default_rng(8), (3, 3), 10.0)

        def loss(x):
            w = jnp.linalg.eigvalsh(x)
            return jnp.sum(jnp.linalg.cholesky(x)) + jnp.sum(w**3)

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


def test_vmap_solve():
    rng = np.random.default_rng(12)
    a = _dw(rng.normal(size=(4, 3, 3)), jnp.float32, rng)
    b = _dw(rng.normal(size=(4, 3, 2)), jnp.float32, rng)
    solve = quax.quaxify(jnp.linalg.solve)
    one = jax.vmap(solve, in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=4)
    assert (to_dec(one(a, b)) == to_dec(solve(a, b))).all()


@pytest.mark.parametrize("f", [lax.linalg.lu, jnp.linalg.eigh], ids=["lu", "eigh"])
def test_vmap_several_outputs(f):
    rng = np.random.default_rng(11)
    a = _dw(rng.normal(size=(4, 3, 3)), jnp.float32, rng)
    several = quax.quaxify(lambda a: list(f(a)))
    refs = jax.jit(several)(a)
    # The pivots and the permutation of `lu` are plain arrays.
    axes = [dwax.MAPPED if isinstance(x, DoubleWord) else 0 for x in refs]
    one = jax.vmap(several, in_axes=dwax.MAPPED, out_axes=axes, axis_size=4)
    for got, ref in zip(jax.jit(one)(a), refs, strict=True):
        exact = to_dec if isinstance(ref, DoubleWord) else np.asarray
        np.testing.assert_array_equal(exact(got), exact(ref))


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


def test_pinv_and_rank_of_a_singular_matrix(dtype):
    # The eigenvalues are 1, s, 0 and 0. The cut-off is the supported page's.
    s = {jnp.float32: 2.0**-30, jnp.float64: 2.0**-80}[dtype]
    sign = np.array([1, -1, 1, -1])
    x = DoubleWord(
        jnp.full((4, 4), 0.25, dtype), jnp.asarray(s / 4 * np.outer(sign, sign), dtype)
    )
    tol = 10 * 4 * float(jnp.finfo(dtype).eps) ** 2

    @_jit
    def f(x):
        pinv = jnp.linalg.pinv(x, rtol=tol, hermitian=True)
        return pinv, jnp.linalg.matrix_rank(x, rtol=tol, hermitian=True)

    pinv, rank = f(x)
    want = 0.25 + np.outer(sign, sign) / (4 * s)
    np.testing.assert_allclose(np.asarray(pinv.hi, np.float64), want, rtol=1e-4)
    assert rank == 2


@pytest.mark.parametrize("name", ["cg", "bicgstab", "gmres"])
def test_iterative_solvers(name, dtype):
    if name == "cg" and jax.__version_info__ >= (0, 12, 1):
        pytest.skip("cg there calls jnp.frexp, which has no dwax rule")
    rng = np.random.default_rng(11)
    m = rng.normal(size=(5, 5))
    a, b = _dw(m @ m.T + 5 * np.eye(5), dtype, rng), _dw(rng.normal(size=5), dtype, rng)
    solve = getattr(jax.scipy.sparse.linalg, name)
    x, _ = _jit(lambda a, b: solve(lambda v: a @ v, b, tol=TOL[dtype]))(a, b)
    db = to_dec(b)
    assert max(abs(to_dec(a) @ to_dec(x) - db)) < D(10 * TOL[dtype]) * max(abs(db))
