# Copyright (c) 2026, Nathaniel Starkman.
"""Dense linear algebra: accuracy against exact (Decimal) references, derivatives
in both orders against JAX's own, and batching."""

import decimal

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

# Unit roundoff squared of each component dtype.
U2 = {jnp.float32: 2.0**-48, jnp.float64: 2.0**-106}
# Constant in the tested backward-error bounds ``C * n * u**2``.
C = 8


def _dw(x: np.ndarray, dtype: type, rng: np.random.Generator) -> DoubleWord:
    """`x` rounded to `dtype`, plus a random genuine ``lo`` (symmetric if `x` is)."""
    hi = x.astype(jnp.dtype(dtype))
    tail = (
        rng.uniform(-0.5, 0.5, x.shape) * np.spacing(np.abs(hi).astype(np.float64)) / 2
    )
    if x.ndim >= 2 and np.array_equal(x, np.swapaxes(x, -1, -2)):
        tail = (tail + np.swapaxes(tail, -1, -2)) / 2
    return DoubleWord.from_parts(jnp.asarray(hi), jnp.asarray(tail, dtype))


def _spd(
    rng: np.random.Generator, shape: tuple[int, ...], n: int, cond: float
) -> np.ndarray:
    """Symmetric positive definite matrices with 2-norm condition number `cond`."""
    q, _ = np.linalg.qr(rng.normal(size=(*shape, n, n)))
    w = np.geomspace(1.0, 1.0 / cond, n)
    a = (q * w[..., None, :]) @ np.swapaxes(q, -1, -2)
    return (a + np.swapaxes(a, -1, -2)) / 2


def _abs(m: np.ndarray) -> np.ndarray:
    return np.vectorize(abs, otypes=[object])(m)


def _mT(m: np.ndarray) -> np.ndarray:  # noqa: N802
    return np.swapaxes(m, -1, -2)


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Batched matrix product of object (Decimal) arrays."""
    return np.einsum("...ij,...jk->...ik", a, b, optimize=False)


def _dec_cholesky(a: np.ndarray) -> np.ndarray:
    """Exact-to-1000-digits Cholesky of one Decimal matrix."""
    n = a.shape[-1]
    lo = np.full((n, n), decimal.Decimal(0), dtype=object)
    for j in range(n):
        s = a[j, j] - sum(lo[j, k] ** 2 for k in range(j))
        lo[j, j] = s.sqrt()
        for i in range(j + 1, n):
            lo[i, j] = (a[i, j] - sum(lo[i, k] * lo[j, k] for k in range(j))) / lo[j, j]
    return lo


def _assert_backward(
    residual: np.ndarray, scale: np.ndarray, n: int, dtype: type
) -> None:
    """``|residual| <= C * n * u**2 * scale`` elementwise."""
    bound = decimal.Decimal(C * n * U2[dtype])
    worst = max(
        float(abs(r) / s) if s else (0.0 if r == 0 else np.inf)
        for r, s in zip(residual.ravel(), scale.ravel(), strict=True)
    )
    assert worst <= bound, (worst / float(U2[dtype]) / n, "n u**2")


# ---------------------------------------------------------------------------
# Cholesky


@pytest.mark.parametrize("n", [1, 3, 6])
def test_cholesky_backward_error(dtype, n):
    rng = np.random.default_rng(n)
    a = _dw(_spd(rng, (4,), n, 1e3), dtype, rng)
    lo = jax.jit(quax.quaxify(jnp.linalg.cholesky))(a)
    da, dl = to_dec(a), to_dec(lo)
    assert all(v == 0 for v in np.triu(dl, 1).ravel())
    _assert_backward(
        da - _matmul(dl, _mT(dl)), _matmul(_abs(dl), _abs(_mT(dl))), n, dtype
    )


@pytest.mark.parametrize("cond", [1e2, 1e6])
def test_cholesky_forward_error(dtype, cond):
    # Against the exact factor of the same (double-word) input: the error is
    # at most about cond(A) * n * u**2 relative.
    rng = np.random.default_rng(int(cond))
    n = 6
    a = _dw(_spd(rng, (3,), n, cond), dtype, rng)
    lo = jax.jit(
        quax.quaxify(lambda x: lax.linalg.cholesky(x, symmetrize_input=False))
    )(a)
    da, dl = to_dec(a), to_dec(lo)
    for k in range(3):
        ref = _dec_cholesky(da[k])
        err = max(abs(g - r) for g, r in zip(dl[k].ravel(), ref.ravel(), strict=True))
        assert float(err / max(abs(r) for r in ref.ravel())) < C * n * cond * U2[dtype]


def test_cholesky_reads_the_lower_triangle(dtype):
    rng = np.random.default_rng(3)
    a = _spd(rng, (), 4, 10.0)
    upper_junk = np.where(np.triu(np.ones((4, 4)), 1) > 0, np.nan, a)
    f = jax.jit(quax.quaxify(lambda x: lax.linalg.cholesky(x, symmetrize_input=False)))
    got = f(_dw(upper_junk, dtype, rng)).to_numpy(np.float64)
    np.testing.assert_allclose(got, np.linalg.cholesky(a), rtol=1e-6, atol=1e-6)


def test_cholesky_not_positive_definite_is_nan(dtype):
    a = np.array(
        [[[4.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, -1.0]], [[2.0, 0.0], [0.0, 3.0]]]
    )
    out = jax.jit(quax.quaxify(jnp.linalg.cholesky))(DoubleWord.from_numpy(a, dtype))
    got = out.to_numpy(np.float64)
    # NaN where JAX gives NaN: the lower triangle (`jnp.linalg.cholesky` zeroes
    # the upper one).
    assert np.isnan(
        np.tril(got[:2])[..., np.tril_indices(2)[0], np.tril_indices(2)[1]]
    ).all()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(jnp.linalg.cholesky(a)))
    np.testing.assert_allclose(got[2], np.sqrt([[2.0, 0.0], [0.0, 3.0]]) * np.eye(2))


# ---------------------------------------------------------------------------
# Triangular solve


@pytest.mark.parametrize("left_side", [True, False])
@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("transpose_a", [False, True])
@pytest.mark.parametrize("unit_diagonal", [False, True])
def test_triangular_solve(dtype, left_side, lower, transpose_a, unit_diagonal):
    rng = np.random.default_rng(5)
    n, m = 5, 3
    t = rng.normal(size=(2, n, n)) + 3 * np.eye(n)
    keep = np.tril(np.ones((n, n))) if lower else np.triu(np.ones((n, n)))
    if unit_diagonal:
        keep = keep - np.eye(n)
    # The other triangle (and a unit diagonal) must not be read: make it NaN.
    t = np.where(keep > 0, t, np.nan)
    b = rng.normal(size=(2, n, m) if left_side else (2, m, n))
    td, bd = _dw(t, dtype, rng), _dw(b, dtype, rng)
    params = {
        "left_side": left_side,
        "lower": lower,
        "transpose_a": transpose_a,
        "unit_diagonal": unit_diagonal,
    }
    x = jax.jit(quax.quaxify(lambda t, b: lax.linalg.triangular_solve(t, b, **params)))(
        td, bd
    )

    tt = to_dec(td)
    tt = np.where(keep > 0, tt, decimal.Decimal(0))
    if unit_diagonal:
        tt = tt + np.eye(n, dtype=int).astype(object) * decimal.Decimal(1)
    op = _mT(tt) if transpose_a else tt
    dx, db = to_dec(x), to_dec(bd)
    prod = _matmul(op, dx) if left_side else _matmul(dx, op)
    scale = _matmul(_abs(op), _abs(dx)) if left_side else _matmul(_abs(dx), _abs(op))
    _assert_backward(db - prod, scale, n, dtype)


def test_solve_triangular_and_cho_solve_vectors(dtype):
    # The `jax.scipy.linalg` entry points, with a batch of vectors.
    rng = np.random.default_rng(6)
    n = 4
    a = _dw(_spd(rng, (3,), n, 1e2), dtype, rng)
    b = _dw(rng.normal(size=(3, n)), dtype, rng)

    def f(a, b):
        c = jnp.linalg.cholesky(a)
        y = jsl.solve_triangular(c, b[..., None], lower=True)[..., 0]
        x = jsl.cho_solve((c, True), b[..., None])[..., 0]
        return y, x

    y, x = jax.jit(quax.quaxify(f))(a, b)
    da, db, dx = to_dec(a), to_dec(b), to_dec(x)
    resid = db - np.einsum("...ij,...j->...i", da, dx, optimize=False)
    scale = np.einsum("...ij,...j->...i", _abs(da), _abs(dx), optimize=False)
    # Two triangular solves and a factorisation: cond(A) enters, so a looser C.
    _assert_backward(resid, scale * 100, n, dtype)
    assert y.hi.shape == (3, n)


# ---------------------------------------------------------------------------
# Derivatives, both orders, against JAX's own rules on the hi words


def _ref_tol(dtype):
    return 1e-5 if dtype == jnp.float32 else 1e-11


def _check_grads(dtype, f, args):
    """`jax.grad` outside `quaxify`, inside it, and `jax.jvp` outside, vs JAX."""
    rng = np.random.default_rng(11)
    plain = [np.asarray(a, jnp.dtype(dtype)) for a in args]
    dws = [_dw(p, dtype, rng) for p in plain]
    # The reference sees the same inputs, rounded to the component dtype.
    plain = [jnp.asarray(d.hi) for d in dws]
    argnums = tuple(range(len(args)))

    def scalar(*xs):
        return jnp.sum(jnp.sin(f(*xs)))

    ref = jax.grad(scalar, argnums)(*plain)
    outside = jax.grad(lambda *xs: quax.quaxify(scalar)(*xs).hi, argnums)(*dws)
    inside = quax.quaxify(jax.grad(scalar, argnums))(*dws)
    tol = _ref_tol(dtype)
    for got in (outside, inside):
        for g, r in zip(got, ref, strict=True):
            np.testing.assert_allclose(g.to_numpy(np.float64), r, rtol=tol, atol=tol)

    tangents = [jnp.asarray(rng.normal(size=p.shape), p.dtype) for p in plain]
    _, ref_t = jax.jvp(f, plain, tangents)
    _, got_t = jax.jvp(quax.quaxify(f), dws, [DoubleWord(t) for t in tangents])
    np.testing.assert_allclose(got_t.to_numpy(np.float64), ref_t, rtol=tol, atol=tol)


def test_cholesky_derivatives(dtype):
    a = _spd(np.random.default_rng(7), (2,), 4, 10.0)
    _check_grads(dtype, jnp.linalg.cholesky, [a])


@pytest.mark.parametrize("left_side", [True, False])
@pytest.mark.parametrize("transpose_a", [False, True])
def test_triangular_solve_derivatives(dtype, left_side, transpose_a):
    rng = np.random.default_rng(8)
    t = np.tril(rng.normal(size=(2, 4, 4))) + 3 * np.eye(4)
    b = rng.normal(size=(2, 4, 3) if left_side else (2, 3, 4))

    def f(t, b):
        return lax.linalg.triangular_solve(
            jnp.tril(t), b, left_side=left_side, lower=True, transpose_a=transpose_a
        )

    _check_grads(dtype, f, [t, b])


# ---------------------------------------------------------------------------
# Batching


def test_vmap_cholesky_solve(dtype):
    rng = np.random.default_rng(9)
    a = _dw(_spd(rng, (5,), 3, 10.0), dtype, rng)
    b = _dw(rng.normal(size=(5, 3, 2)), dtype, rng)

    def f(a, b):
        return jsl.cho_solve((jnp.linalg.cholesky(a), True), b)

    batched = jax.jit(quax.quaxify(f))(a, b).to_numpy(np.float64)
    inside = quax.quaxify(jax.vmap(f))(a, b).to_numpy(np.float64)
    outside = jax.vmap(
        quax.quaxify(f), in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=5
    )(a, b).to_numpy(np.float64)
    # One unbatched operand: the columns of b[0] as a batch, against a[0].
    cols = DoubleWord(
        jnp.moveaxis(b.hi[0], -1, 0)[..., None], jnp.moveaxis(b.lo[0], -1, 0)[..., None]
    )
    half = jax.vmap(
        quax.quaxify(f), in_axes=(None, dwax.MAPPED), out_axes=dwax.MAPPED, axis_size=2
    )(DoubleWord(a.hi[0], a.lo[0]), cols).to_numpy(np.float64)
    np.testing.assert_array_equal(inside, batched)
    np.testing.assert_array_equal(outside, batched)
    np.testing.assert_allclose(
        np.moveaxis(half[..., 0], 0, -1), batched[0], rtol=TOL[dtype]
    )


# ---------------------------------------------------------------------------
# Functions that already compose from supported primitives


def test_norm_cross_block_diag(dtype):
    rng = np.random.default_rng(10)
    v = _dw(rng.normal(size=(2, 3)), dtype, rng)
    m = _dw(rng.normal(size=(3, 3)), dtype, rng)
    dv, dm = to_dec(v), to_dec(m)

    norm = jax.jit(quax.quaxify(lambda v: jnp.linalg.norm(v, axis=-1)))(v)
    fro = jax.jit(quax.quaxify(jnp.linalg.norm))(m)
    one = jax.jit(quax.quaxify(lambda m: jnp.linalg.norm(m, ord=1)))(m)
    inf = jax.jit(quax.quaxify(lambda v: jnp.linalg.norm(v, ord=jnp.inf, axis=-1)))(v)
    cross = jax.jit(quax.quaxify(lambda v: jnp.cross(v[0], v[1])))(v)
    bd = jax.jit(quax.quaxify(jsl.block_diag))(m, v)

    tol = decimal.Decimal(8 * U2[dtype])
    for got, ref in (
        (norm, [sum(x * x for x in row).sqrt() for row in dv]),
        (fro, [sum(x * x for x in dm.ravel()).sqrt()]),
        (one, [max(sum(abs(x) for x in col) for col in dm.T)]),
        (inf, [max(abs(x) for x in row) for row in dv]),
    ):
        for g, r in zip(to_dec(got).ravel(), ref, strict=True):
            assert abs(g - r) <= tol * r
    a, b = dv
    ref = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
    scale = [
        abs(a[1] * b[2]) + abs(a[2] * b[1]),
        abs(a[2] * b[0]) + abs(a[0] * b[2]),
        abs(a[0] * b[1]) + abs(a[1] * b[0]),
    ]
    for g, r, s in zip(to_dec(cross), ref, scale, strict=True):
        assert abs(g - r) <= tol * s
    got = to_dec(bd)
    assert got.shape == (5, 6)
    assert (got[:3, :3] == dm).all()
    assert (got[3:, 3:] == dv).all()
    assert all(x == 0 for x in got[:3, 3:].ravel())
    assert all(x == 0 for x in got[3:, :3].ravel())


# ---------------------------------------------------------------------------
# Symmetric eigendecomposition

# Constant in the tested bounds ``C_EIGH * n * u**2 * max|A|``: Jacobi
# accumulates a few u**2 per rotation into each column (observed: residual
# below 1.5 n u**2, loss of orthogonality below 4 n u**2).
C_EIGH = 16


def _dec_eigh(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues (ascending) and eigenvectors of one Decimal matrix, by Jacobi."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        n = a.shape[0]
        a = a.copy()
        v = np.eye(n, dtype=int).astype(object) * decimal.Decimal(1)
        one, tiny = decimal.Decimal(1), decimal.Decimal(10) ** -70
        for _ in range(50):
            off = max(
                (abs(a[p, q]) for p in range(n) for q in range(n) if p != q), default=0
            )
            if off < tiny:
                break
            for p in range(n - 1):
                for q in range(p + 1, n):
                    if a[p, q] == 0:
                        continue
                    tau = (a[q, q] - a[p, p]) / (2 * a[p, q])
                    t = (one if tau >= 0 else -one) / (
                        abs(tau) + (1 + tau * tau).sqrt()
                    )
                    c = 1 / (1 + t * t).sqrt()
                    s = t * c
                    rp, rq = a[p].copy(), a[q].copy()
                    a[p], a[q] = c * rp - s * rq, s * rp + c * rq
                    cp, cq = a[:, p].copy(), a[:, q].copy()
                    a[:, p], a[:, q] = c * cp - s * cq, s * cp + c * cq
                    vp, vq = v[:, p].copy(), v[:, q].copy()
                    v[:, p], v[:, q] = c * vp - s * vq, s * vp + c * vq
        w = np.array([a[i, i] for i in range(n)], dtype=object)
        order = sorted(range(n), key=lambda i: w[i])
        return w[order], v[:, order]


def _spectrum(
    rng: np.random.Generator, shape: tuple[int, ...], w: np.ndarray
) -> np.ndarray:
    """Symmetric matrices ``Q diag(w) Q^T`` with random orthogonal ``Q``."""
    q, _ = np.linalg.qr(rng.normal(size=(*shape, len(w), len(w))))
    a = (q * w) @ _mT(q)
    return (a + _mT(a)) / 2


def _eigh_cases(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    x = rng.normal(size=(4, n, n))
    ladder = 2.0 + np.arange(n)
    return {
        "random": x + _mT(x),
        "cluster": _spectrum(rng, (4,), np.r_[1.0, 1 + 1e-9, ladder][:n]),
        "near-degenerate": _spectrum(
            rng, (4,), np.r_[1.0, 1 + 1e-20, 1 + 2e-20, ladder][:n]
        ),
        "degenerate": _spectrum(rng, (4,), np.r_[1.0, 1.0, 1.0, ladder][:n]),
        "graded": _spectrum(rng, (4,), np.geomspace(1.0, 1e-12, n)),
    }


@pytest.mark.parametrize("n", [1, 3, 6])
@pytest.mark.parametrize(
    "kind", ["random", "cluster", "near-degenerate", "degenerate", "graded"]
)
def test_eigh_backward_error(dtype, n, kind):
    rng = np.random.default_rng(20 + n)
    a = _dw(_eigh_cases(n, rng)[kind], dtype, rng)
    w, v = jax.jit(quax.quaxify(jnp.linalg.eigh))(a)
    da, dw_, dv = to_dec(a), to_dec(w), to_dec(v)
    eye = np.eye(n, dtype=int).astype(object) * decimal.Decimal(1)
    bound = decimal.Decimal(C_EIGH * n * U2[dtype])
    for k in range(da.shape[0]):
        scale = max(abs(x) for x in da[k].ravel())
        resid = da[k] @ dv[k] - dv[k] * dw_[k][None, :]
        assert max(abs(x) for x in resid.ravel()) <= bound * scale
        orth = _mT(dv[k]) @ dv[k] - eye
        assert max(abs(x) for x in orth.ravel()) <= bound
        assert list(dw_[k]) == sorted(dw_[k])
        # Eigenvalues are well conditioned (Weyl): within the backward error.
        ref_w, _ = _dec_eigh(da[k])
        assert (
            max(abs(g - r) for g, r in zip(dw_[k], ref_w, strict=True)) <= bound * scale
        )


def test_eigh_eigenvectors_against_reference(dtype):
    # Separated eigenvalues: each eigenvector is within about
    # n u**2 max|A| / gap of the exact one (Davis-Kahan).
    rng = np.random.default_rng(30)
    n = 6
    a = _dw(_spectrum(rng, (3,), np.r_[1.0, 2.0, 3.5, 5.0, 7.0, 9.0]), dtype, rng)
    _, v = jax.jit(quax.quaxify(jnp.linalg.eigh))(a)
    da, dv = to_dec(a), to_dec(v)
    for k in range(3):
        _, ref_v = _dec_eigh(da[k])
        for j in range(n):
            got, ref = dv[k][:, j], ref_v[:, j]
            if sum(g * r for g, r in zip(got, ref, strict=True)) < 0:
                ref = -ref
            err = max(abs(g - r) for g, r in zip(got, ref, strict=True))
            # max|A| <= 9 and the smallest gap is 1.
            assert err <= decimal.Decimal(C_EIGH * n * U2[dtype] * 9)


def test_eigh_exactly_repeated_eigenvalue(dtype):
    # [[2, 1, 0], [1, 2, 0], [0, 0, 3]] has eigenvalues 1, 3, 3.
    a = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
    w, v = jax.jit(quax.quaxify(jnp.linalg.eigh))(DoubleWord.from_numpy(a, dtype))
    dw_, dv = to_dec(w), to_dec(v)
    for g, r in zip(dw_, (1, 3, 3), strict=True):
        assert abs(g - r) <= 8 * decimal.Decimal(U2[dtype])
    da = np.vectorize(decimal.Decimal, otypes=[object])(a)
    resid = da @ dv - dv * dw_[None, :]
    assert max(abs(x) for x in resid.ravel()) <= 8 * decimal.Decimal(U2[dtype])


def test_eigvalsh_and_triangles(dtype):
    rng = np.random.default_rng(31)
    a = _spectrum(rng, (2,), np.r_[-1.0, 0.5, 4.0])
    want = np.linalg.eigvalsh(a)
    w = jax.jit(quax.quaxify(jnp.linalg.eigvalsh))(_dw(a, dtype, rng))
    np.testing.assert_allclose(w.to_numpy(np.float64), want, rtol=1e-6)
    for lower in (True, False):
        # Only the named triangle is read: put NaNs in the other one.
        junk = np.triu(np.ones((3, 3)), 1) if lower else np.tril(np.ones((3, 3)), -1)
        x = np.where(junk > 0, np.nan, a)

        def f(x, lower=lower):
            return lax.linalg.eigh(x, lower=lower, symmetrize_input=False)[1]

        got = jax.jit(quax.quaxify(f))(_dw(x, dtype, rng)).to_numpy(np.float64)
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_eigh_subset_by_index(dtype):
    rng = np.random.default_rng(32)
    a = _dw(_spectrum(rng, (2,), np.r_[1.0, 2.0, 3.0, 4.0]), dtype, rng)

    def f(a):
        return lax.linalg.eigh(a, subset_by_index=(1, 3))

    v, w = jax.jit(quax.quaxify(f))(a)
    full_w, full_v = jax.jit(quax.quaxify(jnp.linalg.eigh))(a)
    assert v.hi.shape == (2, 4, 2)
    np.testing.assert_array_equal(
        w.to_numpy(np.float64), full_w.to_numpy(np.float64)[:, 1:3]
    )
    np.testing.assert_array_equal(
        np.abs(v.to_numpy(np.float64)), np.abs(full_v.to_numpy(np.float64)[..., 1:3])
    )


def test_eigh_derivatives(dtype):
    # Functions of the eigenvectors that do not depend on their signs.
    a = _spectrum(np.random.default_rng(33), (2,), np.r_[1.0, 2.0, 4.0])
    weights = np.arange(9.0).reshape(3, 3)

    def f(a):
        w, v = jnp.linalg.eigh(a)
        return jnp.concatenate([w, jnp.sum(v * v * weights, axis=-1)], axis=-1)

    _check_grads(dtype, f, [a])


def test_vmap_eigh(dtype):
    rng = np.random.default_rng(34)
    a = _dw(_spectrum(rng, (4,), np.r_[1.0, 2.0, 4.0]), dtype, rng)
    batched = jax.jit(quax.quaxify(jnp.linalg.eigvalsh))(a).to_numpy(np.float64)
    inside = quax.quaxify(jax.vmap(jnp.linalg.eigvalsh))(a).to_numpy(np.float64)
    outside = jax.vmap(
        quax.quaxify(jnp.linalg.eigvalsh),
        in_axes=dwax.MAPPED,
        out_axes=dwax.MAPPED,
        axis_size=4,
    )(a).to_numpy(np.float64)
    np.testing.assert_array_equal(inside, batched)
    np.testing.assert_array_equal(outside, batched)
