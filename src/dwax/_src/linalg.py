# Copyright (c) 2026, Nathaniel Starkman.
"""Small dense linear algebra on ``(hi, lo)`` pairs, and its derivatives.

The algorithms here are the ``expand`` rules behind `dwax._src.prims.Linalg`.
Each works on a stack of matrices, ``(..., n, n)``, with a Python loop over the
``n`` columns (or rows): every step is a few double-word operations vectorised
over the batch and the column, so the graph grows with ``n``, not with ``n**2``
or with the batch. They are meant for small matrices. `eigh` instead scans
over its rotations, so its graph does not grow with ``n`` at all.

Inner products are double-word products summed pairwise, so in the classical
error analyses (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
ed., SIAM 2002, chapters 8 and 10) the unit roundoff becomes a small multiple
of ``u**2``.

The ``*_tangent`` functions are JAX's own forward-mode formulas for these
primitives, written on the primitive's outputs instead of recomputing them.
`prims.Linalg` runs them through `quax.quaxify` on `DoubleWord`s for `jax.jvp`
and, transposed by JAX, for `jax.grad`.
"""

__all__ = (
    "cholesky",
    "cholesky_tangent",
    "eigh",
    "eigh_tangent",
    "triangular_solve",
    "triangular_solve_tangent",
)

import math
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import lax

from . import ops
from .fence import fence
from .ops import P, Pair


def _at(p: Pair, idx: Any) -> Pair:
    """``p[idx]`` on both words."""
    return Pair(p.hi[idx], p.lo[idx])


def _to(p: Pair, shape: tuple[int, ...]) -> Pair:
    """Broadcast both words to `shape`."""
    return Pair(jnp.broadcast_to(p.hi, shape), jnp.broadcast_to(p.lo, shape))


def _mT(p: Pair) -> Pair:  # noqa: N802
    return Pair(jnp.swapaxes(p.hi, -1, -2), jnp.swapaxes(p.lo, -1, -2))


def _set(p: Pair, idx: Any, v: Pair) -> Pair:
    """``p.at[idx].set(v)`` on both words."""
    return Pair(p.hi.at[idx].set(v.hi), p.lo.at[idx].set(v.lo))


def _recip(x: Pair) -> Pair:
    # The 1 behind a barrier: XLA folds TwoSum's error term when an operand
    # is a constant (see `prims._pair`).
    one = lax.optimization_barrier((jnp.ones_like(x.hi), jnp.zeros_like(x.lo)))
    return ops.div(Pair(*one), x)


def _dot(a: Pair, b: Pair, axis: int) -> Pair:
    """``sum(a * b, axis)``: double-word products, summed pairwise.

    A fence after the products and after each level of the sum stops XLA from
    recomputing the products inside every consumer (see `fence`).
    """
    p = fence(ops.mul(a, b))
    hi, lo = jnp.moveaxis(p.hi, axis, 0), jnp.moveaxis(p.lo, axis, 0)
    while hi.shape[0] > 1:
        h = hi.shape[0] // 2
        s = fence(ops.add(Pair(hi[:h], lo[:h]), Pair(hi[h : 2 * h], lo[h : 2 * h])))
        hi = jnp.concatenate([s.hi, hi[2 * h :]])
        lo = jnp.concatenate([s.lo, lo[2 * h :]])
    return Pair(hi[0], lo[0])


# ---------------------------------------------------------------------------
# Cholesky


def cholesky(a: Pair) -> Pair:
    """Lower Cholesky factor of each ``(..., n, n)`` matrix, from its lower triangle.

    Left-looking, one column per step: ``s_i = a_ij - sum_{k<j} l_ik l_jk``
    for the rows ``i >= j``, then ``l_jj = sqrt(s_j)`` and ``l_ij = s_i / l_jj``
    (a product with one reciprocal). A matrix that is not positive definite
    gives all NaNs, as `jax.lax.linalg.cholesky` does on CPU.
    """
    n = a.shape[-1]
    out = P(jnp.zeros_like(a.hi))
    ok = jnp.ones(a.shape[:-2], bool)
    for j in range(n):
        s = _at(a, (..., slice(j, None), j))
        if j:
            below = _at(out, (..., slice(j, None), slice(0, j)))
            s = ops.sub(
                s,
                _dot(
                    below,
                    _to(_at(below, (..., slice(0, 1), slice(None))), below.shape),
                    -1,
                ),
            )
        ok &= s.hi[..., 0] > 0
        col = ops.sqrt(_at(s, (..., slice(0, 1))))
        if j < n - 1:
            rest = _at(s, (..., slice(1, None)))
            rest = ops.mul(rest, _to(_recip(col), rest.shape))
            col = Pair(*(jnp.concatenate(w, -1) for w in zip(col, rest, strict=True)))
        out = _set(out, (..., slice(j, None), j), fence(col))
    keep = ok[..., None, None]
    nan = jnp.asarray(jnp.nan, a.hi.dtype)
    return Pair(jnp.where(keep, out.hi, nan), jnp.where(keep, out.lo, 0))


def cholesky_tangent(primals: Any, outs: Any, tangents: Any) -> Any:
    """JAX's `cholesky` jvp (Murray, arXiv:1602.07527), given the factor."""
    del primals
    (low,), (sigma_dot,) = outs, tangents
    n = low.shape[-1]
    halve_diagonal = 1 + jnp.eye(n, dtype=jnp.result_type(float))
    tmp = lax.linalg.triangular_solve(
        low, sigma_dot, left_side=False, transpose_a=True, conjugate_a=True, lower=True
    )
    x = lax.linalg.triangular_solve(low, tmp, left_side=True, lower=True)
    return (low @ (jnp.tril(x) / halve_diagonal),)


# ---------------------------------------------------------------------------
# Triangular solve


def _substitute(a: Pair, b: Pair, *, lower: bool, unit_diagonal: bool) -> Pair:
    """Solve ``a @ x = b``, reading only the `lower` (or upper) triangle of `a`.

    One row of ``x`` per step, ``x_i = (b_i - sum_k a_ik x_k) / a_ii``, the
    division a product with the reciprocals of the diagonal, formed once.
    """
    n = a.shape[-1]
    if not unit_diagonal:
        inv = fence(_recip(Pair(*(jnp.diagonal(w, 0, -2, -1) for w in a))))
    x = P(jnp.zeros_like(b.hi))
    for i in range(n) if lower else range(n - 1, -1, -1):
        r = _at(b, (..., i, slice(None)))
        known = slice(0, i) if lower else slice(i + 1, n)
        solved = _at(x, (..., known, slice(None)))
        if solved.shape[-2]:
            coef = _to(_at(a, (..., i, known, None)), solved.shape)
            r = ops.sub(r, _dot(coef, solved, -2))
        if not unit_diagonal:
            r = ops.mul(r, _to(_at(inv, (..., slice(i, i + 1))), r.shape))
        x = _set(x, (..., i, slice(None)), fence(r))
    return x


def triangular_solve(  # noqa: PLR0913  # lax.linalg.triangular_solve's parameters
    a: Pair,
    b: Pair,
    *,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    conjugate_a: bool,
    unit_diagonal: bool,
) -> Pair:
    """`jax.lax.linalg.triangular_solve` by forward or back substitution."""
    del conjugate_a  # real only
    if transpose_a:
        a, lower = _mT(a), not lower
    if left_side:
        return _substitute(a, b, lower=lower, unit_diagonal=unit_diagonal)
    # x @ a = b  <=>  a^T @ x^T = b^T
    x = _substitute(_mT(a), _mT(b), lower=not lower, unit_diagonal=unit_diagonal)
    return _mT(x)


def triangular_solve_tangent(
    primals: Any, outs: Any, tangents: Any, **params: Any
) -> Any:
    """JAX's `triangular_solve` jvp, given the solution."""
    from jax._src.lax.linalg import _triangular_solve_jvp_rule_a  # noqa: PLC0415

    (a, b), (x,), (da, db) = primals, outs, tangents
    return (
        _triangular_solve_jvp_rule_a(da, x, a, b, **params)
        + lax.linalg.triangular_solve(a, db, **params),
    )


# ---------------------------------------------------------------------------
# Symmetric eigendecomposition


def _f(fn: Any) -> Any:
    """`fn`, then a fence: one XLA fusion per double-word operation."""
    return lambda *xs: fence(fn(*xs))


_add, _sub, _mul, _div, _sqrt = (
    _f(f) for f in (ops.add, ops.sub, ops.mul, ops.div, ops.sqrt)
)


def _const(value: float, like: Pair) -> Pair:
    # Behind a barrier, as in `_recip`.
    full = jnp.full(like.hi.shape, value, like.hi.dtype)
    return Pair(*lax.optimization_barrier((full, jnp.zeros_like(full))))


def _pick(mask: Any, x: Pair, y: Pair) -> Pair:
    return Pair(jnp.where(mask, x.hi, y.hi), jnp.where(mask, x.lo, y.lo))


def _rotate(carry: tuple[Pair, Pair], pq: Any) -> tuple[tuple[Pair, Pair], None]:
    """One Jacobi rotation, zeroing entry ``(p, q)`` of ``a``; ``v`` follows.

    The angle is the smaller root of Golub and Van Loan's ``sym.schur2``,
    ``t = sign(d) 2 a_pq / (|d| + sqrt(d**2 + 4 a_pq**2))`` with
    ``d = a_qq - a_pp``; the diagonal is updated as ``a_pp - t a_pq`` and
    ``a_qq + t a_pq`` (Rutishauser). ``p`` and ``q`` are traced, so one sweep
    is a `lax.scan` and compiles once whatever ``n``.
    """
    a, v = carry
    p, q = pq[0], pq[1]
    n = a.shape[-1]

    def take(x: Pair, i: Any, axis: int) -> Pair:
        return Pair(
            *(lax.dynamic_index_in_dim(w, i, w.ndim + axis, keepdims=False) for w in x)
        )

    rp, rq = take(a, p, -2), take(a, q, -2)
    app, aqq, apq = take(rp, p, -1), take(rq, q, -1), take(rp, q, -1)
    d = _sub(aqq, app)
    two = Pair(apq.hi * 2, apq.lo * 2)
    den = _add(ops.abs(d), _sqrt(_add(_mul(d, d), _mul(two, two))))
    zero = den.hi == 0  # a_pq = 0 and d = 0: no rotation
    sign = jnp.where(d.hi >= 0, 1, -1).astype(d.hi.dtype)
    t = _div(Pair(two.hi * sign, two.lo * sign), _pick(zero, _const(1, den), den))
    t = _pick(zero, _const(0, t), t)
    one = _const(1, t)
    c = _div(one, _sqrt(_add(one, _mul(t, t))))
    s = _mul(t, c)
    cb, sb = _to(_at(c, (..., None)), rp.shape), _to(_at(s, (..., None)), rp.shape)
    tapq = _to(_at(_mul(t, apq), (..., None)), rp.shape)
    idx = jnp.arange(n)
    at_p, at_q = idx == p, idx == q
    zeros = _const(0, rp)
    new_p = _sub(_mul(cb, rp), _mul(sb, rq))
    new_p = _pick(
        at_p,
        _sub(_to(_at(app, (..., None)), rp.shape), tapq),
        _pick(at_q, zeros, new_p),
    )
    new_q = _add(_mul(sb, rp), _mul(cb, rq))
    new_q = _pick(
        at_q,
        _add(_to(_at(aqq, (..., None)), rp.shape), tapq),
        _pick(at_p, zeros, new_q),
    )
    # Rows p and q, then (by symmetry) columns p and q.
    a = _pick(at_p[:, None], _at(new_p, (..., None, slice(None))), a)
    a = _pick(at_q[:, None], _at(new_q, (..., None, slice(None))), a)
    a = _pick(at_p, _at(new_p, (..., slice(None), None)), a)
    a = _pick(at_q, _at(new_q, (..., slice(None), None)), a)
    vp, vq = take(v, p, -1), take(v, q, -1)
    new_vp = _sub(_mul(cb, vp), _mul(sb, vq))
    new_vq = _add(_mul(sb, vp), _mul(cb, vq))
    v = _pick(at_p, _at(new_vp, (..., slice(None), None)), v)
    v = _pick(at_q, _at(new_vq, (..., slice(None), None)), v)
    return (a, v), None


def _max_sweeps(n: int) -> int:
    # Cyclic Jacobi converges quadratically; random 3x3 matrices need 5 sweeps
    # to reach u**2 for float64 words, 6x6 ones 7. The loop stops earlier once
    # converged; this only caps it.
    return 6 + math.ceil(math.log2(max(n, 2)))


def eigh(
    a: Pair,
    *,
    lower: bool,
    sort_eigenvalues: bool,
    subset_by_index: tuple[int, int] | None,
    algorithm: Any,
) -> tuple[Pair, Pair]:
    """`jax.lax.linalg.eigh` by cyclic Jacobi in double-word arithmetic.

    Reads the `lower` (or upper) triangle. Sweeps of rotations over every
    ``(p, q)``, ``p < q``, run until the off-diagonal entries are below
    ``eps**2`` times the largest entry (``eps`` of the component dtype), at
    most `_max_sweeps` of them. The matrix is first scaled by a power of two
    (exactly) so that its largest entry is about 1, so no square overflows.
    Returns the eigenvectors, as columns, and the eigenvalues, ascending if
    `sort_eigenvalues`.
    """
    del algorithm
    n = a.shape[-1]
    tri = jnp.tril if lower else jnp.triu
    strict = (lambda x: jnp.tril(x, -1)) if lower else (lambda x: jnp.triu(x, 1))
    a = Pair(*(tri(w) + jnp.swapaxes(strict(w), -1, -2) for w in a))
    _, e = jnp.frexp(jnp.max(jnp.abs(a.hi), axis=(-2, -1)))
    a = Pair(*(jnp.ldexp(w, -e[..., None, None]) for w in a))

    v = P(jnp.broadcast_to(jnp.eye(n, dtype=a.hi.dtype), a.shape))
    pairs = np.stack(np.triu_indices(n, 1), -1).astype(np.int32)  # (p, q), p < q
    eps2 = float(jnp.finfo(a.hi.dtype).eps) ** 2
    off_diag = ~np.eye(n, dtype=bool)

    def unconverged(carry: Any) -> Any:
        k, a, _ = carry
        off = jnp.max(jnp.where(off_diag, jnp.abs(a.hi), 0), initial=0)
        return (k < _max_sweeps(n)) & (off > eps2 * jnp.max(jnp.abs(a.hi), initial=0))

    def sweep(carry: Any) -> Any:
        k, a, v = carry
        (a, v), _ = lax.scan(_rotate, (a, v), pairs)
        return k + 1, a, v

    _, a, v = lax.while_loop(unconverged, sweep, (0, a, v))
    w = Pair(*(jnp.diagonal(x, axis1=-2, axis2=-1) for x in a))
    w = Pair(*(jnp.ldexp(x, e[..., None]) for x in w))
    if sort_eigenvalues:
        order = jnp.lexsort((w.lo, w.hi), axis=-1)
        w = Pair(*(jnp.take_along_axis(x, order, -1) for x in w))
        v = Pair(*(jnp.take_along_axis(x, order[..., None, :], -1) for x in v))
    if subset_by_index is not None:
        start, stop = subset_by_index
        w = _at(w, (..., slice(start, stop)))
        v = _at(v, (..., slice(None), slice(start, stop)))
    return v, w


def eigh_tangent(
    primals: Any, outs: Any, tangents: Any, *, subset_by_index: Any, **_: Any
) -> Any:
    """JAX's `eigh` jvp (first-order perturbation theory), given ``v`` and ``w``."""
    (a,), (v, w), (a_dot,) = primals, outs, tangents
    n = a.shape[-1]
    if subset_by_index not in (None, (0, n)):
        msg = "Derivatives not defined for partial eigen decomposition."
        raise NotImplementedError(msg)
    eye = jnp.eye(n, dtype=jnp.result_type(float))
    # 1 / (w_j - w_i) off the diagonal, 0 on it (inf for equal eigenvalues, as in JAX).
    f = 1 / (eye + w[..., None, :] - w[..., :, None]) - eye
    vt_adot_v = jnp.swapaxes(v, -1, -2) @ a_dot @ v
    dv = v @ (f * vt_adot_v)
    dw = jnp.sum(vt_adot_v * eye, axis=-1)  # the diagonal, without a gather
    return dv, dw
