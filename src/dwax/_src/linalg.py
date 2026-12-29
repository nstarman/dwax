# Copyright (c) 2026, Nathaniel Starkman.
"""Small dense linear algebra on ``(hi, lo)`` pairs.

The implementations (the ``expand`` rules) behind `dwax._src.prims.Linalg`;
nothing here knows about hijax or quax. Each works on a stack of matrices, with
a `jax.lax.fori_loop` over the ``n`` columns or rows (for `eigh`, over the pairs
of them), so the graph and the compile time grow only slowly with ``n``.

Except in `eigh`, inner products are double-word products summed pairwise, and
the updates of LU are double-word too, so the classical backward-error bounds
(Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002,
chapters 8 to 10) hold with the unit roundoff replaced by a small multiple of
``u**2``.
"""

__all__ = ("cholesky", "eigh", "lu", "triangular_solve")

from typing import Any

import jax.numpy as jnp
from jax import lax

from . import ops
from .fence import fence
from .ops import P, Pair, _fixup
from .transcendental import _exponent, _ldexp, _scalar

# About ten sweeps are enough, or a few times that where eigenvalues repeat.
_MAX_SWEEPS = 100


def _at(p: Pair, idx: Any) -> Pair:
    """``p[idx]`` on both words."""
    return Pair(p.hi[idx], p.lo[idx])


def _set(p: Pair, idx: Any, v: Pair) -> Pair:
    """``p.at[idx].set(v)`` on both words."""
    return Pair(p.hi.at[idx].set(v.hi), p.lo.at[idx].set(v.lo))


def _mT(p: Pair) -> Pair:  # noqa: N802
    return Pair(jnp.matrix_transpose(p.hi), jnp.matrix_transpose(p.lo))


def _dot(a: Pair, b: Pair, axis: int) -> Pair:
    """``sum(a * b, axis)``: double-word products, summed pairwise."""
    # Fenced, so that XLA does not recompute the products in every consumer.
    return fence(ops.pairwise_sum(fence(ops.mul(a, b)), axis))


def cholesky(a: Pair) -> Pair:
    """Lower Cholesky factor of each ``(..., n, n)`` matrix, from its lower triangle.

    Left-looking, one column per step: ``s_i = a_ij - sum_{k<j} l_ik l_jk``
    for the rows ``i >= j``, then ``l_jj = sqrt(s_j)`` and ``l_ij = s_i / l_jj``.
    A matrix that is not positive definite gives NaNs, as
    `jax.lax.linalg.cholesky` does on CPU.
    """
    n = a.shape[-1]
    if a.shape[-2:] != (n, n):
        msg = f"cholesky needs square matrices, got shape {a.shape}."
        raise ValueError(msg)
    if a.hi.size == 0:
        return a

    def column(j: Any, out: Pair) -> Pair:
        # Columns j and later of `out` are still zero, so the sum runs over k < j.
        # What lands above the diagonal stays there, and is dropped at the end.
        row = _at(out, (..., j, None, slice(None)))
        s = fence(ops.sub(_at(a, (..., j)), _dot(out, row, -1)))
        diag = fence(ops.sqrt(_at(s, (..., j, None))))
        out = _set(out, (..., j), fence(ops.div(s, diag)))
        return _set(out, (..., j, j), _at(diag, (..., 0)))

    out = lax.fori_loop(0, n, column, P(jnp.zeros_like(a.hi)))
    ok = jnp.all(jnp.diagonal(out.hi, 0, -2, -1) > 0, -1)[..., None, None]
    return Pair(
        jnp.where(ok, jnp.tril(out.hi), jnp.nan), jnp.where(ok, jnp.tril(out.lo), 0)
    )


def eigh(
    a: Pair,
    *,
    lower: bool,
    subset_by_index: tuple[int, int] | None,
    **_: Any,  # always Jacobi; always sorted, as in JAX on CPU and GPU
) -> list[Pair]:
    """`jax.lax.linalg.eigh` by cyclic Jacobi, from one triangle of each matrix.

    Each sweep zeroes the entries ``(p, q)``, ``p < q``, in turn with the
    rotation of Golub and Van Loan (*Matrix Computations*, 4th ed., section
    8.5), and sweeps run until every entry off the diagonal is below about
    ``eps**2`` times the largest entry of the matrix. Returns the eigenvectors,
    as columns, and the eigenvalues. A matrix that is not finite, or that has not
    converged after `_MAX_SWEEPS`, gives NaNs.
    """
    n = a.shape[-1]
    if a.shape[-2:] != (n, n):
        msg = f"eigh needs square matrices, got shape {a.shape}."
        raise ValueError(msg)
    kept = slice(*(subset_by_index or (0, n)))
    if a.hi.size == 0:
        v = _at(a, (..., kept))
        return [v, P(jnp.zeros((*v.shape[:-2], v.shape[-1]), v.hi.dtype))]
    a = a if lower else _mT(a)
    a = Pair(*(jnp.tril(w) + jnp.matrix_transpose(jnp.tril(w, -1)) for w in a))
    # Scaled exactly, so that the largest entry is near 1 and no square overflows.
    top = jnp.max(jnp.abs(a.hi), (-2, -1), keepdims=True)
    exponent = _exponent(top)
    a = _ldexp(a, -exponent)
    tol = jnp.finfo(a.hi.dtype).eps ** 2
    ps, qs = jnp.triu_indices(n, 1)  # not NumPy's: Pallas refuses constants
    add, sub, mul, div = (
        lambda x, y, op=op: fence(op(x, y))
        for op in (ops.add, ops.sub, ops.mul, ops.div)
    )

    one = _scalar(1.0, top[..., 0])  # behind a barrier, or XLA folds error terms

    def rotate(i: Any, x: Pair) -> Pair:
        p, q = ps[i], qs[i]
        app, aqq, apq = (_at(x, (..., *j, None)) for j in ((p, p), (q, q), (p, q)))
        # tan = sin / cos is the smaller root, so the angle is at most pi / 4.
        d = sub(aqq, app)
        sign = jnp.where(d.hi < 0, -2, 2).astype(d.hi.dtype)
        sin = Pair(apq.hi * sign, apq.lo * sign)
        cos = add(ops.abs(d), fence(ops.sqrt(add(mul(d, d), mul(sin, sin)))))
        # Normalised through the tangent: next to 1, its square cannot underflow.
        tan = div(sin, cos)
        tan = Pair(*(jnp.where(jnp.abs(apq.hi) <= tol, 0, t) for t in tan))
        cos = div(one, fence(ops.sqrt(add(one, mul(tan, tan)))))
        sin = mul(tan, cos)
        for at in (lambda j: (..., j), lambda j: (..., j, slice(None))):
            xp, xq = _at(x, at(p)), _at(x, at(q))
            x = _set(x, at(p), sub(mul(cos, xp), mul(sin, xq)))
            x = _set(x, at(q), add(mul(sin, xp), mul(cos, xq)))
        zero = P(jnp.zeros((), x.hi.dtype))
        return _set(_set(x, (..., p, q), zero), (..., q, p), zero)

    def unconverged(x: Pair) -> Any:  # for each matrix
        return jnp.any(jnp.abs(x.hi[..., ps, qs]) > tol, -1)

    def go_on(carry: Any) -> Any:
        sweeps, x = carry
        return (sweeps < _MAX_SWEEPS) & jnp.any(unconverged(x))

    def sweep(carry: Any) -> Any:
        sweeps, x = carry
        return sweeps + 1, lax.fori_loop(0, len(ps), rotate, x)

    # The columns of the identity below `a` turn into the eigenvectors.
    eye = jnp.broadcast_to(jnp.eye(n, dtype=a.hi.dtype), a.shape)
    x = Pair(*(jnp.concatenate(w, -2) for w in zip(a, P(eye), strict=True)))
    if n > 1:
        x = lax.while_loop(go_on, sweep, (0, x))[1]
    ok = jnp.isfinite(top) & ~unconverged(x)[..., None, None]
    x = Pair(jnp.where(ok, x.hi, jnp.nan), jnp.where(ok, x.lo, 0))
    w = Pair(*(jnp.diagonal(u, 0, -2, -1) for u in x))
    w = _ldexp(w, exponent[..., 0])
    w = _fixup(w, w.hi)  # an eigenvalue can overflow
    v = _at(x, (..., slice(n, None), slice(None)))
    order = jnp.lexsort((w.lo, w.hi))[..., kept]
    w = Pair(*(jnp.take_along_axis(u, order, -1) for u in w))
    v = Pair(*(jnp.take_along_axis(u, order[..., None, :], -1) for u in v))
    return [v, w]


def lu(a: Pair) -> list[Any]:
    """`jax.lax.linalg.lu`: ``a[perm] = L U`` for each ``(..., m, n)`` matrix.

    Right-looking elimination: each step swaps the row with the largest ``|hi|``
    in its column up, divides the column below by that pivot, and subtracts the
    rank-one update. Returns ``U`` with the multipliers (``L`` without its unit
    diagonal) below it, the pivot rows and the permutation. A zero pivot leaves
    its column of ``L`` zero, as LAPACK does.
    """
    *batch, m, n = a.shape
    rows, cols = jnp.arange(m, dtype=jnp.int32), jnp.arange(n)
    perm = jnp.broadcast_to(rows, (*batch, m))
    pivots = jnp.zeros((*batch, min(m, n)), jnp.int32)
    if a.hi.size == 0:
        return [a, pivots, perm]

    def step(k: Any, carry: Any) -> Any:
        a, pivots, perm = carry
        size = jnp.where(rows < k, -1, jnp.abs(a.hi[..., k]))
        pivot = jnp.argmax(size, -1, keepdims=True).astype(jnp.int32)
        swap = jnp.where(rows == k, pivot, jnp.where(rows == pivot, k, rows))
        a = Pair(*(jnp.take_along_axis(w, swap[..., None], -2) for w in a))
        row, col = _at(a, (..., k, None, slice(None))), _at(a, (..., k, None))
        below = (rows > k)[:, None] & (row.hi[..., k, None] != 0)
        col = fence(ops.div(col, _at(row, (..., k, None))))
        rest = fence(ops.sub(a, fence(ops.mul(col, row))))
        a = Pair(
            *(
                jnp.where(below & (cols > k), r, jnp.where(below & (cols == k), c, w))
                for r, c, w in zip(rest, col, a, strict=True)
            )
        )
        perm = jnp.take_along_axis(perm, swap, -1)
        return a, pivots.at[..., k].set(pivot[..., 0]), perm

    return list(lax.fori_loop(0, min(m, n), step, (a, pivots, perm)))


def triangular_solve(  # noqa: PLR0913  # lax.linalg.triangular_solve's parameters
    a: Pair,
    b: Pair,
    *,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
    **_: Any,  # conjugate_a: real only
) -> Pair:
    """`jax.lax.linalg.triangular_solve` by forward or back substitution.

    One row of ``x`` per step, ``x_i = (b_i - sum_k a_ik x_k) / a_ii``.
    """
    n = a.shape[-1]
    fits = b.ndim > 1 and b.shape[-2 if left_side else -1] == n
    if not fits or a.shape != (*b.shape[:-2], n, n):
        # JAX's shape rule leaves the sizes of the batches to its lowering.
        msg = f"triangular_solve got incompatible shapes {a.shape} and {b.shape}."
        raise ValueError(msg)
    if b.hi.size == 0:
        return b
    if not left_side:  # x @ a = b  <=>  a^T @ x^T = b^T
        b, transpose_a = _mT(b), not transpose_a
    if transpose_a:
        a, lower = _mT(a), not lower
    # The other triangle is not to be read: it may hold anything, NaN included.
    off = Pair(*(jnp.tril(w, -1) if lower else jnp.triu(w, 1) for w in a))

    def row(step: Any, x: Pair) -> Pair:
        i = step if lower else n - 1 - step
        r = _at(b, (..., i, slice(None)))
        r = fence(ops.sub(r, _dot(_at(off, (..., i, slice(None), None)), x, -2)))
        if not unit_diagonal:
            r = fence(ops.div(r, _at(a, (..., i, i, None))))
        return _set(x, (..., i, slice(None)), r)

    x = lax.fori_loop(0, n, row, P(jnp.zeros_like(b.hi)))
    return x if left_side else _mT(x)
