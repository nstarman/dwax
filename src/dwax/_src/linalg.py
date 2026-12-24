# Copyright (c) 2026, Nathaniel Starkman.
"""Small dense linear algebra on ``(hi, lo)`` pairs, and its derivatives.

The algorithms here are the ``expand`` rules behind `dwax._src.prims.Linalg`.
Each works on a stack of matrices, ``(..., n, n)``, with a Python loop over the
``n`` columns (or rows): every step is a few double-word operations vectorised
over the batch and the column, so the graph grows with ``n``, not with ``n**2``
or with the batch. They are meant for small matrices.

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
    "triangular_solve",
    "triangular_solve_tangent",
)

from typing import Any

import jax.numpy as jnp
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
