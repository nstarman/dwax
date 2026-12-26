# Copyright (c) 2026, Nathaniel Starkman.
"""Scatter with a combiner or a function (``.at[].add``, ``.max``, ``.apply``, ...).

XLA scatters one array at a time, so its combiner cannot see both words of a
double-word element. The updates are combined here first, with double-word
operations, and then each target takes one combined update. The code is written
for plain arrays and run through `quax.quaxify`, so it serves `DoubleWord` and
`DoubleInt` alike.
"""

__all__ = ("negated", "scatter_apply", "scatter_combine")

import math
from typing import Any

import jax
import jax.numpy as jnp
import quax
from jax import lax
from jax.extend.core import ClosedJaxpr, jaxpr_as_fun

_COMBINE = {
    "add": jnp.add,
    "mul": jnp.multiply,
    "max": jnp.maximum,
    "min": jnp.minimum,
}


def negated(x: Any) -> Any:
    """``-x``, for a plain or a double-word `x`."""
    return quax.quaxify(jnp.negative)(x)


def _targets(shape: tuple[int, ...], idx: Any, u_shape: Any, params: Any) -> Any:
    """Flat operand position of each update element, -1 where it is dropped.

    The gather that `jax.lax.scatter_add`'s transpose uses, applied to the
    positions ``0 .. size - 1`` of the operand.
    """
    dn = params["dimension_numbers"]
    skip = (*dn.inserted_window_dims, *dn.operand_batching_dims)
    sizes, pos = [], 0
    for i in range(len(shape)):
        if i in skip:
            sizes.append(1)
        else:
            sizes.append(u_shape[dn.update_window_dims[pos]])
            pos += 1
    gdn = lax.GatherDimensionNumbers(
        offset_dims=dn.update_window_dims,
        collapsed_slice_dims=dn.inserted_window_dims,
        start_index_map=dn.scatter_dims_to_operand_dims,
        operand_batching_dims=dn.operand_batching_dims,
        start_indices_batching_dims=dn.scatter_indices_batching_dims,
    )
    ids = jnp.arange(math.prod(shape), dtype=jnp.int32).reshape(shape)
    # A gather clamps every mode but FILL_OR_DROP, while a scatter drops
    # out-of-bounds updates in every mode but CLIP.
    clip = lax.GatherScatterMode.CLIP
    drop = lax.GatherScatterMode.FILL_OR_DROP
    mode = clip if lax.GatherScatterMode.from_any(params["mode"]) == clip else drop
    return lax.gather(ids, idx, gdn, tuple(sizes), mode=mode, fill_value=-1)


def scatter_combine(  # noqa: PLR0913, PLR0917
    op: str, x: Any, idx: Any, updates: Any, init: Any, params: dict[str, Any]
) -> Any:
    """``x.at[idx].<op>(updates)`` for a double-word `x` and `updates`.

    `init` is the double-word scalar identity of `op`, one of ``add``, ``mul``,
    ``max`` and ``min``; `params` are the scatter primitive's.
    """
    combine = _COMBINE[op]
    if params.get("unique_indices") or updates.size == 0:
        # Into an array of `init`, each element receives at most one update, so
        # combining is replacing, exactly (as a plain scatter: the combiner's
        # `update_jaxpr` is typed for the dtype presented, not the words').
        # Then one double-word operation.
        put = {**params, "update_jaxpr": None, "update_consts": ()}
        put["unique_indices"] = True

        @quax.quaxify
        def once(x: Any, u: Any, init: Any) -> Any:
            into = jnp.broadcast_to(init, x.shape)
            return combine(x, lax.scatter_p.bind(into, idx, u, **put))

        return once(x, updates, init)
    # Repeated indices: sort the updates by target and combine each run of equal
    # targets with a segmented step-doubling scan (Hillis and Steele, "Data
    # parallel algorithms", Communications of the ACM 29(12), 1986), so each
    # result is a balanced tree: a sum's error is about log2(n) u**2. The last
    # element of each run holds the run's result; scatter those, now unique.
    t = _targets(x.shape, idx, updates.shape, params).ravel()
    order = jnp.argsort(t, stable=True)
    ts = t[order]
    m, n = ts.size, x.size
    last = jnp.append(ts[1:] != ts[:-1], True) & (ts >= 0)
    # Distinct. Partial results go past the n targets, into room that is sliced
    # off: on jax-mps 0.11.1, dropping out-of-range indices gave wrong sums.
    where_to = jnp.where(last, ts, n + jnp.arange(m))

    @quax.quaxify
    def segments(x: Any, u: Any, init: Any) -> Any:
        s = u.ravel().at[order].get(unique_indices=True)
        d = 1
        while d < m:
            same = jnp.concat([jnp.zeros(d, bool), ts[d:] == ts[:-d]])
            shifted = lax.pad(s[: m - d], init, [(d, 0, 0)])
            s = combine(s, jnp.where(same, shifted, init))
            d *= 2
        into = jnp.broadcast_to(init, (n + m,))
        total = into.at[where_to].set(s, unique_indices=True)[:n]
        return combine(x, total.reshape(x.shape))

    return segments(x, updates, init)


def scatter_apply(
    x: Any, idx: Any, u_shape: tuple[int, ...], params: dict[str, Any]
) -> Any:
    """``x.at[idx].apply(f)`` for a double-word `x`.

    `params` are the scatter primitive's: `f` arrives as the scalar
    ``update_jaxpr``. The addressed elements are gathered, `f` runs on them as
    double words, and they are put back. As in JAX, an element addressed
    ``n`` times gets `f` applied ``n`` times.
    """
    if x.size == 0 or math.prod(u_shape) == 0:
        return x
    # `f` with an unused second argument, traced for the presented dtype.
    closed = ClosedJaxpr(params["update_jaxpr"], params["update_consts"])
    scalar = jaxpr_as_fun(closed)
    put = {**params, "update_jaxpr": None, "update_consts": ()}
    # One index vector addresses one window, which cannot overlap itself.
    unique = params.get("unique_indices") or math.prod(jnp.shape(idx)[:-1]) == 1
    put["unique_indices"] = unique
    t = _targets(x.shape, idx, u_shape, params).ravel()
    at = jnp.maximum(t, 0)  # dropped elements are never put back

    def f(v: Any) -> Any:
        return jax.vmap(lambda e: scalar(e, e)[0])(v)

    @quax.quaxify
    def run(x: Any) -> Any:
        v = x.ravel().at[at].get(mode="clip", unique_indices=bool(unique))
        out = jnp.where(t >= 0, f(v), v)
        if not unique:
            times = jnp.zeros(x.size, jnp.int32).at[at].add(jnp.where(t >= 0, 1, 0))
            n, most = times[at], jnp.max(times)
            _, out = lax.while_loop(
                lambda c: c[0] < most,
                lambda c: (c[0] + 1, jnp.where(c[0] < n, f(c[1]), c[1])),
                (jnp.asarray(1, jnp.int32), out),
            )
        return lax.scatter_p.bind(x, idx, out.reshape(u_shape), **put)

    return run(x)
