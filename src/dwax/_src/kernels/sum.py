# Copyright (c) 2026, Nathaniel Starkman.
"""Row sums of a 2-D double-word array.

The Pallas kernel streams each row in ``bn``-wide chunks and adds every
128-lane slice of a chunk into a ``(br, 128)`` double-word accumulator: one
sequential sum per lane, of ``N / 128`` terms. The 128 lanes are then combined
with the reference pairwise sum. The error bound grows like
``(N / 128 + 7) * u**2``.
"""

__all__ = ("row_sum",)

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from dwax._src import ops

from . import mosaic_gpu
from ._common import dw_add, pad_to
from .config import Impl, has_triton

LANES = 128
BR, BN = 8, 8 * LANES


def _kernel(xh: Any, xl: Any, oh: Any, ol: Any, *, chunks: int) -> None:
    from jax.experimental import pallas as pl  # noqa: PLC0415

    @pl.when(pl.program_id(1) == 0)
    def _() -> None:
        oh[...] = jnp.zeros(oh.shape, oh.dtype)
        ol[...] = jnp.zeros(ol.shape, ol.dtype)

    ch, cl = oh[...], ol[...]
    for c in range(chunks):  # static unroll over 128-lane slices
        sl = slice(c * LANES, (c + 1) * LANES)
        ch, cl = dw_add(ch, cl, xh[:, sl], xl[:, sl])
    oh[...] = ch
    ol[...] = cl


def _pallas(xh: Array, xl: Array, *, interpret: bool) -> tuple[Array, Array]:
    from jax.experimental import pallas as pl  # noqa: PLC0415

    r = xh.shape[0]
    if 0 in xh.shape:
        return jnp.zeros((r,), xh.dtype), jnp.zeros((r,), xh.dtype)
    bn = min(BN, max(LANES, 1 << (xh.shape[1] - 1).bit_length()))
    xh, xl = pad_to(xh, (BR, bn)), pad_to(xl, (BR, bn))
    rp, n_p = xh.shape
    x_spec = pl.BlockSpec((BR, bn), lambda i, j: (i, j))
    o_spec = pl.BlockSpec((BR, LANES), lambda i, _j: (i, 0))
    out = jax.ShapeDtypeStruct((rp, LANES), xh.dtype)
    kwargs: dict[str, Any] = {}
    if not interpret and jax.default_backend() == "tpu":
        from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

        kwargs["compiler_params"] = pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        )
    hi, lo = pl.pallas_call(
        functools.partial(_kernel, chunks=bn // LANES),
        out_shape=(out, out),
        grid=(rp // BR, n_p // bn),
        in_specs=[x_spec, x_spec],
        out_specs=(o_spec, o_spec),
        interpret=interpret,
        **kwargs,
    )(xh, xl)
    lanes = ops.pairwise_sum(ops.Pair(hi[:r], lo[:r]), axis=1)
    return lanes.hi, lanes.lo


def _pallas_rows(x: ops.Pair, *, interpret: bool) -> ops.Pair:
    hi, lo = _pallas(x.hi, x.lo, interpret=interpret)
    return ops.Pair(hi, lo)


def _reference_rows(x: ops.Pair) -> ops.Pair:
    return ops.pairwise_sum(x, axis=1)


def _mosaic_gpu_rows(x: ops.Pair) -> ops.Pair:
    if 0 in x.hi.shape:
        return _reference_rows(x)
    return ops.pairwise_sum(ops.Pair(*mosaic_gpu.row_sum(x.hi, x.lo)), axis=1)


def row_sum(x: ops.Pair, axes: tuple[int, ...], *, impl: Impl) -> ops.Pair:
    """Sum a component pair over `axes`, with implementation `impl`."""
    if impl == "reference" or not axes:
        for ax in sorted(axes, reverse=True):
            x = ops.pairwise_sum(x, ax)
        return x
    keep = [d for d in range(x.ndim) if d not in axes]
    out_shape = tuple(x.shape[d] for d in keep)
    n = math.prod(x.shape[d] for d in axes)

    def flat(a: jax.Array) -> jax.Array:
        return jnp.transpose(a, [*keep, *axes]).reshape(math.prod(out_shape), n)

    rows = ops.Pair(flat(x.hi), flat(x.lo))
    if impl == "pallas_interpret":
        out = _pallas_rows(rows, interpret=True)
    else:
        compiled = functools.partial(_pallas_rows, interpret=False)
        interpreted = functools.partial(_pallas_rows, interpret=True)
        triton = compiled if has_triton() else _reference_rows
        cuda = _mosaic_gpu_rows if mosaic_gpu.available() else triton
        out = jax.lax.platform_dependent(
            rows, tpu=compiled, cuda=cuda, rocm=triton, default=interpreted
        )
    return ops.Pair(out.hi.reshape(out_shape), out.lo.reshape(out_shape))
