# Copyright (c) 2026, Nathaniel Starkman.
"""Row sums of a 2-D double-word array.

The Pallas kernel streams each row in ``bn``-wide chunks and adds every
128-lane slice of a chunk into a ``(br, 128)`` double-word accumulator: one
sequential sum per lane, of ``N / 128`` terms. The 128 lanes are then combined
with the reference pairwise sum. The error bound grows like
``(N / 128 + 7) * u**2``.
"""

__all__ = ("dw_sum", "dw_sum_p")

import functools
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
from jax.extend.core import Primitive
from jax.interpreters import batching, mlir
from jaxtyping import Array

from dwax._src import ops
from dwax._src.core import DoubleWord

from ._common import dw_add, pad_to
from .config import Impl, resolve_impl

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
    bn = min(BN, -(-xh.shape[1] // LANES) * LANES)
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
    lanes = ops.pairwise_sum(DoubleWord(hi[:r], lo[:r]), axis=1)
    return lanes.hi, lanes.lo


def _impl(xh: Array, xl: Array, *, impl: Impl) -> tuple[Array, Array]:
    if impl == "reference":
        out = ops.pairwise_sum(DoubleWord(xh, xl), axis=1)
        return out.hi, out.lo
    return _pallas(xh, xl, interpret=impl == "pallas_interpret")


dw_sum_p = Primitive("dw_sum")
dw_sum_p.multiple_results = True
dw_sum_p.def_impl(_impl)


def _abstract_eval(xh: Any, xl: Any, *, impl: Impl) -> list[Any]:
    del xl, impl
    out = jax.core.ShapedArray(xh.shape[:1], xh.dtype)
    return [out, out]


dw_sum_p.def_abstract_eval(_abstract_eval)
mlir.register_lowering(dw_sum_p, mlir.lower_fun(_impl, multiple_results=True))


def _batch(
    args: tuple[Array, ...], dims: tuple[int | None, ...], *, impl: Impl
) -> tuple[list[Array], list[int]]:
    in_axes = tuple(d if isinstance(d, int) else None for d in dims)
    outs = jax.vmap(functools.partial(_impl, impl=impl), in_axes=in_axes)(*args)
    return list(outs), [0, 0]


batching.primitive_batchers[dw_sum_p] = _batch


@jax.custom_vjp
def _dw_sum(xh: Array, xl: Array) -> tuple[Array, Array]:
    hi, lo = dw_sum_p.bind(xh, xl, impl=resolve_impl())
    return hi, lo


def _fwd(xh: Array, xl: Array) -> tuple[Any, Any]:
    return _dw_sum(xh, xl), xh.shape


def _bwd(shape: Any, g: tuple[Array, Array]) -> tuple[Array, Array]:
    gx = jnp.broadcast_to(g[0][:, None], shape)
    return gx, gx


_dw_sum.defvjp(_fwd, _bwd)


def dw_sum(x: DoubleWord) -> DoubleWord:
    """Sum each row of a 2-D double-word array with the current kernel mode."""
    return DoubleWord(*_dw_sum(x.hi, x.lo))
