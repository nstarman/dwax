# Copyright (c) 2026, Nathaniel Starkman.
"""Blocked double-word matrix multiplication.

The Pallas kernel tiles the output into ``(bm, bn)`` blocks and streams the
contraction dimension in ``bk`` chunks (the last, sequential grid axis). Each
step does ``bk`` exact rank-1 updates into a double-word accumulator held in
the output block, so memory is O(M*N) rather than the reference
implementation's O(M*N*K).

Accumulation along K is sequential, so the error bound grows like ``K * u**2``
(relative to ``sum |a_ik b_kj|``), against ``log2(K) * u**2`` for the
reference's pairwise sum.
"""

__all__ = ("batched_matmul",)

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from dwax._src import ops

from . import mosaic_gpu
from ._common import dw_add, dw_mul, pad_to
from .config import Impl, has_triton

# Block sizes. TPU wants multiples of (8, 128) for float32; these are a
# conservative default, to be tuned per backend.
BM, BN, BK = 128, 128, 128


def _kernel(  # noqa: PLR0913, PLR0917  # Pallas passes refs positionally
    ah: Any, al: Any, bh: Any, bl: Any, oh: Any, ol: Any, *, bk: int
) -> None:
    from jax.experimental import pallas as pl  # noqa: PLC0415

    @pl.when(pl.program_id(2) == 0)
    def _() -> None:
        oh[...] = jnp.zeros(oh.shape, oh.dtype)
        ol[...] = jnp.zeros(ol.shape, ol.dtype)

    def body(k: Array, acc: tuple[Array, Array]) -> tuple[Array, Array]:
        p = dw_mul(
            ah[:, pl.ds(k, 1)],
            al[:, pl.ds(k, 1)],
            bh[pl.ds(k, 1), :],
            bl[pl.ds(k, 1), :],
        )
        return dw_add(*acc, *p)

    ch, cl = jax.lax.fori_loop(0, bk, body, (oh[...], ol[...]))
    oh[...] = ch
    ol[...] = cl


def _pallas(
    ah: Array, al: Array, bh: Array, bl: Array, *, interpret: bool
) -> tuple[Array, Array]:
    from jax.experimental import pallas as pl  # noqa: PLC0415

    m, n = ah.shape[0], bh.shape[1]
    if 0 in (m, n, ah.shape[1]):
        return jnp.zeros((m, n), ah.dtype), jnp.zeros((m, n), ah.dtype)
    bm, bn, bk = min(BM, _ceil8(m)), min(BN, _ceil8(n)), min(BK, _ceil8(ah.shape[1]))
    ah, al = pad_to(ah, (bm, bk)), pad_to(al, (bm, bk))
    bh, bl = pad_to(bh, (bk, bn)), pad_to(bl, (bk, bn))
    mp, kp, np_ = ah.shape[0], ah.shape[1], bh.shape[1]

    a_spec = pl.BlockSpec((bm, bk), lambda i, _j, k: (i, k))
    b_spec = pl.BlockSpec((bk, bn), lambda _i, j, k: (k, j))
    o_spec = pl.BlockSpec((bm, bn), lambda i, j, _k: (i, j))
    out = jax.ShapeDtypeStruct((mp, np_), ah.dtype)
    kwargs: dict[str, Any] = {}
    if not interpret and jax.default_backend() == "tpu":
        from jax.experimental.pallas import tpu as pltpu  # noqa: PLC0415

        kwargs["compiler_params"] = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")
        )
    hi, lo = pl.pallas_call(
        functools.partial(_kernel, bk=bk),
        out_shape=(out, out),
        grid=(mp // bm, np_ // bn, kp // bk),
        in_specs=[a_spec, a_spec, b_spec, b_spec],
        out_specs=(o_spec, o_spec),
        interpret=interpret,
        **kwargs,
    )(ah, al, bh, bl)
    return hi[:m, :n], lo[:m, :n]


def _ceil8(n: int) -> int:
    """Next power of two, at least 8 (Pallas-Triton needs power-of-2 blocks)."""
    return max(8, 1 << max(0, n - 1).bit_length())


def _pallas_batched(a: ops.Pair, b: ops.Pair, *, interpret: bool) -> ops.Pair:
    hi, lo = jax.vmap(functools.partial(_pallas, interpret=interpret))(
        a.hi, a.lo, b.hi, b.lo
    )
    return ops.Pair(hi, lo)


def _reference(a: ops.Pair, b: ops.Pair) -> ops.Pair:
    return ops.dot_general(a, b, (((2,), (1,)), ((0,), (0,))))


def _mosaic_gpu_batched(a: ops.Pair, b: ops.Pair) -> ops.Pair:
    return ops.Pair(*jax.vmap(mosaic_gpu.matmul)(a.hi, a.lo, b.hi, b.lo))


def batched_matmul(a: ops.Pair, b: ops.Pair, *, impl: Impl) -> ops.Pair:
    """``(B, M, K) @ (B, K, N)`` on component pairs, with implementation `impl`.

    ``"pallas"`` picks, per platform at lowering time, the compiled kernel on
    TPU and GPU and the interpreted kernel elsewhere.
    """
    if impl == "reference":
        return _reference(a, b)
    if impl == "pallas_interpret":
        return _pallas_batched(a, b, interpret=True)
    compiled = functools.partial(_pallas_batched, interpret=False)
    interpreted = functools.partial(_pallas_batched, interpret=True)
    triton = compiled if has_triton() else _reference
    cuda = _mosaic_gpu_batched if mosaic_gpu.available() else triton
    return jax.lax.platform_dependent(
        a, b, tpu=compiled, cuda=cuda, rocm=triton, default=interpreted
    )
