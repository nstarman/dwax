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

__all__ = ("dw_matmul", "dw_matmul_p")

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

from ._common import dw_add, dw_mul, pad_to
from .config import Impl, resolve_impl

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
    return max(8, -(-n // 8) * 8)


def _reference(ah: Array, al: Array, bh: Array, bl: Array) -> tuple[Array, Array]:
    out = ops.dot_general(
        DoubleWord(ah, al), DoubleWord(bh, bl), (((1,), (0,)), ((), ()))
    )
    return out.hi, out.lo


def _impl(
    ah: Array, al: Array, bh: Array, bl: Array, *, impl: Impl
) -> tuple[Array, Array]:
    if impl == "reference":
        return _reference(ah, al, bh, bl)
    return _pallas(ah, al, bh, bl, interpret=impl == "pallas_interpret")


dw_matmul_p = Primitive("dw_matmul")
dw_matmul_p.multiple_results = True
dw_matmul_p.def_impl(_impl)


def _abstract_eval(ah: Any, al: Any, bh: Any, bl: Any, *, impl: Impl) -> list[Any]:
    del al, bl, impl
    out = jax.core.ShapedArray((ah.shape[0], bh.shape[1]), ah.dtype)
    return [out, out]


dw_matmul_p.def_abstract_eval(_abstract_eval)
mlir.register_lowering(dw_matmul_p, mlir.lower_fun(_impl, multiple_results=True))


def _batch(
    args: tuple[Array, ...], dims: tuple[int | None, ...], *, impl: Impl
) -> tuple[list[Array], list[int]]:
    in_axes = tuple(d if isinstance(d, int) else None for d in dims)
    outs = jax.vmap(functools.partial(_impl, impl=impl), in_axes=in_axes)(*args)
    return list(outs), [0, 0]


batching.primitive_batchers[dw_matmul_p] = _batch


# --------------------------------------------------------------------------
# Public entry point, with a VJP so `grad(quaxify(f))` can see through it.


@jax.custom_vjp
def _dw_matmul(ah: Array, al: Array, bh: Array, bl: Array) -> tuple[Array, Array]:
    hi, lo = dw_matmul_p.bind(ah, al, bh, bl, impl=resolve_impl())
    return hi, lo


def _fwd(ah: Array, al: Array, bh: Array, bl: Array) -> tuple[Any, Any]:
    return _dw_matmul(ah, al, bh, bl), (ah + al, bh + bl)


def _bwd(res: Any, g: tuple[Array, Array]) -> tuple[Array, Array, Array, Array]:
    # As for the reference algorithm, the output's `hi` carries the whole
    # first-order sensitivity (its `lo` is a rounding error, whose derivative
    # vanishes), and `hi` and `lo` of an input are interchangeable. This is a
    # component-precision gradient; use `quaxify(grad(f))` for a double-word one.
    a, b = res
    hp = jax.lax.Precision.HIGHEST  # default is one bf16 pass on TPU
    ga = jnp.matmul(g[0], b.T, precision=hp)
    gb = jnp.matmul(a.T, g[0], precision=hp)
    return ga, ga, gb, gb


_dw_matmul.defvjp(_fwd, _bwd)


def dw_matmul(a: DoubleWord, b: DoubleWord) -> DoubleWord:
    """Multiply 2-D double-word matrices with the current kernel mode."""
    return DoubleWord(*_dw_matmul(a.hi, a.lo, b.hi, b.lo))
