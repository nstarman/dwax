# Copyright (c) 2026, Nathaniel Starkman.
"""The matmul and sum kernels for NVIDIA GPUs, on Pallas's Mosaic GPU backend.

Mosaic GPU does not compile the `pl.pallas_call` kernels that TPU (and, up to
JAX 0.12.1, Triton) use: a kernel is a `plgpu.kernel`, one Pallas thread is a
warpgroup of 128 lanes, and every array in it has a layout saying which lane
holds which element. So these are separate kernels, not a new backend for the
existing ones. They use the same arithmetic (`_common`).

Both read global memory directly. A double-word multiply-add is around 60
flops, so the kernels are limited by arithmetic, not by memory, and staging
blocks through shared memory would add code for little gain.

Both use *lane* lowering semantics. The other mode (warpgroup, the default in
newer JAX) infers array layouts by solving a constraint system, which takes a
minute on a graph the size of a double-word ``exp``.
"""

__all__ = ("available", "load", "matmul", "row_sum", "store")

import functools
import importlib
import inspect
import math
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ._common import dw_add, dw_mul, pad_to

# One block computes a (BM, BN) tile of the output. BM is what the layout
# needs. BN, by item size, is the largest power of two that ptxas compiles for
# an H100 without spilling registers.
BM = 64
BN = {2: 32, 4: 32, 8: 16}
LANES = 128
# Each block sums at most this many terms per lane.
TERMS = 64


def available() -> bool:
    """Whether this JAX has the Mosaic GPU backend."""
    try:
        importlib.import_module("jax.experimental.pallas.mosaic_gpu")
    except ImportError:
        return False
    return True


def load(ref: Any, layout: Any = None, *, interpret: bool) -> Array:
    """Read all of `ref` in global memory into registers, laid out as `layout`."""
    if interpret:  # layouts are a GPU matter; the interpreter has no `load`
        return ref[...]
    from jax.experimental.pallas import mosaic_gpu as plgpu  # noqa: PLC0415

    # JAX < 0.12 takes the index as an argument.
    idx = (...,) if "idx" in inspect.signature(plgpu.load).parameters else ()
    return plgpu.load(ref, *idx, layout=layout, optimized=False)


def store(ref: Any, value: Array, *, interpret: bool) -> None:
    """Write `value` to all of `ref` in global memory."""
    # Not a plain import: linters would check `store` against the installed JAX,
    # and JAX < 0.12 has none.
    plgpu: Any = importlib.import_module("jax.experimental.pallas.mosaic_gpu")
    if hasattr(plgpu, "store") and not interpret:
        plgpu.store(ref, value, optimized=False)
    else:
        ref[...] = value


def _run(
    body: Any, *args: Array, out: Any, grid: tuple[int, ...], interpret: bool
) -> tuple[Array, Array]:
    from jax.experimental.pallas import mosaic_gpu as plgpu  # noqa: PLC0415

    mode: Any = None
    if interpret:  # for tests; `interpret=True` is the TPU interpreter
        # Not exported from `mosaic_gpu` in older JAX.
        from jax._src.pallas.mosaic_gpu.interpret import params  # noqa: PLC0415

        mode = params.InterpretGPUParams()
    hi, lo = plgpu.kernel(
        body,
        out_type=(out, out),
        grid=grid,
        grid_names=tuple(f"dwax_{i}" for i in range(len(grid))),
        compiler_params=plgpu.CompilerParams(
            lowering_semantics=plgpu.LoweringSemantics.Lane
        ),
        interpret=mode,
    )(*args)
    return hi, lo


def _matmul_body(  # noqa: PLR0913, PLR0917  # Pallas passes refs positionally
    ah: Any, al: Any, bh: Any, bl: Any, oh: Any, ol: Any, *, terms: int, interpret: bool
) -> None:
    from jax.experimental import pallas as pl  # noqa: PLC0415
    from jax.experimental.pallas import mosaic_gpu as plgpu  # noqa: PLC0415

    rows = pl.ds(jax.lax.axis_index("dwax_0") * BM, BM)
    bn = BN[ah.dtype.itemsize]
    cols = pl.ds(jax.lax.axis_index("dwax_1") * bn, bn)
    # The layout of a tile. One row or column of it broadcasts for free.
    tile = plgpu.Layout.WGMMA

    def column(ref: Any, k: Any) -> Array:
        x = load(ref.at[k, rows], tile.reduce(1), interpret=interpret)
        return jax.lax.broadcast_in_dim(x, (BM, bn), (0,))

    def row(ref: Any, k: Any) -> Array:
        x = load(ref.at[k, cols], tile.reduce(0), interpret=interpret)
        return jax.lax.broadcast_in_dim(x, (BM, bn), (1,))

    def term(k: Any) -> tuple[Array, Array]:
        return dw_mul(column(ah, k), column(al, k), row(bh, k), row(bl, k))

    def step(k: Any, acc: tuple[Array, Array]) -> tuple[Array, Array]:
        return dw_add(*acc, *term(k))

    hi, lo = jax.lax.fori_loop(1, terms, step, term(0))
    store(oh.at[rows, cols], hi, interpret=interpret)
    store(ol.at[rows, cols], lo, interpret=interpret)


def matmul(
    ah: Array, al: Array, bh: Array, bl: Array, *, interpret: bool = False
) -> tuple[Array, Array]:
    """``(M, K) @ (K, N)`` on component arrays."""
    (m, terms), n = ah.shape, bh.shape[1]
    if 0 in (m, terms, n):
        return jnp.zeros((m, n), ah.dtype), jnp.zeros((m, n), ah.dtype)
    # Transposed, so that the column a step reads is contiguous in memory.
    ah, al = pad_to(ah, (BM, 1)).T, pad_to(al, (BM, 1)).T
    bn = BN[bh.dtype.itemsize]
    bh, bl = pad_to(bh, (1, bn)), pad_to(bl, (1, bn))
    mp, np_ = ah.shape[1], bh.shape[1]
    hi, lo = _run(
        functools.partial(_matmul_body, terms=terms, interpret=interpret),
        *(ah, al, bh, bl),
        out=jax.ShapeDtypeStruct((mp, np_), ah.dtype),
        grid=(mp // BM, np_ // bn),
        interpret=interpret,
    )
    return hi[:m, :n], lo[:m, :n]


def _sum_body(  # noqa: PLR0913
    xh: Any, xl: Any, oh: Any, ol: Any, *, terms: int, interpret: bool
) -> None:
    from jax.experimental import pallas as pl  # noqa: PLC0415

    r, s = jax.lax.axis_index("dwax_0"), jax.lax.axis_index("dwax_1")

    def term(k: Any) -> tuple[Array, Array]:
        lanes = pl.ds((s * terms + k) * LANES, LANES)
        return (
            load(xh.at[r, lanes], interpret=interpret),
            load(xl.at[r, lanes], interpret=interpret),
        )

    def step(k: Any, acc: tuple[Array, Array]) -> tuple[Array, Array]:
        return dw_add(*acc, *term(k))

    hi, lo = jax.lax.fori_loop(1, terms, step, term(0))
    out = pl.ds(s * LANES, LANES)
    store(oh.at[r, out], hi, interpret=interpret)
    store(ol.at[r, out], lo, interpret=interpret)


def row_sum(xh: Array, xl: Array, *, interpret: bool = False) -> tuple[Array, Array]:
    """Partial sums of the rows of a nonempty ``(R, N)`` array.

    Returns shape ``(R, 128 S)``, with ``S`` segments of at most ``128 TERMS``
    elements, each summed by its own block. A single block per row would run a
    long sum on one of the GPU's processors.
    """
    rows, n = xh.shape
    terms = min(TERMS, math.ceil(n / LANES))
    xh, xl = pad_to(xh, (1, terms * LANES)), pad_to(xl, (1, terms * LANES))
    segments = xh.shape[1] // (terms * LANES)
    return _run(
        functools.partial(_sum_body, terms=terms, interpret=interpret),
        *(xh, xl),
        out=jax.ShapeDtypeStruct((rows, segments * LANES), xh.dtype),
        grid=(rows, segments),
        interpret=interpret,
    )
