# Copyright (c) 2026, Nathaniel Starkman.
"""Kernels for the operations where a hand-written kernel beats XLA.

Each kernel sits behind its own primitive (`dw_matmul_p`, `dw_sum_p`), which
picks an implementation when it is bound:

- ``"reference"``: plain `jax.numpy`, the same algorithm as the rest of `dwax`.
- ``"pallas"``: a Pallas kernel, compiled for TPU (Mosaic) or GPU (Triton).
- ``"pallas_interpret"``: the same Pallas kernel run by Pallas's interpreter,
  which works on CPU. This is what the CPU test suite uses.

Elementwise operations deliberately have no kernel: XLA already fuses chains
of them into one loop, and a kernel per primitive would break that fusion.
"""

__all__ = (
    "KernelMode",
    "dw_matmul",
    "dw_matmul_p",
    "dw_sum",
    "dw_sum_p",
    "get_kernel_mode",
    "kernel_mode",
    "set_kernel_mode",
)

from .config import KernelMode, get_kernel_mode, kernel_mode, set_kernel_mode
from .matmul import dw_matmul, dw_matmul_p
from .sum import dw_sum, dw_sum_p
