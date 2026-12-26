# Copyright (c) 2026, Nathaniel Starkman.
"""Kernels for the operations where a hand-written kernel beats XLA.

The `Matmul` and `Sum` hijax primitives pick an implementation when they are
bound:

- ``"reference"``: plain `jax.numpy`, the same algorithm as the rest of `dwax`.
- ``"pallas"``: a Pallas kernel, compiled for TPU (Mosaic) or NVIDIA GPU
  (Mosaic GPU), chosen per platform at lowering time; interpreted on other
  platforms. AMD GPUs use Triton where JAX still has it (before 0.12.2) and
  the reference implementation after.
- ``"pallas_interpret"``: the same Pallas kernel run by Pallas's interpreter,
  which works on CPU. This is what the CPU test suite uses.

Elementwise operations deliberately have no kernel: XLA already fuses chains
of them into one loop, and a kernel per primitive would break that fusion.
"""

__all__ = (
    "KernelMode",
    "get_kernel_mode",
    "kernel_mode",
    "set_kernel_mode",
)

from . import barrier as _barrier  # noqa: F401  # registers kernel lowerings
from .config import KernelMode, get_kernel_mode, kernel_mode, set_kernel_mode
