# Copyright (c) 2026, Nathaniel Starkman.
"""Choosing between reference and Pallas implementations."""

__all__ = (
    "KernelMode",
    "get_kernel_mode",
    "kernel_mode",
    "has_triton",
    "resolve_impl",
    "set_kernel_mode",
)

import contextlib
import importlib
from collections.abc import Iterator
from typing import Literal, TypeAlias

import jax

KernelMode: TypeAlias = Literal["auto", "reference", "pallas"]
Impl: TypeAlias = Literal["reference", "pallas", "pallas_interpret"]

_ACCELERATORS = frozenset({"tpu", "gpu", "cuda", "rocm"})
_mode: KernelMode = "auto"


def set_kernel_mode(mode: KernelMode, /) -> None:
    """Set how `dwax` chooses kernels.

    - ``"auto"`` (default): the reference implementation everywhere, for now.
      The Pallas kernels are tested on NVIDIA GPUs but have not been run on a
      TPU yet, and are not tuned, so they are opt-in.
    - ``"reference"``: always the `jax.numpy` implementation.
    - ``"pallas"``: always Pallas; on CPU through Pallas's interpreter (slow,
      for testing).

    The choice is made when a function is traced, and JAX caches traces by
    the Python function: one traced in another mode keeps that mode, even
    under a new `jax.jit` or `quax.quaxify`. After changing the mode, call
    `jax.clear_caches()` or define the function again.
    """
    global _mode  # noqa: PLW0603  # pylint: disable=global-statement
    if mode not in ("auto", "reference", "pallas"):
        msg = f"unknown kernel mode {mode!r}"
        raise ValueError(msg)
    _mode = mode


def get_kernel_mode() -> KernelMode:
    """Return the current kernel mode."""
    return _mode


@contextlib.contextmanager
def kernel_mode(mode: KernelMode, /) -> Iterator[None]:
    """Use `mode` inside a ``with`` block."""
    old = _mode
    set_kernel_mode(mode)
    try:
        yield
    finally:
        set_kernel_mode(old)


def has_triton() -> bool:
    """Whether this JAX has Pallas's Triton backend, removed in JAX 0.12.2."""
    try:
        importlib.import_module("jax.experimental.pallas.triton")
    except ImportError:
        return False
    return True


def resolve_impl() -> Impl:
    """Turn the current mode and default backend into an implementation."""
    if _mode in ("reference", "auto"):
        return "reference"
    on_accel = jax.default_backend() in _ACCELERATORS
    return "pallas" if on_accel else "pallas_interpret"
