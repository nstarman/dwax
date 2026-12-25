# Copyright (c) 2026, Nathaniel Starkman.
"""Which optional dependencies are installed."""

__all__ = ("OptDeps",)

from optional_dependencies import OptionalDependencyEnum, auto


# pylint takes the base's helpers for members; it has none, so this is legal.
class OptDeps(OptionalDependencyEnum):  # pylint: disable=invalid-enum-extension
    """Optional dependencies of `dwax`, each with its installed version.

    A member is falsy when its package is not installed. Being installed does
    not make a backend the default: check `jax.default_backend` for that.
    """

    JAX_GRAFT = auto()
    """Apple GPUs, as JAX's ``"mtl"`` backend. From the ``graft`` extra."""

    JAX_MPS = auto()
    """Apple GPUs, as JAX's ``"mps"`` backend. From the ``mps`` extra."""
