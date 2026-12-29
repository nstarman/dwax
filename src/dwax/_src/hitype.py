# Copyright (c) 2026, Nathaniel Starkman.
"""The hijax type of a double-word array.

`DW` is the value, a pair of arrays that is deliberately *not* a pytree, and
`DWTy` is its JAX type, printed in jaxprs as e.g. ``dw32[3,4]``. A double-word
number's tangent and cotangent are double-word numbers too, which is the main
reason `dwax` is built on hijax: gradients come back as one double-word value,
not as a pair of partial derivatives with respect to ``hi`` and ``lo``.
"""

__all__ = ("DW", "DWSpec", "DWTy")

from dataclasses import dataclass
from typing import Any

import jax
import jax._src.core as jax_core
import jax.numpy as jnp
from quax.experimental.hijax import HiType, MappingSpec, ShapedArray, register_hitype

from .convert import refuse_complex


class _DWMeta(type):
    """Make ``isinstance(x, DW)`` true for a tracer of a `DW` as well."""

    def __instancecheck__(cls, instance: Any) -> bool:
        return super().__instancecheck__(instance) or (
            isinstance(instance, jax_core.Tracer)
            and isinstance(jax.typeof(instance), DWTy)
        )


@dataclass(frozen=True)
class DW(metaclass=_DWMeta):
    """A double-word array as hijax sees it: ``hi + lo``.

    Not a pytree, by design: JAX flattens pytrees before consulting the hijax
    registry. Build one with `dwax._src.prims.pack`, not this constructor,
    under a trace.
    """

    hi: Any
    lo: Any

    def __repr__(self) -> str:
        return f"DW(hi={self.hi}, lo={self.lo})"

    def __hash__(self) -> int:  # pylint: disable=invalid-hash-returned
        # Unhashable, as an array is. `eqx.filter_jit` gets here: it takes a `DW`
        # for a static argument, as it is neither an array nor a pytree of them.
        msg = (
            "A DoubleWord cannot be hashed, so it cannot be a static argument. "
            "Equinox's filtered transforms treat it as one outside `quaxify`: "
            "write `quaxify(eqx.filter_jit(f))`, not `eqx.filter_jit(quaxify(f))`, "
            "or use `jax.jit`."
        )
        raise TypeError(msg)


@dataclass(frozen=True)
class DWSpec(MappingSpec):
    """`vmap` mapping spec for a `DW`: always its leading axis.

    It compares equal to the integer axis ``0``. JAX's batching rule for
    `lax.scan` asks for a carry mapped along axis ``0`` and compares that with
    the spec the carry already has; for a hijax value that spec is this object,
    so without the equality `jax.vmap` of a `scan` with a double-word carry
    raises ``StoreException: Store empty`` (from a `SpecMatchError`).
    """

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DWSpec) or (
            isinstance(other, int) and not isinstance(other, bool) and other == 0
        )

    def __hash__(self) -> int:
        return hash(DWSpec)


@dataclass(frozen=True)
class DWTy(HiType):
    """The type of a `DW`: a shape and a component dtype."""

    shape: tuple[int, ...]
    dtype: Any

    def __post_init__(self) -> None:
        refuse_complex(self.dtype)

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return len(self.shape)

    @property
    def mat(self) -> Any:
        """Manual-axis type: none (needed by ``lax.scan``'s carry check)."""
        return jax_core.empty_mat

    @property
    def vma(self) -> frozenset[Any]:
        """Varying manual axes: none (read by ``lax.scan`` on older JAX)."""
        return frozenset()

    # -- lowering: two arrays of the component dtype
    def lo_ty(self) -> list[Any]:
        """Return the low-level types, ``[hi, lo]``."""
        return [ShapedArray(self.shape, self.dtype)] * 2

    def lower_val(self, value: DW) -> list[Any]:
        """Split a value into its arrays."""
        return [value.hi, value.lo]

    def raise_val(self, hi: Any, lo: Any) -> DW:
        """Rebuild a value from its arrays."""
        # JAX also calls this while tracing, for the placeholder residuals of a
        # `lax.cond` branch. A `DW` of two tracers would be a constant to that
        # trace, and the tracers would leak, so bind `pack` where hijax
        # primitives are allowed (they are not once JAX is lowering).
        if (
            isinstance(hi, jax_core.Tracer)
            and not jax_core.trace_ctx.trace.requires_low
        ):
            from .prims import pack  # noqa: PLC0415  # circular

            return pack(hi, lo, normalize=False)
        return DW(hi, lo)

    # -- autodiff: a perturbation of a double-word number is one too
    def to_tangent_aval(self) -> "DWTy":
        """Tangent type: the same."""
        return self

    def to_ct_aval(self) -> "DWTy":
        """Cotangent type: the same."""
        return self

    def vspace_zero(self) -> DW:
        """Return a zero tangent."""
        from .prims import pack  # noqa: PLC0415  # circular

        # Not `DW(z, z)`: under a trace that is a value holding two tracers,
        # which JAX takes for a constant, and the tracers leak.
        z = jnp.zeros(self.shape, self.dtype)
        return pack(z, z, normalize=False)

    def vspace_add(self, x: DW, y: DW) -> DW:
        """Accumulate tangents with double-word addition."""
        from .prims import add  # noqa: PLC0415  # circular

        return add(x, y)

    # -- vmap / scan
    def dec_rank(self, size: int | None, spec: Any) -> "DWTy":
        """Drop the mapped (leading) axis."""
        del size, spec
        return DWTy(self.shape[1:], self.dtype)

    def inc_rank(self, size: int | None, spec: Any) -> "DWTy":
        """Add a mapped leading axis."""
        del spec
        return DWTy((size, *self.shape), self.dtype)

    def leading_axis_spec(self) -> DWSpec:
        """`scan` maps the leading axis."""
        return DWSpec()

    # -- printing
    def str_short(self, short_dtypes: bool = False, **kwargs: Any) -> str:  # noqa: FBT001, FBT002
        """E.g. ``dw32[3,4]``."""
        del short_dtypes, kwargs
        bits = jnp.dtype(self.dtype).itemsize * 8
        dims = ",".join(map(str, self.shape))
        return f"dw{bits}[{dims}]"

    __repr__ = str_short


register_hitype(DW, lambda v: DWTy(tuple(jnp.shape(v.hi)), jnp.dtype(v.hi.dtype)))
