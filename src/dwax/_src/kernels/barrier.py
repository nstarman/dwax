# Copyright (c) 2026, Nathaniel Starkman.
"""Let dwax's barriers lower inside Pallas kernels.

dwax puts a barrier on every constant that enters a double word, to stop XLA's
algebraic simplifier folding ``(x + c) - c`` to ``x`` (which zeroes TwoSum's
error term). Pallas's Triton and Mosaic TPU backends have no lowering for the
barrier, so a dwax function could not run inside a kernel. Those compilers run
no such simplifier, so the barrier is an identity there. So are dwax's own
fusion fence (`dwax._src.fence`), as those compilers do no XLA fusion, and its
guard `assert_plain`.

Mosaic GPU has its own lowering for `lax.optimization_barrier`, which is kept,
so there only the fence and the guard are added. It also has no lowering for
some primitives that double-word functions use: `is_finite`, `floor` and
`log1p`, and `sqrt` in older JAX. They are written here in terms of ones it
has. Where JAX has a rule of its own, that one is kept.
"""

__all__ = ("floor", "is_finite", "log1p", "sqrt")

from typing import Any

import jax.numpy as jnp
from jax import lax

from dwax._src.eft import _two_prod_fallback, two_prod_p
from dwax._src.fence import fence_p, plain_p


def is_finite(x: Any, **_: Any) -> Any:
    """``isfinite(x)``."""
    return jnp.abs(x) < jnp.asarray(jnp.inf, x.dtype)  # False for NaN


def floor(x: Any, **_: Any) -> Any:
    """``floor(x)``, exact."""
    r = lax.round(x, lax.RoundingMethod.TO_NEAREST_EVEN)
    # ``r > x`` only where x is not an integer, so ``r - 1`` is exact.
    return jnp.where(r > x, r - 1, r)


def log1p(x: Any, **_: Any) -> Any:
    """``log1p(x)``, to a few ulps."""
    # Kahan's formula: the rounding error of ``1 + x`` cancels in the ratio.
    u = 1 + x
    d = u - 1
    exact = (d == 0) | (u == jnp.inf)  # tiny x, and inf
    ratio = jnp.log(u) * (x / jnp.where(exact, jnp.ones_like(d), d))
    return jnp.where(exact, x, ratio)


def sqrt(x: Any, **_: Any) -> Any:
    """``sqrt(x)``, to a few ulps."""
    special = (x == 0) | (x == jnp.inf)
    root = x * lax.rsqrt(jnp.where(special, jnp.ones_like(x), x))
    return jnp.where(special, x, root)


# TwoProduct by FMA: ``.rn`` instructions are never contracted, so ``p`` is
# ``fl(a b)`` and ``e`` exact.
_PTX_TWO_PROD = (
    "{ .reg .f32 t; mul.rn.f32 $0, $2, $3; neg.f32 t, $0; fma.rn.f32 $1, $2, $3, t; }"
)


def _register_triton() -> None:
    # Imported here, not at the top: private modules that a CPU-only or
    # future JAX may lack, so a failed import just skips the rules.
    try:
        from jax._src.pallas.triton import lowering as tl  # noqa: PLC0415
        from jaxlib.triton import dialect as tt  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return

    ensure: Any = getattr(tl, "_ensure_ir_value", None)
    rules: Any = getattr(tl, "triton_lowering_rules", None)
    if not callable(ensure) or not isinstance(rules, dict):
        return  # a private API: tolerate it moving

    def identity(ctx: Any, *args: Any, **_: Any) -> list[Any]:
        return [ensure(x, a) for x, a in zip(args, ctx.avals_in, strict=True)]

    fallback = tl.lower_fun(_two_prod_fallback, multiple_results=True)

    def two_prod(ctx: Any, a: Any, b: Any, *, checks: str) -> list[Any]:
        # PTX, so NVIDIA only. elementwise_inline_asm (the primitive) returns
        # one result of several, so the two-result op is built here.
        cuda = getattr(ctx.context, "platform", None) == "cuda"
        if not cuda or ctx.avals_in[0].dtype != jnp.float32:
            return fallback(ctx, a, b, checks=checks)
        a, b = identity(ctx, a, b)
        # The inputs' own types: a 0-d value is a scalar in Triton, not a tensor.
        op: Any = tt.elementwise_inline_asm(
            [a.type, a.type],
            _PTX_TWO_PROD,
            constraints="=f,=f,f,f",
            pure=True,
            packed_element=1,
            args=[a, b],
        )
        return list(op)

    rules.setdefault(lax.optimization_barrier_p, identity)
    rules.setdefault(fence_p, identity)
    rules.setdefault(plain_p, lambda ctx, x: identity(ctx, x)[0])
    rules.setdefault(two_prod_p, two_prod)


def _register_mosaic_tpu() -> None:
    try:
        from jax._src.pallas.mosaic import lowering as ml  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return

    def rule(ctx: Any, *args: Any, **_: Any) -> list[Any]:
        del ctx
        return list(args)

    tables: Any = getattr(ml, "lowering_rules", None)
    lower_fun: Any = getattr(ml, "lower_fun", None)
    if isinstance(tables, dict):  # a private API: tolerate it moving
        for rules in tables.values():
            if isinstance(rules, dict):
                rules.setdefault(lax.optimization_barrier_p, rule)
                rules.setdefault(fence_p, rule)
                rules.setdefault(plain_p, lambda _, x: x)
                if callable(lower_fun):
                    rules.setdefault(two_prod_p, lower_fun(_two_prod_fallback))


def _register_mosaic_gpu() -> None:
    try:
        from jax._src.pallas.mosaic_gpu import lowering as gl  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return

    tables: Any = getattr(gl, "mosaic_lowering_rules", None)
    lower_fun: Any = getattr(gl, "_lower_fun", None)
    if not callable(lower_fun) or not isinstance(tables, dict):
        return  # a private API: tolerate it moving

    def rule(ctx: Any, *args: Any, **_: Any) -> list[Any]:
        del ctx
        return list(args)

    for rules in tables.values():
        if isinstance(rules, dict):
            rules.setdefault(fence_p, rule)
            rules.setdefault(plain_p, lambda _, x: x)
            rules.setdefault(lax.is_finite_p, lower_fun(is_finite))
            rules.setdefault(lax.floor_p, lower_fun(floor))
            rules.setdefault(lax.log1p_p, lower_fun(log1p))
            rules.setdefault(lax.sqrt_p, lower_fun(sqrt))
            rules.setdefault(two_prod_p, lower_fun(_two_prod_fallback))


_register_triton()
_register_mosaic_tpu()
_register_mosaic_gpu()
