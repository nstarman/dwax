# Copyright (c) 2026, Nathaniel Starkman.
"""Let `lax.optimization_barrier` lower inside Pallas kernels.

dwax puts a barrier on every constant that enters a double word, to stop XLA's
algebraic simplifier folding ``(x + c) - c`` to ``x`` (which zeroes TwoSum's
error term). Pallas's Triton and Mosaic TPU backends have no lowering for the
barrier, so a dwax function could not run inside a kernel. Those compilers run
no such simplifier, so the barrier is an identity there. So are dwax's own
fusion fence (`dwax._src.fence`), as those compilers do no XLA fusion, and its
guard `assert_plain`.
"""

__all__: tuple[str, ...] = ()

from typing import Any

from jax import lax

from dwax._src.fence import fence_p, plain_p


def _register_triton() -> None:
    try:
        from jax._src.pallas.triton import lowering as tl  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return

    def rule(ctx: Any, *args: Any, **_: Any) -> list[Any]:
        return [
            tl._ensure_ir_value(x, a)  # noqa: SLF001  # pylint: disable=protected-access
            for x, a in zip(args, ctx.avals_in, strict=True)
        ]

    rules: Any = getattr(tl, "triton_lowering_rules", None)
    if not callable(getattr(tl, "_ensure_ir_value", None)):
        return  # a private API: tolerate it moving
    if isinstance(rules, dict):
        rules.setdefault(lax.optimization_barrier_p, rule)
        rules.setdefault(fence_p, rule)
        rules.setdefault(plain_p, lambda ctx, x: rule(ctx, x)[0])


def _register_mosaic_tpu() -> None:
    try:
        from jax._src.pallas.mosaic import lowering as ml  # noqa: PLC0415
    except ImportError:  # pragma: no cover
        return

    def rule(ctx: Any, *args: Any, **_: Any) -> list[Any]:
        del ctx
        return list(args)

    tables: Any = getattr(ml, "lowering_rules", None)
    if isinstance(tables, dict):  # a private API: tolerate it moving
        for rules in tables.values():
            if isinstance(rules, dict):
                rules.setdefault(lax.optimization_barrier_p, rule)
                rules.setdefault(fence_p, rule)
                rules.setdefault(plain_p, lambda _, x: x)


_register_triton()
_register_mosaic_tpu()
