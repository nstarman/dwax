# Copyright (c) 2026, Nathaniel Starkman.
"""`quax` rules for loops whose carry starts plain and becomes a `DoubleWord`.

``lax.scan(lambda c, v: (c + v, None), 0.0, x)`` starts from a plain ``0.0`` and
returns a double-word number from the first step on. quax's own rule for `scan`
keeps such a carry plain: one array goes in and two come out, nothing checks
that, and the results are read from the wrong arrays. The gradient of a `scan`
meets this too, because JAX starts its cotangents from plain zeros.

These rules find the plain carries that the body turns into double-word numbers,
start them as double-word numbers, and hand over to quax's rules. Importing this
module registers them.
"""

import weakref
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import quax
from jax import lax
from jax.extend import core as jexc
from jaxtyping import ArrayLike

# Private: quax has no public way to extend its loop rules. If these move, the
# import fails, which is better than loops that are silently wrong.
from quax._compat import unpack_scan_args
from quax._dispatch import _caches_of_dispatch
from quax._primitives import _scan_step_type, scan_quax, while_quax

from .core import DoubleWord
from .dint import DoubleInt
from .rules import _lift

# For each carry, the name of the component dtype to lift it to, or None to leave
# it alone. A name, as `np.dtype("float64") == None` is true.
Lifts = tuple[str | None, ...]

# (id(body), structure and types of its operands) -> Lifts. An entry is dropped
# with its body, before the id can be reused, and all of them when a rule is
# registered.
_cache: dict[tuple[Any, ...], Lifts] = {}
_caches_of_dispatch.append(_cache)


def _lift_carry(carry: Sequence[Any], lifts: Lifts) -> list[Any]:
    return [
        c if dtype is None else DoubleWord(_lift(c, jnp.dtype(dtype)))
        for c, dtype in zip(carry, lifts, strict=True)
    ]


def _returned(
    body: Callable[..., Any],
    consts: Sequence[Any],
    carry: Sequence[Any],
    xs: Sequence[Any],
    lifts: Lifts,
) -> Lifts:
    """Trace one step from `carry` lifted by `lifts`; return the lifts it needs."""
    needed: list[str | None] = []

    def probe(consts: Any, carry: Any, xs: Any) -> None:
        out = body(*consts, *_lift_carry(carry, lifts), *xs)
        # `out` is the new carry and then the stacked outputs.
        for before, after, name in zip(carry, out, lifts, strict=False):
            if isinstance(after, DoubleWord) and not isinstance(before, DoubleWord):
                needed.append(after.component_dtype.name)
            else:
                needed.append(name)

    jax.make_jaxpr(probe)(consts, carry, xs)
    return tuple(needed)


def _settle(
    jaxpr: Any, consts: Sequence[Any], carry: Sequence[Any], steps: Sequence[Any] = ()
) -> list[Any]:
    """Return `carry`, lifted where the loop body `jaxpr` makes it double-word.

    `steps` are the types of one step of the scanned-over arrays, given as a
    pytree of the same structure as those arrays.
    """
    if not any(
        not isinstance(c, DoubleWord | DoubleInt)
        and jnp.issubdtype(jnp.result_type(c), jnp.floating)
        for c in carry
    ):
        return list(carry)  # only a plain float can become a DoubleWord

    leaves, treedef = jax.tree.flatten((consts, carry))
    step_leaves, step_treedef = jax.tree.flatten(steps)
    types = (*map(jax.typeof, leaves), *step_leaves)
    key = (id(jaxpr), treedef, step_treedef, types)
    lifts = _cache.get(key)
    if lifts is None:
        # `make_jaxpr` takes an array's type for the array, but not a hijax one.
        xs = [
            t.vspace_zero() if getattr(t, "is_high", False) else t for t in step_leaves
        ]
        body = quax.quaxify(jexc.jaxpr_as_fun(jaxpr))
        steps = jax.tree.unflatten(step_treedef, xs)
        # Lifting one carry can make another come back double-word, or widen it, so
        # repeat until nothing changes. The bound allows each carry both.
        lifts = (None,) * len(carry)
        for _ in range(2 * len(carry) + 1):
            previous, lifts = lifts, _returned(body, consts, carry, steps, lifts)
            if lifts == previous:
                break
        _cache[key] = lifts
        weakref.finalize(jaxpr, _cache.pop, key, None)
    return _lift_carry(carry, lifts)


@quax.register(lax.scan_p)
def scan_dw(
    *args: DoubleWord | DoubleInt | ArrayLike, jaxpr: Any, **params: Any
) -> Any:
    consts, carry, xs = unpack_scan_args(args, params)
    steps = jax.tree.map(lambda x: _scan_step_type(x, params["length"]), xs)
    carry = _settle(jaxpr, consts, carry, steps)
    return scan_quax(*consts, *carry, *xs, jaxpr=jaxpr, **params)


@quax.register(lax.while_p)
def while_dw(
    *args: DoubleWord | DoubleInt | ArrayLike,
    cond_nconsts: int,
    body_nconsts: int,
    body_jaxpr: Any,
    **params: Any,
) -> Any:
    n = cond_nconsts + body_nconsts
    carry = _settle(body_jaxpr, args[cond_nconsts:n], args[n:])
    return while_quax(
        *args[:n],
        *carry,
        cond_nconsts=cond_nconsts,
        body_nconsts=body_nconsts,
        body_jaxpr=body_jaxpr,
        **params,
    )
