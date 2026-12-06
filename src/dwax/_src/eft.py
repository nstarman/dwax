# Copyright (c) 2026, Nathaniel Starkman.
"""Error-free transformations on floating-point arrays."""

__all__ = (
    "fast_two_sum",
    "rounded",
    "split",
    "splitter",
    "two_prod",
    "two_sum",
)

import jax.numpy as jnp
from jaxtyping import Array


def splitter(dtype: "jnp.dtype | type", /) -> float:
    """Veltkamp's splitting constant ``2**ceil(p / 2) + 1`` for `dtype`.

    ``p`` is the significand precision in bits, including the implicit bit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import splitter
    >>> [splitter(d) for d in (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64)]
    [17.0, 65.0, 4097.0, 134217729.0]

    """
    p = jnp.finfo(dtype).nmant + 1
    return float(2 ** ((p + 1) // 2) + 1)


def rounded(x: Array, /) -> Array:
    """Return `x`, forcing it to be rounded to its dtype before further use.

    XLA's fused CPU (and GPU) kernels are emitted with LLVM's ``contract``
    fast-math flag, so inside one `jax.jit` a rounded product that feeds an add
    or subtract can be fused into a single FMA. That silently breaks every
    error-free transformation, which needs the rounded product itself.

    `jax.lax.optimization_barrier`, `jax.lax.reduce_precision` and an int32
    bitcast round trip are all optimised away before LLVM sees them. A select on
    a data-dependent condition is not, so this wraps `x` in one. Its result is
    `x` bit for bit except for NaN payloads.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import rounded
    >>> rounded(jnp.array([1.0, 2.0]))
    Array([1., 2.], dtype=float32)

    """
    return jnp.where(jnp.isnan(x), jnp.asarray(jnp.nan, x.dtype), x)


def two_sum(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(s, e)`` with ``s = fl(a + b)`` and ``s + e == a + b`` exactly.

    Knuth's branch-free TwoSum: 6 flops, no condition on the inputs.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_sum
    >>> s, e = two_sum(jnp.float32(1.0), jnp.float32(1e-8))
    >>> float(s), float(e)
    (1.0, 9.99999993922529e-09)

    """
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def fast_two_sum(a: Array, b: Array, /) -> tuple[Array, Array]:
    """As `two_sum`, but only exact when ``|a| >= |b|`` (or ``a == 0``).

    Dekker's FastTwoSum: 3 flops.
    """
    s = a + b
    e = b - (s - a)
    return s, e


def split(a: Array, /) -> tuple[Array, Array]:
    """Split `a` into ``(hi, lo)`` with ``a == hi + lo`` and half-width halves.

    Veltkamp's splitting, which lets `two_prod` form exact partial products
    without an FMA. Works for any IEEE float dtype; overflows if
    ``|a| > finfo(dtype).max / splitter(dtype)``.
    """
    t = rounded(jnp.asarray(splitter(a.dtype), a.dtype) * a)
    hi = t - (t - a)
    return hi, a - hi


def two_prod(a: Array, b: Array, /) -> tuple[Array, Array]:
    """Return ``(p, e)`` with ``p = fl(a * b)`` and ``p + e == a * b`` exactly.

    Dekker's TwoProduct, which needs no FMA: 17 flops. Exact unless the
    error term underflows, which for narrow formats such as float16 happens
    already for moderately small inputs.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from dwax.eft import two_prod
    >>> a = jnp.float32(1 + 2**-20)
    >>> p, e = two_prod(a, a)
    >>> float(p) + float(e) == float(a) ** 2
    True

    """
    p = rounded(a * b)
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e
