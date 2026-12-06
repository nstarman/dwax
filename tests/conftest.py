# Copyright (c) 2026, Nathaniel Starkman.
"""Shared fixtures: component dtypes and exact (Decimal) references."""

import decimal
from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dwax import DoubleWord

# Enough digits that sums of float64 parts (and products of a few) are exact.
decimal.getcontext().prec = 1000

# Component dtype -> relative tolerance: a small multiple of u**2.
TOL = {jnp.float32: 1e-13, jnp.float64: 1e-30}


@pytest.fixture(params=[jnp.float32, jnp.float64], ids=["f32", "f64"])
def dtype(request: pytest.FixtureRequest) -> Iterator[type]:
    """Each component dtype worth double-word arithmetic, with x64 as needed."""
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", request.param == jnp.float64)
    try:
        yield request.param
    finally:
        jax.config.update("jax_enable_x64", old)


def random_dw(rng: np.random.Generator, n: int, dtype: type, lo=0.5, hi=2.0):
    """A DoubleWord with a genuinely non-zero `lo`, in ``[lo, hi)``."""
    a = rng.uniform(lo, hi, n).astype(jnp.dtype(dtype))
    tail = rng.uniform(-0.5, 0.5, n) * np.spacing(a.astype(np.float64)) / 2
    return DoubleWord.from_parts(jnp.asarray(a), jnp.asarray(tail, dtype))


def to_dec(x: DoubleWord) -> np.ndarray:
    """Exact value of each element, as an object array of Decimals."""
    hi = np.asarray(x.hi, np.float64).ravel()
    lo = np.asarray(x.lo, np.float64).ravel()
    out = [
        decimal.Decimal(float(h)) + decimal.Decimal(float(lo_))
        for h, lo_ in zip(hi, lo)
    ]
    return np.array(out, dtype=object).reshape(np.shape(x.hi))


def max_rel_err(out: DoubleWord, ref: np.ndarray) -> float:
    """Largest relative error of `out` against Decimal reference `ref`."""
    got = to_dec(out).ravel()
    ref = np.asarray(ref, dtype=object).ravel()
    return max(float(abs((g - r) / r)) for g, r in zip(got, ref))
