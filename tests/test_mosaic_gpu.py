# Copyright (c) 2026, Nathaniel Starkman.
"""Pallas's Mosaic GPU backend: dwax's kernels, and dwax inside a kernel.

Without a GPU these check two things separately: the numbers, through Pallas's
interpreter, and that the kernels lower. `tests/test_kernels.py` and the
``gpu`` tests of `tests/test_backends.py` run the compiled kernels on a GPU.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dwax
from dwax import DoubleWord, pair
from dwax._src.kernels import barrier, mosaic_gpu
from dwax._src.kernels.matmul import batched_matmul
from dwax._src.kernels.sum import row_sum

from .conftest import random_dw, to_dec

plgpu = pytest.importorskip("jax.experimental.pallas.mosaic_gpu")

TOL = {jnp.float32: 1e-12, jnp.float64: 1e-29}
N = 128


def _random(rng, shape, dtype):
    x = random_dw(rng, int(np.prod(shape)), dtype, lo=-1, hi=1)
    return x.hi.reshape(shape), x.lo.reshape(shape)


def _lower(fn, *args):
    return jax.jit(fn).trace(*args).lower(lowering_platforms=("cuda",)).as_text()


# ---------------------------------------------------------------------------
# dwax's kernels


@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(5, 7, 3), (70, 9, 35), (64, 1, 32)],
    ids=["within a tile", "several tiles", "one term"],
)
def test_matmul_interpreted(dtype, m, k, n):
    rng = np.random.default_rng(0)
    a, b = _random(rng, (m, k), dtype), _random(rng, (k, n), dtype)
    hi, lo = mosaic_gpu.matmul(*a, *b, interpret=True)
    assert hi.shape == lo.shape == (m, n)
    da, db = to_dec(DoubleWord(*a)), to_dec(DoubleWord(*b))
    err = np.abs(to_dec(DoubleWord(hi, lo)) - da @ db)
    assert float(np.max(err / (np.abs(da) @ np.abs(db)))) < TOL[dtype]


@pytest.mark.parametrize("n", [3, 300, 20_000], ids=["one term", "one", "several"])
def test_row_sum_interpreted(dtype, n):
    x = _random(np.random.default_rng(1), (3, n), dtype)
    hi, lo = mosaic_gpu.row_sum(*x, interpret=True)
    assert hi.shape == lo.shape == (3, 128 * -(-n // (128 * 64)))
    dx = to_dec(DoubleWord(*x))
    err = np.abs(to_dec(DoubleWord(hi, lo)).sum(axis=1) - dx.sum(axis=1))
    assert float(np.max(err / np.abs(dx).sum(axis=1))) < TOL[dtype]


def test_matmul_empty():
    a, b = jnp.zeros((3, 0)), jnp.zeros((0, 2))
    hi, lo = mosaic_gpu.matmul(a, a, b, b)
    assert hi.shape == lo.shape == (3, 2)


def test_kernels_lower_for_nvidia(dtype):
    # Through the entry points the hijax primitives use, batch dimension
    # included, so this also covers the choice of backend per platform.
    rng = np.random.default_rng(2)
    a = pair.Pair(*_random(rng, (2, 70, 5), dtype))
    b = pair.Pair(*_random(rng, (2, 5, 35), dtype))
    text = _lower(lambda a, b: tuple(batched_matmul(a, b, impl="pallas")), a, b)
    assert "mosaic_gpu" in text
    text = _lower(lambda a: tuple(row_sum(a, (0, 2), impl="pallas")), a)
    assert "mosaic_gpu" in text


def test_matmul_lowers_with_fma_two_prod():
    # Mosaic GPU has no inline PTX rule: the products fall back to
    # two_prod_split.
    rng = np.random.default_rng(2)
    a = pair.Pair(*_random(rng, (2, 70, 5), jnp.float32))
    b = pair.Pair(*_random(rng, (2, 5, 35), jnp.float32))
    with dwax.precision(two_prod="fma"):
        text = _lower(lambda a, b: tuple(batched_matmul(a, b, impl="pallas")), a, b)
    assert "mosaic_gpu" in text


# ---------------------------------------------------------------------------
# dwax inside a kernel

UNARY = (
    "abs", "acosh", "asinh", "atanh", "cbrt", "ceil", "cos", "cosh", "erf", "exp",
    "exp2", "expm1", "floor", "gammaln", "log", "log1p", "log2", "logistic", "neg",
    "rint", "rsqrt", "sign", "sin", "sinh", "sqrt", "square", "tanh",
)  # fmt: skip
BINARY = ("add", "sub", "mul", "div", "maximum", "minimum")


def _in_kernel(fn, semantics):
    def body(h_ref, l_ref, oh_ref, ol_ref):
        y = fn(pair.Pair(h_ref[...], l_ref[...]))
        mosaic_gpu.store(oh_ref, y.hi, interpret=False)
        mosaic_gpu.store(ol_ref, y.lo, interpret=False)

    def call(hi, lo):
        return plgpu.kernel(
            body,
            out_type=(jax.ShapeDtypeStruct(hi.shape, hi.dtype),) * 2,
            compiler_params=plgpu.CompilerParams(lowering_semantics=semantics),
        )(hi, lo)

    return call


@pytest.mark.parametrize("name", UNARY + BINARY)
def test_pair_lowers_in_kernel(name):
    op = getattr(pair, name)
    fn = op if name in UNARY else (lambda x: op(x, pair.add(x, 1.0)))
    x = _random(np.random.default_rng(3), (N,), jnp.float32)
    call = _in_kernel(fn, plgpu.LoweringSemantics.Lane)
    assert "mosaic_gpu" in _lower(call, *x)


@pytest.mark.parametrize("name", ["mul", "div", "sinh"])
def test_pair_lowers_in_kernel_warpgroup(name):
    if name == "sinh" and jax.__version_info__ < (0, 12, 2):
        pytest.skip("older JAX cannot lower a barrier on scalars here")
    op = getattr(pair, name)
    x = _random(np.random.default_rng(3), (N,), jnp.float32)
    fn = op if name in UNARY else (lambda x: op(x, x))
    call = _in_kernel(fn, plgpu.LoweringSemantics.Warpgroup)
    assert "mosaic_gpu" in _lower(call, *x)


# ---------------------------------------------------------------------------
# The primitives dwax lowers for Mosaic GPU, as plain functions

SPECIAL = [0.0, -0.0, jnp.inf, -jnp.inf, jnp.nan, 1.0, -1.0, 0.5, -0.5, 1e-30]


@pytest.mark.parametrize(
    ("rule", "ref", "ulps"),
    [
        (barrier.is_finite, jnp.isfinite, 0),
        (barrier.floor, jnp.floor, 0),
        (barrier.log1p, jnp.log1p, 4),
        (barrier.sqrt, jnp.sqrt, 4),
    ],
    ids=["is_finite", "floor", "log1p", "sqrt"],
)
def test_primitive_rules(rule, ref, ulps):
    rng = np.random.default_rng(4)
    x = rng.normal(size=2000) * 10.0 ** rng.uniform(-6, 9, 2000)
    x = jnp.asarray(np.concatenate([x, SPECIAL]), jnp.float32)
    got, want = np.asarray(rule(x)), np.asarray(ref(x))
    if ulps == 0:
        np.testing.assert_array_equal(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=ulps * 2.0**-23, atol=0)
    if got.dtype != bool:
        zero = want == 0
        np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(want[zero]))
