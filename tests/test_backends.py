# Copyright (c) 2026, Nathaniel Starkman.
"""dwax under compilers that rewrite floating-point code, and inside kernels.

Three rewrites break error-free transformations: FMA contraction (LLVM on CPU,
NVIDIA GPUs and Triton), XLA's algebraic simplifier folding ``(x + c) - c``
when ``c`` is a constant, and XLA:GPU's excess precision dropping a
``float64 -> float32 -> float64`` round trip. The probes here catch each one;
run them on every new backend before trusting results there.

The hardware tests are marked ``gpu``, ``tpu`` and ``metal`` and skip unless
that backend is JAX's default. Run them on the machine with ``pytest -m gpu``.
"""

import functools as ft

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from jax.experimental import pallas as pl

import dwax
from dwax._src.optional_deps import OptDeps
from dwax.eft import two_prod, two_sum

from .conftest import max_rel_err, random_dw, to_dec

N = 20_000
BACKEND = jax.default_backend()


def _wide(rng, n):
    """float32 values spanning 1e-8 to 1e8, both signs."""
    return (rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n)).astype(np.float32)


# ---------------------------------------------------------------------------
# Probes: the error-free transformations survive the compiler


def test_probe_two_sum_exact_under_jit():
    rng = np.random.default_rng(0)
    a, b = _wide(rng, N), _wide(rng, N)
    s, e = jax.jit(two_sum)(a, b)
    assert np.array_equal(
        np.float64(s) + np.float64(e), np.float64(a) + np.float64(b)
    ), "reassociation or fast math"


@pytest.mark.parametrize("square", [False, True], ids=["a*b", "a*a"])
def test_probe_two_prod_under_jit(square):
    rng = np.random.default_rng(1)
    a = _wide(rng, N)
    b = a if square else _wide(rng, N)
    p, e = jax.jit(two_prod)(a, b)
    ab = np.float64(a) * np.float64(b)
    ok = ab != 0
    rel = np.abs(np.float64(p) + np.float64(e) - ab)[ok] / np.abs(ab[ok])
    assert rel.max() <= 2.0**-46, "FMA contraction"


def test_probe_traced_float64_split():
    # XLA:GPU's excess precision gave lo = 0 here (3e-8) without a barrier.
    # XLA:CPU keeps the round trip anyway, so this only bites on a GPU.
    from dwax._src.convert import split_plain as _split_plain  # noqa: PLC0415

    jax.config.update("jax_enable_x64", True)
    try:
        x = np.random.default_rng(2).lognormal(0, 8, N)
        hi, lo = jax.jit(lambda x: _split_plain(x, jnp.float32))(x)
        got = np.float64(hi) + np.float64(lo)
        assert np.max(np.abs(got - x) / x) < 2.0**-46
    finally:
        jax.config.update("jax_enable_x64", False)


# ---------------------------------------------------------------------------
# Constant folding: a constant must not cancel out of TwoSum under jit


def _force(x, y, z):
    r2 = x * x + y * y + z * z + 0.25
    r = jnp.sqrt(r2)
    return x / (r2 * r) * (1 + 0.375 / (r + 2.0) + 0.125 * r / (r2 + 4.0))


@pytest.mark.parametrize(
    ("name", "fn", "nargs"),
    [("u/(1+u)", lambda u: u / (1 + u), 1), ("force law", _force, 3)],
)
def test_constants_survive_jit(name, fn, nargs):
    rng = np.random.default_rng(3)
    xs = [random_dw(rng, 500, jnp.float32, 1e-3, 10.0) for _ in range(nargs)]
    eager = quax.quaxify(fn)(*xs)
    jitted = jax.jit(quax.quaxify(fn))(*xs)
    ref = to_dec(eager)
    assert max_rel_err(jitted, ref) < 1e-13, name
    np.testing.assert_array_equal(np.asarray(jitted.hi), np.asarray(eager.hi))


_ONES = dwax.DoubleWord(jnp.ones(500, jnp.float32))


@pytest.mark.parametrize(
    "make",
    [
        lambda: dwax.DoubleWord(jnp.ones(500, jnp.float32)),
        lambda: dwax.DoubleWord.from_numpy(np.ones(500)),
        lambda: _ONES,  # captured from outside the jitted function
    ],
    ids=["built-in-jit", "from_numpy-in-jit", "captured"],
)
def test_doubleword_constants_survive_jit(make):
    # A DoubleWord made of constants never passes `_lift`; it must still be
    # hidden from XLA's simplifier.
    u = random_dw(np.random.default_rng(3), 500, jnp.float32, 1e-3, 10.0)
    f = quax.quaxify(lambda u, c: u / (c + u))
    eager = f(u, make())
    jitted = jax.jit(lambda u: f(u, make()))(u)
    assert max_rel_err(jitted, to_dec(eager)) < 1e-13


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_infinite_constant_has_zero_lo(jit):
    x = dwax.DoubleWord(jnp.asarray([1.0, -1.0], jnp.float32))
    f = quax.quaxify(lambda x: jnp.concat([x, jnp.array([jnp.inf], jnp.float32)]))
    y = (jax.jit(f) if jit else f)(x)
    np.testing.assert_array_equal(np.asarray(y.lo), np.zeros(3, np.float32))
    np.testing.assert_array_equal(y.to_numpy(), [1.0, -1.0, np.inf])


# ---------------------------------------------------------------------------
# Inside a Pallas kernel


BL = 128


def _mix(x):
    """Arithmetic, sqrt, elementary functions, comparisons, select, constants."""
    y = x * x * x + x / (x + 1) + jnp.sqrt(x) - 0.5
    y = y + jnp.exp(x / 4) * jnp.sin(x) + jnp.cos(x) * jnp.expm1(x / 8)
    y = y + jnp.log(x) * jnp.log1p(x) + jnp.floor(x * 3)
    return jnp.where(x < 1, y, jnp.maximum(y, x) * 2)


def _kernel(h_ref, l_ref, oh_ref, ol_ref):
    y = quax.quaxify(_mix)(dwax.DoubleWord(h_ref[...], l_ref[...]))
    oh_ref[...] = y.hi
    ol_ref[...] = y.lo


def _call(x, **kw):
    out = (jax.ShapeDtypeStruct(x.hi.shape, x.dtype),) * 2
    return pl.pallas_call(_kernel, out_shape=out, **kw)(x.hi, x.lo)


def _kernel_input(shape=(BL,)):
    rng = np.random.default_rng(4)
    return quax.quaxify(jnp.reshape)(
        random_dw(rng, int(np.prod(shape)), jnp.float32), shape
    )


def test_kernel_interpret():
    x = _kernel_input()
    oh, ol = _call(x, interpret=True)
    ref = to_dec(quax.quaxify(_mix)(x))
    assert max_rel_err(dwax.DoubleWord(oh, ol), ref) < 1e-13


# Newer JAX deprecates Pallas's Triton backend in favour of Mosaic GPU; it
# still lowers and still has users.
@pytest.mark.filterwarnings("ignore:The Pallas Triton backend is deprecated")
def test_kernel_lowers_to_triton(monkeypatch):
    tr = pytest.importorskip("jax.experimental.pallas.triton")
    try:  # JAX >= 0.11 reads the target GPU from the device; name one.
        from jax._src import gpu_info  # noqa: PLC0415
    except ImportError:
        pass
    else:
        monkeypatch.setattr(gpu_info, "get_device_kind", lambda: "NVIDIA H100")
    x = _kernel_input()
    call = ft.partial(_call, compiler_params=tr.CompilerParams())
    text = jax.jit(call).trace(x).lower(lowering_platforms=("cuda",)).as_text()
    assert "triton" in text


def test_kernel_lowers_to_mosaic_tpu():
    x = _kernel_input((8, BL))
    text = jax.jit(_call).trace(x).lower(lowering_platforms=("tpu",)).as_text()
    assert "tpu_custom_call" in text


# ---------------------------------------------------------------------------
# On hardware


def _call_mosaic_gpu(x):
    plgpu = pytest.importorskip("jax.experimental.pallas.mosaic_gpu")

    def body(h_ref, l_ref, oh_ref, ol_ref):
        y = quax.quaxify(_mix)(dwax.DoubleWord(h_ref[...], l_ref[...]))
        for ref, val in ((oh_ref, y.hi), (ol_ref, y.lo)):
            if hasattr(plgpu, "store"):  # JAX >= 0.12
                plgpu.store(ref, val, optimized=False)
            else:
                ref[...] = val

    params = plgpu.CompilerParams(lowering_semantics=plgpu.LoweringSemantics.Lane)
    out = (jax.ShapeDtypeStruct(x.hi.shape, x.dtype),) * 2
    return plgpu.kernel(body, out_type=out, compiler_params=params)(x.hi, x.lo)


def test_kernel_lowers_to_mosaic_gpu():
    x = _kernel_input()
    lowered = jax.jit(_call_mosaic_gpu).trace(x).lower(lowering_platforms=("cuda",))
    assert "mosaic_gpu" in lowered.as_text()


def _on_hardware(call=_call):
    x = _kernel_input((8, BL))
    ref = to_dec(quax.quaxify(_mix)(x))
    # Plain XLA on the device: contraction and excess precision.
    y = jax.jit(quax.quaxify(_mix))(x)
    assert max_rel_err(y, ref) < 1e-13, "XLA"
    # Inside a compiled kernel.
    oh, ol = jax.jit(call)(x)
    assert max_rel_err(dwax.DoubleWord(oh, ol), ref) < 1e-13, "kernel"


@pytest.mark.gpu
@pytest.mark.skipif(BACKEND not in ("gpu", "cuda", "rocm"), reason="needs a GPU")
def test_gpu():
    # Mosaic GPU is NVIDIA only; JAX < 0.12.2 has Triton for AMD.
    amd = "amd" in jax.devices()[0].device_kind.lower() or BACKEND == "rocm"
    _on_hardware(_call if amd else _call_mosaic_gpu)


@pytest.mark.tpu
@pytest.mark.skipif(BACKEND != "tpu", reason="needs a TPU")
def test_tpu():
    _on_hardware()


@pytest.mark.metal
@pytest.mark.skipif(
    not (
        (OptDeps.JAX_GRAFT and BACKEND in ("mtl", "metal"))
        or (OptDeps.JAX_MPS and BACKEND == "mps")
    ),
    reason="needs an Apple GPU and the graft or mps extra",
)
def test_metal():
    # jax-graft compiles XLA's kernels to Metal, and jax-mps runs the program
    # through MLX; whether the shader compiler runs with fast math (which
    # reassociates) is what this checks. XLA only: Pallas on Metal is not known
    # to work.
    x = _kernel_input((8, BL))
    ref = to_dec(quax.quaxify(_mix)(x))
    assert max_rel_err(jax.jit(quax.quaxify(_mix))(x), ref) < 1e-13
