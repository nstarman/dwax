# Copyright (c) 2026, Nathaniel Starkman.
"""`dwax.precision` (checks, accuracy) and the mixed double-word / float ops.

Bounds are those of Joldes, Muller and Popescu, "Tight and rigorous error
bounds for basic building blocks of double-word arithmetic", ACM TOMS 44(2),
2017, in units of ``u**2`` of the component dtype, plus slack where dwax's
default `two_prod` ("split") rounds the product's error term twice.
"""

import decimal
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from jax.experimental import pallas as pl

import dwax
from dwax import DoubleWord, pair
from dwax.eft import get_two_prod_algorithm
from dwax.pair import Pair

from .conftest import random_dw, to_dec

N = 2000


def _u2(dtype) -> float:
    return 2.0 ** (-2 * (jnp.finfo(dtype).nmant + 1))


def _operands(dtype, seed=0, *, signed=False):
    rng = np.random.default_rng(seed)
    x = random_dw(rng, N, dtype)
    x = Pair(x.hi, x.lo)
    y = rng.uniform(0.5, 2.0, N).astype(jnp.dtype(dtype))
    if signed:  # mixed signs: cancellation in x + y
        x = Pair(*(v * jnp.asarray(rng.choice([-1, 1], N), dtype) for v in x))
        y = y * rng.choice([-1, 1], N).astype(y.dtype)
    return x, jnp.asarray(y)


def _dec(y) -> np.ndarray:
    return np.array(
        [decimal.Decimal(float(v)) for v in np.asarray(y, np.float64)], object
    )


def _rel(out: Pair, ref: np.ndarray) -> np.ndarray:
    got = to_dec(out)
    return np.array([float(abs((g - r) / r)) for g, r in zip(got, ref)])


def _bits(p: Pair) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.asarray(v).view(f"u{np.asarray(v).itemsize}") for v in p)


# ---------------------------------------------------------------------------
# The context manager


def test_precision_sets_and_restores():
    from dwax._src.ops import _ACCURACY, _CHECKS  # noqa: PLC0415

    assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
        "ieee",
        "accurate",
        "split",
    )
    with dwax.precision(checks="none", accuracy="sloppy", two_prod="veltkamp"):
        assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
            "none",
            "sloppy",
            "veltkamp",
        )
        with dwax.precision(accuracy="accurate"):  # unset ones keep their value
            assert (_CHECKS.value, _ACCURACY.value) == ("none", "accurate")
        assert _ACCURACY.value == "sloppy"
    assert (_CHECKS.value, _ACCURACY.value, get_two_prod_algorithm()) == (
        "ieee",
        "accurate",
        "split",
    )


@pytest.mark.parametrize(
    "kw", [{"checks": "fast"}, {"accuracy": "rough"}, {"two_prod": "dekker"}]
)
def test_precision_rejects_unknown(kw):
    with pytest.raises(ValueError, match="unknown"), dwax.precision(**kw):
        pass


def test_precision_retraces_jit():
    traces = []

    @jax.jit
    def f(x):
        traces.append(1)
        return pair.add(x, x)

    x = pair.from_float(np.float64(0.1))
    f(x)
    f(x)
    with dwax.precision(checks="none"):
        f(x)
    assert len(traces) == 2


def test_checks_none_drops_isfinite():
    x, y = _operands(jnp.float32)

    def prims(**kw):
        with dwax.precision(**kw):
            jaxpr = jax.make_jaxpr(lambda a, b: pair.mul(pair.add(a, b), a))(x, y)
        return [e.primitive.name for e in jaxpr.jaxpr.eqns]

    assert "is_finite" in prims()
    assert "is_finite" not in prims(checks="none")
    assert len(prims(checks="none")) < len(prims())


# ---------------------------------------------------------------------------
# Defaults unchanged; checks="none" the same on finite values


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div"])
def test_mixed_same_as_pair_path(dtype, name):
    """A plain operand of the component dtype gives the same words as ``(y, 0)``
    did (eager: no FMA contraction across operations)."""
    fn = getattr(pair, name)
    x, y = _operands(dtype, signed=True)
    with jax.disable_jit():
        new = fn(x, y), fn(y, x)
        old = fn(x, Pair(y, jnp.zeros_like(y))), fn(Pair(y, jnp.zeros_like(y)), x)
    for a, b in zip(new, old):
        np.testing.assert_array_equal(np.asarray(a.hi), np.asarray(b.hi))
        np.testing.assert_array_equal(np.asarray(a.lo), np.asarray(b.lo))  # -0 == +0


def test_mixed_wide_scalar_keeps_its_low_word():
    """0.1 is not a float32: it takes the full double-word path, as before."""
    x = pair.from_float(np.float64(1.0))
    np.testing.assert_array_equal(
        pair.to_numpy(pair.add(x, 0.1)),
        pair.to_numpy(pair.add(x, pair.from_float(0.1))),
    )
    assert abs(float(pair.to_numpy(pair.add(x, 0.1))) - 1.1) < 1e-14


@pytest.mark.parametrize("name", ["add", "sub", "mul", "div", "sqrt", "log1p", "exp"])
def test_checks_none_bit_identical_on_finite(dtype, name):
    fn = getattr(pair, name)
    x, _ = _operands(dtype)
    z = Pair(*(v * 1.5 for v in x))
    args = (x,) if name in ("sqrt", "log1p", "exp") else (x, z)
    ref = jax.jit(fn)(*args)
    with dwax.precision(checks="none"):
        got = jax.jit(fn)(*args)
    if name in (
        "log1p",
        "exp",
    ):  # without the fix-ups' selects XLA fuses (and FMA-contracts) differently
        e = _rel(got, to_dec(ref))
        assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)
        return
    for a, b in zip(_bits(got), _bits(ref)):
        np.testing.assert_array_equal(a, b)


def test_checks_ieee_keeps_special_values():
    x = pair.from_float(np.array([np.inf, 1.0, np.nan], np.float32))
    y = jnp.asarray([1.0, np.inf, 1.0], jnp.float32)
    out = pair.to_numpy(pair.add(x, y))
    assert np.isinf(out[:2]).all()
    assert np.isnan(out[2])


# ---------------------------------------------------------------------------
# Error bounds (Joldes, Muller and Popescu 2017)


def test_add_fp_bound(dtype):  # Algorithm 4 (DWPlusFP): 2u^2
    x, y = _operands(dtype, signed=True)
    e = _rel(jax.jit(pair.add)(x, y), to_dec(x) + _dec(y))
    assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)


def test_sub_fp_bound(dtype):
    x, y = _operands(dtype, signed=True)
    e = _rel(jax.jit(pair.sub)(y, x), _dec(y) - to_dec(x))
    assert e.max() <= 2 * _u2(dtype), e.max() / _u2(dtype)


@pytest.mark.parametrize("alg", ["split", "fma"])
def test_mul_fp_bound(
    dtype, alg
):  # Algorithm 8 (DWTimesFP2): 3u^2; split two_prod: +2u^2
    x, y = _operands(dtype, signed=True)
    with dwax.precision(two_prod=alg):
        e = _rel(jax.jit(pair.mul)(x, y), to_dec(x) * _dec(y))
    assert e.max() <= 5 * _u2(dtype), e.max() / _u2(dtype)


@pytest.mark.parametrize("checks", ["ieee", "none"])
def test_div_fp_sloppy_bound(
    dtype, checks
):  # Algorithm 15 (DWDivFP3): 3u^2; split two_prod: +2u^2
    x, y = _operands(dtype, signed=True)
    with dwax.precision(checks=checks, accuracy="sloppy"):
        e = _rel(jax.jit(pair.div)(x, y), to_dec(x) / _dec(y))
    assert e.max() <= 5 * _u2(dtype), e.max() / _u2(dtype)


def test_div_sloppy_bound(dtype):  # Algorithm 17 (DWDivDW2): 15u^2 + 56u^3
    x, _ = _operands(dtype, seed=0, signed=True)
    y, _ = _operands(dtype, seed=1, signed=True)
    with dwax.precision(accuracy="sloppy"):
        e = _rel(jax.jit(pair.div)(x, y), to_dec(x) / to_dec(y))
    assert e.max() <= 16 * _u2(dtype), e.max() / _u2(dtype)


def test_add_sloppy_bound(
    dtype,
):  # Algorithm 5 (SloppyDWPlusDW): |err| <= ~3u^2 (|x| + |y|)
    x, _ = _operands(dtype, seed=0, signed=True)
    y, _ = _operands(dtype, seed=1, signed=True)
    with dwax.precision(accuracy="sloppy"):
        got = to_dec(jax.jit(pair.add)(x, y))
    dx, dy = to_dec(x), to_dec(y)
    e = np.array(
        [float(abs(g - (a + b)) / (abs(a) + abs(b))) for g, a, b in zip(got, dx, dy)]
    )
    assert e.max() <= 3.1 * _u2(dtype), e.max() / _u2(dtype)


# ---------------------------------------------------------------------------
# Inside a Pallas kernel (interpret mode off GPU)


def test_mixed_in_pallas_matches_xla():
    x, y = _operands(jnp.float32)
    x, y = Pair(x.hi[:128], x.lo[:128]), y[:128]

    def f(a, b):
        s = pair.add(a, b)
        return pair.div(pair.mul(pair.sub(s, 0.5), b), b)

    def kern(ah, al, b, o):
        out = f(Pair(ah[...], al[...]), b[...])
        o[0], o[1] = out.hi, out.lo

    with dwax.precision(checks="none", accuracy="sloppy"):
        got = pl.pallas_call(
            kern,
            out_shape=jax.ShapeDtypeStruct((2, 128), jnp.float32),
            interpret=jax.default_backend() != "gpu",
        )(x.hi, x.lo, y)
        ref = jax.jit(f)(x, y)
    np.testing.assert_allclose(
        np.asarray(got[0], np.float64) + np.asarray(got[1], np.float64),
        pair.to_numpy(ref),
        rtol=1e-13,
    )


# ---------------------------------------------------------------------------
# A block inside a jitted function, on `DoubleWord`s. JAX runs the primitives'
# rules (their algorithm, derivatives and batching) after the block has ended.

SETTINGS = [{"checks": "none"}, {"accuracy": "sloppy"}, {"two_prod": "veltkamp"}]


def _dws(dtype, n=64) -> tuple[DoubleWord, DoubleWord]:
    """``x`` and ``y`` with ``x + y`` cancelling: sloppy and accurate differ."""
    rng = np.random.default_rng(0)
    eps = float(jnp.finfo(dtype).eps)
    a = rng.uniform(0.5, 2.0, n).astype(jnp.dtype(dtype))
    b = (-a * (1 + 4 * eps)).astype(a.dtype)
    lo = (rng.uniform(-eps / 4, eps / 4, (2, n)) * np.abs(a)).astype(a.dtype)
    return DoubleWord(*map(jnp.asarray, (a, lo[0]))), DoubleWord(
        *map(jnp.asarray, (b, lo[1]))
    )


def _program(f, *args) -> frozenset[str]:
    """The distinct functions `f` is lowered to, without their names.

    JAX names them after Python functions, and can emit a helper such as
    `jnp.where`'s twice if it was traced under two settings.
    """
    text = jax.jit(f).lower(*args).as_text().rstrip("}\n ")
    text = re.sub(r'@("[^"]*"|\w+)', "@f", text)
    return frozenset(t.rstrip("}\n ") for t in text.split("\n  func.func ")[1:])


def _recorded(f, setting, *args) -> set[tuple[str, str]]:
    """Each elementwise operation in `f`, with the value of `setting` it recorded."""
    eqns = jax.make_jaxpr(f)(*args).jaxpr.eqns
    prims = [e.params["_prim"].params for e in eqns if "_prim" in e.params]
    return {(p["op"], dict(p["_settings"])[setting]) for p in prims if "op" in p}


def _under(f, **setting):
    """`f` with the block inside it."""

    def g(*args):
        with dwax.precision(**setting):
            return f(*args)

    return g


def _same(a, b) -> bool:
    return np.array_equal(a.hi, b.hi) and np.array_equal(a.lo, b.lo)


def _vmap(f):
    return jax.vmap(f, in_axes=dwax.MAPPED, out_axes=dwax.MAPPED, axis_size=4)


def _checkpointed(f):
    """`f` of plain arrays, which `jax.checkpoint` takes on every JAX version."""
    g = jax.checkpoint(lambda x, y: f(DoubleWord(x), DoubleWord(y)).hi)
    return lambda x, y: jnp.sum(g(x.hi, y.hi))


def _lead(f):
    """The sum of the leading words of ``f(...)``, to differentiate."""
    return lambda *xs: jnp.sum(f(*xs).hi)


_OPS = {
    "div": lambda x, y: x / y,  # reads all three settings
    "sum": lambda x, _: jnp.sum(x.reshape(8, 8), axis=0),
    "matmul": lambda x, y: x.reshape(8, 8) @ y.reshape(8, 8),
    "solve": lambda x, y: jax.scipy.linalg.solve_triangular(
        x.reshape(8, 8), y.reshape(8, 8)
    ),
}


@pytest.mark.parametrize("setting", SETTINGS, ids=str)
@pytest.mark.parametrize("name", _OPS)
def test_block_inside_jit_is_the_block_outside(dtype, name, setting):
    x, y = _dws(dtype)
    f = quax.quaxify(_OPS[name])
    with dwax.precision(**setting):
        outside = _program(f, x, y)
    assert _program(_under(f, **setting), x, y) == outside
    # The block may also be inside the quaxified function.
    assert _program(quax.quaxify(_under(_OPS[name], **setting)), x, y) == outside
    if name != "sum" or setting == {"accuracy": "sloppy"}:  # a sum has no products
        assert outside != _program(f, x, y)


def test_block_inside_jit_changes_the_value(dtype):
    x, y = _dws(dtype)
    add = quax.quaxify(jnp.add)
    accurate = jax.jit(add)(x, y)
    with dwax.precision(accuracy="sloppy"):
        sloppy = jax.jit(add)(x, y)
    assert not _same(accurate, sloppy)

    @jax.jit
    def both(x, y):
        with dwax.precision(accuracy="sloppy"):
            inside = add(x, y)
        return inside, add(x, y)

    got = both(x, y)
    assert _same(got[0], sloppy)
    assert _same(got[1], accurate)


def test_checks_inside_jit_change_the_value():
    x = DoubleWord(jnp.array([jnp.inf, 1.0], jnp.float32))

    @jax.jit
    @quax.quaxify
    def both(x):
        with dwax.precision(checks="none"):
            inside = x + x
        return inside, x + x

    inside, outside = both(x)
    assert np.isnan(inside.hi[0])  # no fix-up
    assert np.isinf(outside.hi[0])


@pytest.mark.parametrize("setting", SETTINGS, ids=str)
@pytest.mark.parametrize(
    "transform",
    [
        lambda f: jax.grad(_lead(f), (0, 1)),
        lambda f: jax.grad(_checkpointed(f), (0, 1)),
        lambda f: lambda x, y: jax.jvp(f, (x, y), (y, x)),
        _vmap,
        lambda f: _vmap(jax.grad(_lead(f), (0, 1))),
        lambda f: jax.grad(_lead(_vmap(f)), (0, 1)),
    ],
    ids=["grad", "checkpoint", "jvp", "vmap", "vmap-grad", "grad-vmap"],
)
def test_derivatives_and_batches_keep_the_settings(dtype, transform, setting):
    # `transform` sees `f` from outside the block, and outside the inner `jit`.
    x, y = _dws(dtype, 4)
    f = quax.quaxify(lambda x, y: x / y)
    with dwax.precision(**setting):
        expected = _program(transform(jax.jit(f)), x, y)
    assert _program(transform(jax.jit(_under(f, **setting))), x, y) == expected
    assert _program(transform(jax.jit(f)), x, y) != expected


def test_backward_pass_of_a_broadcast_keeps_the_settings(dtype):
    # Its transpose is a compensated sum, bound while differentiating.
    x = random_dw(np.random.default_rng(0), 8, dtype)
    f = quax.quaxify(lambda x: jnp.broadcast_to(x, (5, 8)))
    with dwax.precision(accuracy="sloppy"):
        expected = _program(jax.grad(_lead(f)), x)
    assert _program(jax.grad(_lead(_under(f, accuracy="sloppy"))), x) == expected
    assert _program(jax.grad(_lead(f)), x) != expected


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
def test_gradient_of_two_operations_with_different_settings(dtype, remat):
    x, y = _dws(dtype)
    mul = quax.quaxify(jnp.multiply)

    def loss(first, second):
        def run(h):
            return jnp.sum(second(first(DoubleWord(h), y), y).hi)

        return _program(jax.grad(jax.checkpoint(run) if remat else run), x.hi)

    none = _under(mul, checks="none")
    texts = {loss(f, g) for f in (mul, none) for g in (mul, none)}
    assert len(texts) == 4


@pytest.mark.parametrize("remat", [False, True], ids=["", "checkpoint"])
def test_cotangents_are_added_under_the_settings_around_grad(dtype, remat):
    # That addition belongs to no operation: `x` is merely used twice.
    x, _ = _dws(dtype)
    neg = quax.quaxify(jnp.negative)  # reads no setting itself

    def grad(f):
        def run(h):
            x = DoubleWord(h)
            return jnp.sum(f(x).hi) + jnp.sum(f(x).hi)

        return jax.grad(jax.checkpoint(run) if remat else run)

    plain = _program(grad(neg), x.hi)
    assert _program(grad(_under(neg, accuracy="sloppy")), x.hi) == plain
    assert _program(_under(grad(neg), accuracy="sloppy"), x.hi) != plain


def test_block_in_a_function_staged_inside_quaxify():
    # As the docstring of `precision` says: JAX traces the body of the scan to
    # `lax` operations, which quax turns into ours after the block has ended.
    x = DoubleWord(jnp.array([jnp.inf, 1.0], jnp.float32))

    def scan(body):
        return lambda x: jax.lax.scan(lambda c, _: (body(c), None), x, length=1)[0]

    def double(x):
        return x + x

    in_the_body = scan(_under(double, checks="none"))
    around = _under(scan(double), checks="none")
    assert np.isinf(jax.jit(quax.quaxify(in_the_body))(x).hi[0])
    assert np.isnan(jax.jit(quax.quaxify(around))(x).hi[0])


@pytest.mark.parametrize("setting", SETTINGS, ids=str)
def test_second_derivatives_keep_the_settings(setting):
    x, y = _dws(jnp.float32, 4)
    f = _under(quax.quaxify(lambda x, y: x / y), **setting)
    hess = jax.grad(_lead(jax.grad(_lead(f), 1)), 1)
    ((key, value),) = setting.items()
    # All but the sums of cotangents, which are taken outside the block.
    got = {s for op, s in _recorded(hess, key, x, y) if op != "add"}
    assert got == {value}


def test_gradient_inside_quaxify_has_the_settings_around_it():
    x, _ = _dws(jnp.float32, 4)

    def grad(f):
        return jax.grad(lambda x: jnp.sum(f(x)))

    def square(x):
        return x * x

    def products(f):
        recorded = _recorded(quax.quaxify(f), "accuracy", x)
        return {s for op, s in recorded if op == "mul"}

    # `x * x` itself, and the products of the backward pass.
    sloppy = {"accuracy": "sloppy"}
    assert products(grad(_under(square, **sloppy))) == {"sloppy", "accurate"}
    assert products(_under(grad(square), **sloppy)) == {"sloppy"}
