# Copyright (c) 2026, Nathaniel Starkman.
import re
from decimal import Decimal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax
from jax import lax

import dwax
from dwax import DoubleInt, DoubleWord

from .conftest import TOL, max_rel_err, random_dw, to_dec

N = 300

CASES = {
    "add": (lambda x, y: x + y, lambda x, y: x + y),
    "sub": (lambda x, y: x - y, lambda x, y: x - y),
    "mul": (lambda x, y: x * y, lambda x, y: x * y),
    "div": (lambda x, y: x / y, lambda x, y: x / y),
    "square_sum": (lambda x, y: x * x + y * y, lambda x, y: x * x + y * y),
    "poly": (
        lambda x, y: 3 * x**3 + 2 * x * y + y / x,
        lambda x, y: 3 * x**3 + 2 * x * y + y / x,
    ),
    "neg_pow": (lambda x, y: x**-2, lambda x, y: 1 / (x * x)),
}


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("case", list(CASES))
def test_binary(dtype, case, jit):
    fn, ref_fn = CASES[case]
    rng = np.random.default_rng(0)
    x, y = random_dw(rng, N, dtype), random_dw(rng, N, dtype)
    f = quax.quaxify(fn)
    out = (jax.jit(f) if jit else f)(x, y)
    assert isinstance(out, DoubleWord)
    assert out.dtype == jnp.dtype(dtype)
    ref = [ref_fn(a, b) for a, b in zip(to_dec(x), to_dec(y))]
    # `sub` can cancel; measure it against the operands' scale instead.
    if case == "sub":
        got = to_dec(out)
        scale = [abs(a) + abs(b) for a, b in zip(to_dec(x), to_dec(y))]
        err = max(float(abs(g - r) / s) for g, r, s in zip(got, ref, scale))
    else:
        err = max_rel_err(out, ref)
    assert err < TOL[dtype]


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_sqrt(dtype, jit):
    x = random_dw(np.random.default_rng(1), N, dtype)
    f = quax.quaxify(jnp.sqrt)
    out = (jax.jit(f) if jit else f)(x)
    assert max_rel_err(out, [v.sqrt() for v in to_dec(x)]) < TOL[dtype]


def test_abs_sign_max_min(dtype):
    rng = np.random.default_rng(2)
    x = random_dw(rng, N, dtype, lo=-2, hi=2)
    y = random_dw(rng, N, dtype, lo=-2, hi=2)
    out = jax.jit(
        quax.quaxify(lambda x, y: (abs(x), jnp.maximum(x, y), jnp.minimum(x, y)))
    )(x, y)
    dx, dy = to_dec(x), to_dec(y)
    assert list(to_dec(out[0])) == [abs(v) for v in dx]
    assert list(to_dec(out[1])) == [max(a, b) for a, b in zip(dx, dy)]
    assert list(to_dec(out[2])) == [min(a, b) for a, b in zip(dx, dy)]


def test_mixed_with_plain_array(dtype):
    x = random_dw(np.random.default_rng(3), N, dtype)
    a = jnp.full((N,), 3, dtype)
    out = jax.jit(quax.quaxify(lambda x, a: a * x + 1))(x, a)
    assert max_rel_err(out, [3 * v + 1 for v in to_dec(x)]) < TOL[dtype]


def test_wider_array_promotes_like_jax():
    # Under x64 a float32 DoubleWord presents itself as float64, so a float64
    # array meets it unrounded and is split exactly into float32 parts.
    jax.config.update("jax_enable_x64", True)
    try:
        x = DoubleWord.from_parts(
            jnp.ones(3, jnp.float32), jnp.full(3, 1e-9, jnp.float32)
        )
        c = jnp.asarray([0.1, 0.2, 0.3], jnp.float64)
        out = quax.quaxify(lambda x, c: x * c)(x, c)
        assert isinstance(out, DoubleWord)
        assert out.dtype == jnp.float64
        assert out.component_dtype == jnp.float32
        xd, cd = to_dec(x), [Decimal(float(v)) for v in np.asarray(c)]
        assert max_rel_err(out, [a * b for a, b in zip(xd, cd)]) < 1e-13
    finally:
        jax.config.update("jax_enable_x64", False)


@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge", "eq", "ne"])
def test_comparisons(dtype, op):
    rng = np.random.default_rng(4)
    x = random_dw(rng, N, dtype)
    # Same hi, different lo: only `lo` can decide.
    y = DoubleWord(x.hi, jnp.where(jnp.arange(N) % 2 == 0, x.lo, -x.lo))
    fn = getattr(
        jnp,
        {
            "lt": "less",
            "le": "less_equal",
            "gt": "greater",
            "ge": "greater_equal",
            "eq": "equal",
            "ne": "not_equal",
        }[op],
    )
    out = np.asarray(jax.jit(quax.quaxify(fn))(x, y))
    pyop = {
        "lt": "__lt__",
        "le": "__le__",
        "gt": "__gt__",
        "ge": "__ge__",
        "eq": "__eq__",
        "ne": "__ne__",
    }[op]
    ref = [getattr(a, pyop)(b) for a, b in zip(to_dec(x), to_dec(y))]
    assert list(out) == ref


def test_float16_well_scaled():
    rng = np.random.default_rng(5)
    x = DoubleWord.from_numpy(rng.uniform(0.5, 2, 200), jnp.float16)
    y = DoubleWord.from_numpy(rng.uniform(0.5, 2, 200), jnp.float16)
    out = jax.jit(quax.quaxify(lambda x, y: x * y + x))(x, y)
    ref = [a * b + a for a, b in zip(to_dec(x), to_dec(y))]
    assert max_rel_err(out, ref) < 2.0**-19  # ~22 bits, vs 11 for one float16


def test_a_subclass_operand_does_not_set_the_result_type():
    """Results are plain `DoubleWord`s, whatever the operand order."""

    class Sub(DoubleWord):
        pass

    s, a = Sub(jnp.ones(3)), DoubleWord(jnp.ones(3))
    mul = quax.quaxify(lambda x, y: x * y)
    assert type(mul(s, a)) is DoubleWord
    assert type(mul(a, s)) is DoubleWord


def test_repeated_operation_is_traced_and_lowered_once():
    # Each distinct operation (op and operand type) is traced once and lowered
    # to one function, which every use calls.
    x = DoubleWord.from_numpy(np.linspace(1.0, 2.0, 16))
    text = jax.jit(quax.quaxify(lambda x: x * x * x * x)).lower(x).as_text()
    assert len(re.findall(r"func\.func private @dwax_elementwise\b", text)) == 1
    assert len(re.findall(r"call @dwax_elementwise\b", text)) == 3


@pytest.mark.parametrize(
    "setting",
    [{"checks": "none"}, {"accuracy": "sloppy"}, {"two_prod": "veltkamp"}],
    ids=["checks", "accuracy", "two_prod"],
)
def test_cached_operations_follow_the_precision_settings(setting):
    # The cached expansions are keyed by the settings too: a later block gets
    # its own trace, and leaving it gets the first one back.
    x = DoubleWord.from_numpy(np.linspace(1.0, 2.0, 16))

    def lower():  # a new function each time, so only dwax's cache can repeat
        return jax.jit(quax.quaxify(lambda x: x * x + x)).lower(x).as_text()

    before = lower()
    with dwax.precision(**setting):
        assert lower() != before
    assert lower() == before


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize(("exponent", "expected"), [(np.array(3), 3.375), (0.0, 1.0)])
def test_integer_pow_takes_an_exponent_that_is_no_int(exponent, expected, jit):
    f = quax.quaxify(lambda a: lax.integer_pow(a, exponent))
    out = (jax.jit(f) if jit else f)(DoubleWord.from_(jnp.float32(1.5)))
    assert float(out.hi) == expected


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("cls", [DoubleWord, DoubleInt])
def test_integer_pow_leaves_a_numpy_exponent_alone(cls, jit):
    n = np.array(5)
    x = cls.from_(jnp.asarray(3, "float32" if cls is DoubleWord else "int32"))
    for _ in range(2):
        f = quax.quaxify(lambda a: lax.integer_pow(a, n))  # new, so jit retraces
        assert (jax.jit(f) if jit else f)(x).to_numpy() == 243
        assert n == 5


def test_a_plain_eager_call_runs_op_by_op():
    # As `dwax.pair` does: compiled as one function, `sin` rounds differently.
    x = DoubleWord.from_(jnp.linspace(0.1, 3.0, 64, dtype=jnp.float32))
    x = quax.quaxify(lambda a: a / 3)(x)
    out = quax.quaxify(jnp.sin)(x)
    assert jnp.array_equal(out.lo, dwax.pair.sin(dwax.pair.Pair(x.hi, x.lo)).lo)


def test_debug_nans_raises_the_usual_error_under_checkpoint():
    def f(h):
        a = DoubleWord(h, jnp.zeros_like(h))
        return quax.quaxify(lambda a: jnp.sum(jnp.sqrt(a - 2)))(a).hi

    with jax.debug_nans(True), pytest.raises(FloatingPointError):
        jax.checkpoint(f)(jnp.array([1.0, 4.0], jnp.float32))


@pytest.mark.parametrize("n", [0, np.uint8(0)])
def test_gradient_of_the_zeroth_power(dtype, n):
    # 0 everywhere, also at 0, as in JAX.
    x = DoubleWord(jnp.array([0.0, 2.0], dtype))
    f = quax.quaxify(lambda x: lax.integer_pow(x, n))
    np.testing.assert_array_equal(jax.grad(lambda x: jnp.sum(f(x).hi))(x).hi, 0)
    np.testing.assert_array_equal(jax.jvp(f, (x,), (x,))[1].hi, 0)


@pytest.mark.parametrize("accuracy", ["accurate", "sloppy"])
def test_division_of_special_values(dtype, accuracy):
    v = jnp.array([0.0, -0.0, 1, -2, jnp.inf, -jnp.inf, jnp.nan], dtype)
    x, y = (a.ravel() for a in jnp.meshgrid(v, v))
    with dwax.precision(accuracy=accuracy):
        for out in (
            jax.jit(quax.quaxify(jnp.divide))(DoubleWord(x), DoubleWord(y)),
            jax.jit(dwax.pair.div)(dwax.pair.Pair(x, jnp.zeros_like(x)), y),
        ):
            np.testing.assert_array_equal(out.hi, x / y)
            np.testing.assert_array_equal(
                jnp.signbit(out.hi)[x / y == 0], jnp.signbit(x / y)[x / y == 0]
            )
            np.testing.assert_array_equal(out.lo, 0)


def test_gradient_that_divides_by_infinity(dtype):
    y = DoubleWord(jnp.array([jnp.inf, -jnp.inf], dtype))

    def f(y):
        return jnp.sum(1 / y)

    for g in (quax.quaxify(jax.grad(f)), jax.grad(lambda y: quax.quaxify(f)(y).hi)):
        np.testing.assert_array_equal(g(y).hi, 0)

    # The derivatives of these divide by a number that overflows.
    x = DoubleWord(jnp.array([1, -1], dtype) * jnp.finfo(dtype).max ** 0.6)
    for f in (jnp.tanh, jnp.arctan):
        g = jax.grad(lambda x, f=f: jnp.sum(quax.quaxify(f)(x).hi))(x)
        np.testing.assert_array_equal(g.hi, 0)

    # That of `cbrt` does not, though `3 * x` would.
    x = DoubleWord(jnp.asarray(jnp.finfo(dtype).max / 2, dtype))
    g = jax.grad(lambda x: quax.quaxify(jnp.cbrt)(x).hi)(x)
    np.testing.assert_allclose(g.hi, float(x.hi) ** (-2 / 3) / 3, rtol=1e-6)
