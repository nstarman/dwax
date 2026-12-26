# Copyright (c) 2026, Nathaniel Starkman.
"""The `from_` constructors and `plum` conversions of `DoubleWord` and `DoubleInt`."""

from collections.abc import Iterator
from decimal import Decimal
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import plum
import pytest

from dwax import DoubleInt, DoubleWord


@pytest.fixture
def x64() -> Iterator[None]:
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", old)


def _parts(x: DoubleWord) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(x.hi), np.asarray(x.lo)


# ---------------------------------------------------------------------------
# DoubleWord.from_


@pytest.mark.parametrize(
    "value",
    [np.array([0.1, 1 / 3, -7.25]), np.float64(0.1), 0.1, [0.1, 0.2], (0.1, 0.2)],
    ids=["ndarray", "np-scalar", "float", "list", "tuple"],
)
def test_host_values_match_from_numpy(value):
    got, want = DoubleWord.from_(value), DoubleWord.from_numpy(value)
    assert got.component_dtype == jnp.float32
    for g, w in zip(_parts(got), _parts(want)):
        np.testing.assert_array_equal(g, w)


def test_python_int_and_bool():
    assert float(DoubleWord.from_(3).to_numpy()) == 3.0
    assert DoubleWord.from_(np.array([True, False])).component_dtype == jnp.float32


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_jax_float64_array_keeps_low_bits(jit):
    xs = np.array([0.1, 1 / 3, np.pi, -(2.0**-20) / 3])
    f = jax.jit(DoubleWord.from_) if jit else DoubleWord.from_
    x = f(jnp.asarray(xs))
    assert isinstance(x, DoubleWord)
    assert x.component_dtype == jnp.float32
    hi, lo = _parts(x)
    np.testing.assert_array_equal(hi, xs.astype(np.float32))
    assert np.all(lo != 0)
    assert np.max(np.abs(x.to_numpy() - xs) / np.abs(xs)) < 2.0**-46


def test_jax_float32_array_has_zero_lo():
    x = DoubleWord.from_(jnp.array([0.1, 0.2], jnp.float32))
    hi, lo = _parts(x)
    np.testing.assert_array_equal(hi, np.array([0.1, 0.2], np.float32))
    np.testing.assert_array_equal(lo, 0)


def test_jax_int_array():
    x = DoubleWord.from_(jnp.arange(3))
    np.testing.assert_array_equal(x.to_numpy(), [0.0, 1.0, 2.0])


def test_dtype_keyword():
    x = DoubleWord.from_(np.array([1 / 3]), dtype=jnp.float16)
    assert x.component_dtype == jnp.float16
    assert abs(x.to_numpy()[0] - 1 / 3) < 1e-6


@pytest.mark.parametrize(
    ("dtype", "bits"), [(jnp.float32, 47), (jnp.float16, 21)], ids=["f32", "f16"]
)
def test_fraction_is_exact(dtype, bits):
    q = Fraction(1, 3)
    x = DoubleWord.from_(q, dtype=dtype)
    assert x.component_dtype == dtype
    hi, lo = _parts(x)
    err = Fraction(float(hi)) + Fraction(float(lo)) - q
    assert abs(err) <= q * Fraction(1, 2**bits)


@pytest.mark.usefixtures("x64")
def test_fraction_float64_beats_float64():
    q = Fraction(1, 3)
    x = DoubleWord.from_(q, dtype=jnp.float64)
    hi, lo = _parts(x)
    err = Fraction(float(hi)) + Fraction(float(lo)) - q
    assert abs(err) <= q * Fraction(1, 2**100)


def test_decimal_is_exact():
    x = DoubleWord.from_(Decimal("0.1"))
    hi, lo = _parts(x)
    err = Fraction(float(hi)) + Fraction(float(lo)) - Fraction(1, 10)
    assert abs(err) <= Fraction(1, 10) * Fraction(1, 2**47)


@pytest.mark.usefixtures("x64")
def test_decimal_float64_is_exact_tenth():
    x = DoubleWord.from_(Decimal("0.1"), dtype=jnp.float64)
    hi, lo = _parts(x)
    err = Fraction(float(hi)) + Fraction(float(lo)) - Fraction(1, 10)
    assert abs(err) <= Fraction(1, 10) * Fraction(1, 2**100)
    assert lo != 0  # 1/10 exactly, not the float64 nearest it


@pytest.mark.parametrize("v", ["inf", "-inf", "nan"])
def test_decimal_non_finite(v):
    hi, lo = _parts(DoubleWord.from_(Decimal(v)))
    np.testing.assert_array_equal(hi, np.float32(v))
    assert lo == 0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("make", [DoubleWord.from_, DoubleWord.from_numpy])
def test_host_non_finite_and_out_of_range(make, dtype):
    x = np.array([np.inf, -np.inf, np.nan, 1e300, -1e300])
    hi, lo = _parts(make(x, dtype=dtype))
    # In float64: older NumPy does not see a bfloat16 NaN as one.
    want = [np.inf, -np.inf, np.nan, np.inf, -np.inf]
    np.testing.assert_array_equal(hi.astype(np.float64), want)
    np.testing.assert_array_equal(lo, 0)


def test_two_parts_normalise():
    x = DoubleWord.from_(np.float32(1.0), np.float32(1.0))  # not normalised
    hi, lo = _parts(x)
    assert hi == 2.0
    assert lo == 0.0


def test_from_doubleword_is_a_copy():
    x = DoubleWord.from_(np.array([1 / 3]))
    y = DoubleWord.from_(x)
    assert y is not x
    for g, w in zip(_parts(y), _parts(x)):
        np.testing.assert_array_equal(g, w)


@pytest.mark.usefixtures("x64")
def test_from_doubleword_changes_components():
    x = DoubleWord.from_(np.array([1 / 3]))
    wide = DoubleWord.from_(x, dtype=jnp.float64)
    assert wide.component_dtype == jnp.float64
    assert wide.to_numpy()[0] == x.to_numpy()[0]  # widening is exact
    narrow = DoubleWord.from_(x, dtype=jnp.float16)
    assert narrow.component_dtype == jnp.float16


def test_from_doubleint():
    i = DoubleInt.from_(np.array([2**40 + 1, -5]))
    x = DoubleWord.from_(i)
    assert x.component_dtype == jnp.float32
    np.testing.assert_array_equal(x.to_numpy(), [2.0**40 + 1, -5.0])


def test_subclass_cls():
    class MyDW(DoubleWord):
        pass

    assert type(MyDW.from_(np.array([0.5]))) is MyDW
    assert type(MyDW.from_(jnp.array([0.5]))) is MyDW


def test_no_method():
    with pytest.raises(Exception, match="from_"):
        DoubleWord.from_(object())


# ---------------------------------------------------------------------------
# DoubleInt.from_


def test_doubleint_host():
    x = DoubleInt.from_(np.array([2**40, -3, 7]))
    np.testing.assert_array_equal(x.to_numpy(), [2**40, -3, 7])
    assert DoubleInt.from_(5).to_numpy() == 5
    np.testing.assert_array_equal(DoubleInt.from_([1, 2]).to_numpy(), [1, 2])


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_doubleint_jax_array(jit):
    f = jax.jit(DoubleInt.from_) if jit else DoubleInt.from_
    x = f(jnp.array([-3, 7], jnp.int32))
    np.testing.assert_array_equal(x.to_numpy(), [-3, 7])


def test_doubleint_parts():
    x = DoubleInt.from_(jnp.int32(1), jnp.uint32(2))
    assert x.to_numpy() == 2**32 + 2


def test_doubleint_from_doubleint():
    x = DoubleInt.from_(np.array([2**40]))
    np.testing.assert_array_equal(DoubleInt.from_(x).to_numpy(), [2**40])
    with pytest.raises(TypeError, match="cannot change"):
        DoubleInt.from_(x, dtype=jnp.int16)


def test_doubleint_from_doubleword():
    x = DoubleWord.from_(np.array([2.0**40 + 0.75, -2.5]))
    np.testing.assert_array_equal(DoubleInt.from_(x).to_numpy(), [2**40, -2])
    np.testing.assert_array_equal(
        DoubleInt.from_(x, rounding="floor").to_numpy(), [2**40, -3]
    )


# ---------------------------------------------------------------------------
# plum.convert


@pytest.mark.parametrize("cls", [DoubleWord, DoubleInt])
@pytest.mark.parametrize(
    "value",
    [np.array([1, -3]), jnp.array([1, -3]), np.int32(5), 5, [1, 2], (1, 2)],
    ids=["ndarray", "jax", "np-scalar", "int", "list", "tuple"],
)
def test_convert_matches_from_(cls, value):
    got, want = plum.convert(value, cls), cls.from_(value)
    assert type(got) is cls
    assert got.component_dtype == want.component_dtype
    for g, w in zip(_parts(got), _parts(want)):
        np.testing.assert_array_equal(g, w)


@pytest.mark.usefixtures("x64")
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_convert_jax_round_trip(jit):
    def f(a):
        x = plum.convert(a, DoubleWord)
        return x, plum.convert(x, jax.Array)

    xs = jnp.array([0.1, 1 / 3, np.pi])  # float64
    x, back = (jax.jit(f) if jit else f)(xs)
    assert np.all(np.asarray(x.lo) != 0)
    assert back.dtype == jnp.float64
    np.testing.assert_array_equal(back, x.to_numpy())


@pytest.mark.usefixtures("x64")
def test_convert_gradient():
    def f(a):
        return jnp.sum(plum.convert(plum.convert(a, DoubleWord), jax.Array) ** 2)

    np.testing.assert_array_equal(jax.grad(f)(jnp.array([1.5, -2.0])), [3.0, -4.0])


def test_convert_doubleint_under_jit():
    x = jax.jit(lambda a: plum.convert(a, DoubleInt))(jnp.array([-3, 7]))
    np.testing.assert_array_equal(x.to_numpy(), [-3, 7])


@pytest.mark.parametrize(
    "x",
    [
        DoubleWord.from_(np.array([0.1, 1 / 3])),
        DoubleWord.from_(0.1),
        DoubleInt.from_(np.array([2**40, -3])),
        DoubleInt.from_(2**40),
    ],
    ids=["dw", "dw-scalar", "di", "di-scalar"],
)
def test_convert_to_numpy(x):
    y = plum.convert(x, np.ndarray)
    assert isinstance(y, np.ndarray)  # for a scalar too
    np.testing.assert_array_equal(y, x.to_numpy())


def test_convert_same_type_is_identity():
    x = DoubleWord.from_(0.1)
    assert plum.convert(x, DoubleWord) is x


def test_convert_doubleint_to_jax_array_raises():
    with pytest.raises(TypeError, match="Cannot convert"):
        plum.convert(DoubleInt.from_(2**40), jax.Array)
