# Copyright (c) 2026, Nathaniel Starkman.
"""`DoubleInt`: double-word integers, checked against Python's exact integers."""

import bisect
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import quax

import dwax
from dwax import DoubleInt, DoubleWord
from dwax._src import intops

# (component dtype, x64): int8 pairs are int16s, ..., int64 pairs are int128s.
CASES = [
    ("int8", False),
    ("int16", False),
    ("int32", False),
    ("int32", True),
    ("int64", True),
]


@pytest.fixture(params=CASES, ids=[f"{c}{'-x64' if x else ''}" for c, x in CASES])
def comp(request: pytest.FixtureRequest) -> Iterator[str]:
    """A component dtype, with x64 set as the case needs."""
    c, x64 = request.param
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", x64)
    try:
        yield c
    finally:
        jax.config.update("jax_enable_x64", old)


def bits(comp: str) -> int:
    return 2 * jnp.dtype(comp).itemsize * 8


def wrap(v: int, nbits: int) -> int:
    v %= 1 << nbits
    return v - (1 << nbits) if v >> (nbits - 1) else v


def values(comp: str, n: int = 200, seed: int = 0) -> list[int]:
    """Random values of the full width, plus the edges."""
    w = bits(comp)
    rng = np.random.default_rng(seed)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    edges = [0, 1, -1, 2, -2, lo, hi, lo + 1, hi - 1]
    for k in (w // 4, w // 2 - 1, w // 2, w // 2 + 1, w - 2):
        edges += [1 << k, -(1 << k), (1 << k) - 1, -(1 << k) + 1]
    # Random words, so every bit pattern of both halves is exercised.
    rand = [
        wrap(int(a) << (w // 2) | int(b), w)
        for a, b in zip(
            rng.integers(0, 1 << (w // 2), n, dtype=np.uint64),
            rng.integers(0, 1 << (w // 2), n, dtype=np.uint64),
            strict=True,
        )
    ]
    small = [int(v) for v in rng.integers(-1000, 1000, n // 4)]
    return [wrap(v, w) for v in edges + rand + small]


def make(vals: list[int], comp: str) -> DoubleInt:
    return DoubleInt.from_numpy(np.array(vals, dtype=object), comp)


def ints(x: DoubleInt | jax.Array) -> list[int]:
    if isinstance(x, DoubleInt):
        return [int(v) for v in np.ravel(x.to_numpy())]
    return [int(v) for v in np.ravel(np.asarray(x))]


def check_binary(
    comp: str, f: Callable, ref: Callable[[int, int], int], seed: int = 0
) -> None:
    a = values(comp, seed=seed)
    b = list(reversed(values(comp, seed=seed + 1)))
    m = min(len(a), len(b))
    a, b = a[:m], b[:m]
    out = jax.jit(quax.quaxify(f))(make(a, comp), make(b, comp))
    w = bits(comp)
    assert ints(out) == [wrap(ref(x, y), w) for x, y in zip(a, b, strict=True)]


# ---------------------------------------------------------------------------
# Representation


def test_roundtrip_and_presentation(comp):
    v = values(comp)
    x = make(v, comp)
    assert ints(x) == v
    assert x.hi.dtype == jnp.dtype(comp)
    assert x.lo.dtype == jnp.dtype("u" + comp)
    want = {
        "int8": "int16",
        "int16": "int32",
        "int32": "int64" if jax.config.jax_enable_x64 else "int32",
        "int64": "int64",
    }[comp]
    assert x.dtype == jnp.dtype(want)


def test_from_int_wraps_and_extends(comp):
    w = bits(comp)
    plain = jnp.array([-5, 0, 7, -128, 127], dtype=jnp.int8)
    assert ints(DoubleInt.from_int(plain, comp)) == [-5, 0, 7, -128, 127]
    u = jnp.array([255, 0], dtype=jnp.uint8)
    assert ints(DoubleInt.from_int(u, comp)) == [wrap(255, w), 0]


# ---------------------------------------------------------------------------
# Arithmetic


@pytest.mark.parametrize(
    ("f", "ref"),
    [
        (lambda x, y: x + y, lambda a, b: a + b),
        (lambda x, y: x - y, lambda a, b: a - b),
        (lambda x, y: x * y, lambda a, b: a * b),
        (jnp.maximum, max),
        (jnp.minimum, min),
        (lambda x, y: x & y, lambda a, b: a & b),
        (lambda x, y: x | y, lambda a, b: a | b),
        (lambda x, y: x ^ y, lambda a, b: a ^ b),
    ],
    ids=["add", "sub", "mul", "max", "min", "and", "or", "xor"],
)
def test_binary(comp, f, ref):
    check_binary(comp, f, ref)


def test_unary(comp):
    v = values(comp)
    w = bits(comp)
    out = jax.jit(quax.quaxify(lambda x: (-x, abs(x), jnp.sign(x), ~x, x**3, x * x)))(
        make(v, comp)
    )
    refs = [
        [-a for a in v],
        [abs(a) for a in v],
        [(a > 0) - (a < 0) for a in v],
        [~a for a in v],
        [a**3 for a in v],
        [a * a for a in v],
    ]
    for o, r in zip(out, refs, strict=True):
        assert ints(o) == [wrap(t, w) for t in r]


@pytest.mark.parametrize("op", ["lt", "le", "gt", "ge", "eq", "ne"])
def test_compare(comp, op):
    a = values(comp)
    b = list(reversed(a))  # equal pairs in the middle, too
    f = {
        "lt": jnp.less,
        "le": jnp.less_equal,
        "gt": jnp.greater,
        "ge": jnp.greater_equal,
        "eq": jnp.equal,
        "ne": jnp.not_equal,
    }[op]
    out = jax.jit(quax.quaxify(f))(make(a, comp), make(b, comp))
    ref = getattr(int, f"__{op}__")
    assert [bool(t) for t in np.asarray(out)] == [
        ref(x, y) for x, y in zip(a, b, strict=True)
    ]


def _trunc_div(a: int, b: int, w: int) -> tuple[int, int]:
    """XLA's integer division: toward zero, x/0 = -1, x%0 = x."""
    if b == 0:
        return -1, a
    q = abs(a) // abs(b)
    q = q if (a < 0) == (b < 0) else -q
    return wrap(q, w), wrap(a - q * b, w)


def test_div_rem(comp):
    w = bits(comp)
    check_binary(comp, jax.lax.div, lambda a, b: _trunc_div(a, b, w)[0])
    check_binary(comp, jax.lax.rem, lambda a, b: _trunc_div(a, b, w)[1])
    # Small divisors, where the quotient is large.
    a = values(comp)
    b = [(i % 13) - 6 for i in range(len(a))]
    q, r = jax.jit(quax.quaxify(lambda x, y: (jax.lax.div(x, y), jax.lax.rem(x, y))))(
        make(a, comp), make(b, comp)
    )
    want = [_trunc_div(x, y, w) for x, y in zip(a, b, strict=True)]
    assert ints(q) == [t[0] for t in want]
    assert ints(r) == [t[1] for t in want]


def test_floor_divide_and_mod(comp):
    # jnp's // and % build on div, rem, sign and select.
    a = values(comp)
    b = [(i % 11) - 5 or 3 for i in range(len(a))]
    w = bits(comp)
    q, r = jax.jit(quax.quaxify(lambda x, y: (x // y, x % y)))(
        make(a, comp), make(b, comp)
    )
    assert ints(q) == [wrap(x // y, w) for x, y in zip(a, b, strict=True)]
    assert ints(r) == [wrap(x % y, w) for x, y in zip(a, b, strict=True)]


def test_python_scalars(comp):
    a = values(comp)
    w = bits(comp)
    out = jax.jit(quax.quaxify(lambda x: 3 * x + 7 - (x >> 2)))(make(a, comp))
    assert ints(out) == [wrap(3 * x + 7 - (x >> 2), w) for x in a]


@pytest.mark.parametrize("kind", ["left", "right_a", "right_l"])
def test_shifts(comp, kind):
    w = bits(comp)
    a = values(comp)
    amounts = [i % (w + 4) for i in range(len(a))]
    amounts[:3] = [-1, w, 10 * w]  # out of range
    f = {
        "left": jax.lax.shift_left,
        "right_a": jax.lax.shift_right_arithmetic,
        "right_l": jax.lax.shift_right_logical,
    }[kind]
    out = jax.jit(quax.quaxify(f))(make(a, comp), make(amounts, comp))

    def ref(x: int, s: int) -> int:
        if not 0 <= s < w:
            return -1 if (kind == "right_a" and x < 0) else 0
        if kind == "left":
            return wrap(x << s, w)
        if kind == "right_a":
            return x >> s
        return wrap((x % (1 << w)) >> s, w)

    assert ints(out) == [ref(x, s) for x, s in zip(a, amounts, strict=True)]


def test_bit_counts(comp):
    w = bits(comp)
    a = values(comp)
    pc, lz = jax.jit(
        quax.quaxify(lambda x: (jax.lax.population_count(x), jax.lax.clz(x)))
    )(make(a, comp))
    assert ints(pc) == [(x % (1 << w)).bit_count() for x in a]
    assert ints(lz) == [w - (x % (1 << w)).bit_length() for x in a]


# ---------------------------------------------------------------------------
# Reductions and contractions


def test_reductions(comp):
    w = bits(comp)
    a = values(comp, n=60)
    x = make(a, comp)
    s, p, mx, mn, amx, amn = jax.jit(
        quax.quaxify(
            lambda x: (
                jnp.sum(x, dtype=x.dtype),  # jnp widens int8/int16 sums
                jnp.prod(x[-10:], dtype=x.dtype),
                jnp.max(x),
                jnp.min(x),
                jnp.argmax(x),
                jnp.argmin(x),
            )
        )
    )(x)
    prod = 1
    for v in a[-10:]:
        prod *= v
    assert ints(s) == [wrap(sum(a), w)]
    assert ints(p) == [wrap(prod, w)]
    assert ints(mx) == [max(a)]
    assert ints(mn) == [min(a)]
    assert int(amx) == a.index(max(a))
    assert int(amn) == a.index(min(a))


def test_reduce_over_axis(comp):
    w = bits(comp)
    a = values(comp, n=40)[:48]
    out = jax.jit(
        quax.quaxify(lambda x: jnp.sum(x.reshape(6, 8), axis=0, dtype=x.dtype))
    )(make(a, comp))
    m = np.array(a, dtype=object).reshape(6, 8)
    assert ints(out) == [wrap(int(sum(m[:, j])), w) for j in range(8)]


def test_cumulative(comp):
    w = bits(comp)
    a = values(comp, n=40)
    cs, cm = jax.jit(quax.quaxify(lambda x: (jnp.cumsum(x), jax.lax.cummax(x))))(
        make(a, comp)
    )
    acc, run = 0, []
    for v in a:
        acc += v
        run.append(wrap(acc, w))
    assert ints(cs) == run
    assert ints(cm) == [max(a[: i + 1]) for i in range(len(a))]


def test_sort_and_argsort(comp):
    a = values(comp)
    x = make(a, comp)
    s, i = jax.jit(quax.quaxify(lambda x: (jnp.sort(x), jnp.argsort(x))))(x)
    assert ints(s) == sorted(a)
    assert [a[int(k)] for k in np.asarray(i)] == sorted(a)


def test_matmul(comp):
    w = bits(comp)
    v = values(comp, n=40)
    a = np.array(v[:12], dtype=object).reshape(3, 4)
    b = np.array(v[12:32], dtype=object).reshape(4, 5)
    out = jax.jit(quax.quaxify(jnp.matmul))(_reshaped(a, comp), _reshaped(b, comp))
    ref = [wrap(int(t), w) for t in (a @ b).ravel()]
    assert ints(out) == ref
    # With a plain operand.
    p = jnp.arange(20, dtype=jnp.int8).reshape(4, 5)
    out = jax.jit(quax.quaxify(jnp.matmul))(_reshaped(a, comp), p)
    ref = [wrap(int(t), w) for t in (a @ np.arange(20).reshape(4, 5)).ravel()]
    assert ints(out) == ref


def _reshaped(m: np.ndarray, comp: str) -> DoubleInt:
    return DoubleInt.from_numpy(m, comp)


# ---------------------------------------------------------------------------
# Structure


def test_structural(comp):
    a = values(comp, n=20)[:24]
    m = np.array(a, dtype=object).reshape(2, 3, 4)

    @jax.jit
    @quax.quaxify
    def f(x):
        y = x.reshape(2, 3, 4).transpose(2, 0, 1)[::-1, :, 1:]
        y = jnp.broadcast_to(y[:, None], (4, 5, 2, 2))
        return jnp.concatenate([y, y[:1]], axis=0).squeeze()

    y = m.transpose(2, 0, 1)[::-1, :, 1:]
    y = np.broadcast_to(y[:, None], (4, 5, 2, 2))
    ref = np.concatenate([y, y[:1]], axis=0).squeeze()
    assert ints(f(make(a, comp))) == [int(t) for t in ref.ravel()]


def test_indexing_where_pad_and_update(comp):
    a = values(comp, n=20)[:10]
    x = make(a, comp)

    @jax.jit
    @quax.quaxify
    def f(x, i):
        g = x[jnp.array([3, 0, 9])]
        s = x.at[jnp.array([1, 2])].set(x[:2])
        d = jax.lax.dynamic_update_slice(x, jax.lax.dynamic_slice(x, (i,), (3,)), (0,))
        p = jnp.pad(x[:2], 1)
        wh = jnp.where(x > 0, x, -1)
        st = jnp.stack([x[:2], x[2:4]])
        return g, s, d, p, wh, st

    g, s, d, p, wh, st = f(x, 5)
    assert ints(g) == [a[3], a[0], a[9]]
    assert ints(s) == [a[0], a[0], a[1], *a[3:]]
    assert ints(d) == [*a[5:8], *a[3:]]
    assert ints(p) == [0, a[0], a[1], 0]
    assert ints(wh) == [v if v > 0 else -1 for v in a]
    assert ints(st) == [*a[:2], *a[2:4]]


def test_out_of_bounds_gather_fill(comp):
    a = values(comp, n=20)[:4]
    out = quax.quaxify(lambda x: x.at[jnp.array([1, 7])].get(mode="fill"))(
        make(a, comp)
    )
    # The pair's minimum, even where the reported dtype is narrower.
    assert ints(out) == [a[1], -(1 << (bits(comp) - 1))]


# ---------------------------------------------------------------------------
# Transformations


def test_vmap_scan_and_loops(comp):
    w = bits(comp)
    a = values(comp, n=20)[:16]
    x = make(a, comp)
    out = jax.vmap(quax.quaxify(lambda v: v * v - 1))(x)
    assert ints(out) == [wrap(v * v - 1, w) for v in a]

    @jax.jit
    @quax.quaxify
    def running(x):
        def body(c, v):
            c = c * 3 + v
            return c, c

        return jax.lax.scan(body, x[0] * 0, x)[1]

    acc, ref = 0, []
    for v in a:
        acc = wrap(acc * 3 + v, w)
        ref.append(acc)
    assert ints(running(x)) == ref

    @jax.jit
    @quax.quaxify
    def loop(x):
        return jax.lax.fori_loop(0, 5, lambda _, c: c + x, x * 0)

    assert ints(loop(x)) == [wrap(5 * v, w) for v in a]


def test_grad_through_a_function_with_integers(comp):
    # Integers have no derivatives, but sit happily beside differentiated floats.
    if comp == "int64":
        pytest.skip("float conversion of int64 words needs float64 words")
    a = [3, -2, 5]
    n = make(a, comp)

    def f(t, n):
        return jnp.sum(t * n.astype(t.dtype))

    # With x64 off the float is a DoubleWord (the float64 stand-in).
    g = jax.jit(quax.quaxify(jax.grad(f)))(jnp.ones(3), n)
    g = g.to_numpy() if isinstance(g, DoubleWord) else np.asarray(g)
    assert [float(v) for v in g] == a


# ---------------------------------------------------------------------------
# Conversions


def test_astype_ints_and_bool(comp):
    a = values(comp)
    x = make(a, comp)
    i8, b = quax.quaxify(lambda x: (x.astype(jnp.int8), x.astype(bool)))(x)
    assert [int(t) for t in np.asarray(i8)] == [wrap(v, 8) for v in a]
    assert [bool(t) for t in np.asarray(b)] == [v != 0 for v in a]
    same = quax.quaxify(lambda x: x.astype(x.dtype))(x)
    assert isinstance(same, DoubleInt)


def test_astype_float(comp):
    if comp == "int64":
        pytest.skip("int128 to float: covered by to_doubleword")
    a = values(comp)
    x = make(a, comp)
    x64 = jax.config.jax_enable_x64
    f = jnp.float64 if x64 else jnp.float32
    out = jax.jit(quax.quaxify(lambda x: x.astype(f)))(x)
    if comp == "int32" and not x64:
        # The float stand-in for an int64 is a DoubleWord, accurate to ~2**-48.
        assert isinstance(out, DoubleWord)
        got = out.to_numpy(np.longdouble)
        for g, v in zip(got, a, strict=True):
            assert abs(round(g) - v) <= abs(v) * 2.0**-47
    else:
        assert [float(t) for t in np.asarray(out)] == [
            float(np.array(v, dtype=object).astype(f)) for v in a
        ]


def test_mixed_with_float(comp):
    if comp != "int32":
        pytest.skip("the int64 stand-in case")
    a = [2**40 + 1, -3, 7]
    x = make(a, comp)
    out = jax.jit(quax.quaxify(lambda x: x * 0.5))(x)
    want = [v * 0.5 for v in a]
    if isinstance(out, DoubleWord):
        got = [float(g) for g in out.to_numpy()]
    else:
        got = [float(g) for g in np.asarray(out)]
    assert got == want


def test_doubleword_roundtrip(comp):
    if comp not in {"int32", "int64"}:
        pytest.skip("words of a float's width")
    f = jnp.float32 if comp == "int32" else jnp.float64
    lim = 1 << 47 if comp == "int32" else 1 << 100  # exact in two words
    rng = np.random.default_rng(3)
    a = [int(v) for v in rng.integers(-(2**47), 2**47, 50)]
    a += [0, 1, -1, lim - 1, -(lim - 1)]
    x = make(a, comp)
    dw = x.to_doubleword(f)
    back = DoubleInt.from_doubleword(dw, comp)
    assert ints(back) == a


def test_from_doubleword_rounding(comp):
    if comp != "int32":
        pytest.skip("float32 words")
    vals = np.array([2.5, -2.5, 1e12 + 0.75, -(1e12 + 0.75), 3.0, -0.25])
    dw = DoubleWord.from_numpy(vals)
    t = DoubleInt.from_doubleword(dw)
    f = DoubleInt.from_doubleword(dw, rounding="floor")
    assert ints(t) == [int(np.trunc(v)) for v in vals]
    assert ints(f) == [int(np.floor(v)) for v in vals]


def test_doubleword_roundtrip_at_the_ends():
    # float32 `hi` rounds to +-2**63 here; the split must still wrap right.
    a = [-(2**63), 2**63 - 1, 2**63 - 5, -(2**63) + 7]
    x = make(a, "int32")
    back = DoubleInt.from_doubleword(x.to_doubleword(), jnp.int32)
    assert ints(back) == a


def test_astype_float_rounds_once():
    # x64 on: int64 -> float32 must round like JAX's own conversion.
    with jax.enable_x64(True):
        a = [2**60 + 2**36 + 1, 2**53 + 2**29 + 1, -(2**62) - 2**38 - 1, 2**63 - 1]
        a += [int(v) for v in np.random.default_rng(5).integers(-(2**63), 2**63, 200)]
        x = make(a, "int32")
        for f in (jnp.float32, jnp.float16, jnp.bfloat16, jnp.float64):
            got = np.asarray(quax.quaxify(lambda x, f=f: x.astype(f))(x))
            want = np.asarray(jnp.asarray(np.array(a, np.int64)).astype(f))
            assert np.array_equal(got, want), f


def test_mixed_width_dot_general():
    with jax.enable_x64(True):
        dn = (((1,), (0,)), ((), ()))
        a = DoubleInt.from_numpy(np.array([[-1, 2]]), jnp.int8)
        b = jnp.array([[2**20], [1]], jnp.int64)
        out = quax.quaxify(lambda a, b: jax.lax.dot_general(a, b, dn))(a, b)
        assert ints(out) == [-(2**20) + 2]
        c = DoubleInt.from_numpy(np.array([[3], [4]]), jnp.int32)
        out = quax.quaxify(lambda a, c: jax.lax.dot_general(a, c, dn))(a, c)
        assert ints(out) == [5]


def test_widen_sign_extends():
    p = intops.from_plain(jnp.array([-1, -300, 5], jnp.int16), jnp.int8)
    w = intops.widen(p, jnp.int32)
    assert ints(DoubleInt(*w)) == [-1, -300, 5]


def test_from_numpy_rejects():
    with pytest.raises(TypeError, match="integers"):
        DoubleInt.from_numpy(np.array([1.7]))
    with pytest.raises(TypeError, match="integers"):
        DoubleInt.from_numpy(np.array([1, 2.5], dtype=object))
    with jax.enable_x64(False), pytest.raises(TypeError, match="x64"):
        DoubleInt.from_numpy(np.array([2**40]), dtype=jnp.int64)


def test_scatter_repeated_indices(comp):
    a = values(comp, n=20)[:6]
    u = [a[3], a[4], a[5]]
    out = jax.jit(quax.quaxify(lambda x, u: x.at[jnp.array([0, 0, 2])].set(u)))(
        make(a, comp), make(u, comp)
    )
    got = ints(out)
    assert got[0] in {u[0], u[1]}  # both words from one update
    assert got[1:] == [a[1], u[2], *a[3:]]


def test_plain_operands_with_doubleint_indices_and_updates(comp):
    w = bits(comp)
    big = wrap(1 << (w - 2), w)
    n = make([big], comp)
    i = make([1, 2], comp)

    @quax.quaxify
    def f(a, n, i):
        return a.at[0].set(n[0]), a[i], jax.lax.dynamic_update_slice(a, n, (i[0],))

    a = jnp.arange(4, dtype=n.dtype)  # the reported dtype, so jnp casts nothing
    s, g, d = f(a, n, i)
    assert ints(s) == [big, 1, 2, 3]
    assert ints(g) == [1, 2]
    assert ints(d) == [0, big, 2, 3]


def test_unsigned_plain_operand_in_dot():
    dn = (((0,), (0,)), ((), ()))
    a = DoubleInt.from_numpy(np.array([1, 1]), jnp.int16)
    b = jnp.array([2**32 - 1, 1], jnp.uint32)
    out = quax.quaxify(lambda a, b: jax.lax.dot_general(a, b, dn))(a, b)
    assert ints(out) == [2**32]


def test_conversion_guards():
    x = DoubleInt.from_numpy(np.array([5, -7]), jnp.int16)
    with pytest.raises(TypeError, match="cannot hold"):
        x.to_doubleword(jnp.float16)
    with jax.enable_x64(False):
        with pytest.raises(TypeError, match="x64"):
            DoubleInt.from_doubleword(DoubleWord(2.0**40), dtype=jnp.int64)
        with pytest.raises(TypeError, match="x64"):
            DoubleInt.from_int(jnp.array([1]), dtype=jnp.int64)


def test_from_float16_doubleword():
    dw = DoubleWord.from_numpy(np.array([5.0, -7.5, 1000.0]), jnp.float16)
    assert ints(DoubleInt.from_doubleword(dw)) == [5, -7, 1000]


def test_doubleword_indexed_by_doubleint():
    dw = DoubleWord.from_numpy(np.arange(6.0) / 3)
    i = DoubleInt.from_numpy(np.array(4))
    out = quax.quaxify(
        lambda d, i: (d[i], jax.lax.dynamic_update_slice(d, d[:1], (i,)))
    )(dw, i)
    assert np.allclose(out[0].to_numpy(), 4 / 3)
    assert np.allclose(out[1].to_numpy(), [0, 1 / 3, 2 / 3, 1, 0, 5 / 3])


def test_dot_preferred_element_type():
    dn = (((0,), (0,)), ((), ()))
    a = DoubleInt.from_numpy(np.array([2, 3]))
    b = jnp.array([4, 5], jnp.int32)
    out = quax.quaxify(
        lambda a, b: jax.lax.dot_general(a, b, dn, preferred_element_type=jnp.float32)
    )(a, b)
    # x64 off: the float stand-in, a DoubleWord.
    assert isinstance(out, DoubleWord)
    assert float(out.to_numpy()) == 23.0


def test_init_refuses_64_bit_words_without_x64():
    with jax.enable_x64(False), pytest.raises(TypeError, match="x64"):
        DoubleInt(np.array([2**40], np.int64), np.array([1], np.uint64))


def test_wider_updates_widen_the_operand():
    x = DoubleInt.from_numpy(np.array([1, 2, 3]), jnp.int16)
    u = DoubleInt.from_numpy(np.array([2**40]), jnp.int32)
    with jax.enable_x64(True):
        s, d, p = quax.quaxify(
            lambda x, u: (
                jax.lax.scatter(
                    x,
                    jnp.array([[1]]),
                    u,
                    jax.lax.ScatterDimensionNumbers((), (0,), (0,)),
                ),
                jax.lax.dynamic_update_slice(x, u, (2,)),
                jax.lax.pad(x, u[0], [(1, 0, 0)]),
            )
        )(x, u)
    assert ints(s) == [1, 2**40, 3]
    assert ints(d) == [1, 2, 2**40]
    assert ints(p) == [2**40, 1, 2, 3]


def test_loop_carry_must_start_as_doubleint():
    x = make([5, 2**40, -3], "int32")
    f = jax.jit(
        quax.quaxify(
            lambda a: jax.lax.fori_loop(0, 3, lambda _, c: c + a, jnp.zeros_like(a))
        )
    )
    with pytest.raises(TypeError):
        f(x)
    g = jax.jit(
        quax.quaxify(lambda a: jax.lax.fori_loop(0, 3, lambda _, c: c + a, a * 0))
    )
    assert ints(g(x)) == [15, 3 * 2**40, -9]


def test_from_int_host_values_keep_their_width():
    with jax.enable_x64(False):
        x = DoubleInt.from_int(np.array([2**40, -(2**40) + 3]))
        assert ints(x) == [2**40, -(2**40) + 3]


def test_searchsorted(comp):
    a = sorted(set(values(comp, n=30)))
    q = values(comp, n=30, seed=4)[:20]
    out = jax.jit(quax.quaxify(jnp.searchsorted))(make(a, comp), make(q, comp))
    assert ints(out) == [bisect.bisect_left(a, v) for v in q]


def test_searchsorted_word_widths_sharing_a_dtype():
    # int16 and int32 words both report int32 with x64 off, so
    # `jnp.searchsorted` traces one jaxpr for both; quax (>= 0.5.0rc2) keys
    # its loop-body cache on the leaf types too, so neither reuses the other's.
    with jax.enable_x64(False):
        for c in ("int16", "int32"):
            a = sorted(set(values(c, n=30)))
            q = values(c, n=30, seed=4)[:20]
            out = quax.quaxify(jnp.searchsorted)(make(a, c), make(q, c))
            assert ints(out) == [bisect.bisect_left(a, v) for v in q]


def test_scatter_apply_raises():
    x = make([5, 6], "int32")
    with pytest.raises(NotImplementedError, match="apply"):
        quax.quaxify(lambda x: x.at[0].apply(lambda v: v + 1))(x)


def test_python_int_high_word_takes_the_low_words_width():
    with jax.enable_x64(True):
        x = DoubleInt(0, np.uint32(7))
        assert x.component_dtype == jnp.int32
        assert ints(x) == [7]


def test_xor_reduce(comp):
    a = values(comp, n=20)
    out = quax.quaxify(lambda x: jnp.bitwise_xor.reduce(x, axis=0))(make(a, comp))
    acc = 0
    for v in a:
        acc ^= v
    assert ints(out) == [acc]


def test_vmap_over_the_word_axis_raises():
    x = make([1, 2, 3], "int32")
    with pytest.raises(ValueError, match="axis of 2"):
        jax.vmap(quax.quaxify(lambda v: v * 2), in_axes=1)(x).to_numpy()


def test_unsupported_primitive_raises(comp):
    x = make([1, 2, 3], comp)
    with pytest.raises(RuntimeError, match="No dwax rule"):
        quax.quaxify(lambda x: jax.lax.top_k(x, 1))(x)


def test_exported():
    assert dwax.DoubleInt is DoubleInt
