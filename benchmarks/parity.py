# Copyright (c) 2026, Nathaniel Starkman.
# ruff: noqa: T201, INP001  # a script that prints its table
"""Side-by-side benchmark of dwax against another double-single implementation.

Runs the same workloads (elementwise arithmetic and elementary functions, two
galactic-potential force functions, a leapfrog integrator in ``lax.scan``, and
a Pallas kernel) with float64, float32, dwax and, optionally, a reference
double-single module, and prints one table: max relative error against
float64, best-of run time of the compiled function, compiled memory
(temp + output bytes from ``memory_analysis``), and trace and compile time.

The reference is any module with a quax value ``DS`` that has
``DS.from_f64(x)``, ``.hi``, ``.lo`` and ``DS(hi, lo)``; name it with
``DWAX_PARITY_REF=package.module`` and put it on ``PYTHONPATH``.

    uv run python benchmarks/parity.py                      # CPU, small sizes
    DWAX_PARITY_REF=pkg.module uv run python benchmarks/parity.py
    JAX_PLATFORMS=cuda DWAX_PARITY_N=1000000 uv run python benchmarks/parity.py

On a GPU, install the CUDA build of the same JAX version in the environment
first. Run the Pallas row there with ``DWAX_PARITY_PALLAS_N`` large (it then
compiles to Triton); on CPU it runs in Pallas's interpreter.

Environment switches (all optional):

- ``DWAX_PARITY_REF``: the reference module (default: none, dwax only).
- ``DWAX_PARITY_N``: points for elementwise and force workloads (100000).
- ``DWAX_PARITY_ORBITS``, ``DWAX_PARITY_STEPS``: leapfrog size (256, 1000).
- ``DWAX_PARITY_PALLAS_N``: points in the Pallas workload (1024; a multiple
  of 128). On CPU the kernel runs in Pallas's interpreter, so keep it small.
  The Pallas row also runs ``dwax.pair`` (the plain-array API, no quax) in
  the kernel.
- ``DWAX_PARITY_REPEAT``: timing repeats, best taken (10).
- ``DWAX_PARITY_ONLY``: comma-separated substrings; run matching rows only.
- ``DWAX_PARITY_PRECISION``: `dwax.precision` settings for the whole run,
  e.g. ``checks=none,accuracy=sloppy,two_prod=fma`` (default: dwax's).
- ``DWAX_PARITY_DEBUG``: print the traceback of an unsupported row.
- ``JAX_PLATFORMS``: e.g. ``cuda`` for an NVIDIA GPU, ``cpu``.
"""

import functools as ft
import importlib
import os
import time
import timeit
import traceback
from collections.abc import Callable
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)  # noqa: FBT003

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import quax  # noqa: E402
from jax import lax  # noqa: E402

import dwax  # noqa: E402
from dwax import pair  # noqa: E402

F32, F64 = jnp.float32, jnp.float64
ENV = os.environ.get
N = int(ENV("DWAX_PARITY_N", "100000"))
ORBITS = int(ENV("DWAX_PARITY_ORBITS", "256"))
STEPS = int(ENV("DWAX_PARITY_STEPS", "1000"))
PALLAS_N = int(ENV("DWAX_PARITY_PALLAS_N", "1024"))
REPEAT = int(ENV("DWAX_PARITY_REPEAT", "10"))
ONLY = [s for s in ENV("DWAX_PARITY_ONLY", "").split(",") if s]
PRECISION = dict(
    kv.split("=") for kv in ENV("DWAX_PARITY_PRECISION", "").split(",") if kv
)
PLATFORM = jax.devices()[0].platform
ON_GPU = PLATFORM in ("gpu", "cuda", "rocm")


# ---------------------------------------------------------------------------
# Implementations: how to enter, leave and run each number type


class Impl:
    """One number type: float64, float32, or a double-single quax value."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        name: str,
        enter: Callable[[np.ndarray], Any],
        leave: Callable[[Any], np.ndarray],
        wrap: Callable[[Callable[..., Any]], Callable[..., Any]],
        make: Callable[[Any, Any], Any] | None = None,
        split: Callable[[Any], Any] | None = None,
    ) -> None:
        self.split = split or enter  # float64 -> the type, under jit
        self.name, self.enter, self.leave, self.wrap, self.make = (
            name,
            enter,
            leave,
            wrap,
            make,
        )


def _ident(f: Callable[..., Any]) -> Callable[..., Any]:
    return f


def _impls() -> list[Impl]:
    out = [
        Impl("float64", lambda x: jnp.asarray(x, F64), np.asarray, _ident),
        Impl("float32", lambda x: jnp.asarray(x, F32), np.asarray, _ident),
    ]
    ref = ENV("DWAX_PARITY_REF")
    if ref:
        ds = importlib.import_module(ref).DS
        out.append(
            Impl(
                ref.rsplit(".", 1)[-1],
                ds.from_f64,
                lambda v: np.float64(v.hi) + np.float64(v.lo),
                quax.quaxify,
                ds,
                ds.from_f64,
            )
        )
    out.append(
        Impl(
            "dwax",
            dwax.DoubleWord.from_numpy,
            lambda v: np.float64(v.hi) + np.float64(v.lo),
            quax.quaxify,
            dwax.DoubleWord,
            dwax.DoubleWord.from_,
        )
    )
    return out


def _leave(impl: Impl, out: Any) -> Any:
    return jax.tree.map(
        impl.leave,
        out,
        is_leaf=lambda v: impl.make is not None and isinstance(v, impl.make),
    )


# ---------------------------------------------------------------------------
# Workloads

G = 4.498502151469554e-12  # kpc^3 / (Msun Myr^2)
# Flattened NFW halo + Miyamoto-Nagai disc: GM, r_s, 1/q^2, GM_disc, a, b.
PARAMS = (G * 10**11.9, 15.0, 1 / 0.9**2, G * 6.8e10, 3.0, 0.28)


def nfw_mn_accel(p: Any, x: Any, y: Any, z: Any) -> Any:
    """Acceleration of a potential-flattened NFW halo plus a Miyamoto-Nagai disc."""
    gm, rs, iq2, gmd, ad, bd = p
    r = jnp.sqrt(x * x + y * y + z * z * iq2)
    u = r / rs
    g = (jnp.log1p(u) - u / (1 + u)) / (u * u)
    dpr = gm * g / (rs * rs * r)
    zz = jnp.sqrt(z * z + bd * bd)
    d2 = x * x + y * y + (ad + zz) ** 2
    gd = gmd / (d2 * jnp.sqrt(d2))
    return (
        -(dpr * x + gd * x),
        -(dpr * y + gd * y),
        -(dpr * z * iq2 + gd * z * (ad + zz) / zz),
    )


def nfw_mn_phi(p: Any, x: Any, y: Any, z: Any) -> Any:
    """Return the potential of `nfw_mn_accel`."""
    gm, rs, iq2, gmd, ad, bd = p
    r = jnp.sqrt(x * x + y * y + z * z * iq2)
    zz = jnp.sqrt(z * z + bd * bd)
    return -gm * jnp.log1p(r / rs) / r - gmd / jnp.sqrt(x * x + y * y + (ad + zz) ** 2)


def table_accel(tab: Any, x: Any, y: Any, z: Any) -> Any:
    """Interpolate a radial force from a table (cubic Hermite in ln r): a gather."""
    lr0, dlr = -3.0, 0.05
    r = jnp.sqrt(x * x + y * y + z * z)
    s = (jnp.log(r) - lr0) / dlr
    i = jnp.clip(jnp.floor(s), 0, tab.shape[1] - 2)
    t = s - i
    i = i.astype(jnp.int32)
    v0, v1, d0, d1 = tab[0, i], tab[0, i + 1], tab[1, i] * dlr, tab[1, i + 1] * dlr
    t2 = t * t
    t3 = t2 * t
    f = (
        (2 * t3 - 3 * t2 + 1) * v0
        + (t3 - 2 * t2 + t) * d0
        + (-2 * t3 + 3 * t2) * v1
        + (t3 - t2) * d1
    )
    return f * x / r, f * y / r, f * z / r


def _table() -> np.ndarray:
    lr = -3.0 + 0.05 * np.arange(200)
    r = np.exp(lr)
    u = r / 15.0
    v = -(np.log1p(u) - u / (1 + u)) / (u * u)
    dv = np.gradient(v, lr)
    return np.stack([v, dv])


def mix(x: Any, y: Any, z: Any) -> Any:
    """Every elementary function and comparison both implementations have."""
    return (
        jnp.sin(x) * jnp.cos(y)
        + jnp.exp(z / 10)
        + jnp.log(jnp.abs(x) + 1)
        + jnp.maximum(x, y)
        - jnp.floor(z)
        + jnp.clip(z, -1, 1)
        + jnp.where(x < y, x, y) ** 3 / jnp.sqrt(jnp.abs(z) + 1)
    )


def pair_body(p: Any, x: Any, y: Any, z: Any) -> Any:
    """`nfw_mn_accel` and `mix` written in `dwax.pair` calls (no quax)."""
    a, s, m, d = pair.add, pair.sub, pair.mul, pair.div
    gm, rs, iq2, gmd, ad, bd = p
    r = pair.sqrt(a(a(m(x, x), m(y, y)), m(m(z, z), iq2)))
    u = d(r, rs)
    g = d(s(pair.log1p(u), d(u, a(u, 1))), m(u, u))
    dpr = d(m(gm, g), m(m(rs, rs), r))
    zz = pair.sqrt(a(m(z, z), m(bd, bd)))
    azz = a(ad, zz)
    d2 = a(a(m(x, x), m(y, y)), m(azz, azz))
    gd = d(gmd, m(d2, pair.sqrt(d2)))
    w = pair.where(pair.lt(x, y), x, y)
    mx = a(
        a(
            s(
                a(
                    a(
                        a(m(pair.sin(x), pair.cos(y)), pair.exp(d(z, 10))),
                        pair.log(a(pair.abs(x), 1)),
                    ),
                    pair.maximum(x, y),
                ),
                pair.floor(z),
            ),
            pair.minimum(pair.maximum(z, -1), 1),
        ),
        d(pair.integer_pow(w, 3), pair.sqrt(a(pair.abs(z), 1))),
    )
    return (
        pair.neg(a(m(dpr, x), m(gd, x))),
        pair.neg(a(m(dpr, y), m(gd, y))),
        pair.neg(a(m(m(dpr, z), iq2), d(m(m(gd, z), azz), zz))),
        mx,
    )


# dwax's plain-array API inside the kernel: the Pallas row only.
PAIR = Impl(
    "dwax.pair",
    pair.from_float,
    lambda v: np.float64(v.hi) + np.float64(v.lo),
    _ident,
    pair.Pair,
)


def kdk(accel: Callable[..., Any], h: float, n: int, x: Any, v: Any) -> Any:
    """`n` kick-drift-kick leapfrog steps; returns the final positions."""

    def step(c: Any, _: Any) -> Any:
        x, v = c
        a = accel(*x)
        v = [v[d] + (0.5 * h) * a[d] for d in range(3)]
        x = [x[d] + h * v[d] for d in range(3)]
        a = accel(*x)
        return (x, [v[d] + (0.5 * h) * a[d] for d in range(3)]), None

    return lax.scan(step, (x, v), length=n)[0][0]


# ---------------------------------------------------------------------------
# Measurement


def _bytes(compiled: Any) -> int | None:
    try:
        m = compiled.memory_analysis()
        return int(m.temp_size_in_bytes + m.output_size_in_bytes)
    except Exception:  # noqa: BLE001  # not every backend reports it
        return None


def _block(out: Any) -> Any:
    # A hijax leaf is not a pytree of arrays: block on its words.
    leaves = jax.tree.leaves(out)
    return jax.block_until_ready(
        [(v.hi, v.lo) if hasattr(v, "lo") else v for v in leaves]
    )


def _flops(compiled: Any) -> float | None:
    try:
        c = compiled.cost_analysis()
        c = c[0] if isinstance(c, list) else c
        return float(c["flops"])
    except Exception:  # noqa: BLE001  # not every backend reports it
        return None


def measure(fn: Callable[..., Any], args: tuple[Any, ...]) -> dict[str, Any]:
    """Trace+lower and compile times, compiled memory, best run time, output."""
    f = jax.jit(lambda *a: fn(*a))  # noqa: PLW0108  # fresh: no trace cache
    t0 = time.perf_counter()
    lowered = f.trace(*args).lower()
    t1 = time.perf_counter()
    compiled = lowered.compile()
    t2 = time.perf_counter()
    # Timed through the jitted function (compiled again, once, on the first
    # call): an AOT-compiled function rejects a plain input when it returns
    # a hijax value.
    out = f(*args)
    _block(out)
    run = min(timeit.repeat(lambda: _block(f(*args)), number=1, repeat=REPEAT))
    return {
        "out": out,
        "trace": t1 - t0,
        "compile": t2 - t1,
        "run": run,
        "mem": _bytes(compiled),
        "flops": _flops(compiled),
    }


def rel(got: Any, ref: Any, floor: float = 0.0) -> float:
    """Max relative error (absolute below `floor`)."""
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(np.max(np.abs(got - ref) / np.maximum(np.abs(ref), floor)))


def rel3(got: Any, ref: Any) -> float:
    """Max over points of |a - a_ref| / |a_ref| for 3-vectors."""
    g, r = (
        np.stack([np.asarray(c) for c in got]),
        np.stack([np.asarray(c) for c in ref]),
    )
    return float(np.max(np.linalg.norm(g - r, axis=0) / np.linalg.norm(r, axis=0)))


# ---------------------------------------------------------------------------
# Rows


def rows(rng: np.random.Generator) -> list[tuple[str, Any, Any, Any]]:
    """(name, function of plain-or-wrapped arrays, host inputs, error function)."""

    def rand(lo: float, hi: float, sign: bool = True) -> np.ndarray:  # noqa: FBT001, FBT002
        v = 10.0 ** rng.uniform(lo, hi, N)
        return v * rng.choice([-1.0, 1.0], N) if sign else v

    a, b = rand(-3, 3), rand(-3, 3)
    pos, lg = rand(-6, 6, sign=False), rand(-3, 3, sign=False)
    xe, s1 = rng.uniform(-50, 50, N), rand(-6, 3, sign=False)
    tr = rng.uniform(-1e3, 1e3, N)
    fl = np.round(rng.uniform(-100, 100, N)) + rng.choice([0.0, 1e-9, -1e-9, 0.3], N)
    xyz = tuple(rng.normal(size=N) * s for s in (20.0, 20.0, 10.0))
    e0 = lambda fl: lambda g, r: rel(g, r, fl)  # noqa: E731
    out = [
        ("add", jnp.add, (a, b), e0(0)),
        ("sub", jnp.subtract, (a, b), e0(0)),
        ("mul", jnp.multiply, (a, b), e0(0)),
        ("div", jnp.divide, (a, b), e0(0)),
        ("sqrt", jnp.sqrt, (pos,), e0(0)),
        ("x**3 * x**-2", lambda x: x**3 * x**-2, (a,), e0(0)),
        ("exp [-50, 50]", jnp.exp, (xe,), e0(0)),
        ("expm1 [-50, 50]", jnp.expm1, (xe,), e0(0)),
        ("log (abs < 1)", jnp.log, (lg,), e0(1)),
        ("log1p", jnp.log1p, (s1,), e0(0)),
        ("sin (abs)", jnp.sin, (tr,), e0(1)),
        ("cos (abs)", jnp.cos, (tr,), e0(1)),
        ("floor", jnp.floor, (fl,), e0(1)),
        (
            "abs min max clip",
            lambda x, y: (
                jnp.abs(jnp.minimum(x, y)) + jnp.clip(jnp.maximum(x, y), -10.0, 10.0)
            ),
            (a, b),
            e0(0),
        ),
        ("mix (all functions)", mix, xyz, e0(1)),
        ("force NFW+MN accel", ft.partial(nfw_mn_accel, PARAMS), xyz, rel3),
        ("force NFW+MN phi", ft.partial(nfw_mn_phi, PARAMS), xyz, e0(0)),
        ("force table (gather)", table_accel, (_table(), *xyz), rel3),
    ]
    return out  # noqa: RET504


def _wrap_inputs(impl: Impl, xs: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(impl.enter(x) for x in xs)


def run_row(impl: Impl, fn: Any, xs: tuple[Any, ...]) -> dict[str, Any]:
    """Measure `fn` on `impl`'s version of the inputs."""
    return measure(impl.wrap(fn), _wrap_inputs(impl, xs))


def leapfrog_row(
    impl: Impl, rng: np.random.Generator, *, whole: bool
) -> tuple[Any, dict[str, Any]]:
    """Measure the leapfrog on `impl`.

    `whole`: quaxify the whole integrator; else only the force, and the loop
    does arithmetic on the wrapped values with Python operators.
    """
    w = np.concatenate(
        [rng.normal(size=(3, ORBITS)) * 15.0, rng.normal(size=(3, ORBITS)) * 0.15]
    )
    accel = ft.partial(nfw_mn_accel, PARAMS)
    if whole:
        fn = impl.wrap(lambda x, v: kdk(accel, -1.0, STEPS, list(x), list(v)))
    else:
        acc = impl.wrap(accel)
        fn = lambda x, v: kdk(acc, -1.0, STEPS, list(x), list(v))  # noqa: E731
    args = (
        [impl.enter(c) for c in w[:3]],
        [impl.enter(c) for c in w[3:]],
    )
    return w, measure(fn, args)


BL = 128


def pallas_row(impl: Impl, rng: np.random.Generator) -> tuple[Any, dict[str, Any]]:
    """Measure the force and `mix` inside a Pallas kernel on `impl`."""
    from jax.experimental import pallas as pl  # noqa: PLC0415

    xs = rng.normal(size=(3, PALLAS_N)) * np.array([[20.0], [20.0], [10.0]])
    params = np.asarray(PARAMS)

    def body(p: Any, x: Any, y: Any, z: Any) -> Any:
        return (*nfw_mn_accel(p, x, y, z), mix(x, y, z))

    if impl.make is None:  # a plain dtype: one word
        dt = F64 if impl.name == "float64" else F32

        def kern(x_ref: Any, f_ref: Any, o_ref: Any) -> None:
            p = tuple(f_ref[0, i] for i in range(6))
            out = body(p, *(x_ref[0, d, :] for d in range(3)))
            for d in range(4):
                o_ref[0, d, :] = out[d]

        xin = jnp.asarray(xs[None], dt)
        fin = jnp.asarray(params[None], dt)
        words = 1
    else:

        def kern(x_ref: Any, f_ref: Any, o_ref: Any) -> None:
            mk = impl.make
            p = tuple(mk(f_ref[0, i], f_ref[1, i]) for i in range(6))
            x = [mk(x_ref[0, d, :], x_ref[1, d, :]) for d in range(3)]
            out = (pair_body if impl is PAIR else impl.wrap(body))(p, *x)
            for d in range(4):
                o_ref[0, d, :], o_ref[1, d, :] = out[d].hi, out[d].lo

        ws = [impl.enter(c) for c in xs]
        fs = [impl.enter(np.float64(c)) for c in params]
        xin = jnp.stack([jnp.stack([w.hi for w in ws]), jnp.stack([w.lo for w in ws])])
        fin = jnp.stack([jnp.stack([f.hi for f in fs]), jnp.stack([f.lo for f in fs])])
        words = 2

    # Triton blocks need power-of-two sizes: pad to 4 coordinates, 8 params.
    xin = jnp.pad(xin, ((0, 0), (0, 1), (0, 0)))
    fin = jnp.pad(fin, ((0, 0), (0, 2)))
    kw: dict[str, Any] = {"interpret": not ON_GPU}
    if ON_GPU:
        try:
            from jax.experimental.pallas import triton as pltr  # noqa: PLC0415

            kw["compiler_params"] = pltr.CompilerParams()
        except ImportError:
            pass
    nb = PALLAS_N // BL
    call = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((words, 4, PALLAS_N), xin.dtype),
        grid=(nb,),
        in_specs=[
            pl.BlockSpec((words, 4, BL), lambda i: (0, 0, i)),
            pl.BlockSpec((words, 8), lambda _: (0, 0)),
        ],
        out_specs=pl.BlockSpec((words, 4, BL), lambda i: (0, 0, i)),
        **kw,
    )
    m = measure(call, (xin, fin))
    o = np.asarray(m["out"], np.float64)
    m["out"] = o.sum(axis=0)
    return xs, m


# ---------------------------------------------------------------------------
# Main


def _fmt_t(s: float | None) -> str:
    if s is None:
        return "-"
    return f"{s * 1e3:.2f}" if s < 10 else f"{s:.0f}s"


def _fmt_f(f: float | None) -> str:
    return "-" if f is None else f"{f:.3g}"


def _fmt_b(b: int | None) -> str:
    return "-" if b is None else f"{b / 2**20:.2f}"


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Print the table."""
    impls = _impls()
    rng = np.random.default_rng(0)
    print(
        f"# dwax parity benchmark: jax {jax.__version__}, dwax {dwax.__version__}, "
        f"platform {PLATFORM} ({jax.devices()[0].device_kind}), N={N}, "
        f"leapfrog {ORBITS} orbits x {STEPS} steps, pallas N={PALLAS_N}, "
        f"best of {REPEAT}, dwax.precision({PRECISION})"
    )
    print(
        "# err: max rel. error vs float64 (abs. where marked); run: ms; "
        "mem: temp+output MiB; flops: XLA's static count (it includes dwax's "
        "CPU fence bodies, which never run); trace, compile: ms"
    )
    hdr = (
        f"{'workload':24s} {'impl':9s} {'err':>9s} {'run':>9s} {'mem':>8s} "
        f"{'flops':>9s} {'trace':>8s} {'compile':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    def keep(name: str) -> bool:
        return not ONLY or any(s in name for s in ONLY)

    def emit(
        name: str,
        impl: Impl,
        m: dict[str, Any] | None,
        err: float | None,
        why: str = "",
    ) -> None:
        if m is None:
            print(f"{name:24s} {impl.name:9s} {'unsupported: ' + why}")
            return
        e = "-" if err is None else f"{err:.2e}"
        print(
            f"{name:24s} {impl.name:9s} {e:>9s} {_fmt_t(m['run']):>9s} "
            f"{_fmt_b(m['mem']):>8s} {_fmt_f(m['flops']):>9s} "
            f"{_fmt_t(m['trace']):>8s} {_fmt_t(m['compile']):>8s}",
            flush=True,
        )

    def guarded(name: str, impl: Impl, thunk: Callable[[], Any]) -> Any:
        try:
            return thunk()
        except Exception as exc:  # noqa: BLE001  # report and go on
            if ENV("DWAX_PARITY_DEBUG"):
                traceback.print_exc()
            emit(
                name,
                impl,
                None,
                None,
                f"{type(exc).__name__}: {str(exc).splitlines()[0][:60]}",
            )
            return None

    name = "split float64 (traced)"
    if keep(name):
        x64 = np.random.default_rng(3).lognormal(0, 8, N)
        for impl in impls:
            m = guarded(
                name, impl, ft.partial(measure, impl.split, (jnp.asarray(x64),))
            )
            if m is not None:
                err = rel(_leave(impl, m["out"]), x64)
                emit(name, impl, m, None if impl.name == "float64" else err)

    for name, fn, xs, efn in rows(rng):
        if not keep(name):
            continue
        ref = None
        for impl in impls:
            m = guarded(name, impl, ft.partial(run_row, impl, fn, xs))
            if m is None:
                continue
            out = _leave(impl, m["out"])
            if impl.name == "float64":
                ref = out
            emit(name, impl, m, None if impl.name == "float64" else efn(out, ref))

    for whole in (False, True):
        name, ref = f"leapfrog ({'quaxify all' if whole else 'operators'})", None
        if not keep(name):
            continue
        for impl in impls:
            r = guarded(
                name,
                impl,
                ft.partial(leapfrog_row, impl, np.random.default_rng(1), whole=whole),
            )
            if r is None:
                continue
            _, m = r
            out = _leave(impl, m["out"])
            if impl.name == "float64":
                ref = out
            emit(name, impl, m, None if impl.name == "float64" else rel3(out, ref))

    if keep("pallas"):
        name, ref = "pallas " + ("triton" if ON_GPU else "interpret"), None
        for impl in (*impls, PAIR):
            r = guarded(
                name, impl, ft.partial(pallas_row, impl, np.random.default_rng(2))
            )
            if r is None:
                continue
            xs, m = r
            o = m["out"]
            if ref is None:  # float64 in XLA, not in the kernel (Triton lacks f64 math)
                ref = jax.jit(lambda *x: (*nfw_mn_accel(PARAMS, *x), mix(*x)))(*xs)
            err = max(rel3(o[:3], ref[:3]), rel(o[3], ref[3], 1.0))
            emit(name, impl, m, err)


if __name__ == "__main__":
    with dwax.precision(**PRECISION):
        main()
