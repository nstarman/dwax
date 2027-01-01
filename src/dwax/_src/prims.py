# Copyright (c) 2026, Nathaniel Starkman.
"""Hijax primitives on double-word arrays, and the functions that bind them.

Every operation on a `DW` is a primitive here. Each one says how to compute
(``expand``, using `dwax._src.ops` on the two component arrays), how to
differentiate (``jvp``, and ``vjp_fwd``/``vjp_bwd_retval`` for reverse mode,
both written in double-word arithmetic), and how to batch (``batch``).

There are few kinds of primitive:

- `Pack` / `Unpack`: between a `DW` and its two component arrays.
- `Cast` / `ToFloat`: to other component dtypes, and to a wider plain float.
- `Elementwise`: the arithmetic (``add``, ``mul``, ``div``, ``sqrt``, ...).
- `Compare`: the comparisons, to plain booleans.
- `Linear`: any `jax.lax` primitive that only moves values around (reshape,
  transpose, broadcast, slices, select, concatenate, pad, ...). These are
  linear and act on ``hi`` and ``lo`` independently, so one generic primitive
  covers them all. Their transposes are derived by running JAX's own transpose
  of the array operation on a double-word cotangent, through quax.
- `Sum` and `Matmul`: the reductions, where the Pallas kernels plug in.
- `Linalg`: the `jax.lax.linalg` primitives, by the algorithms in
  `dwax._src.linalg` and JAX's own derivative rules.
- `SolutionOf`: the identity on the solution of a linear solve, whose derivative
  with respect to the matrix raises.

Each primitive records the `dwax.precision` settings it is bound under, and all
its rules run under them (see `_Prim`).
"""

# One short class per primitive: long, but flat.
# pylint: disable=too-many-lines

__all__ = (
    "cast",
    "compare",
    "elementwise",
    "linalg_bind",
    "linear",
    "matmul",
    "one_minus_square",
    "pack",
    "reduce_sum",
    "solution_of",
    "to_float",
    "unpack",
)

import functools
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.extend.core import Primitive
from jax.interpreters import ad
from quax.experimental.hijax import HiPrim, ShapedArray, instantiate_zeros

from . import elementary, linalg, ops, special, transcendental
from .convert import split_plain
from .eft import _ALGORITHM, _CHECKS, two_sum
from .fence import assert_plain, fence
from .hitype import DW, DWSpec, DWTy
from .ops import _ACCURACY

# ---------------------------------------------------------------------------
# Helpers


def _ty(x: Any) -> Any:
    return jax.typeof(x)


def _is_dw_ty(aval: Any) -> bool:
    return isinstance(aval, DWTy)


def _pair(x: DW) -> ops.Pair:
    # A barrier on every double-word operand: a `DoubleWord` built from
    # constants inside `jit`, or captured from outside it, is a constant to
    # XLA, whose simplifier would fold ``(x + c) - c`` and zero TwoSum's error
    # term. An identity inside Pallas kernels (see `kernels.barrier`).
    return ops.Pair(*jax.lax.optimization_barrier((x.hi, x.lo)))


def _dw(p: ops.Pair) -> DW:
    # One XLA fusion per operation; see `fence.py`.
    return DW(*fence(p))


def _float0_zeros(aval: Any) -> Any:
    return np.zeros(aval.shape, dtype=jax.dtypes.float0)


def _zero_like(aval: Any) -> Any:
    """Return a zero cotangent for an input of type `aval`."""
    if _is_dw_ty(aval):
        z = jnp.zeros(aval.shape, aval.dtype)
        return pack(z, z, normalize=False)
    if jnp.issubdtype(aval.dtype, jnp.inexact):
        return jnp.zeros(aval.shape, aval.dtype)
    return _float0_zeros(aval)


def _to_leading(x: Any, dim: Any, size: int) -> Any:
    """Move a batched argument's mapped axis to the front, or add one."""
    aval = _ty(x)
    if _is_dw_ty(aval):
        if dim is None:
            shape = (size, *aval.shape)
            return linear(
                jax.lax.broadcast_in_dim_p,
                x,
                shape=shape,
                broadcast_dimensions=tuple(range(1, len(shape))),
                sharding=None,
            )
        return x  # a DW is always mapped along its leading axis
    if dim is None:
        return jnp.broadcast_to(x, (size, *aval.shape))
    return jnp.moveaxis(x, dim, 0)


def _quaxed(fn: Callable[..., Any], *args: Any) -> Any:
    """Run `fn` through quax, with each `DW` in `args` as a `DoubleWord`."""
    from quax import quaxify  # noqa: PLC0415

    from .core import DoubleWord, _presented  # noqa: PLC0415  # circular

    def wrap(x: Any) -> Any:
        if isinstance(x, ad.Zero) and isinstance(x.aval, DWTy):
            return ad.Zero(ShapedArray(x.aval.shape, _presented(x.aval.dtype)))
        return DoubleWord(x) if isinstance(x, DW) else x

    def unwrap(x: Any) -> Any:
        return x.leaf if isinstance(x, DoubleWord) else x

    # A symbolic zero is a pytree node, with no leaves.
    args = jax.tree.map(wrap, args, is_leaf=lambda x: isinstance(x, ad.Zero))
    out = quaxify(fn)(*args)
    return jax.tree.map(unwrap, out, is_leaf=lambda x: isinstance(x, DoubleWord))


def _settings() -> tuple[tuple[str, Any], ...]:
    """Return the current settings, as the arguments of `dwax.precision`."""
    return (
        ("checks", _CHECKS.value),
        ("accuracy", _ACCURACY.value),
        ("two_prod", _ALGORITHM.value),
    )


def _as_bound(rule: Callable[..., Any]) -> Callable[..., Any]:
    """Run the method `rule` of a `_Prim` under the settings it was bound with."""

    @functools.wraps(rule)
    def run(self: Any, *args: Any) -> Any:
        settings = self.params["_settings"]
        if settings == _settings():
            return rule(self, *args)
        with ops.precision(**dict(settings)):
            return rule(self, *args)

    return run


class _Prim(HiPrim):
    """A primitive that keeps the `dwax.precision` settings it was bound under.

    JAX runs the rules of a primitive in a jitted function after tracing it, when
    a ``with dwax.precision(...)`` block in that function has ended. So the
    settings are a parameter, and every rule runs under them. The primitives a
    rule binds record them in turn, for derivatives of any order.

    A transpose is written as `transpose_retval`, which returns one cotangent per
    operand (any value for an operand that is a `DW`, which has none). `transpose`
    accumulates them outside the settings, as JAX does for the ``vjp`` rules: the
    sum of the cotangents of a value used twice belongs to neither use.
    """

    def __init__(self) -> None:
        # The underscore keeps newer JAX from printing it in jaxprs.
        self.params["_settings"] = _settings()
        super().__init__()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in (
            "expand",
            "jvp",
            "vjp_fwd",
            "vjp_bwd_retval",
            "transpose_retval",
            "batch",
        ):
            if name in vars(cls):
                setattr(cls, name, _as_bound(vars(cls)[name]))

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        cts = self.transpose_retval(out_ct, *maybe_accums)
        for acc, ct in zip(maybe_accums, cts, strict=True):
            if not isinstance(acc, DW):
                acc.accum(ct)


class _LinearPrim(_Prim):
    """A primitive that is linear in all its differentiable inputs.

    `jax.checkpoint` transposes the tangent program itself rather than calling
    the ``vjp`` rules, so each primitive in that program needs a ``transpose``.
    For a linear primitive that is its ``vjp`` rule, which depends on no
    residuals.
    """

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        self.vjp_bwd(None, out_ct, *maybe_accums)


# ---------------------------------------------------------------------------
# Pack / Unpack


class Pack(_LinearPrim):
    """``(hi, lo) -> DW``. With ``normalize``, renormalise with TwoSum first."""

    def __init__(self, hi_aval: Any, lo_aval: Any, *, normalize: bool) -> None:
        self.in_avals = (hi_aval, lo_aval)
        self.out_aval = DWTy(tuple(hi_aval.shape), jnp.dtype(hi_aval.dtype))
        self.params = {"normalize": normalize}
        super().__init__()

    def expand(self, hi: Any, lo: Any) -> DW:
        if self.normalize:
            s, e = two_sum(jnp.asarray(hi), jnp.asarray(lo))
            # An infinite (e.g. out-of-range) value gets lo = 0, not NaN.
            return DW(s, jnp.where(jnp.isfinite(s), e, jnp.zeros_like(e)))
        return DW(hi, lo)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        th, tl = (instantiate_zeros(t) for t in tangents)
        return self(*primals), pack(th, tl, normalize=True)

    def vjp_fwd(self, nzs_in: Any, hi: Any, lo: Any) -> Any:
        return self(hi, lo), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        # The value is hi + lo, so its derivative with respect to each part is
        # 1: both get the cotangent, rounded to the component dtype.
        gh, _ = unpack(instantiate_zeros(g))
        return (gh, gh)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        hi, lo = (
            jnp.moveaxis(a, d, 0) if d is not None else a
            for a, d in zip(args, dims, strict=True)
        )
        hi, lo = jnp.broadcast_arrays(
            *(
                jnp.broadcast_to(a, (axis_data.size, *a.shape)) if d is None else a
                for a, d in zip((hi, lo), dims, strict=True)
            )
        )
        return pack(hi, lo, normalize=self.normalize), DWSpec()


class Unpack(_LinearPrim):
    """``DW -> (hi, lo)``."""

    def __init__(self, x_aval: DWTy) -> None:
        self.in_avals = (x_aval,)
        part = ShapedArray(x_aval.shape, x_aval.dtype)
        self.out_aval = (part, part)
        self.params: dict[str, Any] = {}
        super().__init__()

    def expand(self, x: DW) -> tuple[Any, Any]:
        return (x.hi, x.lo)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        return self(*primals), unpack(instantiate_zeros(tangents[0]))

    def vjp_fwd(self, nzs_in: Any, x: Any) -> Any:
        return self(x), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        # `lo` is what rounding `x` to `hi` left over, so its derivative is 0 to
        # rounding, as in `jvp`. Adding its cotangent to that of `hi` would double
        # the gradient of `hi + lo`, and of a `pack` of the two.
        gh = instantiate_zeros(g[0])
        return (pack(gh, jnp.zeros_like(gh), normalize=False),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x,), (d,) = args, dims
        return unpack(x), (None, None) if d is None else (0, 0)


def pack(hi: Any, lo: Any, *, normalize: bool = True) -> DW:
    """Build a `DW` from two arrays of one floating dtype and shape."""
    hi = jnp.asarray(hi)
    lo = jnp.asarray(lo, hi.dtype)
    return Pack(_ty(hi), _ty(lo), normalize=normalize)(hi, lo)


def unpack(x: DW) -> tuple[Any, Any]:
    """Return the two component arrays of a `DW`."""
    return Unpack(_ty(x))(x)


# ---------------------------------------------------------------------------
# Conversions
#
# Primitives of their own, not `unpack`, a cast and `pack`: a cotangent keeps
# only its leading word through those two.


class Cast(_LinearPrim):
    """A `DW` with its components widened or rounded to ``dtype``."""

    def __init__(self, x_aval: DWTy, dtype: Any) -> None:
        self.in_avals = (x_aval,)
        self.out_aval = DWTy(x_aval.shape, dtype)
        self.params = {"dtype": dtype}
        super().__init__()

    def expand(self, x: DW) -> DW:
        old, new = self.in_avals[0].dtype, self.dtype
        if jnp.finfo(old).nmant < jnp.finfo(new).nmant:  # widen: exact
            hi, lo = x.hi.astype(new), x.lo.astype(new)
        else:  # round to two words
            # Barrier: see `split_plain` on XLA:GPU's excess precision.
            hi = jax.lax.optimization_barrier(x.hi.astype(new))
            # x.hi - hi is exact in the wide dtype; add lo there, then split.
            lo = ((x.hi - hi.astype(old)) + x.lo).astype(new)
            lo = jnp.where(jnp.isfinite(hi), lo, jnp.zeros_like(lo))
        s, e = two_sum(hi, lo)
        # An infinite (out-of-range) value gets lo = 0, not NaN.
        return DW(s, jnp.where(jnp.isfinite(s), e, jnp.zeros_like(e)))

    def jvp(self, primals: Any, tangents: Any) -> Any:
        return self(*primals), self(instantiate_zeros(tangents[0]))

    def vjp_fwd(self, nzs_in: Any, x: Any) -> Any:
        return self(x), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        return (cast(instantiate_zeros(g), self.in_avals[0].dtype),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        return cast(_to_leading(args[0], dims[0], axis_data.size), self.dtype), DWSpec()


def cast(x: DW, dtype: Any) -> DW:
    """Convert the components of a `DW` to `dtype`, keeping both words."""
    dtype = jnp.dtype(dtype)
    return x if _ty(x).dtype == dtype else Cast(_ty(x), dtype)(x)


class ToFloat(_LinearPrim):
    """``hi + lo`` as a plain array of a ``dtype`` wider than the components."""

    def __init__(self, x_aval: DWTy, dtype: Any) -> None:
        self.in_avals = (x_aval,)
        self.out_aval = ShapedArray(x_aval.shape, dtype)
        self.params = {"dtype": dtype}
        super().__init__()

    def expand(self, x: DW) -> Any:
        return x.hi.astype(self.dtype) + x.lo.astype(self.dtype)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        return self(*primals), self(instantiate_zeros(tangents[0]))

    def vjp_fwd(self, nzs_in: Any, x: Any) -> Any:
        return self(x), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        hi, lo = split_plain(instantiate_zeros(g), self.in_avals[0].dtype)
        return (pack(hi, lo, normalize=False),)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        return to_float(_to_leading(args[0], dims[0], axis_data.size), self.dtype), 0


def to_float(x: DW, dtype: Any) -> Any:
    """Convert a `DW` to a plain array of a wider float `dtype`."""
    return ToFloat(_ty(x), jnp.dtype(dtype))(x)


# ---------------------------------------------------------------------------
# Elementwise arithmetic

_BINARY: dict[str, Callable[[ops.Pair, ops.Pair], ops.Pair]] = {
    "add": ops.add,
    "sub": ops.sub,
    "mul": ops.mul,
    "div": ops.div,
    "max": ops.maximum,
    "min": ops.minimum,
    "pow": transcendental.pow,
    "atan2": elementary.atan2,
    "rem": elementary.rem,
}
_UNARY: dict[str, Callable[[ops.Pair], ops.Pair]] = {
    "neg": ops.neg,
    "abs": ops.abs,
    "sqrt": ops.sqrt,
    "sign": ops.sign,
    "exp": transcendental.exp,
    "expm1": transcendental.expm1,
    "log": transcendental.log,
    "log1p": transcendental.log1p,
    "log2": transcendental.log2,
    "logistic": transcendental.logistic,
    "sin": transcendental.sin,
    "cos": transcendental.cos,
    "erf": transcendental.erf,
    "erfc": transcendental.erfc,
    "erf_deriv": transcendental.erf_deriv,  # 2/sqrt(pi) exp(-x**2): erf's tangent
    "exp2": transcendental.exp2,
    "tan": transcendental.tan,
    "asin": elementary.asin,
    "acos": elementary.acos,
    "atan": elementary.atan,
    "sinh": elementary.sinh,
    "cosh": elementary.cosh,
    "tanh": elementary.tanh,
    "asinh": elementary.asinh,
    "acosh": elementary.acosh,
    "atanh": elementary.atanh,
    "cbrt": elementary.cbrt,
    "rsqrt": elementary.rsqrt,
    "erfinv": special.erfinv,
    "gammaln": special.gammaln,
    "digamma": special.digamma,
    "trigamma": special.trigamma,
    "floor": transcendental.floor,
    "round_even": elementary.round_even,
    "round_away": elementary.round_away,
}


class Elementwise(_Prim):
    """Elementwise double-word arithmetic. ``op`` names it; ``n`` is a power."""

    def __init__(self, op: str, *avals: DWTy, n: int = 0) -> None:
        if len({a.shape for a in avals}) != 1 or len({a.dtype for a in avals}) != 1:
            msg = f"{op}: operands must share shape and dtype, got {avals}"
            raise TypeError(msg)
        self.in_avals = avals
        self.out_aval = avals[0]
        self.params = {"op": op, "n": n}
        super().__init__()

    def expand(self, *args: DW) -> DW:
        parts = [(a.hi, a.lo) for a in args]
        # Eagerly, run op by op as `dwax.pair` does: compiled as one function,
        # XLA would round the same operation differently. Only a Python `int`
        # exponent can key the reuse (`lax.integer_pow` also passes on arrays
        # and floats), and under the NaN and inf checks a jitted function would
        # change the error raised, so those are not reused either.
        traced = any(isinstance(x, Tracer) for p in parts for x in p)
        # pylint: disable-next=no-member
        debug = jax.config.jax_debug_nans or jax.config.jax_debug_infs  # type: ignore[attr-defined]
        if traced and isinstance(self.n, int) and not debug:
            hi, lo = _expansion(self.op, self.n)(*parts)
        else:
            hi, lo = _arithmetic(self.op, self.n, *parts)
        return DW(hi, lo)

    def _tangent(  # noqa: C901, PLR0911, PLR0912, PLR0915  # one branch per op
        self, primals: Sequence[Any], out: Any, tangents: Sequence[Any]
    ) -> Any:
        op, t = self.op, [instantiate_zeros(t) for t in tangents]
        x = primals[0]
        match op:
            case "add":
                return add(t[0], t[1])
            case "sub":
                return sub(t[0], t[1])
            case "mul":
                return add(mul(t[0], primals[1]), mul(x, t[1]))
            case "div":
                return div(sub(t[0], mul(out, t[1])), primals[1])
            case "neg":
                return neg(t[0])
            case "abs":
                return mul(sign(x), t[0])
            case "sign" | "floor" | "round_even" | "round_away":
                return _zero_like(_ty(x))
            case "exp":
                return mul(out, t[0])
            case "expm1":  # exp(x), not out + 1, which cancels for x << 0
                return mul(elementwise("exp", x), t[0])
            case "log":
                return div(t[0], x)
            case "log1p":
                return div(t[0], add(x, _ones_like(x)))
            case "log2":  # 1 / (x ln 2)
                return div(t[0], mul(x, _ln2_like(x)))
            case "logistic":  # out (1 - out), as out * logistic(-x): no cancellation
                return mul(mul(out, elementwise("logistic", neg(x))), t[0])
            case "sin":
                return mul(elementwise("cos", x), t[0])
            case "cos":
                return neg(mul(elementwise("sin", x), t[0]))
            case "erf":
                return mul(elementwise("erf_deriv", x), t[0])
            case "erfc":
                return neg(mul(elementwise("erf_deriv", x), t[0]))
            case "erf_deriv":  # -2x out
                return mul(neg(mul(add(x, x), out)), t[0])
            case "erfinv":
                return div(t[0], elementwise("erf_deriv", out))
            case "gammaln":
                return mul(elementwise("digamma", x), t[0])
            case "digamma":
                return mul(elementwise("trigamma", x), t[0])
            case "trigamma":
                msg = "DoubleWord does not support derivatives of polygamma(1, x)"
                raise NotImplementedError(msg)
            case "exp2":
                return mul(mul(out, _ln2_like(x)), t[0])
            case "tan":
                return mul(add(_ones_like(x), mul(out, out)), t[0])
            case "asin" | "acos":
                dt = mul(elementwise("rsqrt", one_minus_square(x)), t[0])
                return dt if op == "asin" else neg(dt)
            case "atan":
                return div(t[0], add(_ones_like(x), mul(x, x)))
            case "sinh":
                return mul(elementwise("cosh", x), t[0])
            case "cosh":
                return mul(elementwise("sinh", x), t[0])
            case "tanh":  # 1 / cosh(x)**2, not 1 - out**2, which cancels
                c = elementwise("cosh", x)
                return div(div(t[0], c), c)
            case "asinh":
                r = elementwise("rsqrt", add(_ones_like(x), mul(x, x)))
                return mul(r, t[0])
            case "acosh":
                r = elementwise("rsqrt", neg(one_minus_square(x)))
                return mul(r, t[0])
            case "atanh":
                return div(t[0], one_minus_square(x))
            case "cbrt":
                third = _full_like(x, transcendental.third_words(_ty(x).dtype))
                return div(mul(mul(out, third), t[0]), x)  # `3 * x` can overflow
            case "rsqrt":
                return div(mul(out, t[0]), _scale(x, -2))
            case "sqrt":
                return div(t[0], add(out, out))
            case "ipow":
                n = self.n
                if n == 0:  # not 0 * x**-1, which is NaN at 0
                    return _zero_like(_ty(x))
                return t[0] if n == 1 else mul(_scale(integer_pow(x, n - 1), n), t[0])
            case "max" | "min":
                take_x = compare("ge" if op == "max" else "le", x, primals[1])
                # select_n picks its first case where `take_x` is False.
                return select(take_x, t[1], t[0])
            case "pow":
                dx, dy = _pow_partials(x, primals[1], out)
                return add(mul(dx, t[0]), mul(dy, t[1]))
            case "atan2":
                dx, dy = _atan2_partials(x, primals[1])
                return add(mul(dx, t[0]), mul(dy, t[1]))
            case "rem":
                return sub(t[0], mul(_trunc_quotient(x, primals[1], out), t[1]))
        raise NotImplementedError(op)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        out = self(*primals)
        return out, self._tangent(primals, out, tangents)

    def vjp_fwd(self, nzs_in: Any, *args: Any) -> Any:
        out = self(*args)
        return out, (args, out)

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:  # noqa: PLR0911
        (args, out), g = res, instantiate_zeros(g)
        op = self.op
        match op:
            case "add":
                return (g, g)
            case "sub":
                return (g, neg(g))
            case "mul":
                return (mul(g, args[1]), mul(g, args[0]))
            case "div":
                gx = div(g, args[1])
                return (gx, neg(mul(gx, out)))
            case "max" | "min":
                take_x = compare("ge" if op == "max" else "le", args[0], args[1])
                zero = _zero_like(_ty(g))
                return (select(take_x, zero, g), select(take_x, g, zero))
            case "pow":
                dx, dy = _pow_partials(args[0], args[1], out)
                return (mul(g, dx), mul(g, dy))
            case "atan2":
                dx, dy = _atan2_partials(args[0], args[1])
                return (mul(g, dx), mul(g, dy))
            case "rem":
                return (g, neg(mul(g, _trunc_quotient(args[0], args[1], out))))
            case _:  # unary: linear in its tangent, so transpose = same map
                return (self._tangent(args, out, [g]),)

    def transpose_retval(self, out_ct: Any, *args: Any) -> tuple[Any, ...]:
        # The tangent program only multiplies and divides a tangent by a primal,
        # and adds, subtracts and negates tangents. An operand that is a `DW` is
        # a value; any other is the accumulator of a linear input.
        g = instantiate_zeros(out_ct)
        linear_in = [not isinstance(a, DW) for a in args]
        match self.op, linear_in:
            case ("mul", [True, False]):
                return (mul(g, args[1]), None)
            case ("mul", [False, True]):
                return (None, mul(g, args[0]))
            case ("div", [True, False]):
                return (div(g, args[1]), None)
            case ("add", _):
                return (g, g)
            case ("sub", _):
                return (g, neg(g))
            case ("neg", _):
                return (neg(g),)
        msg = f"{self.op} is not linear in operands {linear_in}"
        raise NotImplementedError(msg)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        args = [
            _to_leading(a, d, axis_data.size) for a, d in zip(args, dims, strict=True)
        ]
        return elementwise(self.op, *args, n=self.n), DWSpec()


def _pow_partials(x: DW, y: DW, out: DW) -> tuple[DW, DW]:
    """``(y x**(y - 1), x**y log x)``, with JAX's conventions at 0.

    As `jax.lax.pow`'s rules: the first is 0 where ``y == 0``, and the
    second takes ``log 1 = 0`` where ``x == 0``.
    """
    aval = _ty(x)
    zero = _zero_like(aval)
    one = _ones_like(x)
    dx = select(
        compare("eq", y, zero), mul(y, elementwise("pow", x, sub(y, one))), zero
    )
    safe_x = select(compare("eq", x, zero), x, one)
    return dx, mul(out, elementwise("log", safe_x))


def _atan2_partials(y: DW, x: DW) -> tuple[DW, DW]:
    """``(x, -y) / (x**2 + y**2)``, the derivatives of ``atan2(y, x)``."""
    r2 = add(mul(x, x), mul(y, y))
    return div(x, r2), neg(div(y, r2))


def _trunc_quotient(x: DW, y: DW, r: DW) -> DW:
    """``trunc(x / y)``, given ``r = rem(x, y)``: an integer to rounding."""
    return elementwise("round_even", div(sub(x, r), y))


def one_minus_square(x: DW) -> DW:
    """``(1 - x) (1 + x)``: ``1 - x**2`` without cancellation near ``|x| = 1``."""
    one = _ones_like(x)
    return mul(sub(one, x), add(one, x))


def _arithmetic(op: str, n: Any, *parts: tuple[Any, Any]) -> tuple[Any, Any]:
    """Run ``Elementwise(op, n)`` on ``(hi, lo)`` pairs."""
    pairs = [_pair(DW(*p)) for p in parts]
    if op in _BINARY:
        out = _BINARY[op](*pairs)
    elif op == "ipow":
        out = ops.integer_pow(pairs[0], n)
    else:
        out = _UNARY[op](pairs[0])
    return tuple(fence(out))


# Bounded: ``ipow`` takes any Python integer.
@functools.lru_cache(maxsize=256)
def _expansion(op: str, n: int) -> Callable[..., tuple[Any, Any]]:
    """Return `_arithmetic` for one operation, jitted.

    `jax.jit` keeps one trace per operand shape and dtype and per
    `dwax.precision` setting, and every later use of the same operation reuses
    it: a function of many double-word operations then traces and lowers each
    distinct one once, not once per use.
    """

    def dwax_elementwise(*parts: tuple[Any, Any]) -> tuple[Any, Any]:
        return _arithmetic(op, n, *parts)

    return jax.jit(dwax_elementwise)


def _ones_like(x: DW) -> DW:
    aval = _ty(x)
    return pack(jnp.ones(aval.shape, aval.dtype), jnp.zeros(aval.shape, aval.dtype))


def _full_like(x: DW, words: tuple[Any, Any]) -> DW:
    aval = _ty(x)
    return pack(*(jnp.full(aval.shape, w, aval.dtype) for w in words))


def _ln2_like(x: DW) -> DW:
    return _full_like(x, transcendental.ln2_words(_ty(x).dtype))


def _scale(x: DW, c: int) -> DW:
    aval = _ty(x)
    return mul(
        x, pack(jnp.full(aval.shape, c, aval.dtype), jnp.zeros(aval.shape, aval.dtype))
    )


def elementwise(op: str, *args: DW, n: int = 0) -> DW:
    """Bind an `Elementwise` primitive."""
    return Elementwise(op, *(_ty(a) for a in args), n=n)(*args)


def add(x: DW, y: DW) -> DW:
    """``x + y``."""
    return elementwise("add", x, y)


def sub(x: DW, y: DW) -> DW:
    """``x - y``."""
    return elementwise("sub", x, y)


def mul(x: DW, y: DW) -> DW:
    """``x * y``."""
    return elementwise("mul", x, y)


def div(x: DW, y: DW) -> DW:
    """``x / y``."""
    return elementwise("div", x, y)


def neg(x: DW) -> DW:
    """``-x``."""
    return elementwise("neg", x)


def sign(x: DW) -> DW:
    """``sign(x)``."""
    return elementwise("sign", x)


def integer_pow(x: DW, n: int) -> DW:
    """``x ** n`` for a Python integer `n`."""
    return elementwise("ipow", x, n=n)


# ---------------------------------------------------------------------------
# Comparisons


class Compare(_Prim):
    """``x <op> y`` for a comparison ``op`` in lt, le, gt, ge, eq, ne, lt_to, ..."""

    def __init__(self, op: str, x_aval: DWTy, y_aval: DWTy) -> None:
        self.in_avals = (x_aval, y_aval)
        self.out_aval = ShapedArray(x_aval.shape, jnp.bool_)
        self.params = {"op": op}
        super().__init__()

    def expand(self, x: DW, y: DW) -> Any:
        # `fence` or `two_prod` refuses a hidden `DoubleWord` elsewhere.
        pairs = (ops.Pair(*map(assert_plain, _pair(v))) for v in (x, y))
        return ops.compare(self.op, *pairs)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        return self(*primals), _float0_zeros(self.out_aval)

    def vjp_fwd(self, nzs_in: Any, x: Any, y: Any) -> Any:
        return self(x, y), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        return tuple(_zero_like(a) for a in self.in_avals)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        x, y = (
            _to_leading(a, d, axis_data.size) for a, d in zip(args, dims, strict=True)
        )
        return compare(self.op, x, y), 0


def compare(op: str, x: DW, y: DW) -> Any:
    """Compare two `DW`s elementwise."""
    return Compare(op, _ty(x), _ty(y))(x, y)


# ---------------------------------------------------------------------------
# Linear (structural) operations


def _freeze(params: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    def fix(v: Any) -> Any:
        if isinstance(v, list):
            return tuple(fix(i) for i in v)
        return v

    return tuple(sorted((k, fix(v)) for k, v in params.items()))


def _bind_one(prim: Primitive, xs: Sequence[Any], params: Any) -> Any:
    out = prim.bind(*xs, **dict(params))
    return out[0] if prim.multiple_results else out  # `device_put` gives a list


class Linear(_LinearPrim):
    """A `jax.lax` primitive that only rearranges values, on `DW` operands.

    ``dw_mask[i]`` says which operands are `DW`s; the others (indices, the
    ``which`` of a select) are plain arrays passed through unchanged. The
    primitive must be linear in its `DW` operands jointly, and act on each
    element without arithmetic, so that applying it to the ``hi`` parts and
    to the ``lo`` parts separately is exact.
    """

    def __init__(
        self,
        prim: Primitive,
        dw_mask: tuple[bool, ...],
        params: tuple[tuple[str, Any], ...],
        *avals: Any,
    ) -> None:
        self.in_avals = avals
        lo_avals = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals]
        out = jax.eval_shape(lambda *xs: _bind_one(prim, xs, params), *lo_avals)
        self.out_aval = DWTy(tuple(out.shape), jnp.dtype(out.dtype))
        self.params = {"prim": prim, "dw_mask": dw_mask, "prim_params": params}
        super().__init__()

    def _apply(self, xs: Sequence[Any]) -> Any:
        return _bind_one(self.prim, xs, self.prim_params)

    def _parts(self, args: Sequence[Any], which: int) -> list[Any]:
        return [
            (a.hi if which == 0 else a.lo) if m else a
            for a, m in zip(args, self.dw_mask, strict=True)
        ]

    def expand(self, *args: Any) -> DW:
        return DW(self._apply(self._parts(args, 0)), self._apply(self._parts(args, 1)))

    def jvp(self, primals: Any, tangents: Any) -> Any:
        ts = [
            instantiate_zeros(t) if m else p
            for p, t, m in zip(primals, tangents, self.dw_mask, strict=True)
        ]
        return self(*primals), self(*ts)

    def vjp_fwd(self, nzs_in: Any, *args: Any) -> Any:
        plain = tuple(None if m else a for a, m in zip(args, self.dw_mask, strict=True))
        return self(*args), plain

    def vjp_bwd_retval(self, plain: Any, g: Any) -> Any:
        # Transpose the *array* operation with JAX, then run that transpose on
        # the double-word cotangent through quax: its reshapes, pads and
        # reductions dispatch back to `Linear` and `Sum`, so the transpose is
        # itself double-word (a broadcast's transpose is a compensated sum).
        mask = self.dw_mask
        dw_avals = [a for a, m in zip(self.in_avals, mask, strict=True) if m]

        def f(*dws: Any) -> Any:
            it = iter(dws)
            return self._apply(
                [next(it) if m else p for p, m in zip(plain, mask, strict=True)]
            )

        # Trace at the dtype a DoubleWord presents (float64 for float32
        # components under x64), which is what the cotangent will present.
        from .core import _presented  # noqa: PLC0415  # circular

        zeros = [jnp.zeros(a.shape, _presented(a.dtype)) for a in dw_avals]
        _, f_vjp = jax.vjp(f, *zeros)
        cts = iter(_quaxed(f_vjp, instantiate_zeros(g)))
        return tuple(
            next(cts) if m else _zero_like(a)
            for a, m in zip(self.in_avals, mask, strict=True)
        )

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        # The residuals of `vjp_fwd`: the plain operands.
        plain = tuple(
            None if m else a for a, m in zip(maybe_accums, self.dw_mask, strict=True)
        )
        self.vjp_bwd(plain, out_ct, *maybe_accums)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        # As for the transpose above: JAX's own batching rule, run through quax,
        # dispatches back to `Linear`. Splitting into words here would round
        # every cotangent to one word.
        in_axes = [0 if isinstance(d, DWSpec) else d for d in dims]
        fn = jax.vmap(
            lambda *xs: self._apply(xs), in_axes=in_axes, axis_size=axis_data.size
        )
        return _quaxed(fn, *args), DWSpec()


def linear(prim: Primitive, *args: Any, **params: Any) -> DW:
    """Apply a rearranging `jax.lax` primitive to `DW` (and plain) operands."""
    mask = tuple(isinstance(a, DW) for a in args)
    return Linear(prim, mask, _freeze(params), *(_ty(a) for a in args))(*args)


def select(which: Any, *cases: DW) -> DW:
    """``jax.lax.select_n`` with a boolean or integer ``which``."""
    return linear(jax.lax.select_n_p, which, *cases)


# ---------------------------------------------------------------------------
# Reductions


class Sum(_LinearPrim):
    """Sum over ``axes`` with a compensated (pairwise) sum."""

    def __init__(self, x_aval: DWTy, axes: tuple[int, ...], impl: str) -> None:
        self.in_avals = (x_aval,)
        shape = tuple(s for i, s in enumerate(x_aval.shape) if i not in axes)
        self.out_aval = DWTy(shape, x_aval.dtype)
        self.params = {"axes": axes, "impl": impl}
        super().__init__()

    def expand(self, x: DW) -> DW:
        from .kernels.sum import row_sum  # noqa: PLC0415

        return _dw(row_sum(_pair(x), self.axes, impl=self.impl))

    def jvp(self, primals: Any, tangents: Any) -> Any:
        return self(*primals), self(instantiate_zeros(tangents[0]))

    def vjp_fwd(self, nzs_in: Any, x: Any) -> Any:
        return self(x), None

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        (aval,) = self.in_avals
        kept = tuple(i for i in range(aval.ndim) if i not in self.axes)
        return (
            linear(
                jax.lax.broadcast_in_dim_p,
                instantiate_zeros(g),
                shape=aval.shape,
                broadcast_dimensions=kept,
                sharding=None,
            ),
        )

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        (x,), (d,) = args, dims
        x = _to_leading(x, d, axis_data.size)
        axes = tuple(a + 1 for a in self.axes)
        return reduce_sum(x, axes), DWSpec()


def reduce_sum(x: DW, axes: tuple[int, ...]) -> DW:
    """Sum `x` over `axes`."""
    from .kernels.config import resolve_impl  # noqa: PLC0415

    return Sum(_ty(x), tuple(sorted(axes)), resolve_impl())(x)


class Matmul(_Prim):
    """Batched matrix product ``(B, M, K) @ (B, K, N) -> (B, M, N)``."""

    def __init__(self, a_aval: DWTy, b_aval: DWTy, impl: str) -> None:
        (bsz, m, k), (bsz2, k2, n) = a_aval.shape, b_aval.shape
        if bsz != bsz2 or k != k2:
            msg = f"matmul shapes {a_aval.shape} and {b_aval.shape} do not match"
            raise TypeError(msg)
        self.in_avals = (a_aval, b_aval)
        self.out_aval = DWTy((bsz, m, n), a_aval.dtype)
        self.params = {"impl": impl}
        super().__init__()

    def expand(self, a: DW, b: DW) -> DW:
        from .kernels.matmul import batched_matmul  # noqa: PLC0415

        return _dw(batched_matmul(_pair(a), _pair(b), impl=self.impl))

    def jvp(self, primals: Any, tangents: Any) -> Any:
        (a, b), (ta, tb) = primals, [instantiate_zeros(t) for t in tangents]
        return self(a, b), add(matmul(ta, b), matmul(a, tb))

    def vjp_fwd(self, nzs_in: Any, a: Any, b: Any) -> Any:
        return self(a, b), (a, b)

    def vjp_bwd_retval(self, res: Any, g: Any) -> Any:
        (a, b), g = res, instantiate_zeros(g)
        return (matmul(g, _swap(b)), matmul(_swap(a), g))

    def transpose_retval(self, out_ct: Any, *args: Any) -> tuple[Any, ...]:
        # Linear in one operand; the other is a value.
        (a, b), g = args, instantiate_zeros(out_ct)
        match isinstance(a, DW), isinstance(b, DW):
            case (False, True):
                return (matmul(g, _swap(b)), None)
            case (True, False):
                return (None, matmul(_swap(a), g))
        msg = "matmul is linear in exactly one operand"
        raise NotImplementedError(msg)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        size = axis_data.size
        a, b = (_to_leading(x, d, size) for x, d in zip(args, dims, strict=True))
        (v, bsz, m, k), (_, _, _, n) = _ty(a).shape, _ty(b).shape
        a = reshape(a, (v * bsz, m, k))
        b = reshape(b, (v * bsz, k, n))
        return reshape(matmul(a, b), (v, bsz, m, n)), DWSpec()


def _swap(x: DW) -> DW:
    return linear(jax.lax.transpose_p, x, permutation=(0, 2, 1))


def reshape(x: DW, shape: tuple[int, ...]) -> DW:
    """Reshape a `DW`."""
    return linear(
        jax.lax.reshape_p, x, new_sizes=tuple(shape), dimensions=None, sharding=None
    )


def matmul(a: DW, b: DW) -> DW:
    """``(B, M, K) @ (B, K, N)`` for `DW`s."""
    from .kernels.config import resolve_impl  # noqa: PLC0415

    return Matmul(_ty(a), _ty(b), resolve_impl())(a, b)


# ---------------------------------------------------------------------------
# Linear algebra

_LINALG: dict[Primitive, Callable[..., Any]] = {
    jax.lax.linalg.cholesky_p: linalg.cholesky,
    jax.lax.linalg.eigh_p: linalg.eigh,
    jax.lax.linalg.lu_p: linalg.lu,
    jax.lax.linalg.triangular_solve_p: linalg.triangular_solve,
}


class Linalg(_Prim):
    """A `jax.lax.linalg` primitive on `DW` operands.

    The value comes from the algorithm in `linalg`. The derivatives are JAX's
    own rules for the primitive, run on `DoubleWord`s through quax. Integer
    outputs (LU's pivots) are plain arrays.
    """

    def __init__(
        self, prim: Primitive, params: tuple[tuple[str, Any], ...], *avals: DWTy
    ) -> None:
        self.in_avals = avals
        lo_avals = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in avals]
        out = jax.eval_shape(lambda *xs: prim.bind(*xs, **dict(params)), *lo_avals)
        self.out_aval = jax.tree.map(
            lambda o: (DWTy if jnp.issubdtype(o.dtype, jnp.floating) else ShapedArray)(
                tuple(o.shape), jnp.dtype(o.dtype)
            ),
            out,
        )
        self.params = {"prim": prim, "prim_params": params}
        super().__init__()

    def _bind(self, *xs: Any) -> Any:
        return self.prim.bind(*xs, **dict(self.prim_params))

    def expand(self, *args: DW) -> Any:
        out = _LINALG[self.prim](*map(_pair, args), **dict(self.prim_params))
        return jax.tree.map(
            lambda x: _dw(x) if isinstance(x, ops.Pair) else x,
            out,
            is_leaf=lambda x: isinstance(x, ops.Pair),
        )

    def jvp(self, primals: Any, tangents: Any) -> Any:
        tangents = tuple(map(instantiate_zeros, tangents))
        return _quaxed(lambda p, t: jax.jvp(self._bind, p, t), primals, tangents)

    def vjp_fwd(self, nzs_in: Any, *args: Any) -> Any:
        return _quaxed(lambda *xs: jax.vjp(self._bind, *xs), *args)

    def vjp_bwd_retval(self, f_vjp: Any, g: Any) -> Any:
        if not any(isinstance(t, DW) for t in jax.tree.leaves(g)):
            return tuple(map(_zero_like, self.in_avals))
        # Some zeros stay symbolic: the derivative of an eigenvector nobody uses
        # may be infinite, and 0 times that is NaN.
        return _quaxed(lambda f, g: f(g), f_vjp, g)

    def transpose_retval(self, out_ct: Any, *args: Any) -> tuple[Any, ...]:
        # A tangent program only solves for a tangent `b`, with `a` a value.
        a, _ = args
        params = dict(self.prim_params)
        params["transpose_a"] = not params["transpose_a"]
        return None, linalg_bind(self.prim, a, instantiate_zeros(out_ct), **params)

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        args = [
            _to_leading(a, d, axis_data.size) for a, d in zip(args, dims, strict=True)
        ]
        out = linalg_bind(self.prim, *args, **dict(self.prim_params))
        dims = jax.tree.map(lambda x: DWSpec() if isinstance(x, DW) else 0, out)
        return out, dims


def linalg_bind(prim: Primitive, *args: DW, **params: Any) -> Any:
    """Apply a `jax.lax.linalg` primitive to `DW` operands."""
    return Linalg(prim, _freeze(params), *map(_ty, args))(*args)


class SolutionOf(_Prim):
    """The solution ``x`` of a linear solve, tied to the matrix it came from.

    The value is ``x``, and the derivative with respect to the matrix raises.
    Outside `quaxify`, quax keeps that derivative in a `jax.custom_jvp`, which
    JAX drops inside another derivative: it would be zero, without an error.
    """

    def __init__(self, x_aval: Any, *matrix_avals: Any) -> None:
        self.in_avals = (x_aval, *matrix_avals)
        self.out_aval = x_aval
        self.params: dict[str, Any] = {}
        super().__init__()

    def expand(self, x: Any, *matrix: Any) -> Any:
        return x

    def _check(self, nonzero: Any) -> None:
        if any(nonzero):
            msg = (
                "Outside `quaxify`, dwax cannot differentiate a linear solve with "
                "respect to its matrix, as a second derivative of `slogdet` does. "
                "Take every derivative inside, as in `quaxify(jax.hessian(f))`."
            )
            raise NotImplementedError(msg)

    def jvp(self, primals: Any, tangents: Any) -> Any:
        t, *rest = tangents
        self._check(not isinstance(r, ad.Zero) for r in rest)
        return self(*primals), self(instantiate_zeros(t), *primals[1:])

    def vjp_fwd(self, nzs_in: Any, x: Any, *matrix: Any) -> Any:
        self._check(nzs_in[1:])
        return self(x, *matrix), matrix

    def vjp_bwd_retval(self, matrix: Any, g: Any) -> Any:
        zeros = map(_zero_like, self.in_avals[1:])
        return self(instantiate_zeros(g), *matrix), *zeros

    def transpose(self, out_ct: Any, *maybe_accums: Any) -> None:
        x, *matrix = maybe_accums
        x.accum(self(instantiate_zeros(out_ct), *matrix))

    def batch(self, axis_data: Any, args: Any, dims: Any) -> Any:
        size = axis_data.size
        args = [_to_leading(a, d, size) for a, d in zip(args, dims, strict=True)]
        return solution_of(*args), DWSpec()


def solution_of(x: Any, *matrix: Any) -> Any:
    """Tie the solution `x` of a linear solve to its matrix; see `SolutionOf`."""
    return SolutionOf(_ty(x), *map(_ty, matrix))(x, *matrix)
