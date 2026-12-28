---
name: code-review
description:
  Use when reviewing a pull request or diff in the dwax repository. Covers the
  dwax-specific defects that generic review misses, such as an error term that
  vanishes only under jit, a derivative rule that is wrong in one autodiff
  order, a dispatch rule that drops `lo`, constants held to one word, accuracy
  claims with no test, and a function missing from dwax.pair or the
  supported-operations page.
---

# Reviewing dwax changes

Two properties of this library generate nearly every real defect in it:

- **A bug costs digits, not correctness you can see.** A lost `lo` leaves a
  value that is right to 7 digits and looks fine. Nothing raises, and a test
  with a loose tolerance passes.
- **The compiler is an adversary.** An algorithm that is exact as written, and
  eagerly, can lose its error term once XLA or LLVM has rewritten it.

## Scope of this review

Leave these alone, because CI covers them:

- Formatting, import order, naming and types: `nox -s lint` runs the pre-commit
  hooks, pylint, mypy and pyright.
- Whether an example runs: Sybil runs the `python` blocks in `README.md`,
  `docs/` and `skills/`, and the `>>>` examples in docstrings. It does **not**
  check numbers quoted in a comment beside a `print`.
- Generic security checklists. There is no network and no untrusted input.

## What changed and what to check

| Change                                                         | Check                                                                          |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| `eft.py`, `ops.py`, `transcendental.py`, or any new arithmetic | [Compiler safety](#compiler-safety), [Accuracy and range](#accuracy-and-range) |
| `prims.py`, or a `jvp`, `vjp` or `batch` rule                  | [Derivatives and batching](#derivatives-and-batching)                          |
| A `quax.register` rule in `rules.py` or `int_rules.py`         | [Dispatch rules](#dispatch-rules)                                              |
| `pair.py`, or any import in the lower layers                   | [The pair layer](#the-pair-layer)                                              |
| `jax._src`, `hasattr(lax, ...)`, or a version bound            | [Version compatibility](#version-compatibility)                                |
| `kernels/`, `fence.py`                                         | [Kernels and fences](#kernels-and-fences)                                      |
| Anything under `tests/`, or a feature with no test             | [Tests](#tests)                                                                |
| `docs/`, or a claimed error bound or timing                    | [Docs and claims](#docs-and-claims)                                            |

## Compiler safety

- **Does every double-word operand reach the arithmetic through an
  `optimization_barrier`?** A constant that does not is folded: `u / (1 + u)`
  lost seven digits under `jit` this way. In `prims.py` the barrier is in
  `_pair`; in `rules.py` it is in `_lift`; in `pair.py`, `_operand`; for a
  constant inside an algorithm, `_const`. A new path that skips all four is a
  bug.
- **Can a rounded product meet an add?** LLVM may contract `a * b + c` into an
  FMA, and `optimization_barrier` does not prevent it. In an error-free
  transformation that breaks the result, so products there go through
  `two_prod`. An ordinary error term such as `x.hi * y.lo` can be contracted
  harmlessly.
- **Is `fast_two_sum(a, b)` used only where `|a| >= |b|`?** Otherwise it needs
  `two_sum`. Read for the case where the leading terms cancel.
- **Is the result normalised?** Anything built with `normalize=False` or a bare
  `Pair(...)` needs a reason why `hi == fl(hi + lo)` already holds.

## Accuracy and range

- **Constants come from decimal strings or `Decimal`**, in as many words as the
  algorithm needs. `math.pi` or `np.log(2)` is one float64, which is 53 of the
  106 bits a float64 pair holds. The float32 tests will not notice.
- **Look for cancellation**: `1 - f(x)` near `f(x) = 1`, `exp(x) - 1`, and
  derivative rules most of all. The rules for `logistic` and `expm1` take
  another form for this reason.
- **Special values**: infinities, NaN, signed zeros, overflow. The plain result
  in `hi` with `lo = 0` is the contract (`_fixup`). `inf - inf` in a split has
  given `lo = nan` more than once.
- **The bottom of the range**: XLA flushes subnormals to zero, so `lo` is gone
  well before `hi` is. A claim that covers "the whole range" should say so.
- **Other component dtypes**: float16 and bfloat16 have odd or short
  significands and a small exponent range. Tables keyed on the precision `p`
  need all four.

## Derivatives and batching

- **Both orders need a test.** `quaxify(jax.grad(f))` mostly uses JAX's own
  rules; `jax.grad` of a quaxified function uses the ones in `prims.py`. The
  `max`/`min` rules here were backwards (#20), and every inside-order test
  passed.
- **`select(which, a, b)` picks `a` where `which` is False.** It is
  `lax.select_n`, not `jnp.where`.
- **Cotangents stay double-word**: rules are written with `add`, `mul` and the
  others from `prims.py`, never with `.hi` or plain `+`.
- **A binary operation needs its own case in `vjp_bwd_retval`.** The fallthrough
  is for unary ones, and returns one cotangent.
- **`Linear` is only for primitives that move values.** Anything that adds or
  rounds, such as a scatter-add, is not exact word by word.
- In `batch`, a `DW` is always mapped along its leading axis (`DWSpec`).

## Dispatch rules

- **Does `lo` survive?** Every path that returns a plain array should be a
  deliberate, documented exit. Dtype conversions are the usual leak: `jnp.sum`
  casts half precision up and back, and used to drop `lo` (#18).
- **Two words, one decision.** If XLA may choose (repeated scatter indices,
  ties), the choice must be made once and applied to both words. Scattering each
  word separately can pair `hi` from one update with `lo` from another.
- **Mixed operands**: plain arrays on either side, two component dtypes, scalars
  that need broadcasting, and `DoubleInt` indices.
- **`**_` for ignored params**, because JAX adds params between releases. If a
  param changes the result (`reverse`, `mode`, `fill_value`), it must not be
  among the ignored ones.
- **`materialise()` raises on purpose**, for both types. A change that makes it
  return an array turns every missing rule into silent rounding.
- **Name rules `<primitive>_dw` or `<primitive>_di`**, never `_`.

## The pair layer

- `eft`, `ops`, `transcendental`, `linalg`, `fence`, `convert`, `pair` and
  `kernels` must not import quax or hijax, even inside a function. `dwax.pair`
  has to work without them.
- A new `DoubleWord` function normally gets a `dwax.pair` one with the same
  bits, in `__all__` of both `_src/pair.py` and `pair.py`, on the API page, and
  in the comparison lists of `tests/test_pair.py`.

## Version compatibility

- A primitive that older supported JAX lacks is guarded with
  `hasattr(lax, ...)`, and its behaviour on that older JAX is stated in the docs
  if it differs (`log2` is the example).
- `jax._src` lookups fail softly, as `_add_any_p` and `kernels/barrier.py` do.
- Check that the "Check Oldest Dependencies" and "Newest supported deps" jobs
  ran. The locked environment covers neither end.

## Kernels and fences

- Barrier and fence must both lower to an identity in Pallas. A new guard
  primitive needs registering in `kernels/barrier.py`, or no dwax code runs in a
  kernel.
- Removing a fence can be right (#29 did), but the cost appears as compile time
  in _composed_ functions. Ask for a before and after timing.
- CI has no GPU or TPU. A claim about one needs a run on it, or has to say it
  was not run.

## Tests

- **Tolerances near `u**2`**: about `1e-13` for float32 components and `1e-30`
  for float64. A test at `1e-6` passes with `lo` missing.
- **References are exact**: `Decimal`, through `to_dec` and `max_rel_err`. A
  float64 reference cannot test float64 components.
- **Inputs have a non-zero `lo`** (`random_dw`). `DoubleWord(jnp.ones(3))` does
  not exercise the low word.
- **Under `jit`, not only eager**, for anything touching constants or products.
- A bug fix comes with a test that fails without it.

## Docs and claims

- [docs/reference/supported.md](../../../docs/reference/supported.md) lists what
  runs. A new operation joins its table **and** leaves the "Not yet supported"
  list; the README's summary may need it too.
- A new error message belongs in
  [docs/reference/errors.md](../../../docs/reference/errors.md).
- Bounds, flop counts and timings need a source: a citation, a docstring that
  derives them, or a measurement with its machine and JAX version.

## Further reading

- [AGENTS.md](../../../AGENTS.md): the module map, the invariants, and the steps
  for adding a primitive.
- [skills/dwax/SKILL.md](../../../skills/dwax/SKILL.md): what a user of the
  library runs into. A change to user-visible behaviour should update it.
- [docs/explanation/sharp-bits.md](../../../docs/explanation/sharp-bits.md):
  each compiler rewrite, and dwax's defence.
