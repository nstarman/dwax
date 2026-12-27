# dwax — Agent Instructions

`dwax` is compensated double-word arithmetic for JAX: each number is an
unevaluated sum `hi + lo` of two components of one dtype. `DoubleWord` (floats)
and `DoubleInt` (integers) are [`quax`](https://github.com/nstarman/quax)
values, so existing `jax.numpy` code runs on them under `quax.quaxify`;
`dwax.pair` is the same float arithmetic as plain functions on `(hi, lo)`, with
no quax.

For _using_ dwax from outside this repo (building values, keeping constants
exact, gradients, loop carries, troubleshooting), read
[skills/dwax/SKILL.md](skills/dwax/SKILL.md). It is the single source of truth
for that; do not duplicate it here. This file is for working _inside_ the repo.

## Essential commands

```bash
uv sync --locked                          # install everything (the dev group is the default)
uv run pytest tests/test_transforms.py    # one test file, while you work
uv run pytest                             # everything: tests, docs, README, skill, docstrings
uv run nox -s lint                        # the CI lint job: pre-commit hooks, pylint, mypy, pyright
uv run prek run --all-files               # the pre-commit hooks alone (no type checking)
uv run zensical serve                     # build and preview the docs
```

> Always use `uv run`, never bare `python` or `pytest`.

The full suite takes about ten minutes on a small machine, because most of it is
XLA compiling. Run the files you touched first, and the full suite once at the
end.

## Code graph

`graphify-out/graph.json` is a committed
[graphify](https://github.com/Graphify-Labs/graphify) graph of `src/`: every
symbol, the links between them, and the cluster each belongs to. It is built by
tree-sitter, with no model call.

- For a question about this codebase, query the graph **before** your first
  grep, glob or source-file read, and then read only the lines it located. Put
  this rule in every subagent prompt that explores the code.
  - `graphify query "<question>"`: a scoped subgraph for a plain-language
    question
  - `graphify explain "<symbol>"`: one symbol and its neighbours
  - `graphify path "<A>" "<B>"`: how two things connect
- If `graphify` is not installed, run it as
  `uvx --python 3.12 --from graphifyy==0.9.119 graphify ...`.
- It covers `src/` only. Grep `tests/` and `docs/` for where a symbol is tested
  or documented.
- It cannot see dispatch. A `quax.register` rule is linked to what it calls, not
  to the `jax.lax` primitive that reaches it, so grep `rules.py` and
  `int_rules.py` for the primitive's name.
- After changing code, rebuild it with
  `PYTHONHASHSEED=0 graphify update . --force`. On Linux the commit hook does
  this; on macOS and Windows do not commit a rebuild, because the graph differs
  slightly by platform.
- Never read, review or hand-merge `graph.json` itself.

Installing it, and the merge driver:
[.github/CONTRIBUTING.md](.github/CONTRIBUTING.md#the-code-graph).

## Architecture

The arithmetic is written once and reached through three public layers
([why](docs/explanation/design.md#three-layers-eft-pair-and-doubleword)). From
the bottom up:

| Module (in `src/dwax/_src/`)                                                                                                                                               | Role                                                                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [eft.py](src/dwax/_src/eft.py)                                                                                                                                             | Error-free transformations: TwoSum, TwoProduct, splits. Public as `dwax.eft`                                                                                                                       |
| [ops.py](src/dwax/_src/ops.py), [transcendental.py](src/dwax/_src/transcendental.py), [elementary.py](src/dwax/_src/elementary.py), [special.py](src/dwax/_src/special.py) | The double-word algorithms on a `Pair` of plain arrays: arithmetic, reductions, `exp`, `sin`, `atan`, `erf`, `gammaln`, ...                                                                        |
| [linalg.py](src/dwax/_src/linalg.py)                                                                                                                                       | Cholesky factorisation and triangular solves on `Pair`s, for the `Linalg` primitive                                                                                                                |
| [fence.py](src/dwax/_src/fence.py), [convert.py](src/dwax/_src/convert.py)                                                                                                 | The fusion fence after each operation; splitting a plain value into `(hi, lo)`                                                                                                                     |
| [pair.py](src/dwax/_src/pair.py)                                                                                                                                           | Public functions behind the two guards (barrier in, fence out). Re-exported by [dwax/pair.py](src/dwax/pair.py)                                                                                    |
| [hitype.py](src/dwax/_src/hitype.py), [prims.py](src/dwax/_src/prims.py)                                                                                                   | The hijax type `DWTy` (`dw32[...]` in jaxprs) and the primitives on it (`Elementwise`, `Compare`, `Linear`, `Sum`, `Matmul`, ...), each with `jvp`, `vjp` and `batch`                              |
| [core.py](src/dwax/_src/core.py), [rules.py](src/dwax/_src/rules.py)                                                                                                       | `DoubleWord`, and the `quax.register` rules from `jax.lax` primitives to those in `prims.py`. Scatters with a combiner or a function are in [scatter.py](src/dwax/_src/scatter.py), for both types |
| [dint.py](src/dwax/_src/dint.py), [intops.py](src/dwax/_src/intops.py), [int_rules.py](src/dwax/_src/int_rules.py)                                                         | `DoubleInt`, its algorithms and its rules. Plain quax, no hijax                                                                                                                                    |
| [constructors.py](src/dwax/_src/constructors.py)                                                                                                                           | The plum overloads of `DoubleWord.from_` and `DoubleInt.from_`, and the `plum.convert` methods                                                                                                     |
| [kernels/](src/dwax/_src/kernels/__init__.py)                                                                                                                              | Opt-in Pallas kernels for `sum` and `dot_general`, and the lowerings that make barrier and fence identities inside a kernel                                                                        |

## Invariants

Breaking most of these gives a wrong number, not an error.

- **Pairs stay normalised**: `hi == fl(hi + lo)`. Comparisons, `floor` and casts
  rely on it. `DoubleWord(hi, lo)` and `pack(..., normalize=False)` do not
  check.
- **Every operand of double-word arithmetic passes through
  `lax.optimization_barrier`, and every result through `fence`.**
  (Rearrangements through `Linear` need neither.) Without the barrier, XLA folds
  `(x + c) - c` for a constant `c` and the error term becomes zero, only under
  `jit`. In `prims.py`, `_pair` and `_dw` do this; in `pair.py`, `_operand` and
  `fence`.
- **No rounded product may enter an addition** in an error-free transformation:
  LLVM may contract the two into an FMA. `optimization_barrier` does not stop
  that. Use `eft.two_prod`.
- **Non-finite results carry `lo = 0`.** The algorithms alone give NaN where the
  plain operation gives an infinity; `ops._fixup` puts the plain result back.
- **`materialise()` raises on purpose.** A missing rule must be an error, never
  a silent rounding to `hi`. Do not make it return an array.
- **`eft`, `ops`, `transcendental`, `elementary`, `special`, `linalg`, `fence`,
  `convert`, `pair` and `kernels` must not import quax or hijax.** `dwax.pair`
  is the fallback for when a JAX release breaks hijax;
  `tests/test_pair.py::test_works_without_quax` checks it.

## Adding a function or primitive

Most features here are "support one more `jax.lax` primitive". Find it with
`jax.make_jaxpr(f)(x)`, on the newest JAX as well as the locked one: some `jnp`
functions gained a primitive of their own (`log2`, `split`, `unstack`, `stack`).

1. **Algorithm**, on `Pair`s, in `transcendental.py` or `ops.py`. Cite the
   paper. Take constants from decimal strings or `Decimal` (`_words`, `_const`),
   not from `math`. A rearrangement needs none: bind `prims.linear`.
2. **Primitive**: an entry in `_UNARY` or `_BINARY` in `prims.py`, and a case in
   `Elementwise._tangent`. A binary operation also needs a case in
   `vjp_bwd_retval`; a unary one reuses its tangent rule.
3. **Rule** in `rules.py`, named `<primitive>_dw` (in `int_rules.py`,
   `<primitive>_di`), taking `**_` for params it ignores. Guard a primitive that
   older supported JAX lacks with `hasattr(lax, ...)`.
4. **`dwax.pair` function** with a docstring example, added to `__all__` in both
   `_src/pair.py` and `pair.py`, and to the import in `pair.py`.
5. **Tests**: accuracy against `Decimal` references, special values against JAX,
   gradients in both orders (`grad` inside and outside `quaxify`), and the
   function in the comparison lists of `tests/test_pair.py`.
6. **Docs**: [docs/reference/supported.md](docs/reference/supported.md) (the
   tables, and its "Not yet supported" list),
   [docs/reference/api/pair.md](docs/reference/api/pair.md), and
   [docs/explanation/algorithms.md](docs/explanation/algorithms.md).

## Testing

- The `dtype` fixture in [tests/conftest.py](tests/conftest.py) runs a test for
  float32 components (x64 off) and float64 components (x64 on), and restores the
  setting. `random_dw` makes values with a non-zero `lo`, `to_dec` and
  `max_rel_err` compare exactly.
- **Compare against `Decimal`, not float64**, for float64 components:
  `to_numpy()` rounds them to `np.longdouble`, which on some platforms is
  float64.
- **Test under `jit` as well as eagerly.** Constant folding and FMA contraction
  only happen in compiled code.
- **Every example is a test.** Sybil ([conftest.py](conftest.py)) runs the
  `python` blocks in `README.md`, `docs/` and `skills/`, each page top to bottom
  in one namespace, and the `>>>` examples in docstrings. Output in a comment is
  not checked, so run it before you write it. `<!-- skip: next -->` skips a
  block.
- Warnings are errors, and `xfail` is strict.
- Tests marked `gpu`, `tpu` and `metal` skip without that hardware, so a green
  CI says nothing about accelerators.

## Pitfalls

- **The supported JAX range is wide and hijax moves inside it.** CI runs the
  oldest allowed versions, the locked ones and the newest; Weekly CI adds
  pre-releases. `jax._src` lookups are guarded so that they fail softly.
- **`JAX_CHECK_TRACER_LEAKS` is off on purpose**: JAX 0.10.2 to 0.11.0 reports a
  leak for any jitted hijax primitive.
- **`DW` is deliberately not a pytree.** JAX flattens pytrees before it looks at
  the hijax registry.
- **`select` (`lax.select_n`) takes the false case first.** Getting this
  backwards sent `max` gradients to the losing operand (#20).
- **The series in `transcendental.py` are fenced every 8 steps, not every
  step**, for compile time (#29). `test_series_stay_small` bounds the operation
  count.
- **The `disallow-caps` hook is a plain text search** over every file, prose
  included. Write NumPy, CMake, GitHub, pytest and pybind11 in those spellings.

## Pull requests

- Titles are a gitmoji and a summary, `✨ Add erf and erfc for DoubleWord`. The
  emoji picks the label, and the label picks the section of the release notes.
- Every pull request needs a milestone, or the Milestone Check fails. A `vX.Y.x`
  milestone also means a backport to `versions/vX.Y.x`.
- To catch up with `main`, rebase; do not merge `main` into a branch.
- `src/dwax/_version.py` is generated from the git tag. The release procedure is
  the one in quax-blocks'
  [Releasing](https://github.com/GalacticDynamics/quax-blocks/blob/main/.github/CONTRIBUTING.md#releasing).

## Further reading

- [skills/dwax/SKILL.md](skills/dwax/SKILL.md): using dwax from outside this
  repo
- [.github/skills/code-review/SKILL.md](.github/skills/code-review/SKILL.md):
  reviewing a dwax change (also picked up by GitHub Copilot code review)
- [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md): setup and workflow
- [docs/explanation/design.md](docs/explanation/design.md) and
  [docs/explanation/sharp-bits.md](docs/explanation/sharp-bits.md): why it is
  built this way, and what the compilers do to it
- The upstream
  [quax skill](https://github.com/nstarman/quax/blob/main/skills/quax/SKILL.md):
  dispatch, rules and the `quaxify` boundary
