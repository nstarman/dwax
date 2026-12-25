See the [Scientific Python Developer Guide][spc-dev-intro] for a detailed
description of best practices for developing scientific packages.

[spc-dev-intro]: https://learn.scientific-python.org/development/

# Quick development

The fastest way to start with development is to use nox. If you don't have nox,
you can use `pipx run nox` to run it without installing, or `pipx install nox`.
If you don't have pipx (pip for applications), then you can install with
`pip install pipx` (the only case were installing an application with regular
pip is reasonable). If you use macOS, then pipx and nox are both in brew, use
`brew install pipx nox`.

To use, run `nox`. This will lint and test using every installed version of
Python on your system, skipping ones that are not installed. You can also run
specific jobs:

```console
$ nox -s lint  # Lint only
$ nox -s test  # Python tests
$ nox -s docs  # Build the docs
$ nox -s build  # Make an SDist and wheel
```

Nox handles everything for you, including setting up an temporary virtual
environment for each run.

# Setting up a development environment manually

You can set up a development environment by running:

```bash
python3 -m venv .venv
source ./.venv/bin/activate
pip install -v -e .[dev]
```

If you have the
[Python Launcher for Unix](https://github.com/brettcannon/python-launcher), you
can instead do:

```bash
py -m venv .venv
py -m install -v -e .[dev]
```

# Post setup

You should prepare pre-commit, which will help you by checking that commits pass
required checks:

```bash
pip install pre-commit # or brew install pre-commit on macOS
pre-commit install # Will install a pre-commit hook into the git repo
```

You can also/alternatively run `pre-commit run` (changes only) or
`pre-commit run --all-files` to check even without installing the hook.

# Testing

Use pytest to run the unit checks:

```bash
pytest
```

The same session also runs the examples in `README.md`, the `docs/` and
`skills/` pages and the docstrings under `src/`, collected by
[Sybil](https://sybil.readthedocs.io) (see `conftest.py`). Each ` ```python `
block on a page runs after the blocks above it. To skip a block, put
`<!-- skip: next -->` before it.

# Coverage

Use pytest-cov to generate coverage reports:

```bash
pytest --cov=dwax
```

# Building docs

You can build the docs using:

```bash
nox -s docs
```

You can see a preview with:

```bash
uv run zensical serve
```

# Pre-commit

This project uses pre-commit for all style checking. While you can run it with
nox, this is such an important tool that it deserves to be installed on its own.
Install pre-commit and run:

```bash
pre-commit run -a
```

to check all files.

# The code graph

`graphify-out/graph.json` is a
[graphify](https://github.com/Graphify-Labs/graphify) map of `src/`: its symbols
and the links between them. AI assistants query it instead of grepping, and you
can too. Extraction is local tree-sitter parsing, with no model call.

```bash
uv tool install "graphifyy==0.9.119"      # the version pinned in .pre-commit-config.yaml
graphify query "how are reductions fenced" # a scoped subgraph for a question
graphify explain "DoubleWord"             # one symbol and its neighbours
graphify path "DoubleWord" "two_prod"     # how two things connect
```

- **On Linux**, the `graphify-update` commit hook rebuilds the graph. Like a
  formatter, it stops the commit if the graph changed:
  `git add graphify-out/graph.json` and commit again.
- **On macOS and Windows**, the hook does not rebuild, because graphify builds a
  slightly different graph there. If you rebuild to query current code, run
  `git restore graphify-out/graph.json` before you commit.
- A weekly job rebuilds the graph on Linux and opens a pull request if it
  drifted. Close and reopen that pull request to start its checks.
- To commit without rebuilding, use `SKIP=graphify-update git commit ...`.
- The hook also registers a git merge driver for the graph, so that two branches
  which both changed it merge cleanly. If it conflicts anyway, rebuild it:
  `rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force`.
