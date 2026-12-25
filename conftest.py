# Copyright (c) 2026, Nathaniel Starkman.
"""Doctest configuration.

Sybil collects the examples in ``README.md``, the ``docs/`` and ``skills/`` pages
and the docstrings under ``src/`` as tests, so every ``pytest`` session runs them
alongside the unit tests. pytest's own doctest plugin is off (``-p no:doctest``
in ``pyproject.toml``) so nothing is collected twice.
"""

import platform
from collections.abc import Callable, Iterable, Sequence
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE
from typing import Any

from sybil import Document, Region, Sybil
from sybil.evaluators.doctest import DocTestEvaluator
from sybil.evaluators.python import PythonEvaluator
from sybil.parsers import myst
from sybil.parsers.abstract.codeblock import PythonDocTestOrCodeBlockParser
from sybil.parsers.abstract.doctest import DocTestStringParser

optionflags = ELLIPSIS | NORMALIZE_WHITESPACE

# TODO: stop skipping `>>>` doctests on Windows when there is uniform support
#       for numpy 2.0+ scalar repr. On windows it is printed as 1.0 instead of
#       `np.float64(1.0)`. Plain code blocks still run there.
RUN_DOCTESTS = platform.system() != "Windows"


class PlainDocTestParser:
    """Parser for plain >>> doctests in Python docstrings."""

    def __init__(self, doctest_optionflags: int = 0) -> None:
        self.doctest_parser = DocTestStringParser(DocTestEvaluator(doctest_optionflags))

    def __call__(self, document: Document) -> Iterable[Region]:
        """Parse plain doctest prompts from Python docstring text."""
        yield from self.doctest_parser(document.text, document.path)


class PyconCodeBlockParser(PythonDocTestOrCodeBlockParser):
    """Parser for MyST pycon code blocks with doctest evaluation."""

    def __init__(
        self,
        future_imports: Sequence[str] = (),
        doctest_optionflags: int = 0,
    ) -> None:
        """Initialize parser state."""
        self.doctest_parser = DocTestStringParser(DocTestEvaluator(doctest_optionflags))
        self.codeblock_parser = myst.CodeBlockParser(
            language="pycon",
            evaluator=PythonEvaluator(future_imports),
        )


def _save_x64(namespace: dict[str, Any]) -> None:
    import jax  # noqa: PLC0415

    namespace["_x64_before"] = jax.config.read("jax_enable_x64")


def _restore_x64(namespace: dict[str, Any]) -> None:
    """Undo a page's `jax_enable_x64` switch, so later tests run as configured."""
    import jax  # noqa: PLC0415

    jax.config.update("jax_enable_x64", namespace["_x64_before"])


# Each code block on a page runs after the ones above it, in the same namespace.
markdown_parsers: Sequence[Callable[[Document], Iterable[Region]]] = [
    *(
        [
            PyconCodeBlockParser(doctest_optionflags=optionflags),
            myst.DocTestDirectiveParser(optionflags=optionflags),
        ]
        if RUN_DOCTESTS
        else []
    ),
    myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
    myst.SkipParser(),
]

docs = Sybil(
    parsers=markdown_parsers,
    patterns=["*.md"],
    # The generated API pages hold no examples.
    excludes=["docs/reference/api/*"],
    setup=_save_x64,
    teardown=_restore_x64,
)
python = Sybil(
    parsers=[
        myst.SkipParser(),
        myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
        *([PlainDocTestParser(optionflags)] if RUN_DOCTESTS else []),
    ],
    patterns=["*.py"],
)

pytest_collect_file = (docs + python).pytest()
