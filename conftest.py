# Copyright (c) 2026, Nathaniel Starkman.
"""Doctest configuration."""

import platform
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE

from sybil import Sybil
from sybil.parsers import markdown
from sybil.parsers.rest import DocTestParser, PythonCodeBlockParser, SkipParser

# TODO: stop skipping doctests on Windows when there is uniform support for
#       numpy 2.0+ scalar repr. On windows it is printed as 1.0 instead of
#       `np.float64(1.0)`.
parsers = (
    [DocTestParser(optionflags=ELLIPSIS | NORMALIZE_WHITESPACE)]
    if platform.system() != "Windows"
    else []
) + [
    PythonCodeBlockParser(),
    SkipParser(),
]

rst_and_py = Sybil(parsers=parsers, patterns=["*.rst", "*.py"])


def _save_x64(namespace: dict) -> None:
    import jax  # noqa: PLC0415

    namespace["_x64_before"] = jax.config.read("jax_enable_x64")


def _restore_x64(namespace: dict) -> None:
    """Undo a page's `jax_enable_x64` switch, so later tests run as configured."""
    import jax  # noqa: PLC0415

    jax.config.update("jax_enable_x64", namespace["_x64_before"])


# The ```python blocks of the docs pages, each run after the blocks above it on
# the same page. The generated API pages hold no examples.
docs_markdown = Sybil(
    parsers=[markdown.PythonCodeBlockParser(), markdown.SkipParser()],
    patterns=["docs/**/*.md"],
    excludes=["docs/reference/api/*"],
    setup=_save_x64,
    teardown=_restore_x64,
)

pytest_collect_file = (rst_and_py + docs_markdown).pytest()
