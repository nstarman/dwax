#!/usr/bin/env -S uv run --script
# Copyright (c) 2026, Nathaniel Starkman.
# /// script
#    dependencies = ["nox", "nox_uv"]
# ///
"""Nox setup."""

import os
import shutil
from pathlib import Path

import nox
from nox_uv import session

nox.needs_version = ">=2024.3.2"
nox.options.default_venv_backend = "uv"

DIR = Path(__file__).parent.resolve()


# =============================================================================
# Comprehensive sessions


@session(uv_groups=["build", "lint", "test", "docs"], reuse_venv=True, default=True)
def all(s: nox.Session, /) -> None:
    """Run all default sessions."""
    lint(s)
    test(s)
    docs(s)


# =============================================================================
# Linting


@session(uv_groups=["lint", "build"], reuse_venv=True)
def lint(s: nox.Session, /) -> None:
    """Run the linter."""
    precommit(s)
    pylint(s)
    mypy_lint(s)
    pyright_lint(s)


@session(uv_groups=["lint"], reuse_venv=True)
def precommit(s: nox.Session, /) -> None:
    """Run the pre-commit hooks (via prek)."""
    # Not a real commit -- no-commit-to-branch would always fail here. And
    # graphify-update fails whenever the committed graph is behind the code,
    # which is routine: commits made on macOS and Windows do not rebuild it.
    # Merge into any SKIP already set, rather than clobber it.
    skip = ",".join(
        filter(None, [os.environ.get("SKIP"), "no-commit-to-branch", "graphify-update"])
    )
    s.run("prek", "run", "--all-files", *s.posargs, env={"SKIP": skip})


@session(uv_groups=["lint"], reuse_venv=True)
def pylint(s: nox.Session, /) -> None:
    """Run PyLint."""
    s.run("pylint", "dwax", *s.posargs)


@session(uv_groups=["lint", "build"], reuse_venv=True)
def mypy_lint(s: nox.Session, /) -> None:
    """Run MyPy."""
    s.run("mypy", "src/dwax", *s.posargs)


@session(uv_groups=["lint", "build"], reuse_venv=True)
def pyright_lint(s: nox.Session, /) -> None:
    """Run Pyright."""
    s.run("pyright", *s.posargs)


# =============================================================================
# Testing


@session(uv_groups=["test", "build"], reuse_venv=True)
def test(s: nox.Session, /) -> None:
    """Run the tests."""
    s.notify("pytest", posargs=s.posargs)


@session(uv_groups=["test"], reuse_venv=True)
def pytest(s: nox.Session, /) -> None:
    """Run the unit and regular tests."""
    s.run("pytest", *s.posargs)


# =============================================================================
# Documentation


@session(uv_groups=["docs"], reuse_venv=True)
def docs(s: nox.Session, /) -> None:
    """Build the docs. To preview them, run ``uv run zensical serve``."""
    s.run("zensical", "build", *s.posargs)


# =============================================================================
# Build


@session(uv_groups=["build"])
def build(s: nox.Session, /) -> None:
    """Build an SDist and wheel."""
    build_path = DIR.joinpath("build")
    if build_path.exists():
        shutil.rmtree(build_path)

    s.run("python", "-m", "build")


# =============================================================================

if __name__ == "__main__":
    nox.main()
