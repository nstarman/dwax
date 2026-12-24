# Copyright (c) 2026, Nathaniel Starkman.
"""The relative links in `AGENTS.md` and the skills point at real files.

Those files send agents to source and docs by path, and nothing else checks the
paths: a rename would leave them pointing nowhere.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DOCS = [
    ROOT / "AGENTS.md",
    *ROOT.glob("skills/*/SKILL.md"),
    *ROOT.glob(".github/skills/*/SKILL.md"),
]
LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
HEADING = re.compile(r"^#+ (.+)$", re.MULTILINE)


def _anchors(path: Path) -> set[str]:
    """Return the anchors GitHub and the docs site give a page's headings."""
    text = re.sub(
        r"^```.*?^```",
        "",
        path.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.DOTALL,
    )
    slugs = (re.sub(r"[^\w\- ]", "", h.lower()) for h in HEADING.findall(text))
    return {s.strip().replace(" ", "-") for s in slugs}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_relative_links_resolve(doc):
    broken = []
    for href in LINK.findall(doc.read_text(encoding="utf-8")):
        if href.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = href.partition("#")
        target = doc.parent / path if path else doc
        if not target.exists() or (
            anchor and target.suffix == ".md" and anchor not in _anchors(target)
        ):
            broken.append(href)
    assert not broken


def test_every_agent_file_is_found():
    names = {p.relative_to(ROOT).as_posix() for p in DOCS}
    assert names >= {
        "AGENTS.md",
        "skills/dwax/SKILL.md",
        ".github/skills/code-review/SKILL.md",
    }
