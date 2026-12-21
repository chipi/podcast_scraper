"""RFC-139 §8 goals 2 and 3 (public's half): the entity readers name no source type. They read the
registered types (``content_types.entity_types``), so a new type is read with no change to their
code; only item readers (§7 row 1a) may name one, and none of these is an item reader.

The allow-list is reviewed by the operator and is empty for these modules when RFC-139 ships."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[4] / "src" / "podcast_scraper"
READERS = (
    "server/kg_index.py",
    "server/relational_view.py",
    "search/scoped_graph.py",
    "server/og/build.py",
)
NAMES = frozenset(
    {"PODCAST_EPISODE", "NEWS_ARTICLE", "PODCAST_ONLY", "ENTITY_SOURCES", "PODCAST", "PODCAST_ITEM"}
)
LITERALS = frozenset({"podcast_episode", "news_article"})
#: ``(module, line)`` the operator accepted; empty at RFC-139's release.
ALLOWED: frozenset[tuple[str, int]] = frozenset()


def _offences(rel: str, root: Path = SRC) -> list[str]:
    tree = ast.parse((root / rel).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and node.value in LITERALS:
            found.append((line, repr(node.value)))
        elif isinstance(node, ast.Name) and node.id in NAMES:
            found.append((line, node.id))
        elif isinstance(node, ast.alias) and (node.asname or node.name) in NAMES:
            found.append((line, f"import {node.name}"))
        elif isinstance(node, ast.Attribute) and node.attr in NAMES:
            found.append((line, f".{node.attr}"))
    return [f"{rel}:{line}: {what}" for line, what in sorted(found) if (rel, line) not in ALLOWED]


@pytest.mark.parametrize("rel", READERS)
def test_an_entity_reader_names_no_source_type(rel: str) -> None:
    assert _offences(rel) == []


def test_the_check_finds_a_named_type(tmp_path: Path) -> None:
    (tmp_path / "reader.py").write_text(
        "from podcast_scraper.content_types import PODCAST_ONLY\nKINDS = ('news_article',)\n",
        encoding="utf-8",
    )
    assert _offences("reader.py", tmp_path) == [
        "reader.py:1: import PODCAST_ONLY",
        "reader.py:2: 'news_article'",
    ]
