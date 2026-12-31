"""No read of ``content_items.served`` bypasses the visibility rule (RFC-138 §3).

``visible(item, viewer) = served(item) and (item.audience == public or viewer == admin)`` lives
in ``graph._served(c, viewer)``. Every other place that reads ``served`` (a column reference, a raw
SQL predicate, a row's ``"served"`` key) is listed below with why it is not a viewer's read: a
writer, an integrity check, a job, or a read that also takes the item's audience. A new one fails
here until it goes through ``_served`` or is added with its reason.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[4] / "src" / "podcast_scraper"
# A comparison (``served = 1``, ``served IN (...)``) or a bare predicate (``WHERE i.served``,
# ``AND NOT served``): Public's review found the scan saw only the first. The SQL keywords are
# matched in upper case only, as the code writes them: prose says "and served" too.
_SQL = re.compile(
    r"(?i:\b(?:\w+\.)?served\s*(?:=|>|<|!=|<>))|\b(?:\w+\.)?served\s+IN\b"
    r"|\b(?:WHERE|AND|OR|NOT|ON)\s+(?:NOT\s+)?(?:\w+\.)?served\b(?!\s*\()",
)

#: (path under src/podcast_scraper, enclosing function) -> why it is not a viewer's read.
ALLOWED: dict[tuple[str, str], str] = {
    ("db/graph.py", "_served"): "the rule itself",
    ("db/schema.py", "<module>"): "the schema: the served CHECK and partial indexes",
    ("db/importers/corpus_items.py", "_flags_from_rows"): "a writer: the import's flag sync",
    ("db/corpus_writer.py", "merge_source"): "a writer: a source's attributes from its items",
    (
        "db/enrichment_rows.py",
        "_carried",
    ): "the enrichment writer's carried outputs: every served item is enriched; the aggregates "
    "filter by audience in bundles_from_rows (RFC-138 §4)",
    ("db/news_recheck.py", "enrol"): "a job: the publisher recheck enrols served articles",
    ("db/news_recheck.py", "due"): "a job: the recheck's due articles",
    ("db/news_recheck.py", "withdraw"): "a job: the recheck withdraws a served article",
    ("db/corpus_checks.py", "<module>"): "the integrity checks' SQL, run before a publish",
    ("db/intents.py", "_chunks_statement"): "returns served with withheld and audience; search "
    "hydration decides per viewer (corpus_search._hydrate_transcript_hits)",
    ("search/corpus_search.py", "_hydrate_transcript_hits"): "hydration: drops a not-served chunk "
    "here and one in review per viewer from the same row's audience",
    ("search/corpus_search.py", "_fill_from_catalog"): "hydration: drops a hit of an item no "
    "longer served for every viewer, and one in review per viewer, from the same row's audience",
    (
        "db/corpus_writer.py",
        "upsert_item",
    ): "a writer: an item an operator rolled back (corpus_0050) "
    "stays unserved through a re-sync",
    ("db/item_rollbacks.py", "_select_items"): "a writer's read: the item's row as the receipt "
    "records it (corpus_0050)",
    ("db/item_rollbacks.py", "served_after"): "a writer's read: the served count a dry run shows",
    ("db/item_rollbacks.py", "roll_back"): "a writer: the rollback writes served 0 and its receipt",
    ("db/item_rollbacks.py", "undo"): "a writer: the undo restores the receipt's served",
    ("upgrade/migrations/m0055_seed_embeddings_from_lance.py", "_served_item_docs"): "a migration",
    ("upgrade/migrations/m0072_published_names_completed.py", "_pending"): "a migration: the "
    "list's episode ids to the served items it rewrites",
    ("upgrade/migrations/m0073_voice_records_agree.py", "<module>"): "a migration: its rule "
    "holds on every served episode's segments and diagnostics",
    ("upgrade/migrations/m0073_voice_records_agree.py", "_pending"): "a migration: the list's "
    "episode ids to the served items it rewrites",
    ("upgrade/migrations/m0075_insight_voice_flags.py", "<module>"): "a migration: the served "
    "podcast insights whose flags it restamps",
    ("upgrade/migrations/m0087_unquoted_insights_not_surfaceable.py", "<module>"): "a migration: "
    "the served podcast insights with no quote whose flags it restamps",
    ("upgrade/migrations/m0077_summaries_from_unparsed_replies.py", "make_reply_snapshot"): "a "
    "migration's snapshot: it keeps only replies of served items",
    ("upgrade/migrations/m0078_news_items_source_title.py", "_selected"): "a migration: it "
    "rewrites served and unserved items alike and counts the served",
    ("upgrade/migrations/m0078_news_items_source_title.py", "apply_rows"): "a migration: the "
    "count of served items it wrote",
    ("upgrade/migrations/m0078_news_items_source_title.py", "verify_rows"): "a migration: the "
    "served items merge_source reads, newest first",
    ("upgrade/migrations/m0080_host_names_guarded.py", "_pending_voices"): "a migration: its "
    "list's episodes, resolved to served items",
}


def _reads(path: Path) -> list[tuple[str, int]]:
    """Each read of ``served`` in ``path``: its enclosing function's name and line."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[tuple[str, int]] = []
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}

    def visit(node: ast.AST, scope: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = node.name
        hit = False
        if isinstance(node, ast.Attribute) and node.attr == "served" and id(node) not in calls:
            hit = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            hit = bool(_SQL.search(node.value)) and not node.value.lstrip().startswith(
                ("content_items.served is", "``")
            )
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            hit = node.slice.value == "served"
        if hit:
            found.append((scope, getattr(node, "lineno", 0)))
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, "<module>")
    return found


def _all_reads() -> dict[tuple[str, str], list[int]]:
    out: dict[tuple[str, str], list[int]] = {}
    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).as_posix()
        if rel.startswith("db/migrations_corpus/"):
            continue
        for scope, line in _reads(path):
            out.setdefault((rel, scope), []).append(line)
    return out


def test_every_read_of_served_goes_through_the_rule_or_says_why_not() -> None:
    unlisted = {k: v for k, v in _all_reads().items() if k not in ALLOWED}
    assert not unlisted, (
        "Reads of content_items.served outside graph._served(c, viewer) (RFC-138 §3); use the "
        f"rule, or list the read in ALLOWED with why it is not a viewer's: {unlisted}"
    )


def test_the_allowed_list_names_only_reads_that_exist() -> None:
    stale = set(ALLOWED) - set(_all_reads())
    assert not stale, f"ALLOWED names reads that no longer exist: {sorted(stale)}"


def test_the_scan_sees_each_shape_of_read(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    sample.write_text(
        "def column(t):\n    return t.c.served == 1\n"
        "def raw():\n    return 'SELECT 1 FROM content_items i WHERE i.served = 1'\n"
        "def row(r):\n    return r['served']\n"
        "def raw_in():\n    return 'SELECT 1 FROM content_items WHERE served IN (1)'\n"
        "def raw_bare():\n    return 'SELECT 1 FROM content_items i WHERE i.served AND x'\n"
        "def raw_not():\n    return 'SELECT 1 FROM content_items WHERE NOT served'\n"
        "def not_a_read(pub, host):\n    return pub.served(host)\n",
        encoding="utf-8",
    )
    assert [scope for scope, _ in _reads(sample)] == [
        "column",
        "raw",
        "row",
        "raw_in",
        "raw_bare",
        "raw_not",
    ]
