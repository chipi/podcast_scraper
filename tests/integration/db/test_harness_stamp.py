"""The harness imports a corpus again when its stamp moves (``tests._corpus_rows._stamp``), and an
import gives every item a new id. What tests write into a fixture corpus at run time must not move
it: on 2026-12-09 the app-validation index build on one xdist worker wrote ``search/lance_index``
while another worker built a scoped graph, the corpus was imported again between that graph's scope
read and its catalog read, and the subject's node was missing (main 4de5cc75c and 25eaeb24a)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._corpus_rows import _stamp

pytestmark = [pytest.mark.integration]


def _corpus(root: Path) -> Path:
    (root / "feeds" / "f").mkdir(parents=True)
    (root / "feeds" / "f" / "e.metadata.json").write_text("{}", encoding="utf-8")
    (root / "search").mkdir()
    (root / "search" / "topic_clusters.json").write_text("{}", encoding="utf-8")
    (root / ".viewer").mkdir()
    (root / ".viewer" / "enrichment_health.json").write_text("{}", encoding="utf-8")
    (root / "enrichments").mkdir()
    (root / "enrichments" / "person_web_cache.json").write_text("{}", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "written",
    [
        "search/lance_index/search_chunks.lance/data.bin",
        "search/metadata.json",
        "search/interest_index.json",
        "search/episode_fingerprints.json",
        ".app/users/u.json",
        ".viewer/jobs.jsonl",
        ".viewer/jobs.jsonl.lock",
        # The index build's writer lock (9b417d98b): on 2026-12-11 it moved the stamp under
        # Player's re-anchor test, whose batch read then found none of the old item ids.
        "search/.index-write.lock",
        "search/query_log.jsonl",
        "users/u1/listen.jsonl",
        "upgrade_ledger.json.lock",
        "enrichments/topic_theme_clusters.delta_cursor.json",
        "enrichments/news_connection.vectors_cache.json",
    ],
)
def test_a_runtime_output_written_into_the_corpus_does_not_move_the_stamp(
    tmp_path: Path, written: str
) -> None:
    root = _corpus(tmp_path)
    before = _stamp(root)
    (root / written).parent.mkdir(parents=True, exist_ok=True)
    (root / written).write_text("x", encoding="utf-8")
    assert _stamp(root) == before


@pytest.mark.parametrize(
    "edited",
    [
        "feeds/f/e.metadata.json",
        "search/topic_clusters.json",
        ".viewer/enrichment_health.json",
        # An enricher's output the importer reads (``corpus_enrichments``): only its delta cursor
        # and vectors cache are skipped, not every file named like a cache.
        "enrichments/person_web_cache.json",
    ],
)
def test_an_edit_to_what_the_import_reads_moves_the_stamp(tmp_path: Path, edited: str) -> None:
    root = _corpus(tmp_path)
    before = _stamp(root)
    (root / edited).write_text('{"changed": true}', encoding="utf-8")
    assert _stamp(root) != before
