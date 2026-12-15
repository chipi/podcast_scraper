"""The harness imports a corpus again when its stamp moves (``tests._corpus_rows._stamp``), and an
import gives every item a new id. What tests write into a fixture corpus at run time must not move
it: on 2026-12-09 the app-validation index build on one xdist worker wrote ``search/lance_index``
while another worker built a scoped graph, the corpus was imported again between that graph's scope
read and its catalog read, and the subject's node was missing (main 4de5cc75c and 25eaeb24a)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

import tests._corpus_rows as harness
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


# A checked-in fixture corpus is stamped once a session (2026-12-15): Player's capability audit
# made 2,863 catalog token reads in one measure(), and re-walking the corpus tree on each took 607
# of its 629 profiled seconds. A tmp_path corpus is still walked on every read.


def _walks(monkeypatch: pytest.MonkeyPatch) -> list:
    walked: list = []
    real = harness._files

    def counted(root: Path) -> harness.Files:
        walked.append(Path(root))
        return real(root)

    monkeypatch.setattr(harness, "_files", counted)
    monkeypatch.setattr(harness, "_FIXTURE_STAMPS", {})
    monkeypatch.setattr(harness, "_FIXTURE_FILES", {})
    return walked


def test_a_second_read_of_an_unchanged_fixture_root_does_not_walk_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walked = _walks(monkeypatch)
    root = _corpus(tmp_path / "tests" / "fixtures" / "corpus")
    first = harness._session_stamp(root)
    assert harness._session_stamp(root) == first
    assert len(walked) == 1


def test_a_corpus_outside_the_fixtures_is_walked_on_every_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walked = _walks(monkeypatch)
    root = _corpus(tmp_path / "corpus")
    harness._session_stamp(root)
    (root / "feeds" / "f" / "e.metadata.json").write_text('{"changed": true}', encoding="utf-8")
    harness._session_stamp(root)
    assert len(walked) == 2


def test_a_write_into_a_fixture_root_fails_the_session_naming_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _walks(monkeypatch)
    root = _corpus(tmp_path / "tests" / "fixtures" / "corpus")
    harness._session_stamp(root)
    harness._check_fixture_roots()
    (root / "feeds" / "f" / "e.metadata.json").write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(AssertionError, match=re.escape(str(root.resolve()))):
        harness._check_fixture_roots()


def test_the_failure_names_each_added_removed_and_changed_file_with_size_and_mtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Player's CI (2026-12-16, workers gw0 and gw3) failed with the root alone, so nobody could
    tell which file moved or which test moved it."""
    _walks(monkeypatch)
    root = _corpus(tmp_path / "tests" / "fixtures" / "corpus")
    gone = root / "search" / "topic_clusters.json"
    gone_size, gone_mtime = gone.stat().st_size, gone.stat().st_mtime_ns
    harness._session_stamp(root)
    edited = root / "feeds" / "f" / "e.metadata.json"
    edited.write_text('{"changed": true}', encoding="utf-8")
    os.utime(edited, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    (root / "feeds" / "f" / "new.gi.json").write_text("{}", encoding="utf-8")
    gone.unlink()
    with pytest.raises(AssertionError) as raised:
        harness._check_fixture_roots()
    message = str(raised.value)
    new = root / "feeds" / "f" / "new.gi.json"
    assert f"added feeds/f/new.gi.json (2 bytes, mtime {new.stat().st_mtime_ns})" in message
    assert f"removed search/topic_clusters.json ({gone_size} bytes, mtime {gone_mtime})" in message
    assert "changed feeds/f/e.metadata.json (2 -> 17 bytes, mtime " in message
    assert "-> 1700000000000000000)" in message
