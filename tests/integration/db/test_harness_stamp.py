"""The harness imports a corpus again when its stamp moves (``tests._corpus_rows._stamp``), and an
import gives every item a new id. What tests write into a fixture corpus at run time must not move
it: on 2026-12-09 the app-validation index build on one xdist worker wrote ``search/lance_index``
while another worker built a scoped graph, the corpus was imported again between that graph's scope
read and its catalog read, and the subject's node was missing (main 4de5cc75c and 25eaeb24a)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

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
# of its 629 profiled seconds. A tmp_path corpus is walked again while a directory in it is newer
# than the racy window (``_RACY_NS``), as one just written is, and after one of them moved.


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


# A check of a tmp_path corpus walked its whole tree: 30 walks of a 714-file copy in one test of
# test_cluster_cards_news (2027-01-01), 3.3 of its 10.9 profiled seconds in the harness, for three
# imports. A check now stats the files the last walk found, and lists the tree again only when a
# directory moved (an entry added or removed) or is newer than the racy window.


def _settled(root: Path) -> Path:
    """Every directory dated a minute back, older than the racy window, as a corpus copied in a
    fixture is by the test's later reads."""
    old = time.time_ns() - 60_000_000_000
    for directory in [root, *(p for p in root.rglob("*") if p.is_dir())]:
        os.utime(directory, ns=(old, old))
    return root


def test_a_check_of_an_unchanged_corpus_lists_no_directory_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walked = _walks(monkeypatch)
    root = _settled(_corpus(tmp_path / "corpus"))
    first = _stamp(root)
    assert [_stamp(root) for _ in range(5)] == [first] * 5
    assert len(walked) == 1


def _add(root: Path) -> None:
    (root / "feeds" / "f" / "new.gi.json").write_text("{}", encoding="utf-8")


def _remove(root: Path) -> None:
    (root / "search" / "topic_clusters.json").unlink()


def _edit(root: Path) -> None:
    (root / "feeds" / "f" / "e.metadata.json").write_text('{"changed": true}', encoding="utf-8")


def _edit_same_size(root: Path) -> None:
    path = root / "feeds" / "f" / "e.metadata.json"
    mtime = path.stat().st_mtime_ns
    path.write_text("[]", encoding="utf-8")
    os.utime(path, ns=(mtime + 1, mtime + 1))


def _add_directory(root: Path) -> None:
    (root / "feeds" / "g").mkdir()
    (root / "feeds" / "g" / "e.metadata.json").write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("change", [_add, _remove, _edit, _edit_same_size, _add_directory])
def test_a_check_of_a_settled_corpus_sees_each_change_to_what_the_import_reads(
    tmp_path: Path, change: Any
) -> None:
    root = _settled(_corpus(tmp_path / "corpus"))
    before = _stamp(root)
    change(root)
    assert _stamp(root) != before


def test_a_root_that_is_no_directory_has_no_files_until_it_is_written(tmp_path: Path) -> None:
    """Search tests name a root that does not exist (``/c``): the pathlib walk found no files."""
    root = tmp_path / "corpus"
    assert harness._files(root) == {}
    assert _stamp(root) == _stamp(root)
    _corpus(root)
    assert set(harness._files(root)) >= {"feeds/f/e.metadata.json"}


def test_a_file_added_in_the_clock_tick_of_the_walk_is_still_seen(tmp_path: Path) -> None:
    """A directory's mtime comes from a coarse clock, so an entry added in the tick the walk read it
    in can leave it unchanged: stood in for by dating the directory back to the value read."""
    root = _corpus(tmp_path / "corpus")
    feeds = root / "feeds" / "f"
    mtime = feeds.stat().st_mtime_ns
    before = _stamp(root)
    (feeds / "new.gi.json").write_text("{}", encoding="utf-8")
    os.utime(feeds, ns=(mtime, mtime))
    assert _stamp(root) != before
