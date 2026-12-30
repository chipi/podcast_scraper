"""The #1656 fingerprint module's failure discipline: every error path degrades to a no-op.

A money-saving gate that can break ingestion costs more than it saves, so the module's contract
is that IO errors, garbage inputs and missing roots all resolve to "no duplicate found" (or a
silent skip on the write side) with at most a warning. These tests pin each of those branches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest

from podcast_scraper.db import audio_fingerprints as fingerprint_rows
from podcast_scraper.utils import audio_fingerprint
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import over_rows  # noqa: F401

pytestmark = [pytest.mark.unit]

FEED = "https://feeds.example/edges.xml"


@pytest.fixture(autouse=True)
def _clean_pending():
    audio_fingerprint.reset_pending_for_tests()
    fingerprint_rows._HELD.clear()
    yield
    audio_fingerprint.reset_pending_for_tests()
    fingerprint_rows._HELD.clear()


@pytest.fixture
def rows(over_rows: None) -> Iterator[None]:  # noqa: F811
    fingerprint_rows.OUTCOMES.clear()
    yield
    fingerprint_rows.OUTCOMES.clear()


def _sync(directory: Path, guid: str) -> None:
    """The episode's rows, as its sync writes them: the fingerprint the gate held for the feed
    becomes a row, and a later copy's skip can be recorded against it."""
    from podcast_scraper.db.corpus_writer import sync_episode
    from podcast_scraper.workflow.metadata_generation import generate_feed_id

    doc = {
        "feed": {"feed_id": generate_feed_id(FEED), "title": "A show", "language": "en"},
        "episode": {
            "episode_id": f"episode:{guid}",
            "guid": guid,
            "title": "E",
            "language": "en",
            "published_date": "2026-11-20T08:00:00+00:00",
        },
    }
    meta = directory / f"{guid}.metadata.json"
    meta.write_text(json.dumps(doc), encoding="utf-8")
    transcript = directory / "transcript.txt"
    transcript.write_text("Hello.\n", encoding="utf-8")
    assert sync_episode(meta, transcript) == "written"


def test_sha256_of_a_missing_file_is_none_not_an_exception(tmp_path: Path) -> None:
    assert audio_fingerprint.sha256_file(str(tmp_path / "gone.mp3")) is None


def test_eligibility_of_a_missing_file_is_false_not_an_exception(tmp_path: Path) -> None:
    assert audio_fingerprint.eligible_for_fingerprint(str(tmp_path / "gone.mp3")) is False


def test_a_corrupt_index_reads_as_empty_and_does_not_block(tmp_path: Path) -> None:
    index = tmp_path / audio_fingerprint.INDEX_RELPATH
    index.parent.mkdir(parents=True)
    index.write_text("{not json", encoding="utf-8")
    assert audio_fingerprint.duplicate_of(str(tmp_path), "d" * 64, "guid-a") is None


def test_record_refuses_garbage_without_touching_disk(tmp_path: Path) -> None:
    for digest in (None, "", 12345):
        audio_fingerprint.record(
            str(tmp_path), digest, identity="guid-a", episode_title="Ep"  # type: ignore[arg-type]
        )
    audio_fingerprint.record(None, "d" * 64, identity="guid-a")
    audio_fingerprint.record(str(tmp_path), "d" * 64, identity=None)
    assert not (tmp_path / audio_fingerprint.INDEX_RELPATH).exists()


def test_rootless_lookup_and_claim_are_inert() -> None:
    assert audio_fingerprint.duplicate_of(None, "d" * 64, "guid-a") is None
    audio_fingerprint.claim(None, "d" * 64, "guid-a")  # must not raise or leak state
    assert audio_fingerprint.duplicate_of(None, "d" * 64, "guid-b") is None


def test_claims_do_not_leak_across_corpora(tmp_path: Path) -> None:
    """The e2e-caught defect, pinned at module level: a claim is per-corpus, not per-process."""
    root_a, root_b = str(tmp_path / "a"), str(tmp_path / "b")
    audio_fingerprint.claim(root_a, "d" * 64, "guid-a")
    assert (
        audio_fingerprint.duplicate_of(root_b, "d" * 64, "guid-b") is None
    ), "a digest claimed for one corpus starved another corpus of its job"
    hit = audio_fingerprint.duplicate_of(root_a, "d" * 64, "guid-b")
    assert hit is not None and hit["in_flight"] is True


def test_record_then_lookup_round_trip_and_pending_release(tmp_path: Path, rows: None) -> None:
    root = str(tmp_path)
    audio_fingerprint.claim(root, "d" * 64, "guid-a")
    audio_fingerprint.record(
        root,
        "d" * 64,
        identity="guid-a",
        feed_id=FEED,
        episode_title="Ep",
        transcript_path="t/0001.txt",
    )
    # The pending claim was released on record; the held fingerprint answers until the episode's
    # sync writes it, then its row does.
    held = audio_fingerprint.duplicate_of(root, "d" * 64, "guid-b", feed_url=FEED)
    assert held is not None and held["identity"] == "guid-a" and held["in_flight"] is True
    _sync(tmp_path, "guid-a")
    hit = audio_fingerprint.duplicate_of(root, "d" * 64, "guid-b", feed_url=FEED)
    assert hit is not None and hit["identity"] == "guid-a" and "in_flight" not in hit
    assert hit["transcript_path"] == "t/0001.txt"
    assert audio_fingerprint.duplicate_of(root, "d" * 64, "guid-a", feed_url=FEED) is None


def test_duplicate_records_are_inert_without_a_root_or_an_original(tmp_path: Path) -> None:
    audio_fingerprint.record_duplicate(None, "d" * 64, "guid-b")
    audio_fingerprint.record_duplicate(str(tmp_path), "d" * 64, "guid-b")
    assert not (tmp_path / audio_fingerprint.INDEX_RELPATH).exists()
    assert audio_fingerprint.known_duplicate_identities(None) == set()


def test_a_duplicate_is_recorded_once(tmp_path: Path, rows: None) -> None:
    root = str(tmp_path)
    audio_fingerprint.record(root, "d" * 64, identity="guid-a", feed_id=FEED)
    _sync(tmp_path, "guid-a")
    audio_fingerprint.record_duplicate(root, "d" * 64, "guid-b", feed_url=FEED)
    audio_fingerprint.record_duplicate(root, "d" * 64, "guid-b", feed_url=FEED)
    assert audio_fingerprint.known_duplicate_identities(root, feed_url=FEED) == {"guid-b"}
    assert fingerprint_rows.OUTCOMES["recorded"] == 1
    assert fingerprint_rows.OUTCOMES["listed"] == 1


def test_a_feed_with_no_url_warns_and_the_gate_finds_nothing(tmp_path: Path, caplog) -> None:
    root = str(tmp_path)
    caplog.set_level("WARNING")
    audio_fingerprint.record(root, "d" * 64, identity="guid-a")
    audio_fingerprint.record_duplicate(root, "d" * 64, "guid-b")
    assert audio_fingerprint.duplicate_of(root, "d" * 64, "guid-b") is None
    assert audio_fingerprint.known_duplicate_identities(root) == set()
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert msgs.count("the gate was given no feed URL") == 4


def test_row_failures_warn_and_never_raise(tmp_path: Path, monkeypatch, caplog) -> None:
    root = str(tmp_path)

    def _boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(fingerprint_rows, "hold", _boom)
    monkeypatch.setattr(fingerprint_rows, "gate_record_duplicate", _boom)
    monkeypatch.setattr(fingerprint_rows, "gate_known_duplicates", _boom)
    caplog.set_level("WARNING")
    audio_fingerprint.record(root, "d" * 64, identity="guid-a", feed_id=FEED)
    audio_fingerprint.record_duplicate(root, "d" * 64, "guid-b", feed_url=FEED)

    assert audio_fingerprint.known_duplicate_identities(root, feed_url=FEED) == set()
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "failed to hold ddd" in msgs and "failed to record duplicate ddd" in msgs
    assert "row read of skipped copies failed" in msgs
