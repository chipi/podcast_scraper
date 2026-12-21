"""A stage's transcript write reaches the stored rows through the register, and a file no stage
wrote does not (``workflow.transcript_writes``, ``metadata_generation._sync_corpus_rows``).

Under rows a stored item's transcript document is replaced only from a file its run wrote. Each
test stores an item, leaves its files different from its rows (as a rows migration does), runs one
stage's real writer, then the pipeline's own sync: the file the stage wrote is in the rows, the
file it did not write is not."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast, Iterator, Optional
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper import config
from podcast_scraper.cleaning import PatternBasedCleaner
from podcast_scraper.db import corpus_writer, leases
from podcast_scraper.db.corpus_writer import sync_episode
from podcast_scraper.db.importers.corpus_documents import served_document, TRANSCRIPT
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS, normalize_url
from podcast_scraper.models.entities import TranscriptionJob
from podcast_scraper.translation.artifacts import _swap_in_translation
from podcast_scraper.workflow import episode_processor as ep, metadata_generation, transcript_writes
from tests.unit.podcast_scraper.db import test_corpus_writer as writer_tests, test_db_corpus

# The fixtures and helpers of the writer's own tests, under their names.
pipeline_db = writer_tests.pipeline_db
conn = test_db_corpus.conn
url = test_db_corpus.url
BASE = writer_tests.BASE
_doc = writer_tests._doc
_metadata = writer_tests._metadata
_row = writer_tests._row

ITEM = "item:tx"


@pytest.fixture(autouse=True)
def _empty_register() -> Iterator[None]:
    transcript_writes._REGISTER.clear()
    yield
    transcript_writes._REGISTER.clear()


def _plain(path: Path, body: str) -> Path:
    """A write no stage made: the file changes and the register does not hear of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body.encode("utf-8"))
    return path


def _digest(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _served(db: Connection, variant: str) -> Optional[str]:
    """The body digest of the item's served transcript document of ``variant``."""
    db.rollback()
    item_id = _row(db, "content_items", ITEM)["item_id"]
    found = served_document(db, item_id, TRANSCRIPT, variant)
    return None if found is None else found[2]


def _stored(
    db: Connection, root: Path, files: dict[str, str], language: str = "en"
) -> tuple[Path, Path]:
    """The item stored from ``files`` (variant tail -> body) in ``root/transcripts``; its metadata
    and its transcript path."""
    meta = _metadata(root, ITEM, _doc(ITEM, language=language))
    for tail, body in files.items():
        _plain(root / "transcripts" / f"{BASE}{tail}", body)
    transcript = root / "transcripts" / f"{BASE}.txt"
    assert sync_episode(meta, transcript) == "written"
    db.rollback()
    return meta, transcript


def _sync(meta: Path, root: Path, stage: str) -> str:
    return metadata_generation._sync_corpus_rows(
        str(meta), str(root), f"transcripts/{BASE}.txt", stage
    )


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")


def test_retranscript_reaches_the_rows_and_a_cleaned_file_it_did_not_write_does_not(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meta, txt = _stored(conn, tmp_path, {".txt": "old text\n", ".cleaned.txt": "cleaned v1\n"})
    _plain(txt.with_name(f"{BASE}.cleaned.txt"), "cleaned v2, never synced\n")
    vtt = (
        "WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n<v Joe Wiesenthal>Hello and welcome.\n\n"
        "00:00:04.000 --> 00:00:08.000\n<v Tracy Alloway>And I'm Tracy.\n"
    )
    monkeypatch.setattr(ep, "_fetch_transcript_content", lambda *_: (vtt.encode(), "text/vtt"))
    monkeypatch.setattr(ep, "_speaker_reprocess", lambda *a, **k: (True, "p", 2))
    episode = SimpleNamespace(
        idx=1,
        on_disk_transcript=str(txt),
        on_disk_transcript_urls=[{"url": "https://ex.com/t.vtt", "type": "text/vtt"}],
        title="Episode",
    )
    # Stand-ins carrying only what the retranscript path reads, as its own tests pass them.
    job = cast(TranscriptionJob, SimpleNamespace(idx=1, episode=episode))
    cfg = cast(config.Config, SimpleNamespace())

    done = ep._refetch_and_reparse_transcript(job, cfg, None, str(tmp_path), None, None)
    assert done == (True, "p", 2)
    new_body = txt.read_text(encoding="utf-8")
    assert new_body != "old text\n"

    assert _sync(meta, tmp_path, "retranscript_only") == "replaced"
    assert _served(conn, "raw") == _digest(new_body)
    assert _served(conn, "cleaned") == _digest("cleaned v1\n")


def test_relabel_reaches_the_rows_through_the_raw_and_the_cleaned_file_it_wrote(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
) -> None:
    meta, txt = _stored(
        conn,
        tmp_path,
        {
            ".txt": "SPEAKER_00: Hello.\nSPEAKER_01: Hi.\n",
            ".cleaned.txt": "SPEAKER_00: Hello.\nSPEAKER_01: Hi.\n",
            ".adfree.txt": "SPEAKER_00: Hello.\nSPEAKER_01: Hi.\n",
        },
    )
    _plain(txt.with_name(f"{BASE}.adfree.txt"), "adfree v2, never synced\n")
    old = [{"speaker_label": "SPEAKER_00"}, {"speaker_label": "SPEAKER_01"}]
    new = [{"speaker_label": "Joe Wiesenthal"}, {"speaker_label": "Tracy Alloway"}]
    relabelled = "Joe Wiesenthal: Hello.\nTracy Alloway: Hi.\n"
    # The speaker stage (a separate package) rewrites the raw file through the same helper.
    transcript_writes.write_transcript_text(txt, relabelled)
    ep._relabel_cleaned_transcript(txt, old, new, 1)
    assert txt.with_name(f"{BASE}.cleaned.txt").read_text(encoding="utf-8") == relabelled

    _sync(meta, tmp_path, "relabel_only")
    assert _served(conn, "raw") == _digest(relabelled)
    assert _served(conn, "cleaned") == _digest(relabelled)
    assert _served(conn, "adfree") == _digest("SPEAKER_00: Hello.\nSPEAKER_01: Hi.\n")


def test_the_translation_swap_reaches_the_rows_and_a_cleaned_file_it_did_not_write_does_not(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
) -> None:
    meta, txt = _stored(
        conn, tmp_path, {".txt": "Hola, v1.\n", ".cleaned.txt": "Hola limpio, v1.\n"}, "es"
    )
    # This run's ASR wrote the source; the swap carries its mark onto the tagged name.
    transcript_writes.write_transcript_text(txt, "Hola, v2.\n")
    _plain(txt.with_name(f"{BASE}.cleaned.txt"), "Hola limpio, v2, never synced.\n")
    english = "Hello, in English.\n"

    swapped = _swap_in_translation(
        f"transcripts/{BASE}.txt",
        str(tmp_path),
        "es",
        target_text=english,
        target_segments=[],
        unit_count=1,
    )
    assert swapped == f"transcripts/{BASE}.txt"
    _plain(
        txt.with_name(f"{BASE}.translation.json"),
        json.dumps({"status": "complete", "units": [{"unit_id": "u1"}]}),
    )

    assert _sync(meta, tmp_path, "translate") == "replaced"
    assert _served(conn, "raw") == _digest("Hola, v2.\n")
    assert _served(conn, "en") == _digest(english)
    assert _served(conn, "cleaned") == _digest("Hola limpio, v1.\n")


def test_the_ad_cut_reaches_the_rows_and_a_raw_file_it_did_not_write_does_not(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
) -> None:
    meta, txt = _stored(conn, tmp_path, {".txt": "Hello. Buy now.\n", ".adfree.txt": "Hello.\n"})
    _plain(txt, "Hello. Buy now, v2, never synced.\n")
    # The ad cut (a separate package) writes the ad-free base through the same helper.
    transcript_writes.write_transcript_text(txt.with_name(f"{BASE}.adfree.txt"), "Hello again.\n")

    _sync(meta, tmp_path, "adfree")
    assert _served(conn, "adfree") == _digest("Hello again.\n")
    assert _served(conn, "raw") == _digest("Hello. Buy now.\n")


def test_cleaning_reaches_the_rows_and_a_raw_file_it_did_not_write_does_not(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
) -> None:
    spoken = "This is a test transcript about trails and rivers. " * 6
    meta, txt = _stored(conn, tmp_path, {".txt": spoken, ".cleaned.txt": "cleaned v1\n"})
    _plain(txt, spoken + "A line added to the file only.\n")
    cfg = config.Config(
        rss="https://example.com/feed.xml",
        generate_summaries=True,
        generate_metadata=True,
        summary_provider="transformers",
        save_cleaned_transcript=True,
    )
    provider = Mock()
    provider.summarize.return_value = {
        "summary": '{"title": "T", "bullets": ["One", "Two", "Three"]}',
        "summary_short": None,
        "metadata": {"model": "test-model"},
    }
    provider.cleaning_processor = PatternBasedCleaner()

    metadata_generation._generate_episode_summary(
        f"transcripts/{BASE}.txt", str(tmp_path), cfg, 1, summary_provider=provider
    )
    cleaned = txt.with_name(f"{BASE}.cleaned.txt").read_text(encoding="utf-8")
    assert cleaned != "cleaned v1\n"

    _sync(meta, tmp_path, "summarize")
    assert _served(conn, "cleaned") == _digest(cleaned)
    assert _served(conn, "raw") == _digest(spoken)


def test_a_deferred_sync_keeps_the_transcripts_its_run_wrote(
    pipeline_db: None,
    conn: Connection,
    url: str,
    rows: None,
    tmp_path: Path,
) -> None:
    meta, txt = _stored(conn, tmp_path, {".txt": "old\n"})
    transcript_writes.write_transcript_text(txt, "new\n")
    other = create_engine(normalize_url(url))
    leases.acquire(other, [leases.LeaseRequest(leases.CORPUS, leases.EXCLUSIVE)], "migrate:t")
    try:
        assert _sync(meta, tmp_path, "relabel_only") == "lease_refused"
    finally:
        leases.release(other, "migrate:t")
        other.dispose()

    assert corpus_writer._DEFERRED[str(meta)][2] == (str(txt),)
    assert transcript_writes.written_transcripts(txt) == []
    assert corpus_writer.flush_deferred(str(tmp_path)) == 0
    assert _served(conn, "raw") == _digest("new\n")


def test_a_file_written_without_the_helper_never_reaches_the_rows(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
) -> None:
    """The failure the register closes: a stage that wrote ``.txt`` its own way."""
    meta, txt = _stored(conn, tmp_path, {".txt": "old\n"})
    _plain(txt, "rewritten by a stage that did not use the helper\n")

    _sync(meta, tmp_path, "relabel_only")

    assert _served(conn, "raw") == _digest("old\n")


@pytest.mark.parametrize("stage", ["relabel_only", "summarize", "retranscript_only", "adfree"])
def test_a_cleaned_document_a_rows_migration_deleted_does_not_come_back_from_its_file(
    pipeline_db: None,
    conn: Connection,
    rows: None,
    tmp_path: Path,
    stage: str,
) -> None:
    """Corpus change 0084's shape: the cleaned document is deleted from the rows while its raw,
    ad-free and cleaned files on disk stay byte-equal to what the rows held (6 of its 36 items on
    the rehearsal snapshot), so a sync's changed-file guard has nothing to refuse. A run that wrote
    none of them must not write the cleaned document back."""
    files = {".txt": "Raw words.\n", ".adfree.txt": "Ad-free words.\n", ".cleaned.txt": "Clean.\n"}
    meta, _ = _stored(conn, tmp_path, files)
    item_id = _row(conn, "content_items", ITEM)["item_id"]
    cleaned = served_document(conn, item_id, TRANSCRIPT, "cleaned")
    assert cleaned is not None
    conn.execute(text("DELETE FROM corpus.segments WHERE document_id = :d"), {"d": cleaned[0]})
    conn.execute(text("DELETE FROM corpus.documents WHERE document_id = :d"), {"d": cleaned[0]})
    conn.commit()

    _sync(meta, tmp_path, stage)

    assert _served(conn, "cleaned") is None
    assert _served(conn, "raw") == _digest("Raw words.\n")
    assert _served(conn, "adfree") == _digest("Ad-free words.\n")
