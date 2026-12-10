"""The corpus root's corpus-wide documents as ``corpus_meta`` rows, and their read
(db.importers.corpus_meta, intents.corpus_meta_values)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.importers.corpus_meta import import_corpus_meta
from podcast_scraper.publishers import Registry
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_intents import _statements

INTERESTS = {"version": 1, "topics": {"topic:ai": ["person:ann"]}}
MANIFEST = {"produced_by": "podcast_scraper 3.0"}


def _root(tmp_path: Path) -> Path:
    (tmp_path / "search").mkdir()
    (tmp_path / "search" / "interest_index.json").write_text(json.dumps(INTERESTS), "utf-8")
    (tmp_path / "corpus_manifest.json").write_text(json.dumps(MANIFEST), "utf-8")
    (tmp_path / "search" / "metadata.json").write_text("{}", "utf-8")
    return tmp_path


def test_each_corpus_wide_document_is_its_keys_row_and_reads_back_in_one_statement(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    written = import_corpus_meta(conn, _root(tmp_path))
    assert (sorted(written.keys), written.refused) == (["corpus_manifest", "interest_index"], [])
    with _statements(conn) as seen:
        found = intents.corpus_meta_values(conn, ["interest_index", "corpus_manifest", "absent"])
    assert len(seen) == 1
    assert {k: v["value"] for k, v in found.items()} == {
        "interest_index": INTERESTS,
        "corpus_manifest": MANIFEST,
    }
    assert found["interest_index"]["updated_at"] is not None
    assert "search_index" not in intents.corpus_meta_values(conn, ["search_index"])
    assert intents.corpus_meta_values(conn, []) == {}
    conn.rollback()


def test_the_naming_coverage_hooks_file_is_imported_from_where_the_hook_writes_it(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Common's naming-coverage hook (its quality stage) writes ``SNAPSHOT_RELPATH``,
    ``.podcast_scraper/naming_coverage.json``, as every prod snapshot holds it; the importer read
    the corpus root's and wrote no row."""
    coverage = {"episodes": 3, "named": 2}
    (tmp_path / ".podcast_scraper").mkdir()
    (tmp_path / ".podcast_scraper" / "naming_coverage.json").write_text(
        json.dumps(coverage), "utf-8"
    )
    written = import_corpus_meta(conn, tmp_path)
    assert (written.keys, written.refused) == (["naming_coverage"], [])
    found = intents.corpus_meta_values(conn, ["naming_coverage"])
    assert found["naming_coverage"]["value"] == coverage
    conn.rollback()


def test_an_equal_document_is_left_and_a_changed_or_unreadable_one_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    root = _root(tmp_path)
    import_corpus_meta(conn, root)
    assert import_corpus_meta(conn, root).keys == []
    (root / "corpus_manifest.json").write_text(json.dumps({"produced_by": "x"}), "utf-8")
    (root / "search" / "interest_index.json").write_text("{not json", "utf-8")
    again = import_corpus_meta(conn, root)
    reasons = dict(again.refused)
    assert "already holds another value" in reasons["corpus_manifest.json"]
    assert "not JSON" in reasons["search/interest_index.json"]
    kept = intents.corpus_meta_values(conn, ["corpus_manifest"])["corpus_manifest"]["value"]
    assert kept == MANIFEST
    conn.rollback()


def test_the_corpus_import_writes_them_and_counts_them(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    root = _root(tmp_path)
    run = root / "feeds" / "rss_example" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True)
    (run / "0001 - One.metadata.json").write_text(json.dumps(_episode()), "utf-8")
    report = import_corpus(conn, root, registry=Registry(publishers=()), unlisted="review")
    assert (report.meta_keys, report.refused) == (2, [])
    conn.rollback()


def test_a_key_of_json_null_is_written_once_and_an_equal_import_is_no_change(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``value == None`` compiled to ``IS NULL`` and refused the key's own row (fable review,
    2026-11-30)."""
    root = _root(tmp_path)
    (root / "overrides.json").write_text("null", "utf-8")
    assert "overrides" in import_corpus_meta(conn, root).keys
    again = import_corpus_meta(conn, root)
    assert (again.keys, again.refused) == ([], [])
    conn.rollback()


def test_a_corpus_import_moves_the_revision_when_it_imported_items(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """An item's KG rows are replaced on every import, so an equal item row can carry new nodes;
    the KG index is cached on the catalog token, which reads the revision (fable review of
    #2713, 2026-11-30)."""
    from sqlalchemy import select

    from podcast_scraper.db.schema import corpus_revision

    def revision() -> int:
        return int(conn.execute(select(corpus_revision.c.revision)).scalar_one())

    run = tmp_path / "feeds" / "rss_example" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True)
    (run / "0001 - One.metadata.json").write_text(json.dumps(_episode()), "utf-8")
    import_corpus(conn, tmp_path, registry=Registry(publishers=()), unlisted="review")
    before = revision()
    again = import_corpus(conn, tmp_path, registry=Registry(publishers=()), unlisted="review")
    assert again.items == 1 and revision() > before
    conn.rollback()


@pytest.mark.parametrize("text", ['{"a": NaN}', '{"a": -Infinity}', '{"a": "x\\u0000"}'])
def test_a_value_jsonb_cannot_hold_is_refused_and_the_other_keys_are_written(
    conn: Connection, tmp_path: Path, text: str  # noqa: F811
) -> None:
    root = _root(tmp_path)
    (root / "overrides.json").write_text(text, "utf-8")
    written = import_corpus_meta(conn, root)
    assert sorted(written.keys) == ["corpus_manifest", "interest_index"]
    assert [r for r, _ in written.refused] == ["overrides.json"]
    assert "JSONB cannot hold it" in written.refused[0][1]
    assert set(intents.corpus_meta_values(conn, ["corpus_manifest", "overrides"])) == {
        "corpus_manifest"
    }
    conn.rollback()


def test_a_float_postgres_returns_as_an_integer_is_not_a_change(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    root = _root(tmp_path)
    (root / "overrides.json").write_text(json.dumps({"big": 1e23}), "utf-8")
    import_corpus_meta(conn, root)
    again = import_corpus_meta(conn, root)
    assert (again.keys, again.refused) == ([], [])
    conn.rollback()


def test_the_time_maps_are_not_a_corpus_meta_key(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    root = _root(tmp_path)
    (root / "audio_time_maps.json").write_text("{}", "utf-8")
    assert "audio_time_maps" not in import_corpus_meta(conn, root).keys
    conn.rollback()


def test_a_written_key_moves_the_corpus_revision_and_an_equal_one_does_not(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The catalog token reads the revision, so the Player caches the interest index on it
    instead of reading the value per request (player, G7, 2026-11-30)."""
    from sqlalchemy import select

    from podcast_scraper.db.schema import corpus_revision

    def revision() -> int:
        return int(conn.execute(select(corpus_revision.c.revision)).scalar_one())

    root = _root(tmp_path)
    before = revision()
    import_corpus_meta(conn, root)
    after = revision()
    assert after > before
    import_corpus_meta(conn, root)
    assert revision() == after
    conn.rollback()
