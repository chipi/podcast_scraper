"""0084: the cleaned transcript documents of the listed items are deleted, on rows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, event, func, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db.corpus_rows import item_row
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    documents,
    evidence,
    insights,
    migration_receipts,
    podcast_ad_maps,
    podcast_word_timings,
    projection_builds,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0084_cleaned_documents_deleted as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    UndoRefused,
    VerifyFailed,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db import test_db_corpus
from tests.unit.podcast_scraper.db.test_corpus_rows import _news

url = test_db_corpus.url

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

SOURCE = "source:blog0000000000000000"
VARIANTS = ("raw", "adfree", "cleaned")
#: Segments per document.
SEGMENTS = 4
#: ``a``, ``b`` and ``c`` are listed; ``d`` has the same shape and is not.
KEYS = ["a", "b", "c", "d"]
LISTED = ["a", "b", "c"]


@dataclass
class World:
    """What ``_seed`` made: item natural ids, item ids and document ids by short name."""

    items: Dict[str, str]
    item_ids: Dict[str, int]
    docs: Dict[Tuple[str, str], int]


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:
    eng = create_engine(normalize_url(url))
    yield eng
    with eng.begin() as c:
        for table in reversed(corpus_metadata.sorted_tables):
            if table is corpus_revision:
                c.execute(corpus_revision.update().values(revision=0))
            else:
                c.execute(table.delete())
    eng.dispose()


@pytest.fixture
def migrator(engine: Engine) -> Iterator[Engine]:
    made = migrator_engine(worker_database_url())
    yield made
    made.dispose()


def _texts(key: str, variant: str) -> List[str]:
    return [f"{key} {variant} {seq}. " for seq in range(SEGMENTS)]


def _sha(key: str, variant: str) -> str:
    return hashlib.sha256("".join(_texts(key, variant)).encode("utf-8")).hexdigest()


def _seed(engine: Engine) -> World:
    """A source and an item per key, each with a raw, an adfree and a cleaned transcript of
    ``SEGMENTS`` unlabelled segments whose document's ``body_sha256`` is their joined text's."""
    world = World({}, {}, {})
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        for n, key in enumerate(KEYS, start=1):
            row = item_row(
                _news(
                    item_id=f"item:news_article:{n:04d}",
                    source_id=SOURCE,
                    url=f"https://blog.example/{n}",
                    serveable="none",
                )
            )
            item_id = c.execute(
                content_items.insert()
                .values(**row, source_id=source_id, source_attrs={})
                .returning(content_items.c.item_id)
            ).scalar_one()
            world.items[key], world.item_ids[key] = row["natural_id"], item_id
            for variant in VARIANTS:
                doc = c.execute(
                    documents.insert()
                    .values(
                        item_id=item_id,
                        kind="transcript",
                        variant=variant,
                        body_sha256=_sha(key, variant),
                    )
                    .returning(documents.c.document_id)
                ).scalar_one()
                world.docs[(key, variant)] = doc
                for seq, body in enumerate(_texts(key, variant)):
                    c.execute(
                        segments.insert().values(
                            item_id=item_id, document_id=doc, seq=seq, text=body
                        )
                    )
    return world


def _entries(w: World) -> List[Dict[str, str]]:
    return [{"item": w.items[k], "sha256": _sha(k, "cleaned")} for k in LISTED]


def _list(tmp_path: Path, entries: List[Dict[str, str]]) -> Path:
    path = tmp_path / "0084.json"
    doc = {"migration": m.MIGRATION_ID, "entries": entries}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _expected_of(path: Path) -> Dict[str, m.Expected]:
    return {
        item: m.Expected(sha, SEGMENTS) for item, sha in m.parse_list(path.read_bytes()).items()
    }


def _run(
    migrator: Engine, list_file: Path, expected: Optional[Dict[str, Any]] = None, **kw: Any
) -> Any:
    """Run 0084 with ``list_file`` as apply's list; verify's constants are the list's entries
    unless ``expected`` is given (the shipped constants name prod's items, not these)."""
    migration = m.CleanedDocumentsDeletedMigration()
    migration.list_file = list_file
    migration.expected = expected if expected is not None else _expected_of(list_file)
    return run_migration(migrator, migration, options={}, **kw)


def _rows(engine: Engine, table: Any, *order: Any) -> List[Tuple[Any, ...]]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(select(table).order_by(*order)).all()]


def _marker() -> Any:
    """``documents_retired``, looked up when a test runs: the table is corpus_0038's."""
    return corpus_metadata.tables["corpus.documents_retired"]


def _retired(engine: Engine) -> List[Tuple[Any, ...]]:
    """The marker rows without ``retired_at``, which a second apply sets again."""
    with engine.connect() as c:
        return [
            tuple(r)
            for r in c.execute(
                select(
                    _marker().c.item_id,
                    _marker().c.kind,
                    _marker().c.variant,
                    _marker().c.migration_id,
                ).order_by(_marker().c.item_id)
            ).all()
        ]


def _digest(engine: Engine) -> str:
    """One hash over every row of the three tables a delete or a stamp could touch."""
    parts = [
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq),
        _rows(engine, documents, documents.c.document_id),
        _rows(engine, content_items, content_items.c.item_id),
        _retired(engine),
    ]
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _receipts_by_table(engine: Engine) -> Dict[str, int]:
    with engine.connect() as c:
        rows = c.execute(
            select(migration_receipts.c.target_table, func.count())
            .select_from(
                migration_receipts.join(
                    corpus_migrations,
                    corpus_migrations.c.migration_id == migration_receipts.c.migration_id,
                )
            )
            .where(corpus_migrations.c.natural_id == m.MIGRATION_ID)
            .group_by(migration_receipts.c.target_table)
        ).all()
    return dict((r[0], int(r[1])) for r in rows)


def _variants(engine: Engine, w: World, key: str) -> List[str]:
    with engine.connect() as c:
        return sorted(
            c.execute(
                select(documents.c.variant).where(documents.c.item_id == w.item_ids[key])
            ).scalars()
        )


def _revision(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(corpus_revision.c.revision)).scalar_one())


def test_apply_deletes_exactly_the_listed_cleaned_documents_and_their_segments(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    segments_before = _rows(
        engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq
    )
    stamps = _rows(engine, content_items, content_items.c.item_id)
    revision = _revision(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)))
    for key in LISTED:
        assert _variants(engine, w, key) == ["adfree", "raw"]
    assert _variants(engine, w, "d") == ["adfree", "cleaned", "raw"]
    gone = {w.docs[(k, "cleaned")] for k in LISTED}
    kept = [r for r in segments_before if r[1] not in gone]
    assert (
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq) == kept
    )
    assert len(kept) == len(segments_before) - len(LISTED) * SEGMENTS
    assert _rows(engine, content_items, content_items.c.item_id) == stamps
    assert _receipts_by_table(engine) == {
        "segments": len(LISTED) * SEGMENTS,
        "documents": len(LISTED),
        "documents_retired": len(LISTED),
    }
    counts = outcome.result["counts"]
    assert (counts["entries"], counts["documents"], counts["segments"], counts["refused"]) == (
        3,
        3,
        12,
        0,
    )
    assert _revision(engine) == revision + 1
    assert outcome.result["verify"]["ok"] is True


def _break(engine: Engine, w: World, case: str) -> str:
    """Put the corpus in the state of one refusal on item ``b``; returns the words the refusal
    names."""
    item, doc = w.item_ids["b"], w.docs[("b", "cleaned")]
    with engine.begin() as c:
        if case == "sha_mismatch":
            c.execute(
                update(documents).where(documents.c.document_id == doc).values(body_sha256="0" * 64)
            )
            return "not the listed"
        if case == "segment_edited":
            c.execute(
                update(segments)
                .where(
                    segments.c.item_id == item,
                    segments.c.document_id == doc,
                    segments.c.seq == 1,
                )
                .values(text="an edited segment")
            )
            return "do not hash"
        if case == "extra_cleaned":
            c.execute(
                insert(documents).values(
                    item_id=item,
                    kind="transcript",
                    variant="cleaned",
                    version=2,
                    supersedes_id=doc,
                )
            )
            return "2 cleaned transcript documents"
        if case == "evidence":
            c.execute(
                insert(evidence).values(
                    natural_id="ev:b:0",
                    item_id=item,
                    document_id=doc,
                    start_seq=0,
                    start_offset=0,
                    end_seq=0,
                    end_offset=3,
                    text="quote",
                )
            )
            return "1 evidence row"
        if case == "insights":
            c.execute(
                insert(insights).values(
                    natural_id="insight:b:0",
                    item_id=item,
                    document_id=doc,
                    insight_type="claim",
                    rank=0,
                    routing_tag="surface",
                    grounded=False,
                    text_origin="authored",
                    text="a claim",
                )
            )
            return "1 insights row"
        if case == "search_chunks":
            c.execute(
                insert(search_chunks).values(
                    natural_id="chunk:b:0",
                    item_id=item,
                    document_id=doc,
                    start_seq=0,
                    start_offset=0,
                    end_seq=1,
                    end_offset=3,
                )
            )
            return "1 search_chunks row"
        if case == "ad_map":
            c.execute(insert(podcast_ad_maps).values(item_id=item, document_id=doc, body={}))
            return "1 podcast_ad_maps row"
        if case == "word_timings":
            c.execute(insert(podcast_word_timings).values(item_id=item, document_id=doc, words=[]))
            return "1 podcast_word_timings row"
        if case == "speaker_label":
            c.execute(
                update(segments)
                .where(
                    segments.c.item_id == item,
                    segments.c.document_id == doc,
                    segments.c.seq == 2,
                )
                .values(speaker_label="Host")
            )
            return "1 segment(s) of its cleaned document name a speaker"
        if case == "no_adfree":
            c.execute(documents.delete().where(documents.c.document_id == w.docs[("b", "adfree")]))
            return "no adfree transcript document would be left"
        if case == "no_raw":
            c.execute(documents.delete().where(documents.c.document_id == w.docs[("b", "raw")]))
            return "no raw transcript document would be left"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "sha_mismatch",
        "segment_edited",
        "extra_cleaned",
        "evidence",
        "insights",
        "search_chunks",
        "ad_map",
        "word_timings",
        "speaker_label",
        "no_adfree",
        "no_raw",
    ],
)
def test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    w = _seed(engine)
    reason = _break(engine, w, case)
    before, revision = _digest(engine), _revision(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    message = str(refused.value)
    assert "nothing written" in message and w.items["b"] in message and reason in message
    assert w.items["a"] not in message and w.items["c"] not in message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {} and _revision(engine) == revision


@pytest.mark.parametrize(
    "other", [{"variant": "raw"}, {"variant": "adfree"}, {"kind": "article"}], ids=str
)
def test_the_documents_key_refuses_a_row_that_supersedes_a_cleaned_transcript_and_is_not_one(
    engine: Engine, other: Dict[str, str]
) -> None:
    """Why the migration needs no rule for a superseded cleaned document: a row that supersedes
    one is a cleaned transcript of the item itself (``documents_supersedes_fkey`` is over item,
    kind, variant and id), so the count of cleaned transcript documents sees it."""
    w = _seed(engine)
    doc = w.docs[(KEYS[0], "cleaned")]
    row: Dict[str, Any] = {
        "item_id": w.item_ids[KEYS[0]],
        "kind": "transcript",
        "variant": "cleaned",
        "version": 2,
        "supersedes_id": doc,
        **other,
    }
    with pytest.raises(IntegrityError, match="documents_supersedes_fkey"), engine.begin() as c:
        c.execute(insert(documents).values(**row))
    row.update(kind="transcript", variant="cleaned")
    with engine.begin() as c:
        c.execute(insert(documents).values(**row))
    assert _variants(engine, w, KEYS[0]).count("cleaned") == 2


def test_a_listed_item_that_does_not_exist_refuses_the_run(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before = _digest(engine)
    entries = _entries(w) + [{"item": "no-such-item", "sha256": "1" * 64}]
    with pytest.raises(RowsRefused, match="no-such-item: no such item"):
        _run(migrator, _list(tmp_path, entries))
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


@pytest.mark.parametrize("change", ["missing", "extra", "other_sha"])
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    full = _expected_of(_list(tmp_path, _entries(w)))
    entries = _entries(w)
    if change == "missing":
        entries = entries[:2]
    elif change == "extra":
        entries.append({"item": w.items["d"], "sha256": _sha("d", "cleaned")})
    else:
        entries[0]["sha256"] = "2" * 64
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="list"):
        _run(migrator, _list(tmp_path, entries), expected=full)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}
    assert "cleaned" in _variants(engine, w, "d")


def test_a_list_with_a_repeated_item_or_a_bad_sha_is_refused(tmp_path: Path) -> None:
    entry = {"item": "x", "sha256": "a" * 64}
    with pytest.raises(RowsRefused, match="twice"):
        m.parse_list(_list(tmp_path, [entry, entry]).read_bytes())
    with pytest.raises(RowsRefused, match="not a sha256"):
        m.parse_list(_list(tmp_path, [{"item": "x", "sha256": "A" * 63}]).read_bytes())


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before, revision = _digest(engine), _revision(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)), dry_run=True)
    assert (outcome.result["counts"]["documents"], outcome.result["counts"]["segments"]) == (3, 12)
    assert outcome.result["verify"]["ok"] is True
    assert _digest(engine) == before and _revision(engine) == revision


def test_a_second_apply_is_refused_and_undo_restores_every_row_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    before = _digest(engine)
    _run(migrator, path)
    applied = _digest(engine)
    assert applied != before
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    assert _receipts_by_table(engine) == {
        "segments": 12,
        "documents": 3,
        "documents_retired": 3,
    }
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 18
    assert _retired(engine) == []
    assert _digest(engine) == before
    for key in LISTED:
        assert _variants(engine, w, key) == ["adfree", "cleaned", "raw"]
    _run(migrator, path)
    assert _digest(engine) == applied


@pytest.mark.parametrize(
    "back,key",
    [
        ({"version": 1}, "documents_item_kind_variant_version_key"),
        ({"version": 2}, "documents_series_root_key"),
    ],
    ids=["same_version", "same_series_root"],
)
@pytest.mark.parametrize("dry_run", [False, True], ids=["undo", "dry_run"])
def test_the_undo_is_refused_naming_the_item_when_a_cleaned_document_is_back(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    back: Dict[str, int],
    key: str,
    dry_run: bool,
) -> None:
    """A sync that wrote the cleaned document of a listed item again leaves the undo's restore
    nowhere to go: its insert would collide on a unique key. The undo says so, before it writes,
    naming the item, and (dry run or not) changes nothing."""
    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    with engine.begin() as c:
        c.execute(
            insert(documents).values(
                item_id=w.item_ids["a"],
                kind="transcript",
                variant="cleaned",
                body_sha256=_sha("a", "cleaned"),
                **back,
            )
        )
    digest, receipts, revision = _digest(engine), _receipts_by_table(engine), _revision(engine)
    with pytest.raises(UndoRefused) as raised:
        undo_migration(migrator, m.MIGRATION_ID, dry_run=dry_run)
    assert any(w.items["a"] in name and key in name for name in raised.value.refused)
    assert _digest(engine) == digest and _revision(engine) == revision
    assert _receipts_by_table(engine) == receipts


def test_a_refused_colliding_undo_runs_no_projections_drop_before_it_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The undo's collision pre-check runs before the projections drop (§4 Revision 9 (c)). The
    refusal rolls the transaction back, so the build's row is there after either order; what a
    committed read cannot tell, the statements can: no DELETE of ``projection_builds`` is sent
    before ``UndoRefused`` (the listener records every statement of the migrator's connections)."""
    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    with engine.begin() as c:
        c.execute(insert(projection_builds).values(state="published", published_at=func.now()))
        c.execute(
            insert(documents).values(
                item_id=w.item_ids["a"],
                kind="transcript",
                variant="cleaned",
                body_sha256=_sha("a", "cleaned"),
                version=1,
            )
        )
        builds = c.execute(select(func.count()).select_from(projection_builds)).scalar_one()
    assert builds == 1
    sent: List[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):  # type: ignore[no-untyped-def]
        sent.append(statement)

    event.listen(migrator, "before_cursor_execute", record)
    try:
        with pytest.raises(UndoRefused):
            undo_migration(migrator, m.MIGRATION_ID)
    finally:
        event.remove(migrator, "before_cursor_execute", record)
    assert any("documents" in s for s in sent)
    assert not [s for s in sent if "DELETE FROM corpus.projection_builds" in s]
    with engine.connect() as c:
        assert c.execute(select(func.count()).select_from(projection_builds)).scalar_one() == 1


def _classify(migrator: Engine, path: Path) -> Dict[str, List[str]]:
    migration = m.CleanedDocumentsDeletedMigration()
    migration.expected = _expected_of(path)
    with migrator.connect() as c:
        return migration.classify_returned(c)


def _cleaned_back(engine: Engine, w: World, key: str, **values: Any) -> None:
    row: Dict[str, Any] = {
        "item_id": w.item_ids[key],
        "kind": "transcript",
        "variant": "cleaned",
        "body_sha256": _sha(key, "cleaned"),
        "change_kind": "created",
        **values,
    }
    with engine.begin() as c:
        c.execute(insert(documents).values(**row))


def test_a_cleaned_document_back_with_the_listed_body_is_recreated(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    assert _classify(migrator, path) == {"recreated": [], "regression": []}
    _run(migrator, path)
    assert _classify(migrator, path) == {"recreated": [], "regression": []}
    _cleaned_back(engine, w, "a")
    assert _classify(migrator, path) == {"recreated": [w.items["a"]], "regression": []}


@pytest.mark.parametrize(
    "values",
    [
        {"body_sha256": "f" * 64},
        {"version": 2},
        {"change_kind": "retranscribed"},
    ],
    ids=["another_body", "another_version", "another_change_kind"],
)
def test_any_other_cleaned_document_back_is_a_regression(
    engine: Engine, migrator: Engine, tmp_path: Path, values: Dict[str, Any]
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    _cleaned_back(engine, w, "b", **values)
    assert _classify(migrator, path) == {"recreated": [], "regression": [w.items["b"]]}


def test_the_unlisted_items_cleaned_document_is_not_classified(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    assert "d" not in LISTED and _variants(engine, w, "d").count("cleaned") == 1
    assert _classify(migrator, path) == {"recreated": [], "regression": []}


def _migration_id(engine: Engine) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                select(corpus_migrations.c.migration_id).where(
                    corpus_migrations.c.natural_id == m.MIGRATION_ID
                )
            ).scalar_one()
        )


def test_apply_retires_each_listed_series_and_only_those(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    assert _retired(engine) == []
    _run(migrator, _list(tmp_path, _entries(w)))
    mid = _migration_id(engine)
    assert _retired(engine) == [
        (w.item_ids[k], "transcript", "cleaned", mid)
        for k in sorted(LISTED, key=lambda key: w.item_ids[key])
    ]


def test_the_markers_receipt_is_an_insert_and_the_undo_removes_it_before_the_document_returns(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    with engine.connect() as c:
        rows = c.execute(
            select(
                migration_receipts.c.seq,
                migration_receipts.c.target_table,
                migration_receipts.c.before,
                migration_receipts.c.after,
            )
            .join(
                corpus_migrations,
                corpus_migrations.c.migration_id == migration_receipts.c.migration_id,
            )
            .where(corpus_migrations.c.natural_id == m.MIGRATION_ID)
            .order_by(migration_receipts.c.seq)
        ).all()
    marks = [r for r in rows if r.target_table == "documents_retired"]
    assert len(marks) == len(LISTED) and all(r.before is None and r.after for r in marks)
    tables = [r.target_table for r in rows]
    # Per item: its segments, its document, its marker; the undo walks them backwards.
    assert tables == (["segments"] * SEGMENTS + ["documents", "documents_retired"]) * len(LISTED)
    undo_migration(migrator, m.MIGRATION_ID)
    assert _retired(engine) == []
    for key in LISTED:
        assert _variants(engine, w, key) == ["adfree", "cleaned", "raw"]


def test_a_re_apply_after_the_undo_retires_the_same_series_again(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    first = _retired(engine)
    undo_migration(migrator, m.MIGRATION_ID)
    assert _retired(engine) == []
    _run(migrator, path)
    assert _retired(engine) == first and len(first) == len(LISTED)


def test_verify_refuses_an_apply_whose_marker_is_missing(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = m.CleanedDocumentsDeletedMigration()
    migration.expected = _expected_of(path)
    with engine.begin() as c:
        c.execute(_marker().delete().where(_marker().c.item_id == w.item_ids["a"]))
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and w.items["a"] in message and "retired" in message


def _write_transcripts(directory: Path, key: str, cleaned: str) -> List[Any]:
    from podcast_scraper.db.importers.corpus_documents import transcript_files

    stem = "0001 - An episode_abc"
    (directory / f"{stem}.txt").write_bytes("".join(_texts(key, "raw")).encode("utf-8"))
    (directory / f"{stem}.cleaned.txt").write_bytes(cleaned.encode("utf-8"))
    return list(transcript_files(directory, stem, "en"))


def test_a_sync_after_the_apply_does_not_write_the_cleaned_document_back(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Drill (i)'s shape: a listed item whose stale ``.cleaned.txt`` equals the deleted body."""
    from podcast_scraper.db.corpus_writer import OUTCOMES, RETRANSCRIBED, sync_documents

    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    # A transcript is a podcast's document; the seed's items are news only for their rows' sake.
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.item_id == w.item_ids["a"])
            .values(content_type="podcast_episode")
        )
    files = _write_transcripts(tmp_path, "a", "".join(_texts("a", "cleaned")))
    before = _digest(engine)
    OUTCOMES.clear()
    with migrator.begin() as c:
        synced = sync_documents(c, w.item_ids["a"], files, change_kind=RETRANSCRIBED)
    assert [d.variant for d in synced] == ["raw"] and OUTCOMES["retired_document"] == 1
    assert _variants(engine, w, "a") == ["adfree", "raw"]
    assert _digest(engine) == before


def test_the_unlisted_items_cleaned_document_is_untouched(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    doc = w.docs[("d", "cleaned")]
    with engine.connect() as c:
        before = c.execute(select(documents).where(documents.c.document_id == doc)).one()
        n = c.execute(
            select(func.count()).select_from(segments).where(segments.c.document_id == doc)
        ).scalar_one()
    _run(migrator, _list(tmp_path, _entries(w)))
    with engine.connect() as c:
        after = c.execute(select(documents).where(documents.c.document_id == doc)).one()
        left = c.execute(
            select(func.count()).select_from(segments).where(segments.c.document_id == doc)
        ).scalar_one()
    assert tuple(after) == tuple(before) and left == n == SEGMENTS


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    migration = m.CleanedDocumentsDeletedMigration()
    migration.expected = _expected_of(path)
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "a cleaned transcript document is still there" in message
    _run(migrator, path)
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is True, message


def test_verify_fails_and_nothing_lands_when_the_apply_leaves_a_document(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An apply that deletes the segments and not the document is caught by verify."""
    w = _seed(engine)

    class _Keeps:
        def __init__(self, rows: Any) -> None:
            self._rows = rows

        def delete(self, table: str, key: Any, **kw: Any) -> bool:
            return False if table == "documents" else bool(self._rows.delete(table, key, **kw))

        def insert(self, table: str, values: Any, **kw: Any) -> Any:
            return self._rows.insert(table, values, **kw)

    original = m.CleanedDocumentsDeletedMigration.apply_rows

    def apply(self: Any, ctx: Any) -> Any:
        return original(self, replace(ctx, rows=_Keeps(ctx.rows)))

    monkeypatch.setattr(m.CleanedDocumentsDeletedMigration, "apply_rows", apply)
    before = _digest(engine)
    with pytest.raises(VerifyFailed, match="still there"):
        _run(migrator, _list(tmp_path, _entries(w)))
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_verify_sees_a_cleaned_document_that_is_back(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = m.CleanedDocumentsDeletedMigration()
    migration.expected = _expected_of(path)
    with engine.begin() as c:
        c.execute(
            insert(documents).values(
                item_id=w.item_ids["a"],
                kind="transcript",
                variant="cleaned",
                body_sha256=_sha("a", "cleaned"),
            )
        )
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and w.items["a"] in message and "still there" in message


def _extra_receipt(engine: Engine, table: str, before: Dict[str, Any]) -> None:
    """One more receipt on the latest run of 0084, of the shape the framework writes."""
    with engine.begin() as c:
        mid, run = c.execute(
            select(migration_receipts.c.migration_id, func.max(migration_receipts.c.run_id))
            .where(migration_receipts.c.target_table == "segments")
            .group_by(migration_receipts.c.migration_id)
        ).one()
        c.execute(
            migration_receipts.insert().values(
                migration_id=mid,
                run_id=run,
                seq=10_000,
                target_table=table,
                target_key="{}",
                before=before,
                after=None,
            )
        )


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("other_table", "receipts on other tables"),
        ("unlisted_document", "a document receipt that is not a listed cleaned document"),
        ("twice", "a document receipt that is not a listed cleaned document"),
        ("unlisted_segment", "a segment receipt not on a listed deleted document"),
        ("one_too_many", "segment receipt(s)"),
    ],
)
def test_verify_refuses_a_receipt_the_apply_does_not_write(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str, message: str
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = m.CleanedDocumentsDeletedMigration()
    migration.expected = _expected_of(path)
    with migrator.connect() as c:
        assert migration.verify_rows(c)[0] is True
    a_doc = {
        "item_id": w.item_ids["a"],
        "document_id": w.docs[("a", "cleaned")],
        "kind": "transcript",
        "variant": "cleaned",
        "body_sha256": _sha("a", "cleaned"),
    }
    if case == "other_table":
        _extra_receipt(engine, "content_items", {"item_id": w.item_ids["a"]})
    elif case == "unlisted_document":
        _extra_receipt(
            engine,
            "documents",
            a_doc | {"item_id": w.item_ids["d"], "document_id": w.docs[("d", "cleaned")]},
        )
    elif case == "twice":
        _extra_receipt(engine, "documents", a_doc)
    elif case == "unlisted_segment":
        _extra_receipt(
            engine,
            "segments",
            {"item_id": w.item_ids["d"], "document_id": w.docs[("d", "cleaned")], "seq": 0},
        )
    else:
        _extra_receipt(
            engine,
            "segments",
            {"item_id": w.item_ids["a"], "document_id": w.docs[("a", "cleaned")], "seq": 99},
        )
    with migrator.connect() as c:
        ok, said = migration.verify_rows(c)
    assert ok is False and message in said


def test_the_shipped_constants_are_the_shipped_list() -> None:
    assert {k: v.sha256 for k, v in m.EXPECTED.items()} == m.load_list()


def test_the_shipped_list_is_the_records_36_items() -> None:
    listed = m.load_list()
    assert len(listed) == 36 and len(set(listed.values())) == 36
    assert sum(v.segments for v in m.EXPECTED.values()) == 3731
    for item in (
        "38c1d164-cc01-11f1-b260-1f602f3533d5",
        "substack:post:174609513",
    ):
        assert item not in listed
    assert listed["1_2721875"] == "8ae8d82954f24fcd488f307f1650397911273182b616b84b5052c99868e8cd24"
    assert m.EXPECTED["6e09d5ae-4028-499d-9606-734aadb982d4"].segments == 3
    assert json.loads(m.LIST_FILE.read_text(encoding="utf-8"))["migration"] == m.MIGRATION_ID


def test_a_marker_already_there_fails_the_apply_on_the_key_and_rolls_it_back(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Control: another migration retired one of the series. The insert fails on
    ``documents_retired_pkey``: 0 receipts, the revision and the rows as they were, the one marker
    left."""
    w = _seed(engine)
    with engine.begin() as c:
        other = c.execute(
            insert(corpus_migrations)
            .values(natural_id="0099_other", status="applied")
            .returning(corpus_migrations.c.migration_id)
        ).scalar_one()
        c.execute(
            _marker()
            .insert()
            .values(
                item_id=w.item_ids["b"], kind="transcript", variant="cleaned", migration_id=other
            )
        )
    before, revision, marks = _digest(engine), _revision(engine), _retired(engine)
    with pytest.raises(IntegrityError, match="documents_retired_pkey"):
        _run(migrator, _list(tmp_path, _entries(w)))
    assert _receipts_by_table(engine) == {}
    assert (_digest(engine), _revision(engine), _retired(engine)) == (before, revision, marks)
    assert len(marks) == 1


def test_the_apply_on_a_database_at_corpus_0037_fails_with_a_raw_error_and_rolls_back(
    url: str, tmp_path: Path
) -> None:
    """Control: no ``documents_retired`` yet. The first marker insert raises ``UndefinedTable``
    (accepted shape, no precheck): 0 receipts, the revision and the rows as they were."""
    import os

    from alembic import command
    from sqlalchemy import text
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import ProgrammingError

    from podcast_scraper.db import migrate

    name = f"m84_at_0037_{os.getpid()}"
    admin = create_engine(normalize_url(url), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        c.execute(text(f'CREATE DATABASE "{name}"'))
    scratch_url = (
        make_url(normalize_url(url)).set(database=name).render_as_string(hide_password=False)
    )
    try:
        scratch = create_engine(scratch_url)
        with scratch.begin() as c:
            for schema in ("player", "shared", "corpus"):
                c.execute(text(f"CREATE SCHEMA IF NOT EXISTS {schema}"))
            c.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        migrate.upgrade_corpus(scratch_url)
        with scratch.connect() as conn:
            command.downgrade(migrate._config("corpus", conn), "corpus_0037_segments_commercial")
            conn.commit()
        assert migrate.corpus_status(scratch_url)[0] == "corpus_0037_segments_commercial"
        w = _seed(scratch)
        before, revision = _digest_without_markers(scratch), _revision(scratch)
        made = migrator_engine(scratch_url)
        try:
            with pytest.raises(ProgrammingError, match="documents_retired"):
                _run(made, _list(tmp_path, _entries(w)))
        finally:
            made.dispose()
        assert _receipts_by_table(scratch) == {}
        assert (_digest_without_markers(scratch), _revision(scratch)) == (before, revision)
        scratch.dispose()
    finally:
        with admin.connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def _digest_without_markers(engine: Engine) -> str:
    # Not ``rolled_back``: the control's database is at corpus_0037, which has no such column.
    columns = [c for c in content_items.c if c.name != "rolled_back"]
    with engine.connect() as c:
        items = [
            tuple(r) for r in c.execute(select(*columns).order_by(content_items.c.item_id)).all()
        ]
    parts = [
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq),
        _rows(engine, documents, documents.c.document_id),
        items,
    ]
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()
