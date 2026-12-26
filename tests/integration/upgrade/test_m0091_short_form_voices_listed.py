"""0091: a voice labelled with a short form of its person's name takes that person, on rows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, func, select, update
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_rows import item_row
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_migrations,
    corpus_revision,
    documents,
    entities,
    evidence,
    migration_receipts,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0091_short_form_voices_listed as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_corpus_rows import _news
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

SOURCE = "source:blog0000000000000000"

FULL, SHORT, HOST = "Rowan Vale", "Rowan", "Host"
NARRATION, FIELD, OTHER = "SPEAKER_07", "SPEAKER_08", "SPEAKER_01"
#: Every seeded item's segments, seq 0..7: ``(voice, label, bound to the reporter)``. The narration
#: voice carries the full name and is bound; the field voice carries the short form and is not.
SHAPE: List[Tuple[str, str, bool]] = [
    (NARRATION, FULL, True),
    (FIELD, SHORT, False),
    (FIELD, SHORT, False),
    (NARRATION, FULL, True),
    (FIELD, SHORT, False),
    (OTHER, HOST, False),
    (NARRATION, FULL, True),
    (FIELD, SHORT, False),
]
LISTED_SEQS = [i for i, (_v, label, _b) in enumerate(SHAPE) if label == SHORT]
#: The adfree document's chunks ``(start_seq, end_seq)``: 4-5 lists nobody until the field voice is
#: named, so it is the one chunk rewritten; the others list the reporter already or nobody after.
CHUNKS = [(0, 2), (3, 3), (4, 5), (5, 5), (6, 7)]
#: The reporter's quotes ``(first, last seq)``: one in the full-name voice, two in the short one.
SPANS = [(0, 0), (1, 2), (4, 4)]


@dataclass
class World:
    """What ``_seed`` made: item natural ids, item ids, entity ids and document ids by short name."""

    items: Dict[str, str]
    item_ids: Dict[str, int]
    ents: Dict[str, int]
    docs: Dict[Tuple[str, str], int]


@pytest.fixture
def engine(url: str) -> Iterator[Engine]:  # noqa: F811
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


#: ``(short name, natural id, type, stored label)``.
ENTITIES: List[Tuple[str, str, str, str]] = [
    ("rep", "person:rowan-vale", "person", FULL),
    ("other", "person:other", "person", "Other"),
]
#: ``listed`` is the entry's item; ``unlisted`` has the same rows, so it shows the list selects.
ITEMS = ["listed", "unlisted"]


def _entity(c: Any, nid: str, kind: str, label: str) -> int:
    eid = c.execute(
        entities.insert()
        .values(
            natural_id=nid,
            type=kind,
            label=label,
            normalized_label=" ".join(label.lower().split()),
            canonical_id=0,
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
    return int(eid)


def _seed(engine: Engine) -> World:
    """A source, two items with a raw and an adfree transcript of ``SHAPE``, the reporter's quotes
    on the adfree one, and its chunks with the writer's derivation of their speakers."""
    world = World({}, {}, {}, {})
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        for short, nid, kind, label in ENTITIES:
            world.ents[short] = _entity(c, nid, kind, label)
        for n, key in enumerate(ITEMS, start=1):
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
            world.items[key], world.item_ids[key] = row["natural_id"], int(item_id)
            by_seq: Dict[int, Optional[int]] = {}
            for variant in ("raw", "adfree"):
                doc = c.execute(
                    documents.insert()
                    .values(item_id=item_id, kind="transcript", variant=variant)
                    .returning(documents.c.document_id)
                ).scalar_one()
                world.docs[(key, variant)] = int(doc)
                for seq, (voice, label, bound) in enumerate(SHAPE):
                    by_seq[seq] = world.ents["rep"] if bound else None
                    c.execute(
                        segments.insert().values(
                            item_id=item_id,
                            document_id=doc,
                            seq=seq,
                            text=f"{key} {variant} {seq}",
                            speaker_label=label,
                            speaker_id=by_seq[seq],
                            voice_id=voice,
                        )
                    )
            adfree = world.docs[(key, "adfree")]
            for n_ev, (first, last) in enumerate(SPANS):
                c.execute(
                    evidence.insert().values(
                        natural_id=f"ev:{key}:{n_ev}",
                        item_id=item_id,
                        document_id=adfree,
                        speaker_id=world.ents["rep"],
                        start_seq=first,
                        start_offset=0,
                        end_seq=last,
                        end_offset=10,
                        text="quote",
                    )
                )
            for start, end in CHUNKS:
                c.execute(
                    search_chunks.insert().values(
                        natural_id=f"chunk:{key}:{start}-{end}",
                        item_id=item_id,
                        document_id=adfree,
                        start_seq=start,
                        start_offset=0,
                        end_seq=end,
                        end_offset=5,
                        speakers=sorted(
                            {by_seq[q] for q in range(start, end + 1) if by_seq[q] is not None}
                        ),
                    )
                )
    return world


def _entries(w: World) -> List[Dict[str, str]]:
    return [
        {
            "item": w.items["listed"],
            "voice": FIELD,
            "label": SHORT,
            "entity": "person:rowan-vale",
            "basis": "hand_confirmed",
            "evidence": "a reader's verdict, the record's",
        }
    ]


def _list(tmp_path: Path, entries: List[Dict[str, str]]) -> Path:
    path = tmp_path / "0091.json"
    doc = {"migration": m.MIGRATION_ID, "entries": entries}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _migration(
    list_file: Path, expected: Optional[m.Listed] = None
) -> m.ShortFormVoicesListedMigration:
    """0091 with ``list_file`` as apply's list; verify's constants are the list's entries unless
    ``expected`` is given (the shipped constants name prod's item, not these)."""
    migration = m.ShortFormVoicesListedMigration()
    migration.list_file = list_file
    migration.expected = expected if expected is not None else m.parse_list(list_file.read_bytes())
    migration.entity_sha256 = None
    return migration


def _run(migrator: Engine, list_file: Path, expected: Optional[m.Listed] = None, **kw: Any) -> Any:
    return run_migration(migrator, _migration(list_file, expected), options={}, **kw)


def _rows(engine: Engine, table: Any, *order: Any) -> List[Tuple[Any, ...]]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(select(table).order_by(*order)).all()]


def _digest(engine: Engine) -> str:
    """One hash over every row of the three tables the migration writes, and the evidence."""
    parts = [
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq),
        _rows(engine, search_chunks, search_chunks.c.chunk_id),
        _rows(engine, content_items, content_items.c.item_id),
        _rows(engine, evidence, evidence.c.evidence_id),
    ]
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _segment_state(engine: Engine) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    with engine.connect() as c:
        rows = c.execute(select(segments)).mappings().all()
    return {(r["item_id"], r["document_id"], r["seq"]): dict(r) for r in rows}


def _chunks(engine: Engine) -> Dict[str, List[int]]:
    with engine.connect() as c:
        rows = c.execute(select(search_chunks.c.natural_id, search_chunks.c.speakers)).all()
    return {r[0]: list(r[1]) for r in rows}


def _stamps(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        rows = c.execute(select(content_items.c.natural_id, content_items.c.updated_at)).all()
    return dict((r[0], r[1]) for r in rows)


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


def test_apply_names_exactly_the_field_voice_and_the_chunks_follow(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before, chunks_before, stamps = _segment_state(engine), _chunks(engine), _stamps(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)))
    after = _segment_state(engine)
    listed = w.item_ids["listed"]
    named = {(listed, w.docs[("listed", v)], q) for v in ("raw", "adfree") for q in LISTED_SEQS}
    assert len(named) == 8
    for at, state in after.items():
        if at in named:
            assert state["speaker_id"] == w.ents["rep"]
            assert {k: v for k, v in state.items() if k != "speaker_id"} == {
                k: v for k, v in before[at].items() if k != "speaker_id"
            }
        else:
            assert state == before[at]
    chunks = _chunks(engine)
    rep = w.ents["rep"]
    assert chunks["chunk:listed:4-5"] == [rep] and chunks_before["chunk:listed:4-5"] == []
    assert chunks["chunk:listed:5-5"] == []
    for start, end in [(0, 2), (3, 3), (6, 7)]:
        assert chunks[f"chunk:listed:{start}-{end}"] == [rep]
    assert {k: v for k, v in chunks.items() if k.startswith("chunk:unlisted:")} == {
        k: v for k, v in chunks_before.items() if k.startswith("chunk:unlisted:")
    }
    now = _stamps(engine)
    assert {k for k in now if now[k] != stamps[k]} == {w.items["listed"]}
    assert _receipts_by_table(engine) == {"segments": 8, "search_chunks": 1, "content_items": 1}
    counts = outcome.result["counts"]
    assert (counts["entries"], counts["segments"], counts["chunks"], counts["refused"]) == (
        1,
        8,
        1,
        0,
    )
    assert outcome.result["verify"]["ok"] is True


def _segment(c: Any, w: World, seq: int, **values: Any) -> None:
    """Change one segment of the listed item on both documents."""
    c.execute(
        update(segments)
        .where(segments.c.item_id == w.item_ids["listed"], segments.c.seq == seq)
        .values(**values)
    )


def _break(engine: Engine, w: World, case: str) -> str:
    """Put the listed item in the state of one refusal; returns the words the refusal names."""
    ent, item = w.ents, w.item_ids["listed"]
    with engine.begin() as c:
        if case == "not_a_person":
            c.execute(update(entities).where(entities.c.entity_id == ent["rep"]).values(type="org"))
            return "is not a person"
        if case == "not_own_canonical":
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent["rep"])
                .values(canonical_id=ent["other"])
            )
            return "is not its own canonical"
        if case == "no_evidence":
            c.execute(
                update(evidence).where(evidence.c.item_id == item).values(speaker_id=ent["other"])
            )
            return "no evidence row of the item names"
        if case in ("clash_short", "clash_full"):
            eid = _entity(c, "person:rowan-2", "person", SHORT if case == "clash_short" else FULL)
            c.execute(
                evidence.insert().values(
                    natural_id="ev:listed:clash",
                    item_id=item,
                    document_id=w.docs[("listed", "adfree")],
                    speaker_id=eid,
                    start_seq=5,
                    start_offset=0,
                    end_seq=5,
                    end_offset=4,
                    text="quote",
                )
            )
            return "another entity speaks in the item's evidence with the label"
        if case == "span_third_label":
            c.execute(
                update(evidence)
                .where(evidence.c.natural_id == "ev:listed:2")
                .values(start_seq=4, end_seq=5)
            )
            return "cover a segment whose label is neither"
        if case == "span_none_in_listed":
            c.execute(
                evidence.delete().where(evidence.c.natural_id.in_(["ev:listed:1", "ev:listed:2"]))
            )
            return "no evidence span of the entity lies in the listed label"
        if case == "no_span":
            c.execute(evidence.delete().where(evidence.c.item_id == item))
            return "no evidence span of the entity in the item"
        if case == "voice_type":
            _segment(c, w, 4, voice_type="commercial")
            return "have a voice_type"
        if case == "another_id":
            _segment(c, w, 4, speaker_id=ent["other"])
            return "already carry another speaker_id"
        if case == "nothing_pending":
            for q in LISTED_SEQS:
                _segment(c, w, q, speaker_id=ent["rep"])
            return "no segment of the voice with the label has no speaker_id and no voice_type"
        if case == "other_voice":
            _segment(c, w, 5, speaker_label=SHORT)
            return "belong to another voice"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "not_a_person",
        "not_own_canonical",
        "no_evidence",
        "clash_short",
        "clash_full",
        "span_third_label",
        "span_none_in_listed",
        "no_span",
        "voice_type",
        "another_id",
        "nothing_pending",
        "other_voice",
    ],
)
def test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    w = _seed(engine)
    reason = _break(engine, w, case)
    before = _digest(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    message = str(refused.value)
    assert w.items["listed"] in message and repr(SHORT) in message and reason in message, message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {}


@pytest.mark.parametrize(
    "change", ["missing", "extra", "other_voice", "other_label", "other_entity"]
)
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    full = m.parse_list(_list(tmp_path, _entries(w)).read_bytes())
    entries = _entries(w)
    if change == "missing":
        entries = []
    elif change == "extra":
        entries.append(entries[0] | {"item": w.items["unlisted"]})
    elif change == "other_voice":
        entries[0]["voice"] = NARRATION
    elif change == "other_label":
        entries[0]["label"] = FULL
    else:
        entries[0]["entity"] = "person:other"
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="not the shipped list"):
        _run(migrator, _list(tmp_path, entries), expected=full)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_a_list_with_another_basis_or_a_repeated_item_is_refused(tmp_path: Path) -> None:
    entries = [
        {"item": "i", "voice": FIELD, "label": SHORT, "entity": "person:x", "basis": "stored_label"}
    ]
    with pytest.raises(RowsRefused, match="basis"):
        m.parse_list(_list(tmp_path, entries).read_bytes())
    entries[0]["basis"] = "hand_confirmed"
    with pytest.raises(RowsRefused, match="twice"):
        m.parse_list(_list(tmp_path, entries + entries).read_bytes())


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before = _digest(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)), dry_run=True)
    assert outcome.result["counts"]["segments"] == 8
    assert outcome.result["counts"]["chunks"] == 1
    assert outcome.result["verify"]["ok"] is True
    assert _digest(engine) == before


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    before = _digest(engine)
    _run(migrator, path)
    applied = (_segment_state(engine), _chunks(engine))
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    entry = m.parse_list(path.read_bytes())[w.items["listed"]]
    with engine.connect() as c:
        assert any("has no speaker_id" in why for why in m._why_not(c, w.items["listed"], entry))
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 10
    assert _digest(engine) == before
    _run(migrator, path)
    assert (_segment_state(engine), _chunks(engine)) == applied


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    migration = _migration(_list(tmp_path, _entries(w)))
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "do not carry" in message
    _run(migrator, _list(tmp_path, _entries(w)))
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is True, message


def test_verify_fails_and_nothing_lands_when_the_chunks_do_not_follow(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify derives the chunks' speakers from the stored segments in SQL, not with the apply's
    function, so an apply that leaves them behind fails it."""
    w = _seed(engine)
    monkeypatch.setattr(m, "chunk_speakers", lambda by_seq, start, end: [])
    before = _digest(engine)
    with pytest.raises(VerifyFailed, match="chunk"):
        _run(migrator, _list(tmp_path, _entries(w)))
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_the_chunks_follow_as_the_writer_derives_them(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """After the apply the writer's own refresh (``search_chunks_writer``) finds nothing to change
    on the listed item, so the chunks are what the writer would store."""
    from podcast_scraper.db.search_chunks_writer import refresh_item_chunk_speakers

    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    with engine.connect() as c:
        with c.begin():
            assert refresh_item_chunk_speakers(c, w.item_ids["listed"]) == 0
            c.rollback()


def test_verify_re_checks_the_span_rule(engine: Engine, migrator: Engine, tmp_path: Path) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = _migration(path)
    with engine.begin() as c:
        c.execute(
            update(evidence)
            .where(evidence.c.natural_id == "ev:listed:2")
            .values(start_seq=4, end_seq=5)
        )
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "span" in message


def test_verify_refuses_a_segment_of_another_voice_with_the_label(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Even bound to the person, a segment of another voice with the label fails verify (4b)."""
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    with engine.begin() as c:
        _segment(c, w, 5, speaker_label=SHORT, speaker_id=w.ents["rep"])
    with migrator.connect() as c:
        ok, message = _migration(path).verify_rows(c)
    assert ok is False and "of another voice" in message


def test_verify_checks_the_listed_entity_by_its_hash(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = _migration(path)
    migration.entity_sha256 = "0" * 64
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "sha256" in message
    migration.entity_sha256 = hashlib.sha256(b"person:rowan-vale").hexdigest()
    with migrator.connect() as c:
        assert migration.verify_rows(c)[0] is True


def _extra_receipt(engine: Engine, table: str, before: Dict[str, Any]) -> None:
    """One more receipt on the latest run of 0091, of the shape the framework writes."""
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
        ("unlisted_stamp", "receipts stamp"),
        ("unlisted_chunk", "a chunk receipt of an item the constants do not name"),
        ("unlisted_segment", "a segment receipt that is not a listed NULL segment"),
        ("other_voice_segment", "a segment receipt that is not a listed NULL segment"),
    ],
)
def test_verify_refuses_a_receipt_the_apply_does_not_write(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str, message: str
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = _migration(path)
    with migrator.connect() as c:
        assert migration.verify_rows(c)[0] is True
    unlisted = {"item_id": w.item_ids["unlisted"]}
    blank = {"speaker_id": None, "voice_type": None, "speaker_label": SHORT, "voice_id": FIELD}
    if case == "other_table":
        _extra_receipt(engine, "entities", {"entity_id": w.ents["rep"]})
    elif case == "unlisted_stamp":
        _extra_receipt(engine, "content_items", unlisted)
    elif case == "unlisted_chunk":
        _extra_receipt(engine, "search_chunks", unlisted)
    elif case == "unlisted_segment":
        _extra_receipt(engine, "segments", unlisted | blank)
    else:
        _extra_receipt(
            engine, "segments", {"item_id": w.item_ids["listed"]} | blank | {"voice_id": OTHER}
        )
    with migrator.connect() as c:
        ok, said = migration.verify_rows(c)
    assert ok is False and message in said


#: The record's §4: the listed entity's natural id, by its sha256 (the record names no person).
RECORD_ENTITY_SHA256 = "f86b8a4495ba7f681344c0307a030a9084cbbd125de5a865b2539e2b861845f3"


def test_the_shipped_constants_are_the_shipped_list() -> None:
    assert m.EXPECTED == m.load_list()


def test_the_shipped_list_is_the_records_one_entry() -> None:
    listed = m.load_list()
    assert list(listed) == ["c22e3a01-0e27-4d49-b742-1fc7ae94d4f3"]
    entry = listed["c22e3a01-0e27-4d49-b742-1fc7ae94d4f3"]
    assert (entry.voice, entry.basis) == ("SPEAKER_08", "hand_confirmed")
    assert hashlib.sha256(entry.entity.encode("utf-8")).hexdigest() == RECORD_ENTITY_SHA256
    assert m.ENTITY_SHA256 == RECORD_ENTITY_SHA256
    assert len(entry.label.split()) == 1


def test_the_shipped_entry_carries_its_deciding_evidence() -> None:
    doc = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
    (entry,) = doc["entries"]
    assert "CONFIRMED" in entry["evidence"] and "seq 400-403" in entry["evidence"]
