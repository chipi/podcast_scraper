"""0083: a segment whose label is its speaker's stored label takes that speaker, on rows."""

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
from podcast_scraper.upgrade.migrations import m0083_segment_speakers_by_stored_label as m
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

#: The segment labels of every seeded item, seq 0..7, one per segment.
HOST, NAMED = "Host", "L"
SHAPE = [HOST, NAMED, NAMED, HOST, NAMED, NAMED, HOST, NAMED]
#: The chunks of an item's adfree document, each ``(start_seq, end_seq)``: one with no listed
#: segment, three with.
CHUNKS = [(0, 0), (0, 2), (3, 5), (6, 7)]


@dataclass
class World:
    """What ``_seed`` made: item natural ids and entity ids by short name."""

    items: Dict[str, str]
    ents: Dict[str, int]
    docs: Dict[Tuple[str, str], int]
    item_ids: Dict[str, int]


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


#: ``(short name, natural id, type, stored label, canonical's short name or None)``.
ENTITIES: List[Tuple[str, str, str, str, Optional[str]]] = [
    ("david", "person:david-tizzard", "person", "David Tizzard", None),
    ("jihoon", "person:jihoon-suk", "person", "Jihoon Suk", None),
    ("tat", "person:tatiana-teixeira", "person", "Tatiana", None),
    ("yushan", "person:yushan", "person", "Yu Shan", None),
    ("yushan_ph", "person:unresolved-yushan-3", "person", "Yushan", "yushan"),
    ("other", "person:other", "person", "Other", None),
]

#: Each item: its label for the listed segments, the speakers its evidence names (short name,
#: first and last seq of the span), the seqs a segment already names a speaker (short name).
ITEMS: Dict[str, Dict[str, Any]] = {
    "a": {
        "label": "David Tizzard",
        "evidence": [("david", 1, 2), ("jihoon", 5, 6)],
        "named": {5: "jihoon", 6: "jihoon"},
        "labels": {5: "Jihoon Suk", 6: "Jihoon Suk"},
    },
    "b": {"label": "Tatiana Teixeira", "evidence": [("tat", 1, 2), ("tat", 4, 5)]},
    "c": {"label": "Yushan", "evidence": [("yushan", 1, 2), ("yushan_ph", 4, 5)]},
    # Not listed: the label and the person of item a, so it shows the list is the selection.
    "d": {"label": "David Tizzard", "evidence": [("david", 1, 2)]},
}
LISTED = ["a", "b", "c"]


def _seed(engine: Engine) -> World:
    """A source, an item per ``ITEMS`` with a raw and an adfree transcript of eight segments, the
    evidence, and four chunks of the adfree one whose speakers are the writer's derivation."""
    world = World({}, {}, {}, {})
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        for short, nid, kind, label, _canon in ENTITIES:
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
            world.ents[short] = eid
        for short, _nid, _kind, _label, canon in ENTITIES:
            if canon:
                c.execute(
                    update(entities)
                    .where(entities.c.entity_id == world.ents[short])
                    .values(canonical_id=world.ents[canon])
                )
        for n, (key, spec) in enumerate(ITEMS.items(), start=1):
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
            by_seq: Dict[int, Optional[int]] = {}
            for variant in ("raw", "adfree"):
                doc = c.execute(
                    documents.insert()
                    .values(item_id=item_id, kind="transcript", variant=variant)
                    .returning(documents.c.document_id)
                ).scalar_one()
                world.docs[(key, variant)] = doc
                for seq, base in enumerate(SHAPE):
                    label = spec.get("labels", {}).get(
                        seq, spec["label"] if base == NAMED else base
                    )
                    named = spec.get("named", {}).get(seq)
                    by_seq[seq] = world.ents[named] if named else None
                    c.execute(
                        segments.insert().values(
                            item_id=item_id,
                            document_id=doc,
                            seq=seq,
                            text=f"{key} {variant} {seq}",
                            speaker_label=label,
                            speaker_id=by_seq[seq],
                        )
                    )
            adfree = world.docs[(key, "adfree")]
            for n_ev, (who, first, last) in enumerate(spec["evidence"]):
                c.execute(
                    evidence.insert().values(
                        natural_id=f"ev:{key}:{n_ev}",
                        item_id=item_id,
                        document_id=adfree,
                        speaker_id=world.ents[who],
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


def _entry(w: World, key: str, basis: str) -> Dict[str, str]:
    who = {"a": "person:david-tizzard", "b": "person:tatiana-teixeira", "c": "person:yushan"}[key]
    return {"item": w.items[key], "label": ITEMS[key]["label"], "entity": who, "basis": basis}


def _entries(w: World) -> List[Dict[str, str]]:
    return [
        _entry(w, "a", "stored_label"),
        _entry(w, "b", "hand_confirmed"),
        _entry(w, "c", "canonical_twin"),
    ]


def _list(tmp_path: Path, entries: List[Dict[str, str]]) -> Path:
    path = tmp_path / "0083.json"
    doc = {"migration": m.MIGRATION_ID, "entries": entries}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _run(migrator: Engine, list_file: Path, expected: Optional[m.Listed] = None, **kw: Any) -> Any:
    """Run 0083 with ``list_file`` as apply's list; verify's constants are the list's entries
    unless ``expected`` is given (the shipped constants name prod's items, not these)."""
    migration = m.SegmentSpeakersByStoredLabelMigration()
    migration.list_file = list_file
    migration.expected = expected if expected is not None else m.parse_list(list_file.read_bytes())
    return run_migration(migrator, migration, options={}, **kw)


def _rows(engine: Engine, table: Any, *order: Any) -> List[Tuple[Any, ...]]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(select(table).order_by(*order)).all()]


def _digest(engine: Engine) -> str:
    """One hash over every row of the three tables the migration writes."""
    parts = [
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq),
        _rows(engine, search_chunks, search_chunks.c.chunk_id),
        _rows(engine, content_items, content_items.c.item_id),
    ]
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _segment_state(engine: Engine) -> Dict[Tuple[int, int, int], Tuple[Any, ...]]:
    with engine.connect() as c:
        rows = c.execute(select(segments)).all()
    return {(r.item_id, r.document_id, r.seq): tuple(r) for r in rows}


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


def _expected_speaker(w: World, key: str) -> int:
    return w.ents["yushan" if key == "c" else {"a": "david", "b": "tat"}[key]]


def test_apply_names_exactly_the_listed_segments_and_the_chunks_follow(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before, chunks_before, stamps = _segment_state(engine), _chunks(engine), _stamps(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)))
    after = _segment_state(engine)
    names = {w.item_ids[key]: ITEMS[key]["label"] for key in LISTED}
    named = {k for k, v in before.items() if names.get(k[0]) == v[7] and v[5] is None}
    assert len(named) == 28
    for at, state in after.items():
        if at in named:
            item = next(k for k, v in w.item_ids.items() if v == at[0])
            assert state[5] == _expected_speaker(w, item)
            assert state[:5] == before[at][:5] and state[6:] == before[at][6:]
        else:
            assert state == before[at]
    chunks = _chunks(engine)
    for key in LISTED:
        who = _expected_speaker(w, key)
        for start, end in CHUNKS:
            held = chunks[f"chunk:{key}:{start}-{end}"]
            was = chunks_before[f"chunk:{key}:{start}-{end}"]
            wanted = {
                s
                for q in range(start, end + 1)
                for s in [after[(w.item_ids[key], w.docs[(key, "adfree")], q)][5]]
                if s is not None
            }
            assert held == sorted(wanted)
            assert set(was) <= set(held)
            if SHAPE[start : end + 1].count(NAMED):
                assert who in held
    assert chunks["chunk:a:0-0"] == [] and chunks["chunk:a:3-5"] == sorted(
        [w.ents["david"], w.ents["jihoon"]]
    )
    for key in ("d",):
        for k, v in chunks_before.items():
            if k.startswith(f"chunk:{key}:"):
                assert chunks[k] == v
    now = _stamps(engine)
    assert {k for k in now if now[k] != stamps[k]} == {w.items[k] for k in LISTED}
    assert _receipts_by_table(engine) == {"segments": 28, "search_chunks": 9, "content_items": 3}
    counts = outcome.result["counts"]
    assert (counts["entries"], counts["segments"], counts["chunks"], counts["refused"]) == (
        3,
        28,
        9,
        0,
    )
    assert outcome.result["verify"]["ok"] is True


NO_EVIDENCE = "no evidence row of the item names"
NO_SPAN = "span rule: no evidence span of the entity in the item"
OTHERS = "another entity speaks in the item's evidence with the label"


def _break(engine: Engine, w: World, case: str) -> str:
    """Put the corpus in the state of one refusal; returns the word the refusal names."""
    ent, item = w.ents, w.item_ids
    with engine.begin() as c:
        if case == "label":
            c.execute(
                update(entities).where(entities.c.entity_id == ent["david"]).values(label="David T")
            )
            return "label"
        if case == "twin_repointed":
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent["yushan_ph"])
                .values(canonical_id=ent["yushan_ph"])
            )
            return "twin"
        if case == "twin_label_unheld":
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent["yushan_ph"])
                .values(label="Yu-Shan")
            )
            return "holds"
        if case == "span_moved":
            c.execute(
                update(evidence)
                .where(evidence.c.natural_id == "ev:b:0")
                .values(start_seq=0, end_seq=1, end_offset=3)
            )
            return "span"
        if case == "not_a_person":
            c.execute(
                update(entities).where(entities.c.entity_id == ent["david"]).values(type="org")
            )
            return "person"
        if case == "not_own_canonical":
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent["tat"])
                .values(canonical_id=ent["other"])
            )
            return "canonical"
        if case == "voice_type":
            c.execute(
                update(segments)
                .where(
                    segments.c.item_id == item["b"],
                    segments.c.document_id == w.docs[("b", "raw")],
                    segments.c.seq == 1,
                )
                .values(voice_type="person")
            )
            return "voice_type"
        if case == "another_id":
            c.execute(
                update(segments)
                .where(
                    segments.c.item_id == item["b"],
                    segments.c.document_id == w.docs[("b", "adfree")],
                    segments.c.seq == 4,
                )
                .values(speaker_id=ent["other"])
            )
            return "another"
        if case == "no_evidence":
            c.execute(evidence.delete().where(evidence.c.item_id == item["a"]))
            return NO_EVIDENCE
        if case == "clash":
            eid = c.execute(
                entities.insert()
                .values(
                    natural_id="person:david-tizzard-2",
                    type="person",
                    label="David Tizzard",
                    normalized_label="david tizzard",
                    canonical_id=0,
                )
                .returning(entities.c.entity_id)
            ).scalar_one()
            c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
            c.execute(
                evidence.insert().values(
                    natural_id="ev:a:clash",
                    item_id=item["a"],
                    document_id=w.docs[("a", "adfree")],
                    speaker_id=eid,
                    start_seq=3,
                    start_offset=0,
                    end_seq=3,
                    end_offset=4,
                    text="quote",
                )
            )
            return "another entity"
        if case == "nothing_pending":
            c.execute(
                update(segments)
                .where(
                    segments.c.item_id == item["b"], segments.c.speaker_label == "Tatiana Teixeira"
                )
                .values(speaker_id=ent["tat"])
            )
            return "no segment"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "label",
        "twin_repointed",
        "twin_label_unheld",
        "span_moved",
        "not_a_person",
        "not_own_canonical",
        "voice_type",
        "another_id",
        "no_evidence",
        "clash",
        "nothing_pending",
    ],
)
def test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    w = _seed(engine)
    reason = _break(engine, w, case)
    before = _digest(engine)
    item = {
        "label": "a",
        "not_a_person": "a",
        "no_evidence": "a",
        "clash": "a",
        "twin_repointed": "c",
        "twin_label_unheld": "c",
    }.get(case, "b")
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    message = str(refused.value)
    assert w.items[item] in message and ITEMS[item]["label"] in message and reason in message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {}


def test_an_entry_with_no_evidence_names_the_rule_it_trips(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Rule 3b needs a span of what resolves to the entity, which is rule 2's own set, so 3b
    cannot fail alone: a stored_label entry (no 3b) trips rule 2 only, a hand_confirmed one both."""
    w = _seed(engine)
    before = _digest(engine)
    with engine.begin() as c:
        c.execute(evidence.delete().where(evidence.c.item_id == w.item_ids["a"]))
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    stored = str(refused.value)
    assert "1 refusal(s)" in stored and NO_EVIDENCE in stored and NO_SPAN not in stored
    with engine.begin() as c:
        c.execute(evidence.delete().where(evidence.c.item_id == w.item_ids["b"]))
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    both = str(refused.value)
    assert "3 refusal(s)" in both and both.count(NO_EVIDENCE) == 2 and both.count(NO_SPAN) == 1
    assert f"{w.items['b']} 'Tatiana Teixeira': {NO_SPAN}" in both
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_a_twin_refuses_when_another_entity_speaks_with_the_label(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The twin's two resolving speakers are intact, so only the others rule can refuse."""
    w = _seed(engine)
    with engine.begin() as c:
        eid = c.execute(
            entities.insert()
            .values(
                natural_id="person:yu-shan-2",
                type="person",
                label="Yu Shan",
                normalized_label="yu shan",
                canonical_id=0,
            )
            .returning(entities.c.entity_id)
        ).scalar_one()
        c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
        c.execute(
            evidence.insert().values(
                natural_id="ev:c:clash",
                item_id=w.item_ids["c"],
                document_id=w.docs[("c", "adfree")],
                speaker_id=eid,
                start_seq=7,
                start_offset=0,
                end_seq=7,
                end_offset=4,
                text="quote",
            )
        )
    before = _digest(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, _entries(w)))
    message = str(refused.value)
    assert "1 refusal(s)" in message and f"{OTHERS}: [{eid}]" in message
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


@pytest.mark.parametrize(
    "change", ["missing", "extra", "other_entity", "other_label", "other_basis"]
)
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    full = m.parse_list(_list(tmp_path, _entries(w)).read_bytes())
    entries = _entries(w)
    if change == "missing":
        entries = entries[:2]
    elif change == "extra":
        entries.append(_entry(w, "a", "stored_label") | {"item": w.items["d"]})
    elif change == "other_entity":
        entries[1]["entity"] = "person:david-tizzard"
    elif change == "other_label":
        entries[0]["label"] = "David"
    else:
        entries[0]["basis"] = "hand_confirmed"
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="list"):
        _run(migrator, _list(tmp_path, entries), expected=full)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_a_list_with_an_unknown_basis_or_a_repeated_item_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    entries = _entries(w)
    entries[0]["basis"] = "hunch"
    with pytest.raises(RowsRefused, match="basis"):
        m.parse_list(_list(tmp_path, entries).read_bytes())
    twice = _entries(w) + [_entries(w)[0]]
    with pytest.raises(RowsRefused, match="twice"):
        m.parse_list(_list(tmp_path, twice).read_bytes())


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before = _digest(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)), dry_run=True)
    assert outcome.result["counts"]["segments"] == 28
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
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == 40
    assert _digest(engine) == before
    _run(migrator, path)
    assert (_segment_state(engine), _chunks(engine)) == applied


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    migration = m.SegmentSpeakersByStoredLabelMigration()
    migration.expected = m.parse_list(_list(tmp_path, _entries(w)).read_bytes())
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


def test_verify_re_checks_the_span_rule(engine: Engine, migrator: Engine, tmp_path: Path) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = m.SegmentSpeakersByStoredLabelMigration()
    migration.expected = m.parse_list(path.read_bytes())
    with engine.begin() as c:
        c.execute(
            update(evidence)
            .where(evidence.c.natural_id == "ev:b:0")
            .values(start_seq=0, end_seq=1, end_offset=3)
        )
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "span" in message


def _extra_receipt(engine: Engine, table: str, before: Dict[str, Any]) -> None:
    """One more receipt on the latest run of 0083, of the shape the framework writes."""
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
    ],
)
def test_verify_refuses_a_receipt_the_apply_does_not_write(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str, message: str
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = m.SegmentSpeakersByStoredLabelMigration()
    migration.expected = m.parse_list(path.read_bytes())
    with migrator.connect() as c:
        assert migration.verify_rows(c)[0] is True
    unlisted = {"item_id": w.item_ids["d"]}
    if case == "other_table":
        _extra_receipt(engine, "entities", {"entity_id": w.ents["david"]})
    elif case == "unlisted_stamp":
        _extra_receipt(engine, "content_items", unlisted)
    elif case == "unlisted_chunk":
        _extra_receipt(engine, "search_chunks", unlisted)
    else:
        _extra_receipt(
            engine,
            "segments",
            unlisted | {"speaker_id": None, "voice_type": None, "speaker_label": "David Tizzard"},
        )
    with migrator.connect() as c:
        ok, said = migration.verify_rows(c)
    assert ok is False and message in said


def test_the_shipped_constants_are_the_shipped_list() -> None:
    assert m.EXPECTED == m.load_list()


def test_the_shipped_list_is_the_records_eight_entries() -> None:
    listed = m.load_list()
    assert len(listed) == 8
    assert sorted(e.basis for e in listed.values()) == sorted(
        ["stored_label"] * 2 + ["hand_confirmed"] * 3 + ["canonical_twin"] * 3
    )
    assert listed["cbd19afe-4f0a-4c12-82b4-dd79afd8d5a5"] == m.Entry(
        "David Tizzard", "person:david-tizzard", "stored_label"
    )
    assert listed["0f5fa6cc-9139-43f1-98fc-34b28f9e12c2"] == m.Entry(
        "João Jaroszynski Silva", "person:joao-jaroszynski-silva", "stored_label"
    )
    assert listed["ad9a591b-bcaa-40e6-8a1c-353e1bbb0704"] == m.Entry(
        "Tatiana Teixeira", "person:tatiana-teixeira", "hand_confirmed"
    )
    assert listed["https://iono.fm/e/1732633"] == m.Entry(
        "Dr Carla Mitchell", "person:carla-mitchell", "hand_confirmed"
    )
    swyx = "person:unresolved-swyx-01a1c6f7-44d3-7eaf-95ea-cb9de51baff2"
    assert listed["01a1c6f7-44d3-7eaf-95ea-cb9de51baff2"] == m.Entry("swyx", swyx, "hand_confirmed")
    assert listed["1_2766140"] == m.Entry("Yushan", "person:yushan", "canonical_twin")
    assert listed["43627a93-796f-4805-89ae-76c7bed4997d"] == m.Entry(
        "Amanda Aronczyk", "person:amanda-aronchik", "canonical_twin"
    )
    assert listed["84e80865-2556-470a-9f62-d1106c5aede6"] == m.Entry(
        "Jeff Guo", "person:jeff-guo", "canonical_twin"
    )


def test_the_two_operator_acceptances_ride_on_their_entries() -> None:
    doc = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
    accepted = {
        e["item"]: e["operator_accepted"] for e in doc["entries"] if "operator_accepted" in e
    }
    assert set(accepted) == {
        "https://iono.fm/e/1732633",
        "01a1c6f7-44d3-7eaf-95ea-cb9de51baff2",
    }
    assert "seq 174" in accepted["https://iono.fm/e/1732633"]
    assert "back-channel" in accepted["01a1c6f7-44d3-7eaf-95ea-cb9de51baff2"]
