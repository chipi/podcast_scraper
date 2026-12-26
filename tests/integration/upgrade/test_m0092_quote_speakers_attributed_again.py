"""0092: a feed's quotes take the speaker GI's own rule gives them, on rows, by a measured list."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest
from sqlalchemy import create_engine, func, insert, select, update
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
    insight_attribution,
    insight_support,
    insights,
    migration_receipts,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0092_quote_speakers_attributed_again as m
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
HOST, GUEST = "Rowan Vale", "Mira O'Dell"
#: Every seeded item's segments, seq 0..8: ``(voice, label, voice_type)``. The guest's segment
#: label keeps an apostrophe its stored label drops, so only ``comparable`` matches them.
SHAPE: List[Tuple[str, str, Optional[str]]] = [
    ("SPEAKER_00", HOST, None),
    ("SPEAKER_00", HOST, None),
    ("SPEAKER_01", GUEST, None),
    ("SPEAKER_01", GUEST, None),
    ("SPEAKER_02", "SPEAKER_02", None),
    ("SPEAKER_01", GUEST, None),
    ("SPEAKER_00", HOST, None),
    ("SPEAKER_03", "SPEAKER_03", "commercial"),
    ("SPEAKER_00", HOST, None),
    # The host reading an ad: a person's label with a voice type, which the write leaves alone.
    ("SPEAKER_00", HOST, "commercial"),
]
BOUND_SEQS = [i for i, (_v, label, t) in enumerate(SHAPE) if label in (HOST, GUEST) and t is None]
#: The quotes ``(first, last seq, the person the replay credits or None)``: q0 and q1 are plain;
#: q2 follows the unnamed voice, so the exclusion rule drops it; q3 follows the commercial voice,
#: whose type is outside the rule's set, so it is kept; q4 the replay leaves uncredited.
QUOTES: List[Tuple[int, int, Optional[str]]] = [
    (0, 1, "rep"),
    (2, 2, "guest"),
    (5, 5, "guest"),
    (8, 8, "rep"),
    (6, 6, None),
]
LISTED_QUOTES = [0, 1, 3]
#: The adfree document's chunks: all list nobody before; (4, 4) lists nobody after either.
CHUNKS = [(0, 1), (2, 4), (4, 4), (5, 7), (8, 8)]
#: Each insight's supporting quotes in ``ord`` order: i0's first quote stays uncredited, so its
#: attribution is its second's; i2's one quote is the dropped one; i3 has none.
INSIGHTS = {"i0": [4, 0], "i1": [1], "i2": [2], "i3": []}
#: A stale attribution row the seed stores, which the readers' rule no longer gives.
STALE = ("i2", "other")


@dataclass
class World:
    """What ``_seed`` made, by short name."""

    items: Dict[str, str]
    item_ids: Dict[str, int]
    ents: Dict[str, int]
    docs: Dict[Tuple[str, str], int]
    insights: Dict[Tuple[str, str], int]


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


#: ``(short name, natural id, stored label)``, all persons.
ENTITIES: List[Tuple[str, str, str]] = [
    ("rep", "person:rowan-vale", HOST),
    ("guest", "person:mira-odell", "Mira ODell"),
    ("other", "person:other", "Other"),
    ("twin", "person:rowan-vale-2", "Rowan-Vale"),
]
ITEMS = ["listed", "unlisted"]
PERSON = {"rep": "person:rowan-vale", "guest": "person:mira-odell"}


def _entity(c: Any, nid: str, label: str) -> int:
    eid = c.execute(
        entities.insert()
        .values(
            natural_id=nid,
            type="person",
            label=label,
            normalized_label=" ".join(label.lower().split()),
            canonical_id=0,
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
    return int(eid)


def _seed(engine: Engine) -> World:
    """A source, two items with a raw and an adfree transcript of ``SHAPE``, the quotes and
    insights on the adfree one (no quote credited), and its chunks listing nobody."""
    world = World({}, {}, {}, {}, {})
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        for short, nid, label in ENTITIES:
            world.ents[short] = _entity(c, nid, label)
        for n, key in enumerate(ITEMS, start=1):
            row = item_row(
                _news(
                    item_id=f"item:news_article:{n:04d}",
                    source_id=SOURCE,
                    url=f"https://blog.example/{n}",
                    serveable="summary",
                )
            )
            item_id = c.execute(
                content_items.insert()
                .values(**row, source_id=source_id, source_attrs={})
                .returning(content_items.c.item_id)
            ).scalar_one()
            world.items[key], world.item_ids[key] = row["natural_id"], int(item_id)
            for variant in ("raw", "adfree"):
                doc = c.execute(
                    documents.insert()
                    .values(item_id=item_id, kind="transcript", variant=variant)
                    .returning(documents.c.document_id)
                ).scalar_one()
                world.docs[(key, variant)] = int(doc)
                for seq, (voice, label, vtype) in enumerate(SHAPE):
                    c.execute(
                        segments.insert().values(
                            item_id=item_id,
                            document_id=doc,
                            seq=seq,
                            text=f"{key} {variant} {seq}",
                            speaker_label=label,
                            voice_id=voice,
                            voice_type=vtype,
                        )
                    )
            adfree = world.docs[(key, "adfree")]
            ev_ids: List[int] = []
            for n_ev, (first, last, _who) in enumerate(QUOTES):
                ev_ids.append(
                    c.execute(
                        evidence.insert()
                        .values(
                            natural_id=f"q:{key}:{n_ev}",
                            item_id=item_id,
                            document_id=adfree,
                            start_seq=first,
                            start_offset=0,
                            end_seq=last,
                            end_offset=4,
                            text="quote",
                        )
                        .returning(evidence.c.evidence_id)
                    ).scalar_one()
                )
            for rank, (name, quotes) in enumerate(INSIGHTS.items()):
                ins = c.execute(
                    insert(insights)
                    .values(
                        natural_id=f"{key}:{name}",
                        item_id=item_id,
                        document_id=adfree,
                        insight_type="claim",
                        rank=rank,
                        routing_tag="surface",
                        text_origin="authored",
                        text=f"insight {name}",
                    )
                    .returning(insights.c.insight_id)
                ).scalar_one()
                world.insights[(key, name)] = int(ins)
                if name == STALE[0]:
                    c.execute(
                        insert(insight_attribution).values(
                            insight_id=ins, person_id=world.ents[STALE[1]], item_id=item_id
                        )
                    )
                for ord_, q in enumerate(quotes):
                    c.execute(
                        insert(insight_support).values(
                            insight_id=ins, evidence_id=ev_ids[q], ord=ord_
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
                        speakers=[],
                    )
                )
    return world


def _entries(w: World) -> List[Dict[str, str]]:
    return [
        {"item": w.items["listed"], "quote": f"q:listed:{q}", "person": PERSON[QUOTES[q][2] or ""]}
        for q in LISTED_QUOTES
    ]


def _list(tmp_path: Path, entries: List[Dict[str, str]]) -> Path:
    path = tmp_path / "0092.json"
    doc = {"migration": m.MIGRATION_ID, "entries": entries}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _migration(list_file: Path, expected: Optional[Path] = None) -> Any:
    """0092 with ``list_file`` as its list; the expected count and sha256 are ``expected``'s (the
    list itself unless given), since the shipped constants name prod's quotes, not these."""
    migration = m.QuoteSpeakersAttributedAgainMigration()
    migration.list_file = list_file
    entries = m.parse_list((expected or list_file).read_bytes())
    migration.expected_count = len(entries)
    migration.expected_sha256 = m.entries_sha256(entries)
    return migration


def _run(migrator: Engine, list_file: Path, expected: Optional[Path] = None, **kw: Any) -> Any:
    return run_migration(migrator, _migration(list_file, expected), options={}, **kw)


def _rows(engine: Engine, table: Any, *order: Any) -> List[Tuple[Any, ...]]:
    with engine.connect() as c:
        return [tuple(r) for r in c.execute(select(table).order_by(*order)).all()]


def _digest(engine: Engine) -> str:
    """One hash over every row of the five tables the migration writes."""
    parts = [
        _rows(engine, evidence, evidence.c.evidence_id),
        _rows(engine, segments, segments.c.item_id, segments.c.document_id, segments.c.seq),
        _rows(engine, search_chunks, search_chunks.c.chunk_id),
        _rows(engine, insight_attribution, insight_attribution.c.insight_id),
        _rows(engine, content_items, content_items.c.item_id),
    ]
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


def _speakers(engine: Engine) -> Dict[str, Optional[int]]:
    with engine.connect() as c:
        return dict(c.execute(select(evidence.c.natural_id, evidence.c.speaker_id)).all())


def _segment_state(engine: Engine) -> Dict[Tuple[int, int, int], Dict[str, Any]]:
    with engine.connect() as c:
        rows = c.execute(select(segments)).mappings().all()
    return {(r["item_id"], r["document_id"], r["seq"]): dict(r) for r in rows}


def _chunks(engine: Engine) -> Dict[str, List[int]]:
    with engine.connect() as c:
        rows = c.execute(select(search_chunks.c.natural_id, search_chunks.c.speakers)).all()
    return {r[0]: list(r[1]) for r in rows}


def _attribution(engine: Engine) -> Dict[int, int]:
    with engine.connect() as c:
        rows = c.execute(
            select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
        ).all()
    return {int(r[0]): int(r[1]) for r in rows}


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


RECEIPTS = {
    "evidence": 3,
    "segments": 14,
    "search_chunks": 4,
    "insight_attribution": 3,
    "content_items": 1,
}


def test_apply_credits_the_listed_quotes_and_everything_derived_follows(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    seg_before, stamps = _segment_state(engine), _stamps(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)))
    rep, guest = w.ents["rep"], w.ents["guest"]
    who = {"rep": rep, "guest": guest}
    speakers = _speakers(engine)
    for key in ITEMS:
        for n, (_a, _b, credit) in enumerate(QUOTES):
            want = who[credit] if key == "listed" and n in LISTED_QUOTES and credit else None
            assert speakers[f"q:{key}:{n}"] == want
    listed = w.item_ids["listed"]
    for at, state in _segment_state(engine).items():
        label = SHAPE[at[2]][1]
        if at[0] == listed and at[2] in BOUND_SEQS:
            assert state["speaker_id"] == (rep if label == HOST else guest)
            assert {k: v for k, v in state.items() if k != "speaker_id"} == {
                k: v for k, v in seg_before[at].items() if k != "speaker_id"
            }
        else:
            assert state == seg_before[at]
    chunks = _chunks(engine)
    assert chunks["chunk:listed:0-1"] == [rep]
    assert chunks["chunk:listed:2-4"] == [guest]
    assert chunks["chunk:listed:4-4"] == []
    assert chunks["chunk:listed:5-7"] == sorted([rep, guest])
    assert chunks["chunk:listed:8-8"] == [rep]
    assert all(v == [] for k, v in chunks.items() if k.startswith("chunk:unlisted:"))
    assert _attribution(engine) == {
        w.insights[("listed", "i0")]: rep,
        w.insights[("listed", "i1")]: guest,
        w.insights[("unlisted", "i2")]: w.ents["other"],
    }
    now = _stamps(engine)
    assert {k for k in now if now[k] != stamps[k]} == {w.items["listed"]}
    assert _receipts_by_table(engine) == RECEIPTS
    counts = outcome.result["counts"]
    assert {k: counts[k] for k in ("entries", "quotes", "segments", "chunks", "refused")} == {
        "entries": 3,
        "quotes": 3,
        "segments": 14,
        "chunks": 4,
        "refused": 0,
    }
    assert (counts["attribution_added"], counts["attribution_removed"]) == (2, 1)
    assert outcome.result["verify"]["ok"] is True, outcome.result["verify"]


def _break(engine: Engine, w: World, case: str, entries: List[Dict[str, str]]) -> str:
    """Put the listed item or the list in the state of one refusal; returns the words it names."""
    ent, item = w.ents, w.item_ids["listed"]
    with engine.begin() as c:
        if case == "not_served":
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == item)
                .values(served=0, withheld=True)
            )
            return "is not served"
        if case == "no_quote":
            entries[0]["quote"] = "q:listed:none"
            return "no such quote in the item"
        if case == "credited_already":
            c.execute(
                update(evidence)
                .where(evidence.c.natural_id == "q:listed:0")
                .values(speaker_id=ent["other"])
            )
            return "already has a speaker"
        if case == "no_person":
            entries[0]["person"] = "person:nobody"
            return "no person person:nobody"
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
        if case == "start_label":
            c.execute(
                update(segments)
                .where(segments.c.item_id == item, segments.c.seq == 8)
                .values(speaker_label="Rowan V")
            )
            return "the start segment's label"
        if case == "span_label":
            c.execute(
                update(segments)
                .where(segments.c.item_id == item, segments.c.seq == 1)
                .values(speaker_label="Someone")
            )
            return "a segment of the span has another label"
        if case == "excluded":
            entries.append(
                {"item": w.items["listed"], "quote": "q:listed:2", "person": PERSON["guest"]}
            )
            return "adjoins another voice with no name"
        if case == "twin_label":
            entries[2]["person"] = "person:rowan-vale-2"
            return "two listed persons of the item share a label"
        if case == "listed_twice":
            entries.append(dict(entries[0]))
            return "listed twice"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "not_served",
        "no_quote",
        "credited_already",
        "no_person",
        "not_a_person",
        "not_own_canonical",
        "start_label",
        "span_label",
        "excluded",
        "twin_label",
    ],
)
def test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    w = _seed(engine)
    entries = _entries(w)
    reason = _break(engine, w, case, entries)
    before = _digest(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, entries))
    message = str(refused.value)
    assert w.items["listed"] in message and reason in message, message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {}


def test_an_unnamed_segment_of_the_quotes_own_voice_does_not_exclude_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """The exclusion rule is about another voice: the quote's own voice with no label beside it
    (here q1's next segment) leaves the credit in place."""
    w = _seed(engine)
    with engine.begin() as c:
        c.execute(
            update(segments)
            .where(segments.c.item_id == w.item_ids["listed"], segments.c.seq == 3)
            .values(speaker_label=None)
        )
    _run(migrator, _list(tmp_path, _entries(w)))
    assert _speakers(engine)["q:listed:1"] == w.ents["guest"]


def test_a_list_with_an_entry_twice_is_refused(tmp_path: Path, engine: Engine) -> None:
    w = _seed(engine)
    entries = _entries(w)
    _break(engine, w, "listed_twice", entries)
    with pytest.raises(RowsRefused, match="listed twice"):
        m.parse_list(_list(tmp_path, entries).read_bytes())


@pytest.mark.parametrize("change", ["missing", "extra", "other_person"])
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    shipped = _list(tmp_path, _entries(w))
    expected = tmp_path / "expected.json"
    expected.write_bytes(shipped.read_bytes())
    entries = _entries(w)
    if change == "missing":
        entries = entries[:2]
    elif change == "extra":
        entries.append({"item": w.items["listed"], "quote": "q:listed:4", "person": PERSON["rep"]})
    else:
        entries[0]["person"] = PERSON["guest"]
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="not the shipped list"):
        _run(migrator, _list(tmp_path, entries), expected=expected)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before = _digest(engine)
    outcome = _run(migrator, _list(tmp_path, _entries(w)), dry_run=True)
    counts = outcome.result["counts"]
    assert (counts["quotes"], counts["segments"], counts["chunks"]) == (3, 14, 4)
    assert outcome.result["verify"]["ok"] is True
    assert _digest(engine) == before


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    before = _digest(engine)
    _run(migrator, path)
    applied = (_speakers(engine), _segment_state(engine), _chunks(engine), _attribution(engine))
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    with engine.connect() as c:
        why = m._why_not(c, m.parse_list(path.read_bytes()))
    assert any("already has a speaker" in x for x in why)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == sum(RECEIPTS.values())
    assert _digest(engine) == before
    _run(migrator, path)
    again = (_speakers(engine), _segment_state(engine), _chunks(engine), _attribution(engine))
    assert again == applied


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    migration = _migration(path)
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "does not carry" in message
    _run(migrator, path)
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is True, message


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("chunk_speakers", "chunk"),
        ("_write_attribution", "attribution"),
        ("_write_segments", "segment"),
    ],
)
def test_verify_fails_and_nothing_lands_when_a_derived_surface_does_not_follow(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    message: str,
) -> None:
    """Verify derives each surface from the stored rows itself, so an apply that leaves one behind
    fails it and the transaction rolls back."""
    w = _seed(engine)
    if target == "chunk_speakers":
        monkeypatch.setattr(m, "chunk_speakers", lambda by_seq, start, end: [])
    else:
        monkeypatch.setattr(m, target, lambda *a, **k: 0)
    before = _digest(engine)
    with pytest.raises(VerifyFailed, match=message):
        _run(migrator, _list(tmp_path, _entries(w)))
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_the_derived_rows_are_the_writers_own(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """After the apply, the chunk writer's refresh and ``derive_attribution`` change nothing."""
    from podcast_scraper.db.corpus_attribution import derive_attribution
    from podcast_scraper.db.search_chunks_writer import refresh_item_chunk_speakers

    w = _seed(engine)
    _run(migrator, _list(tmp_path, _entries(w)))
    stored = _attribution(engine)
    with engine.connect() as c:
        with c.begin():
            assert refresh_item_chunk_speakers(c, w.item_ids["listed"]) == 0
            assert derive_attribution(c, [w.item_ids["listed"]]) == 2
            got = {
                int(r[0]): int(r[1])
                for r in c.execute(
                    select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
                ).all()
            }
            assert got == stored
            c.rollback()


def _extra_receipt(engine: Engine, table: str, before: Optional[Dict[str, Any]]) -> None:
    """One more receipt on the latest run of 0092, of the shape the framework writes."""
    with engine.begin() as c:
        mid, run = c.execute(
            select(migration_receipts.c.migration_id, func.max(migration_receipts.c.run_id))
            .where(migration_receipts.c.target_table == "evidence")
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
        ("unlisted_quote", "an evidence receipt that is not a listed uncredited quote"),
        ("unlisted_segment", "a segment receipt that is not a listed item's unbound segment"),
        ("unlisted_chunk", "a receipt of an item the list does not name"),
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
    if case == "other_table":
        _extra_receipt(engine, "entities", {"entity_id": w.ents["rep"]})
    elif case == "unlisted_stamp":
        _extra_receipt(engine, "content_items", unlisted)
    elif case == "unlisted_quote":
        _extra_receipt(
            engine,
            "evidence",
            {"item_id": w.item_ids["listed"], "natural_id": "q:listed:4", "speaker_id": None},
        )
    elif case == "unlisted_segment":
        _extra_receipt(
            engine,
            "segments",
            {"item_id": w.item_ids["listed"], "speaker_id": None, "voice_type": None}
            | {"speaker_label": "SPEAKER_02"},
        )
    else:
        _extra_receipt(engine, "search_chunks", unlisted)
    with migrator.connect() as c:
        ok, said = migration.verify_rows(c)
    assert ok is False and message in said, said


def test_verify_refuses_a_list_file_that_is_not_the_expected_one(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _entries(w))
    _run(migrator, path)
    migration = _migration(path)
    migration.expected_sha256 = "0" * 64
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "sha256" in message


#: 0093's items (2754, 2419), which the list must not reach (§4 spot check h).
ITEMS_0093 = {
    "20177d24-05ee-4c8a-92ea-5e7dd479e3c0",
    "brilliantexperience.podbean.com/d38b8e68-6623-381a-ad55-d229941f82e8",
}


def test_the_shipped_list_is_the_records_count_and_hash() -> None:
    entries = m.load_list()
    assert len(entries) == m.EXPECTED_COUNT == 1577
    assert m.entries_sha256(entries) == m.EXPECTED_SHA256
    assert m.EXPECTED_SHA256.startswith("0c5d187be04f")
    assert len({e.item for e in entries}) == 35
    assert not {e.item for e in entries} & ITEMS_0093
