"""0094: a voice that wrongly shares a host's name is unnamed on rows, by a list."""

from __future__ import annotations

import copy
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
    item_sidecars,
    migration_receipts,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0094_shared_name_voices_unnamed as m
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
HOST, HOST2 = "Rowan Vale", "Mira O'Dell"
ENTITIES = [
    ("host", "person:rowan-vale", HOST),
    ("host2", "person:mira-odell", HOST2),
    ("other", "person:other", "Other"),
]
#: Every item's segments, seq 0..: ``(voice, label, role, bound to)``. SPEAKER_00 shares the host's
#: name with SPEAKER_02, the voice that keeps it; SPEAKER_01 is the second host.
SEGS: List[Tuple[str, str, Optional[str], Optional[str]]] = [
    ("SPEAKER_02", HOST, "host", "host"),
    ("SPEAKER_00", HOST, "host", "host"),
    ("SPEAKER_00", HOST, "host", "host"),
    ("SPEAKER_01", HOST2, "host", "host2"),
    ("SPEAKER_02", HOST, "host", "host"),
    ("SPEAKER_00", HOST, "host", "host"),
]
UNNAMED = "SPEAKER_00"
#: Quotes ``(first, last seq, credited to)`` on the adfree document; q0 and q1 start in SPEAKER_00.
QUOTES = [(1, 2, "host"), (5, 5, "host"), (0, 0, "host"), (3, 3, "host2"), (4, 4, "host")]
LISTED = [0, 1]
#: Supporting quotes per insight in ``ord`` order: i0 loses its person; i1 passes to its second
#: quote's person; i2 is untouched; i3's first quote is uncredited, its second keeps the host.
INSIGHTS = {"i0": [0], "i1": [1, 3], "i2": [2], "i3": [0, 4]}
CHUNKS = [(0, 2), (1, 2), (3, 5), (5, 5)]
TURNS = [
    ("t0000", "SPEAKER_02"),
    ("t0001", "SPEAKER_00"),
    ("t0002", "SPEAKER_01"),
    ("t0003", "SPEAKER_00"),
]
ITEMS = ["a", "u"]


@dataclass
class World:
    items: Dict[str, str]
    item_ids: Dict[str, int]
    ents: Dict[str, int]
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


def _seed(engine: Engine) -> World:
    """A source; item ``a`` (listed) and its twin ``u``, each with a raw and an adfree transcript
    of ``SEGS``, quotes, insights and attribution, chunks and a ``turns`` sidecar."""
    world = World({}, {}, {}, {})
    with engine.begin() as c:
        source_id = c.execute(
            sources.insert()
            .values(natural_id=SOURCE, content_type="news_article", title="Blog")
            .returning(sources.c.source_id)
        ).scalar_one()
        for short, nid, label in ENTITIES:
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
            world.ents[short] = int(eid)
        ent = world.ents
        for n, key in enumerate(ITEMS, start=1):
            row = item_row(
                _news(
                    item_id=f"item:news_article:{n:04d}",
                    source_id=SOURCE,
                    url=f"https://blog.example/{n}",
                    serveable="summary",
                )
            )
            item_id = int(
                c.execute(
                    content_items.insert()
                    .values(**row, source_id=source_id, source_attrs={})
                    .returning(content_items.c.item_id)
                ).scalar_one()
            )
            world.items[key], world.item_ids[key] = row["natural_id"], item_id
            docs = {}
            for variant in ("raw", "adfree"):
                docs[variant] = int(
                    c.execute(
                        documents.insert()
                        .values(item_id=item_id, kind="transcript", variant=variant)
                        .returning(documents.c.document_id)
                    ).scalar_one()
                )
                for seq, (voice, label, role, bound) in enumerate(SEGS):
                    c.execute(
                        segments.insert().values(
                            item_id=item_id,
                            document_id=docs[variant],
                            seq=seq,
                            text=f"{key} {variant} {seq}",
                            speaker_label=label,
                            speaker_role=role,
                            voice_id=voice,
                            speaker_id=ent[bound] if bound else None,
                        )
                    )
            ev_ids = []
            for n_ev, (first, last, who) in enumerate(QUOTES):
                ev_ids.append(
                    c.execute(
                        evidence.insert()
                        .values(
                            natural_id=f"q:{key}:{n_ev}",
                            item_id=item_id,
                            document_id=docs["adfree"],
                            speaker_id=ent[who],
                            start_seq=first,
                            start_offset=0,
                            end_seq=last,
                            end_offset=4,
                            text="quote",
                        )
                        .returning(evidence.c.evidence_id)
                    ).scalar_one()
                )
            for rank, (name, qs) in enumerate(INSIGHTS.items()):
                ins = int(
                    c.execute(
                        insert(insights)
                        .values(
                            natural_id=f"{key}:{name}",
                            item_id=item_id,
                            document_id=docs["adfree"],
                            insight_type="claim",
                            rank=rank,
                            routing_tag="surface",
                            text_origin="authored",
                            text=f"insight {name}",
                        )
                        .returning(insights.c.insight_id)
                    ).scalar_one()
                )
                world.insights[(key, name)] = ins
                for ord_, q in enumerate(qs):
                    c.execute(
                        insert(insight_support).values(
                            insight_id=ins, evidence_id=ev_ids[q], ord=ord_
                        )
                    )
                c.execute(
                    insert(insight_attribution).values(
                        insight_id=ins, person_id=ent[QUOTES[qs[0]][2]], item_id=item_id
                    )
                )
            for start, end in CHUNKS:
                speakers = sorted({ent[b] for _v, _l, _r, b in SEGS[start : end + 1] if b})
                c.execute(
                    search_chunks.insert().values(
                        natural_id=f"chunk:{key}:{start}-{end}",
                        item_id=item_id,
                        document_id=docs["adfree"],
                        start_seq=start,
                        start_offset=0,
                        end_seq=end,
                        end_offset=5,
                        speakers=speakers,
                    )
                )
            label_of = {v: (lab, r) for v, lab, r, _b in SEGS}
            turns = [
                {
                    "turn_id": t,
                    "speaker": v,
                    "speaker_label": label_of[v][0],
                    "speaker_role": label_of[v][1],
                    "x": 1,
                }
                for t, v in TURNS
            ]
            c.execute(
                insert(item_sidecars).values(
                    item_id=item_id, kind="turns", body={"version": 1, "turns": turns}
                )
            )
    return world


def _doc(w: World) -> Dict[str, Any]:
    a = w.items["a"]
    return {
        "migration": m.MIGRATION_ID,
        "voices": [
            {
                "item": a,
                "voice": UNNAMED,
                "label": HOST,
                "entity": "person:rowan-vale",
                "evidence": "seq 1-2 (answers as the guest); reader: CONFIRMED",
            }
        ],
        "quotes": [
            {"item": a, "quote": f"q:a:{q}", "credited": "person:rowan-vale"} for q in LISTED
        ],
    }


def _list(tmp_path: Path, doc: Dict[str, Any], name: str = "0094.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _migration(list_file: Path, expected: Optional[Path] = None) -> Any:
    """0094 with ``list_file`` as its list, held to ``expected``'s counts and sha256 (the list
    itself unless given)."""
    migration = m.SharedNameVoicesUnnamedMigration()
    migration.list_file = list_file
    listed = m.parse_list((expected or list_file).read_bytes())
    migration.expected_counts = m.counts_of(listed)
    migration.expected_sha256 = m.listed_sha256(listed)
    return migration


def _run(migrator: Engine, list_file: Path, expected: Optional[Path] = None, **kw: Any) -> Any:
    return run_migration(migrator, _migration(list_file, expected), options={}, **kw)


TABLES = [evidence, segments, item_sidecars, search_chunks, insight_attribution, content_items]


def _digest(engine: Engine) -> str:
    with engine.connect() as c:
        parts = [sorted(repr(tuple(r)) for r in c.execute(select(t)).all()) for t in TABLES]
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


RECEIPTS = {
    "evidence": 2,
    "segments": 6,
    "item_sidecars": 1,
    "search_chunks": 2,
    "insight_attribution": 3,
    "content_items": 1,
}


def _state(engine: Engine) -> Dict[str, Any]:
    with engine.connect() as c:
        return {
            "speakers": dict(c.execute(select(evidence.c.natural_id, evidence.c.speaker_id)).all()),
            "segs": {
                (r.item_id, r.document_id, r.seq): (r.speaker_label, r.speaker_role, r.speaker_id)
                for r in c.execute(select(segments)).all()
            },
            "chunks": {
                r[0]: list(r[1])
                for r in c.execute(select(search_chunks.c.natural_id, search_chunks.c.speakers))
            },
            "attribution": {
                (int(r[0]), int(r[1]))
                for r in c.execute(
                    select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
                )
            },
            "turns": {
                int(r[0]): r[1]["turns"]
                for r in c.execute(select(item_sidecars.c.item_id, item_sidecars.c.body))
            },
            "stamps": dict(
                c.execute(select(content_items.c.natural_id, content_items.c.updated_at)).all()
            ),
        }


def test_apply_unnames_the_listed_voice_and_its_derived_rows_follow(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    ent, a, u = w.ents, w.item_ids["a"], w.item_ids["u"]
    before = _state(engine)
    outcome = _run(migrator, _list(tmp_path, _doc(w)))
    after = _state(engine)
    assert after["speakers"]["q:a:0"] is None and after["speakers"]["q:a:1"] is None
    changed = {k for k in before["speakers"] if before["speakers"][k] != after["speakers"][k]}
    assert changed == {"q:a:0", "q:a:1"}
    for (item, doc, seq), value in after["segs"].items():
        if item == a and SEGS[seq][0] == UNNAMED:
            assert value == (UNNAMED, None, None)
        else:
            assert value == before["segs"][(item, doc, seq)]
    assert after["chunks"]["chunk:a:0-2"] == [ent["host"]]
    assert after["chunks"]["chunk:a:1-2"] == []
    assert after["chunks"]["chunk:a:3-5"] == sorted([ent["host"], ent["host2"]])
    assert after["chunks"]["chunk:a:5-5"] == []
    assert after["chunks"]["chunk:u:1-2"] == before["chunks"]["chunk:u:1-2"]
    ins = w.insights
    assert before["attribution"] - after["attribution"] == {
        (ins[("a", "i0")], ent["host"]),
        (ins[("a", "i1")], ent["host"]),
    }
    assert after["attribution"] - before["attribution"] == {(ins[("a", "i1")], ent["host2"])}
    turns = after["turns"][a]
    for t, (turn_id, voice) in zip(turns, TURNS):
        assert t["turn_id"] == turn_id and t["x"] == 1
        if voice == UNNAMED:
            assert (t["speaker_label"], t["speaker_role"]) == (UNNAMED, None)
        else:
            assert t == before["turns"][a][TURNS.index((turn_id, voice))]
    assert after["turns"][u] == before["turns"][u]
    stamped = {k for k in after["stamps"] if after["stamps"][k] != before["stamps"][k]}
    assert stamped == {w.items["a"]}
    assert _receipts_by_table(engine) == RECEIPTS
    assert outcome.result["verify"]["ok"] is True, outcome.result["verify"]


def _break(engine: Engine, w: World, case: str, doc: Dict[str, Any]) -> str:
    """Put the rows or the list in the state of one refusal; returns the words it names."""
    ent, a = w.ents, w.item_ids["a"]
    unnamed = segments.c.voice_id == UNNAMED
    with engine.begin() as c:
        if case == "not_served":
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == a)
                .values(served=0, withheld=True)
            )
            return "is not served"
        if case == "second_label":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, segments.c.seq == 5)
                .values(speaker_label="R. Vale")
            )
            return "is not the listed one"
        if case == "no_keeper":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, segments.c.voice_id == "SPEAKER_02")
                .values(speaker_id=ent["other"])
            )
            return "no other voice keeps"
        if case == "not_bound":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, unnamed, segments.c.seq == 2)
                .values(speaker_id=ent["other"])
            )
            return "not bound to"
        if case == "voice_type":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, unnamed, segments.c.seq == 2)
                .values(voice_type="commercial")
            )
            return "voice_type"
        if case == "quote_elsewhere":
            c.execute(update(evidence).where(evidence.c.natural_id == "q:a:0").values(start_seq=0))
            return "does not start in"
        if case == "quote_credit":
            c.execute(
                update(evidence)
                .where(evidence.c.natural_id == "q:a:0")
                .values(speaker_id=ent["other"])
            )
            return "is not credited to"
        if case == "quote_unlisted":
            doc["quotes"] = doc["quotes"][:1]
            return "is not listed"
        if case == "no_quote":
            doc["quotes"][0]["quote"] = "q:a:none"
            return "no such quote"
        if case == "no_entity":
            doc["voices"][0]["entity"] = "person:nobody"
            return "no entity"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "not_served",
        "second_label",
        "no_keeper",
        "not_bound",
        "voice_type",
        "quote_elsewhere",
        "quote_credit",
        "quote_unlisted",
        "no_quote",
        "no_entity",
    ],
)
def test_an_entry_the_rules_do_not_hold_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str
) -> None:
    w = _seed(engine)
    doc = _doc(w)
    reason = _break(engine, w, case, doc)
    before = _digest(engine)
    with pytest.raises(RowsRefused) as refused:
        _run(migrator, _list(tmp_path, doc))
    message = str(refused.value)
    assert reason in message and w.items["a"] in message, message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {}


@pytest.mark.parametrize("change", ["voice_missing", "quote_missing", "evidence_text"])
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    shipped = _list(tmp_path, _doc(w), "shipped.json")
    doc = copy.deepcopy(_doc(w))
    if change == "voice_missing":
        doc["voices"] = []
    elif change == "quote_missing":
        doc["quotes"] = doc["quotes"][:1]
    else:
        doc["voices"][0]["evidence"] = "another reading"
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="not the shipped list"):
        _run(migrator, _list(tmp_path, doc), expected=shipped)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_a_voice_listed_twice_is_refused(tmp_path: Path) -> None:
    doc = {
        "migration": m.MIGRATION_ID,
        "voices": [
            {"item": "i", "voice": UNNAMED, "label": HOST, "entity": "e", "evidence": "x"},
            {"item": "i", "voice": UNNAMED, "label": HOST, "entity": "e", "evidence": "y"},
        ],
        "quotes": [],
    }
    with pytest.raises(RowsRefused, match="listed twice"):
        m.parse_list(json.dumps(doc).encode("utf-8"))


def test_the_dry_run_writes_nothing_and_counts_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    before = _digest(engine)
    outcome = _run(migrator, _list(tmp_path, _doc(w)), dry_run=True)
    assert outcome.receipts == sum(RECEIPTS.values())
    assert outcome.result["verify"]["ok"] is True
    assert _digest(engine) == before


def test_a_second_apply_is_refused_and_undo_then_apply_writes_the_same(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    before = _digest(engine)
    _run(migrator, path)
    applied = {k: v for k, v in _state(engine).items() if k != "stamps"}
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    # Rule 1 refuses it as well: the voice's label is no longer the listed one.
    with engine.connect() as c:
        why = m._why_not(c, m.parse_list(path.read_bytes()))
    assert any("is not the listed one" in x for x in why), why
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == sum(RECEIPTS.values())
    assert _digest(engine) == before
    _run(migrator, path)
    assert {k: v for k, v in _state(engine).items() if k != "stamps"} == applied


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    with migrator.connect() as c:
        ok, message = _migration(path).verify_rows(c)
    assert ok is False and "still carries" in message, message
    _run(migrator, path)
    with migrator.connect() as c:
        ok, message = _migration(path).verify_rows(c)
    assert ok is True, message


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("chunk_speakers", "chunk"),
        ("_write_attribution", "attribution"),
        ("_write_voice", "voice"),
        ("_write_turns", "turn"),
    ],
)
def test_verify_fails_and_nothing_lands_when_a_surface_does_not_follow(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    message: str,
) -> None:
    w = _seed(engine)
    if target == "chunk_speakers":
        monkeypatch.setattr(m, "chunk_speakers", lambda by_seq, start, end: [])
    else:
        monkeypatch.setattr(m, target, lambda *a, **k: 0)
    before = _digest(engine)
    with pytest.raises(VerifyFailed, match=message):
        _run(migrator, _list(tmp_path, _doc(w)))
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


def test_verify_refuses_a_listed_quote_credited_again(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    _run(migrator, path)
    with engine.begin() as c:
        c.execute(
            update(evidence)
            .where(evidence.c.natural_id == "q:a:1")
            .values(speaker_id=w.ents["host"])
        )
    with migrator.connect() as c:
        ok, said = _migration(path).verify_rows(c)
    assert ok is False and "still carries a speaker" in said, said


def test_verify_refuses_when_the_voice_that_keeps_the_name_lost_it(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    _run(migrator, path)
    with engine.begin() as c:
        c.execute(
            update(segments)
            .where(segments.c.item_id == w.item_ids["a"], segments.c.voice_id == "SPEAKER_02")
            .values(speaker_id=None)
        )
    with migrator.connect() as c:
        ok, said = _migration(path).verify_rows(c)
    assert ok is False and "no other voice keeps" in said, said


def test_the_derived_rows_are_the_writers_own(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """After the apply, the chunk writer's refresh and ``derive_attribution`` change nothing."""
    from podcast_scraper.db.corpus_attribution import derive_attribution
    from podcast_scraper.db.search_chunks_writer import refresh_item_chunk_speakers

    w = _seed(engine)
    _run(migrator, _list(tmp_path, _doc(w)))
    stored = _state(engine)["attribution"]
    with engine.connect() as c:
        with c.begin():
            assert refresh_item_chunk_speakers(c, w.item_ids["a"]) == 0
            derive_attribution(c, [w.item_ids["a"]])
            got = {
                (int(r[0]), int(r[1]))
                for r in c.execute(
                    select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
                )
            }
            assert got == stored
            c.rollback()


def _extra_receipt(engine: Engine, table: str, before: Dict[str, Any]) -> None:
    """One more receipt on the latest run of 0094, of the shape the framework writes."""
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
        ("unlisted_quote", "an evidence receipt that is not a listed quote's"),
        ("other_voice", "a segment receipt that is not a listed voice's"),
        ("other_sidecar", "a sidecar receipt that is not a listed item's turns"),
        ("unlisted_chunk", "a receipt of an item the list does not name"),
    ],
)
def test_verify_refuses_a_receipt_the_apply_does_not_write(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str, message: str
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    _run(migrator, path)
    with migrator.connect() as c:
        assert _migration(path).verify_rows(c)[0] is True
    a, u = w.item_ids["a"], w.item_ids["u"]
    extras: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "other_table": ("entities", {"entity_id": w.ents["host"]}),
        "unlisted_stamp": ("content_items", {"item_id": u}),
        "unlisted_quote": ("evidence", {"item_id": a, "natural_id": "q:a:2"}),
        "other_voice": ("segments", {"item_id": a, "voice_id": "SPEAKER_02"}),
        "other_sidecar": ("item_sidecars", {"item_id": a, "kind": "context"}),
        "unlisted_chunk": ("search_chunks", {"item_id": u}),
    }
    _extra_receipt(engine, *extras[case])
    with migrator.connect() as c:
        ok, said = _migration(path).verify_rows(c)
    assert ok is False and message in said, said


def test_verify_refuses_a_list_file_that_is_not_the_expected_one(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    _run(migrator, path)
    migration = _migration(path)
    migration.expected_sha256 = "0" * 64
    with migrator.connect() as c:
        ok, message = migration.verify_rows(c)
    assert ok is False and "sha256" in message


#: 0094's two items on the clone, by natural id, and 3328's, which left the list (§3).
ITEMS_0094 = 2


def test_the_shipped_list_is_the_records() -> None:
    listed = m.load_list()
    assert m.counts_of(listed) == m.EXPECTED_COUNTS == {"voices": 2, "quotes": 25}
    assert m.listed_sha256(listed) == m.EXPECTED_SHA256
    assert len({v.item for v in listed.voices}) == ITEMS_0094
    assert {q.item for q in listed.quotes} == {v.item for v in listed.voices}
