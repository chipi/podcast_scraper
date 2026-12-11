"""0072: 0049's published names completed on rows, with every surface built from a voice's name."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest
from sqlalchemy import create_engine, insert, select, text, update
from sqlalchemy.engine import Engine

from podcast_scraper.db.corpus_attribution import derive_attribution
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    entities,
    evidence,
    identity_builds,
    identity_clusters,
    identity_members,
    insight_attribution,
    insight_support,
    insights,
    item_entities,
    item_nodes,
    item_sidecars,
    person_roles,
    search_chunks,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.identity.slugify import person_id
from podcast_scraper.upgrade import reviewer_verdicts as rv
from podcast_scraper.upgrade.migrations import m0072_published_names_completed as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
    VerifyFailed,
)
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

EP = "ep1"
PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
TOUCHED = (
    "segments",
    "documents",
    "evidence",
    "search_chunks",
    "insights",
    "insight_attribution",
    "person_roles",
    "item_entities",
    "item_nodes",
    "item_sidecars",
    "content_items",
)

# (voice, text) of the raw and adfree variants; a turn after the first starts with its newline.
OLD: List[Tuple[str, str]] = [
    ("SPEAKER_00", "Alice Old: Hello and welcome to the show today."),
    ("SPEAKER_01", "\nCarol Wrong: Thanks for having me on here."),
    ("SPEAKER_00", "\nAlice Old: Tell me about your work now."),
    ("SPEAKER_02", "\nDave Keep: I will chip in with a comment."),
    ("SPEAKER_01", "\nCarol Wrong: More thoughts from me about it."),
    ("SPEAKER_00", " And a closing remark without any prefix."),
]
NEW_TEXT: List[str] = [
    "Bob New: Hello and welcome to the show today.",
    "\nSPEAKER_01: Thanks for having me on here.",
    "\nBob New: Tell me about your work now.",
    OLD[3][1],
    "\nSPEAKER_01: More thoughts from me about it.",
    OLD[5][1],
]
OLD_TEXT = [t for _v, t in OLD]
CLEANED_OLD = [
    "Alice Old: Hello and welcome to the show today.\n"
    "Carol Wrong: Thanks for having me on here.\n"
    "Alice Old: Tell me about your work now.",
    "\nDave Keep: I will chip in with a comment.\nCarol Wrong: More thoughts from me about it.",
]
CLEANED_NEW = [
    "Bob New: Hello and welcome to the show today.\n"
    "SPEAKER_01: Thanks for having me on here.\n"
    "Bob New: Tell me about your work now.",
    "\nDave Keep: I will chip in with a comment.\nSPEAKER_01: More thoughts from me about it.",
]


def _sha(texts: Sequence[str]) -> str:
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Span:
    """A span as segment offsets and as offsets into the joined body, in one text version."""

    start_seq: int
    start_offset: int
    end_seq: int
    end_offset: int
    char_start: int
    char_end: int
    text: str


def _span(texts: Sequence[str], s_seq: int, s_anchor: str, e_seq: int, e_anchor: str) -> Span:
    """The span from the start of ``s_anchor`` in segment ``s_seq`` to the end of ``e_anchor`` in
    segment ``e_seq``."""
    so = texts[s_seq].index(s_anchor)
    eo = texts[e_seq].index(e_anchor) + len(e_anchor)
    cs = sum(len(t) for t in texts[:s_seq]) + so
    ce = sum(len(t) for t in texts[:e_seq]) + eo
    return Span(s_seq, so, e_seq, eo, cs, ce, "".join(texts)[cs:ce])


@dataclass(frozen=True)
class Quote:
    name: str
    voice: str
    old: Tuple[int, str, int, str]
    new: Tuple[int, str, int, str]


# Each quote's anchors in the old and in the new segment text.
QUOTES = [
    Quote("q1", "alice", (0, "Alice Old: Hello", 0, "Alice Old: Hello"), (0, "Bob New: Hello", 0, "Bob New: Hello")),
    Quote("q2", "alice", (0, "Hello and welcome", 0, "the show"), (0, "Hello and welcome", 0, "the show")),
    Quote("q3", "alice", (2, "Tell me", 2, "your work"), (2, "Tell me", 2, "your work")),
    Quote("q4", "carol", (1, "Thanks", 1, "having me"), (1, "Thanks", 1, "having me")),
    Quote("q5", "dave", (3, "I will", 3, "chip in"), (3, "I will", 3, "chip in")),
    Quote("q6", "carol", (4, "More", 4, "thoughts"), (4, "More", 4, "thoughts")),
    Quote("q7", "alice", (2, "about your", 3, "\nDave Keep: I will"), (2, "about your", 3, "\nDave Keep: I will")),
    Quote("q8", "alice", (5, "closing remark", 5, "closing remark"), (5, "closing remark", 5, "closing remark")),
]  # fmt: skip
# search chunks: (name, old anchors, new anchors, speakers before, speakers after) by person name.
CHUNKS = [
    ("c1", (0, "Alice Old:", 2, "Tell me"), (0, "Bob New:", 2, "Tell me"), ["alice", "carol"], ["bob"]),
    ("c2", (3, "I will", 4, "More thoughts"), (3, "I will", 4, "More thoughts"), ["carol"], []),
    ("c3", (5, "closing", 5, "remark"), (5, "closing", 5, "remark"), ["alice"], ["bob"]),
    ("c4", (3, "Dave Keep: I will", 3, "chip in"), (3, "Dave Keep: I will", 3, "chip in"), [], []),
]  # fmt: skip

# The insights: (name, first-quote voice order, support quotes, tier, grounded, surfaceable,
# routing, voice type, salience) before.
INSIGHTS = [
    ("i1", ["q2"], 2, True, None, "connect", None, 0.1),
    ("i2", ["q4"], 2, True, None, "surface", "person", 0.7667),
    ("i3", ["q5"], 2, True, True, "surface", "person", 0.9),
    ("i4", ["q6", "q3"], 1, False, None, "connect", None, 0.5),
]  # fmt: skip


@dataclass
class World:
    item: int
    docs: Dict[str, int]
    ent: Dict[str, int]
    ev: Dict[str, int]
    ins: Dict[str, int]
    chunk: Dict[str, int]
    migration: m.PublishedNamesCompletedMigration
    list_path: Path
    verdicts_dir: Path


def _write_inputs(
    directory: Path, rows: List[List[Optional[str]]], verdicts: List[Tuple[str, str, str, str]]
) -> Tuple[Path, Path]:
    """The list and verdicts files for ``rows`` (``[voice, old, old_role, new, new_role]``) and
    ``verdicts`` (``(voice, name, verdict, basis)``), the list fingerprint as the file header
    carries it."""
    directory.mkdir(parents=True, exist_ok=True)
    list_path = directory / "list.json"
    body = [
        [EP, v, old or "", orole or "", new or "", nrole or "", "why"]
        for v, old, orole, new, nrole in rows
    ]
    list_path.write_text(json.dumps({"voices": body}), encoding="utf-8")
    listed = m.load_list(list_path)
    header = [
        f"# migration: {m.MIGRATION_ID}",
        "# reviewed_commit: abc1234",
        f"# list_sha256: {rv.list_sha256(listed)}",
        "# reviewer: test",
        "# date: 2026-12-11",
        "\t".join(rv.COLUMNS_WITH_BASIS),
    ]
    line = rv.line_sha256("a deciding line")
    lines = [
        "\t".join([EP, "meta", voice, name, verdict, "evidence", basis, "3", line])
        for voice, name, verdict, basis in verdicts
    ]
    vdir = directory / "verdicts"
    vdir.mkdir(exist_ok=True)
    (vdir / f"{m.MIGRATION_ID}.tsv").write_text("\n".join(header + lines) + "\n", encoding="utf-8")
    return list_path, vdir


def _entity(c: Any, name: str) -> int:
    natural = person_id(name)
    entity_id = c.execute(
        insert(entities)
        .values(
            natural_id=natural,
            type="person",
            label=name,
            normalized_label=name.lower(),
            canonical_id=0,
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    c.execute(
        update(entities).where(entities.c.entity_id == entity_id).values(canonical_id=entity_id)
    )
    return int(entity_id)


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


@pytest.fixture
def world(engine: Engine, tmp_path: Path) -> World:
    list_path, vdir = _write_inputs(
        tmp_path / "inputs",
        [
            ["SPEAKER_00", "Alice Old", "host", "Bob New", "host"],
            ["SPEAKER_01", "Carol Wrong", "guest", None, None],
        ],
        [
            ("SPEAKER_00", "Bob New", "CORRECT", "self_intro"),
            ("SPEAKER_01", "Carol Wrong", "WRONG_PERSON", "another_person"),
        ],
    )
    migration = m.PublishedNamesCompletedMigration()
    migration.list_file = list_path
    migration.verdicts_dir = vdir
    with engine.begin() as c:
        source = ensure_source(
            c,
            {"feed": {"feed_id": generate_feed_id("https://a.example/feed.xml"), "title": "Show"}},
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id=EP,
                slug="ep1-slug",
                source_id=source,
                external_item_id="ext-1",
                content_type="podcast_episode",
                title="Episode 1",
                published_at=PUBLISHED,
                type_attrs={
                    "other": 1,
                    "speakers": [
                        {"id": "", "name": "Alice Old", "role": "host", "placed": True,
                         "voices": ["SPEAKER_00"], "source": "detector"},
                        {"id": "", "name": "Carol Wrong", "role": "guest", "placed": True,
                         "voices": ["SPEAKER_01"], "source": "detector"},
                        {"id": "", "name": "Dave Keep", "role": "guest", "placed": True,
                         "voices": ["SPEAKER_02"], "source": "detector"},
                    ],
                },  # fmt: skip
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
        ent = {
            k: _entity(c, name)
            for k, name in (("alice", "Alice Old"), ("bob", "Bob New"), ("carol", "Carol Wrong"))
        }
        docs: Dict[str, int] = {}
        for variant, texts in (("raw", OLD_TEXT), ("adfree", OLD_TEXT), ("cleaned", CLEANED_OLD)):
            docs[variant] = c.execute(
                insert(documents)
                .values(
                    item_id=item,
                    kind="transcript",
                    variant=variant,
                    version=1,
                    change_kind="created",
                    body_sha256=_sha(texts),
                )
                .returning(documents.c.document_id)
            ).scalar_one()
        label = {
            "SPEAKER_00": ("Alice Old", "host"),
            "SPEAKER_01": ("Carol Wrong", "guest"),
            "SPEAKER_02": ("Dave Keep", "guest"),
        }
        speaker = {"SPEAKER_00": ent["alice"], "SPEAKER_01": ent["carol"], "SPEAKER_02": None}
        for variant in ("raw", "adfree"):
            c.execute(
                insert(segments),
                [
                    {
                        "item_id": item,
                        "document_id": docs[variant],
                        "seq": seq,
                        "text": t,
                        "speaker_label": label[v][0],
                        "speaker_role": label[v][1],
                        "voice_type": None,
                        "voice_id": v,
                        "speaker_id": speaker[v],
                    }
                    for seq, (v, t) in enumerate(OLD)
                ],
            )
        c.execute(
            insert(segments),
            [
                {"item_id": item, "document_id": docs["cleaned"], "seq": seq, "text": t}
                for seq, t in enumerate(CLEANED_OLD)
            ],
        )
        who = {"alice": ent["alice"], "carol": ent["carol"], "dave": None}
        ev: Dict[str, int] = {}
        for n, q in enumerate(QUOTES):
            s = _span(OLD_TEXT, *q.old)
            ev[q.name] = c.execute(
                insert(evidence)
                .values(
                    natural_id=f"{EP}:{q.name}",
                    item_id=item,
                    document_id=docs["adfree"],
                    speaker_id=who[q.voice],
                    start_seq=s.start_seq,
                    start_offset=s.start_offset,
                    end_seq=s.end_seq,
                    end_offset=s.end_offset,
                    char_start=s.char_start,
                    char_end=s.char_end,
                    text=s.text,
                )
                .returning(evidence.c.evidence_id)
            ).scalar_one()
        ins: Dict[str, int] = {}
        for rank, (
            name,
            support,
            tier,
            grounded,
            surfaceable,
            routing,
            vtype,
            salience,
        ) in enumerate(INSIGHTS):
            ins[name] = c.execute(
                insert(insights)
                .values(
                    natural_id=f"{EP}:{name}",
                    item_id=item,
                    document_id=docs["adfree"],
                    insight_type="claim",
                    rank=rank,
                    salience=salience,
                    routing_tag=routing,
                    surfaceable=surfaceable,
                    grounded=grounded,
                    tier=tier,
                    text_origin="authored",
                    text=f"insight {name}",
                    speaker_voice_type=vtype,
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
            for ord_, quote in enumerate(support):
                c.execute(
                    insert(insight_support).values(
                        insight_id=ins[name], evidence_id=ev[quote], ord=ord_
                    )
                )
        chunk: Dict[str, int] = {}
        for name, old, _new, before, _after in CHUNKS:
            s = _span(OLD_TEXT, *old)
            chunk[name] = c.execute(
                insert(search_chunks)
                .values(
                    natural_id=f"{EP}:{name}",
                    item_id=item,
                    document_id=docs["adfree"],
                    start_seq=s.start_seq,
                    start_offset=s.start_offset,
                    end_seq=s.end_seq,
                    end_offset=s.end_offset,
                    speakers=sorted(ent[p] for p in before),
                )
                .returning(search_chunks.c.chunk_id)
            ).scalar_one()
        derive_attribution(c, [item])
        c.execute(insert(person_roles).values(item_id=item, person_id=ent["carol"], role="guest"))
        for role in ("contributes_to", "mentions"):
            c.execute(
                insert(item_entities).values(
                    item_id=item,
                    entity_id=ent["carol"],
                    role=role,
                    published_at=PUBLISHED,
                    content_type="podcast_episode",
                    edge_props=[{"role": "guest"}] if role == "contributes_to" else [],
                )
            )
        c.execute(
            insert(item_nodes).values(
                item_id=item, entity_id=ent["carol"], position=0, props={"label": "Carol Wrong"}
            )
        )
        c.execute(
            insert(item_sidecars).values(
                item_id=item,
                kind="speaker_diagnostics",
                body={
                    "voices": [
                        {
                            "voice": v,
                            "resolved_name": label[v][0],
                            "named": True,
                            "role": label[v][1],
                            "source": "detector",
                        }
                        for v in ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02")
                    ]
                },
            )
        )
    return World(item, docs, ent, ev, ins, chunk, migration, list_path, vdir)


def _snapshot(engine: Engine) -> Dict[str, List[str]]:
    """Every row of every table the migration may touch, as ``to_jsonb``, in a fixed order."""
    out: Dict[str, List[str]] = {}
    with engine.connect() as c:
        for table in TOUCHED:
            statement = f"SELECT to_jsonb(t) FROM corpus.{table} t"  # nosec B608
            rows = c.execute(text(statement)).scalars().all()
            out[table] = sorted(json.dumps(r, sort_keys=True) for r in rows)
        out["corpus_revision"] = [str(c.execute(select(corpus_revision.c.revision)).scalar_one())]
    return out


def _run(migrator: Engine, w: World, **kw: Any) -> Any:
    return run_migration(migrator, w.migration, options={}, **kw)


def _rows(engine: Engine, sql: str, **kw: Any) -> List[Any]:
    with engine.connect() as c:
        return list(c.execute(text(sql), kw).all())


def test_apply_writes_every_surface_of_the_two_voices(
    engine: Engine, migrator: Engine, world: World
) -> None:
    w = world
    outcome = _run(migrator, w)
    assert outcome.result["verify"]["ok"] is True
    counts = outcome.result["counts"]
    assert (counts["voices_listed"], counts["voices_written"], counts["episodes_written"]) == (
        2,
        2,
        1,
    )
    assert (counts["segments_text_rewritten"], counts["cleaned_prefixes_aligned"]) == (8, 4)
    assert counts["documents_corrected"] == 3
    assert (
        counts["kg_persons_added"],
        counts["kg_persons_demoted"],
        counts["kg_contributes_added"],
    ) == (1, 1, 1)

    bob, carol = w.ent["bob"], w.ent["carol"]

    # segments, raw and adfree: the speaker columns and the turn prefix
    expected_segments = [
        ("Bob New", "host", None, bob, NEW_TEXT[0]),
        (None, "guest", "unknown", None, NEW_TEXT[1]),
        ("Bob New", "host", None, bob, NEW_TEXT[2]),
        ("Dave Keep", "guest", None, None, NEW_TEXT[3]),
        (None, "guest", "unknown", None, NEW_TEXT[4]),
        ("Bob New", "host", None, bob, NEW_TEXT[5]),
    ]
    for variant in ("raw", "adfree"):
        got = _rows(
            engine,
            "select speaker_label, speaker_role, voice_type, speaker_id, text from corpus.segments"
            " where document_id=:d order by seq",
            d=w.docs[variant],
        )
        assert [tuple(r) for r in got] == expected_segments, variant
    cleaned = _rows(
        engine,
        "select text from corpus.segments where document_id=:d order by seq",
        d=w.docs["cleaned"],
    )
    assert [r[0] for r in cleaned] == CLEANED_NEW
    other = _rows(
        engine,
        "select voice_id, speaker_label from corpus.segments where document_id=:d and seq=3",
        d=w.docs["raw"],
    )
    assert [tuple(r) for r in other] == [("SPEAKER_02", "Dave Keep")]

    # documents: corrected in place, the body hash of the joined segments
    for variant, texts in (("raw", NEW_TEXT), ("adfree", NEW_TEXT), ("cleaned", CLEANED_NEW)):
        d = _rows(
            engine,
            "select version, change_kind, body_sha256 from corpus.documents where document_id=:d",
            d=w.docs[variant],
        )[0]
        assert tuple(d) == (2, "corrected", _sha(texts)), variant
        assert d.body_sha256 != _sha(OLD_TEXT if variant != "cleaned" else CLEANED_OLD)

    # evidence: offsets and text in both coordinate systems, and the quote's speaker
    speaker_after = {"alice": bob, "carol": None, "dave": None}
    for n, q in enumerate(QUOTES):
        want = _span(NEW_TEXT, *q.new)
        row = _rows(
            engine,
            "select start_seq, start_offset, end_seq, end_offset, char_start, char_end, text, speaker_id"
            " from corpus.evidence where evidence_id=:e",
            e=w.ev[q.name],
        )[0]
        assert tuple(row) == (
            want.start_seq,
            want.start_offset,
            want.end_seq,
            want.end_offset,
            want.char_start,
            want.char_end,
            want.text,
            speaker_after[q.voice],
        ), q.name
        body = "".join(NEW_TEXT)
        assert body[row.char_start : row.char_end] == row.text
    assert (
        _rows(engine, "select text from corpus.evidence where evidence_id=:e", e=w.ev["q1"])[0][0]
        == "Bob New: Hello"
    )

    # chunks: offsets and speakers
    for name, _old, new, _before, after in CHUNKS:
        want = _span(NEW_TEXT, *new)
        row = _rows(
            engine,
            "select start_seq, start_offset, end_seq, end_offset, speakers from corpus.search_chunks where chunk_id=:c",
            c=w.chunk[name],
        )[0]
        assert tuple(row[:4]) == (
            want.start_seq,
            want.start_offset,
            want.end_seq,
            want.end_offset,
        ), name
        assert list(row[4]) == sorted(w.ent[p] for p in after), name

    # insights: the voice type, surfaceability, routing and salience
    def insight(name: str) -> Tuple[Any, ...]:
        r = _rows(
            engine,
            "select speaker_voice_type, surfaceable, routing_tag, salience from corpus.insights where insight_id=:i",
            i=w.ins[name],
        )[0]
        return (r[0], r[1], r[2], pytest.approx(r[3], abs=1e-4))

    assert insight("i1") == (None, None, "surface", pytest.approx(0.7667, abs=1e-4))
    assert insight("i2") == ("unknown", False, "connect", pytest.approx(0.6667, abs=1e-4))
    assert insight("i3") == ("person", True, "surface", pytest.approx(0.9, abs=1e-4))
    assert insight("i4") == ("unknown", False, "connect", pytest.approx(0.2333, abs=1e-4))

    # attribution: what the rule itself writes
    stored = set(
        map(
            tuple,
            _rows(
                engine,
                "select insight_id, person_id from corpus.insight_attribution where item_id=:i",
                i=w.item,
            ),
        )
    )
    assert stored == {(w.ins["i1"], bob), (w.ins["i4"], bob)}
    with engine.connect() as c, c.begin() as tx:
        derive_attribution(c, [w.item])
        derived = {
            (r[0], r[1])
            for r in c.execute(
                select(insight_attribution.c.insight_id, insight_attribution.c.person_id).where(
                    insight_attribution.c.item_id == w.item
                )
            )
        }
        tx.rollback()
    assert stored == derived

    # people: Carol is demoted to mentioned, her node and mentions kept; Bob is added as host
    assert set(
        map(
            tuple,
            _rows(
                engine, "select person_id, role from corpus.person_roles where item_id=:i", i=w.item
            ),
        )
    ) == {
        (carol, "mentioned"),
        (bob, "host"),
    }
    edges = {
        (r[0], r[1]): r[2]
        for r in _rows(
            engine,
            "select entity_id, role, edge_props from corpus.item_entities where item_id=:i",
            i=w.item,
        )
    }
    assert edges == {(carol, "mentions"): [], (bob, "contributes_to"): [{"role": "host"}]}
    contributes = _rows(
        engine,
        "select published_at, content_type from corpus.item_entities where item_id=:i and entity_id=:e",
        i=w.item,
        e=bob,
    )[0]
    assert tuple(contributes) == (PUBLISHED, "podcast_episode")
    nodes = {
        r[0]: (r[1], r[2])
        for r in _rows(
            engine,
            "select entity_id, position, props from corpus.item_nodes where item_id=:i",
            i=w.item,
        )
    }
    assert nodes == {carol: (0, {"label": "Carol Wrong"}), bob: (1, {"label": "Bob New"})}

    # records: the diagnostics sidecar and the roster
    body = _rows(
        engine,
        "select body from corpus.item_sidecars where item_id=:i and kind='speaker_diagnostics'",
        i=w.item,
    )[0][0]
    assert body["voices"] == [
        {
            "voice": "SPEAKER_00",
            "resolved_name": "Bob New",
            "named": True,
            "role": "host",
            "source": "roster",
        },
        {
            "voice": "SPEAKER_01",
            "resolved_name": "SPEAKER_01",
            "named": False,
            "role": "guest",
            "source": "raw",
        },
        {
            "voice": "SPEAKER_02",
            "resolved_name": "Dave Keep",
            "named": True,
            "role": "guest",
            "source": "detector",
        },
    ]
    attrs = _rows(engine, "select type_attrs from corpus.content_items where item_id=:i", i=w.item)[
        0
    ][0]
    assert attrs["other"] == 1
    assert attrs["speakers"] == [
        {
            "id": "",
            "name": "Bob New",
            "role": "host",
            "placed": True,
            "voices": ["SPEAKER_00"],
            "source": "roster",
        },
        {
            "id": "",
            "name": "Dave Keep",
            "role": "guest",
            "placed": True,
            "voices": ["SPEAKER_02"],
            "source": "detector",
        },
    ]


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, world: World) -> None:
    before = _snapshot(engine)
    outcome = _run(migrator, world, dry_run=True)
    assert outcome.result["counts"]["voices_written"] == 2
    assert _snapshot(engine) == before


def test_undo_restores_every_touched_table_exactly(
    engine: Engine, migrator: Engine, world: World
) -> None:
    before = _snapshot(engine)
    outcome = _run(migrator, world)
    applied = _snapshot(engine)
    assert applied != before
    assert {t for t in TOUCHED if applied[t] != before[t]} == set(TOUCHED)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == outcome.receipts
    restored = _snapshot(engine)
    assert {t: restored[t] for t in TOUCHED} == {t: before[t] for t in TOUCHED}
    # The corpus revision is the framework's own counter: the apply and the undo each bump it.
    assert int(restored["corpus_revision"][0]) == int(before["corpus_revision"][0]) + 2


def test_a_second_apply_is_refused_while_applied(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _run(migrator, world)
    applied = _snapshot(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, world)
    assert _snapshot(engine) == applied


def test_a_chained_rename_in_one_item_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    list_path, vdir = _write_inputs(
        tmp_path / "chained",
        [
            ["SPEAKER_00", "Alice Old", "host", "Bob New", "host"],
            ["SPEAKER_01", "Carol Wrong", "guest", None, None],
            ["SPEAKER_02", "Dave Keep", "guest", "Alice Old", "guest"],
        ],
        [
            ("SPEAKER_00", "Bob New", "CORRECT", "self_intro"),
            ("SPEAKER_01", "Carol Wrong", "WRONG_PERSON", "another_person"),
            ("SPEAKER_02", "Alice Old", "CORRECT", "addressed"),
        ],
    )
    world.migration.list_file = list_path
    world.migration.verdicts_dir = vdir
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="another listed voice's old name"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_host_the_list_names_as_a_guest_stays_host(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    list_path, vdir = _write_inputs(
        tmp_path / "host",
        [
            ["SPEAKER_00", "Alice Old", "host", "Bob New", "guest"],
            ["SPEAKER_01", "Carol Wrong", "guest", None, None],
        ],
        [
            ("SPEAKER_00", "Bob New", "CORRECT", "self_intro"),
            ("SPEAKER_01", "Carol Wrong", "WRONG_PERSON", "another_person"),
        ],
    )
    world.migration.list_file = list_path
    world.migration.verdicts_dir = vdir
    _sql(
        engine,
        "insert into corpus.person_roles (item_id, person_id, role) values (:i, :p, 'host')",
        i=world.item,
        p=world.ent["bob"],
    )
    _run(migrator, world)
    roles = _rows(
        engine,
        "select role from corpus.person_roles where item_id=:i and person_id=:p",
        i=world.item,
        p=world.ent["bob"],
    )
    assert [r.role for r in roles] == ["host"]
    edge = _rows(
        engine,
        "select edge_props from corpus.item_entities where item_id=:i and entity_id=:p"
        " and role='contributes_to'",
        i=world.item,
        p=world.ent["bob"],
    )
    assert [r.edge_props for r in edge] == [[{"role": "host"}]]


def _sql(engine: Engine, sql: str, **kw: Any) -> None:
    with engine.begin() as c:
        c.execute(text(sql), kw)


def _cleaned_texts(engine: Engine, w: World) -> List[str]:
    rows = _rows(
        engine,
        "select text from corpus.segments where document_id=:d order by seq",
        d=w.docs["cleaned"],
    )
    return [r[0] for r in rows]


def test_cleaned_turns_that_do_not_align_are_rewritten_by_a_label_no_other_voice_keeps(
    engine: Engine, migrator: Engine, world: World
) -> None:
    # An unlisted voice holds "Carol Wrong" as well, so that label is left; "Alice Old" is only
    # the listed voice's, so it is rewritten. The cleaned turns are not raw's in order.
    for variant in ("raw", "adfree"):
        _sql(
            engine,
            "update corpus.segments set speaker_label='Carol Wrong'"
            " where document_id=:d and voice_id='SPEAKER_02'",
            d=world.docs[variant],
        )
    old = ["Carol Wrong: Thanks.\nAlice Old: Hello.", "\nAlice Old: And more."]
    for seq, t in enumerate(old):
        _sql(
            engine,
            "update corpus.segments set text=:t where document_id=:d and seq=:s",
            t=t,
            d=world.docs["cleaned"],
            s=seq,
        )
    outcome = _run(migrator, world)
    counts = outcome.result["counts"]
    new = ["Carol Wrong: Thanks.\nBob New: Hello.", "\nBob New: And more."]
    assert _cleaned_texts(engine, world) == new
    assert counts["cleaned_prefixes_aligned"] == 0
    assert counts["cleaned_prefixes_by_label"] == 2
    assert counts["cleaned_prefixes_left"] == 1
    d = _rows(
        engine,
        "select version, change_kind, body_sha256 from corpus.documents where document_id=:d",
        d=world.docs["cleaned"],
    )[0]
    assert tuple(d) == (2, "corrected", _sha(new))


def test_a_voice_holding_the_identity_ledgers_respelling_is_counted_and_not_written(
    engine: Engine, migrator: Engine, world: World
) -> None:
    for variant in ("raw", "adfree"):
        _sql(
            engine,
            "update corpus.segments set speaker_label='Bobby New'"
            " where document_id=:d and voice_id='SPEAKER_00'",
            d=world.docs[variant],
        )
    bob = world.ent["bob"]
    with engine.begin() as c:
        build = c.execute(
            insert(identity_builds)
            .values(rule_version="t", state="published", published_at=PUBLISHED)
            .returning(identity_builds.c.build_id)
        ).scalar_one()
        c.execute(
            insert(identity_clusters).values(
                build_id=build,
                cluster_id=bob,
                scope="person",
                canonical_id=bob,
                display_name="Bobby New",
                member_count=1,
            )
        )
        c.execute(
            insert(identity_members).values(
                build_id=build, cluster_id=bob, member_id=bob, scope="person"
            )
        )
    voice0 = (
        "select document_id, seq, speaker_label, speaker_role, voice_type, speaker_id, text"
        " from corpus.segments where voice_id='SPEAKER_00' order by document_id, seq"
    )
    quotes = (
        "select evidence_id, speaker_id, text, start_offset from corpus.evidence"
        " where speaker_id=:a order by 1"
    )
    before = [tuple(r) for r in _rows(engine, voice0)]
    quotes_before = [tuple(r) for r in _rows(engine, quotes, a=world.ent["alice"])]
    assert quotes_before
    outcome = _run(migrator, world)
    counts = outcome.result["counts"]
    assert (counts["voices_listed"], counts["voices_respelled"], counts["voices_written"]) == (
        2,
        1,
        1,
    )
    assert counts["voices_as_listed"] == 0
    after = [tuple(r) for r in _rows(engine, voice0)]
    assert after == before
    assert all(r[2] == "Bobby New" for r in after)
    assert [tuple(r) for r in _rows(engine, quotes, a=world.ent["alice"])] == quotes_before


def test_a_voice_in_a_third_state_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _sql(engine, "update corpus.segments set speaker_label='Zed Other' where voice_id='SPEAKER_00'")
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="neither"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_segment_with_two_turn_prefixes_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _sql(
        engine,
        "update corpus.segments set text=:t where document_id=:d and seq=0",
        t="Alice Old: Hello again\nAlice Old: and again",
        d=world.docs["raw"],
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="2 turn prefixes"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_named_target_without_an_entity_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _sql(engine, "delete from corpus.entities where entity_id=:e", e=world.ent["bob"])
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="no entity person:bob-new"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_quote_that_does_not_slice_in_segment_coordinates_fails_verify_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    # q5 is an unlisted voice's quote: its characters slice, its segment offsets do not.
    _sql(
        engine,
        "update corpus.evidence set start_offset=start_offset+1 where evidence_id=:e",
        e=world.ev["q5"],
    )
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_quote_that_does_not_slice_as_stored_is_refused_not_given_a_new_text(
    engine: Engine, migrator: Engine, world: World
) -> None:
    # q5's characters no longer slice before the run: its text must not become the new slice.
    _sql(
        engine,
        "update corpus.evidence set char_start=char_start+1 where evidence_id=:e",
        e=world.ev["q5"],
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="is not its stored slice"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_tier_zero_insight_routes_drop_and_a_null_tier_keeps_its_routing_and_salience(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _sql(engine, "update corpus.insights set tier=0 where insight_id=:i", i=world.ins["i1"])
    _sql(
        engine,
        "update corpus.insights set tier=null, routing_tag='surface', salience=0.5"
        " where insight_id=:i",
        i=world.ins["i4"],
    )
    _run(migrator, world)
    sql = (
        "select routing_tag, salience, surfaceable, speaker_voice_type from corpus.insights"
        " where insight_id=:i"
    )
    i1 = _rows(engine, sql, i=world.ins["i1"])[0]
    assert (i1[0], i1[2], i1[3]) == ("drop", None, None)
    assert i1[1] == pytest.approx(0.3, abs=1e-4)
    i4 = _rows(engine, sql, i=world.ins["i4"])[0]
    assert (i4[0], i4[2], i4[3]) == ("surface", False, "unknown")
    assert i4[1] == pytest.approx(0.5, abs=1e-4)
