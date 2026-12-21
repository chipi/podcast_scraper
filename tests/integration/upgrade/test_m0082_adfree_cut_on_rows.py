"""0082: today's ad cut applied to the served ad-free rows, with every surface built from them."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import AbstractSet, Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import pytest
from sqlalchemy import create_engine, insert, select, text, update
from sqlalchemy.engine import Engine

from podcast_scraper import stage_hooks
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    canonical_insight_ids,
    canonical_insight_members,
    canonical_insights,
    cluster_builds,
    cluster_ids,
    cluster_members,
    clusters,
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    entities,
    evidence,
    insight_attribution,
    insight_mentions,
    insight_support,
    insights,
    item_entities,
    item_nodes,
    item_sidecars,
    podcast_ad_maps,
    search_chunks,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.stage_hooks import PipelineHooks
from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m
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

EP = "ep-a"
EP_B = "ep-b"
PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
#: What the reviewed rule writes besides evidence, in the order it writes it.
REVIEWED_TABLES = (
    "cluster_members",
    "clusters",
    "insight_mentions",
    "insight_attribution",
    "insight_support",
    "insights",
)
TOUCHED = (
    "segments",
    "documents",
    "evidence",
    "search_chunks",
    "podcast_ad_maps",
    "item_nodes",
    "item_entities",
    "item_sidecars",
    "content_items",
    "entities",
    *REVIEWED_TABLES,
)

# (voice, text): a turn after the first starts with its newline; seq 3 is an ad in the middle, and
# seq 6 an ad that closes the document and carries its final newline.
VOICES = {
    "SPEAKER_00": ("Host", "host"),
    "SPEAKER_01": ("Guest", "guest"),
    "SPEAKER_02": ("Sponsor", "sponsor"),
}
OLD: List[Tuple[str, str]] = [
    ("SPEAKER_00", "Host: Welcome to the show."),
    ("SPEAKER_00", " We start with news."),
    ("SPEAKER_01", "\nGuest: Thanks for having me."),
    ("SPEAKER_02", "\nSponsor: Buy Acme today."),
    ("SPEAKER_01", "\nGuest: Back to the topic."),
    ("SPEAKER_00", "\nHost: Final thoughts."),
    ("SPEAKER_02", "\nSponsor: Visit acme dot com.\n"),
]
AD = {3, 6}
# What the document reads after the cut: the two Guest turns join, and the last kept segment takes
# the final newline the cut one carried.
NEW: List[str] = [
    "Host: Welcome to the show.",
    " We start with news.",
    "\nGuest: Thanks for having me.",
    " Back to the topic.",
    "\nHost: Final thoughts.\n",
]
NEW_OF = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4}
OLD_TEXTS = [t for _, t in OLD]
AD_MAP = {"marker": "ad-map-after", "regions": [3, 6]}


def _sha(texts: Sequence[str]) -> str:
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Span:
    start_seq: int
    start_offset: int
    end_seq: int
    end_offset: int
    char_start: int
    char_end: int
    text: str


def _span(texts: Sequence[str], s_seq: int, s_anchor: str, e_seq: int, e_anchor: str) -> Span:
    so = texts[s_seq].index(s_anchor)
    eo = texts[e_seq].index(e_anchor) + len(e_anchor)
    cs = sum(len(t) for t in texts[:s_seq]) + so
    ce = sum(len(t) for t in texts[:e_seq]) + eo
    return Span(s_seq, so, e_seq, eo, cs, ce, "".join(texts)[cs:ce])


# name: (old span anchors, new span anchors). An evidence row after the cut keeps its text.
QUOTES: Dict[str, Tuple[Tuple[int, str, int, str], Tuple[int, str, int, str]]] = {
    "before": ((1, "We start", 1, "news"), (1, "We start", 1, "news")),
    "joined": ((4, "the topic", 4, "topic"), (3, "the topic", 3, "topic")),
    "across": ((4, "topic", 5, "Final"), (3, "topic", 4, "Final")),
    "tail": ((5, "thoughts", 5, "thoughts."), (4, "thoughts", 4, "thoughts.")),
}
MOVED_QUOTES = {"joined", "across", "tail"}

# name: (old anchors, speakers before, new anchors or None for deleted, speakers after).
CHUNKS: Dict[str, Tuple[Any, ...]] = {
    "before": ((0, "Welcome", 1, "start"), ["host"], (0, "Welcome", 1, "start"), ["host"]),
    "spans_cut": ((2, "Thanks", 4, "the topic"), ["guest", "sponsor"], "rebound", ["guest"]),
    "starts_cut": (
        (3, "Buy", 5, "Final"),
        ["guest", "host", "sponsor"],
        "rebound",
        ["guest", "host"],
    ),
    "wholly_cut": ((3, "Buy", 3, "today"), ["sponsor"], None, None),
    "after": (
        (4, "Back", 5, "Final"),
        ["guest", "host"],
        (3, "Back", 4, "Final"),
        ["guest", "host"],
    ),
    "ends_cut": ((5, "Final", 6, "Visit"), ["host", "sponsor"], "rebound", ["host"]),
}


@dataclass
class World:
    item: int
    natural_id: str
    docs: Dict[str, int]
    ent: Dict[str, int]
    list_path: Path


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


def _entity(c: Any, natural: str, kind: str, label: str) -> int:
    entity_id = c.execute(
        insert(entities)
        .values(
            natural_id=natural,
            type=kind,
            label=label,
            normalized_label=label.lower(),
            canonical_id=0,
        )
        .returning(entities.c.entity_id)
    ).scalar_one()
    c.execute(
        update(entities).where(entities.c.entity_id == entity_id).values(canonical_id=entity_id)
    )
    return int(entity_id)


def _item(c: Any, source: int, natural: str) -> int:
    return int(
        c.execute(
            insert(content_items)
            .values(
                natural_id=natural,
                slug=f"{natural}-slug",
                source_id=source,
                external_item_id=f"ext-{natural}",
                content_type="podcast_episode",
                title=natural,
                published_at=PUBLISHED,
                type_attrs={"other": 1},
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
    )


def _document(
    c: Any, item: int, variant: str, rows: Sequence[Tuple[str, str]], ent: Dict[str, int]
) -> int:
    doc = c.execute(
        insert(documents)
        .values(
            item_id=item,
            kind="transcript",
            variant=variant,
            version=1,
            change_kind="created",
            body_sha256=_sha([t for _, t in rows]),
        )
        .returning(documents.c.document_id)
    ).scalar_one()
    speaker = {"SPEAKER_00": ent["host"], "SPEAKER_01": ent["guest"], "SPEAKER_02": ent["sponsor"]}
    c.execute(
        insert(segments),
        [
            {
                "item_id": item,
                "document_id": doc,
                "seq": seq,
                "start_ms": seq * 1000,
                "end_ms": seq * 1000 + 900,
                "text": t,
                "speaker_label": VOICES[v][0],
                "speaker_role": VOICES[v][1],
                "voice_type": None,
                "voice_id": v,
                "speaker_id": speaker[v],
                "source_segment_id": f"s{seq}",
            }
            for seq, (v, t) in enumerate(rows)
        ],
    )
    return int(doc)


def _seed(engine: Engine, tmp_path: Path, which: str = "a") -> World:
    """Item A (the ad in the middle, the cut last segment, evidence, chunks, KG, sidecars) or item
    B (only the last segment cut), and the list file naming it."""
    with engine.begin() as c:
        source = ensure_source(
            c,
            {"feed": {"feed_id": generate_feed_id("https://a.example/feed.xml"), "title": "Show"}},
        )
        ent = {
            "host": _entity(c, "person:host", "person", "Host Person"),
            "guest": _entity(c, "person:guest", "person", "Guest Person"),
            "sponsor": _entity(c, "person:sponsor", "person", "Sponsor Person"),
            "acme": _entity(c, "org:acme", "org", "Acme Corp"),
            "pat": _entity(c, "person:pat-ad", "person", "Pat Ad"),
            "keep": _entity(c, "topic:keep", "topic", "Keep"),
            "lonely": _entity(c, "topic:lonely", "topic", "Lonely"),
        }
        if which == "b":
            rows = [
                ("SPEAKER_00", "Host: One."),
                ("SPEAKER_01", "\nGuest: Two."),
                ("SPEAKER_02", "\nSponsor: Ad.\n"),
            ]
            item = _item(c, source, EP_B)
            docs = {v: _document(c, item, v, rows, ent) for v in ("raw", "adfree")}
            natural, dropped, items_ = EP_B, [2], rows
        else:
            item = _item(c, source, EP)
            docs = {v: _document(c, item, v, OLD, ent) for v in ("raw", "adfree")}
            natural, dropped, items_ = EP, sorted(AD), OLD
            _seed_a_rows(c, item, docs["adfree"], ent)
    list_path = tmp_path / "0082.json"
    kg = [{"item": natural, "entity": n} for n in ("org:acme", "person:pat-ad")]
    doc = {
        "migration": m.MIGRATION_ID,
        "measured_on": "test",
        "items": [
            {
                "item": natural,
                "adfree_sha256": _sha([t for _, t in items_]),
                "dropped_seqs": dropped,
            }
        ],
        "kg_removed": kg if which == "a" else [],
    }
    list_path.write_text(json.dumps(doc), encoding="utf-8")
    return World(item, natural, docs, ent, list_path)


def _seed_a_rows(c: Any, item: int, doc: int, ent: Dict[str, int]) -> None:
    for name, (old, _new) in QUOTES.items():
        s = _span(OLD_TEXTS, *old)
        c.execute(
            insert(evidence).values(
                natural_id=f"{EP}:{name}",
                item_id=item,
                document_id=doc,
                speaker_id=ent["guest"],
                start_seq=s.start_seq,
                start_offset=s.start_offset,
                end_seq=s.end_seq,
                end_offset=s.end_offset,
                char_start=s.char_start,
                char_end=s.char_end,
                text=s.text,
            )
        )
    for name, (old, before, _new, _after) in CHUNKS.items():
        s = _span(OLD_TEXTS, *old)
        c.execute(
            insert(search_chunks).values(
                natural_id=f"{EP}:{name}",
                item_id=item,
                document_id=doc,
                start_seq=s.start_seq,
                start_offset=s.start_offset,
                end_seq=s.end_seq,
                end_offset=s.end_offset,
                speakers=sorted(ent[p] for p in before),
            )
        )
    c.execute(insert(podcast_ad_maps).values(item_id=item, document_id=doc, body={"old": True}))
    for pos, name in enumerate(("acme", "pat", "keep")):
        c.execute(insert(item_nodes).values(item_id=item, entity_id=ent[name], position=pos))
        c.execute(
            insert(item_entities).values(
                item_id=item,
                entity_id=ent[name],
                role="mentions",
                published_at=PUBLISHED,
                content_type="podcast_episode",
                edge_props=[{"n": pos}],
            )
        )
    for kind, body in (
        ("context", CONTEXT),
        ("bridge", BRIDGE),
        ("turns", {"turns": [1, 2], "source": {"transcript_ref": "raw.txt"}}),
    ):
        c.execute(insert(item_sidecars).values(item_id=item, kind=kind, body=copy.deepcopy(body)))


def _ident(iid: str) -> Dict[str, Any]:
    return {"id": iid, "type": iid.split(":")[0], "aliases": [], "display_name": iid}


CONTEXT: Dict[str, Any] = {
    "schema_version": "1.0",
    "basic": {"title": "T", "hosts": ["Host Person"], "guests": ["Guest Person", "Pat Ad"]},
    "people": ["Host Person", "Guest Person", "pat ad"],
    "companies": ["ACME CORP", "Other Inc"],
    "topics": ["Acme Corp"],
    "voices": [{"name": "Acme Corp"}],
}
BRIDGE: Dict[str, Any] = {
    "schema_version": "1.0",
    "identities": [_ident("org:acme"), _ident("person:pat-ad"), _ident("topic:keep")],
    "fuzzy_merges": [{"gi_id": "org:acme", "kg_id": "org:acme"}],
}


def _migration(w: World, **over: Any) -> m.AdfreeCutOnRowsMigration:
    """0082 with this world's list file and the receipts its run is expected to write."""
    migration = m.AdfreeCutOnRowsMigration()
    migration.list_file = w.list_path
    migration.list_sha256 = hashlib.sha256(w.list_path.read_bytes()).hexdigest()
    migration.expected_items = 1
    migration.expected_receipts = (
        {
            "segments": 6,
            "evidence": 3,
            "search_chunks": 5,
            "documents": 1,
            "podcast_ad_maps": 1,
            "item_sidecars": 2,
            "item_nodes": 2,
            "item_entities": 2,
            "content_items": 1,
        }
        if w.natural_id == EP
        else {
            "segments": 2,
            "documents": 1,
            "podcast_ad_maps": 1,
            "content_items": 1,
        }
    )
    for k, v in over.items():
        setattr(migration, k, v)
    return migration


class _Cut:
    """A stand-in for Common's owner: keeps every raw seq but the given ones, and records what it
    was handed."""

    def __init__(self, keep_all_but: AbstractSet[int]) -> None:
        self.keep_all_but = keep_all_but
        self.calls: List[List[Tuple[Any, ...]]] = []

    def __call__(self, rows: Sequence[Any]) -> Any:
        self.calls.append(
            [(r.seq, r.text, r.start_ms, r.end_ms, r.voice_id, r.speaker_label) for r in rows]
        )
        return [r.seq for r in rows if r.seq not in self.keep_all_but], copy.deepcopy(AD_MAP)


def _cut(keep_all_but: AbstractSet[int]) -> _Cut:
    return _Cut(keep_all_but)


def _hooks(monkeypatch: pytest.MonkeyPatch, fake: Optional[Callable[..., Any]]) -> None:
    hooks = PipelineHooks(name="t", adfree_cut_from_rows=fake)
    monkeypatch.setattr(stage_hooks, "_all", lambda: iter([hooks]))


def _snapshot(engine: Engine) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    with engine.connect() as c:
        for table in TOUCHED:
            found = c.execute(select(corpus_metadata.tables[f"corpus.{table}"])).mappings().all()
            out[table] = sorted(json.dumps(dict(r), sort_keys=True, default=str) for r in found)
        out["corpus_revision"] = [str(c.execute(select(corpus_revision.c.revision)).scalar_one())]
    return out


def _rows(engine: Engine, sql: str, **kw: Any) -> List[Any]:
    with engine.connect() as c:
        return list(c.execute(text(sql), kw).all())


def _run(migrator: Engine, migration: m.AdfreeCutOnRowsMigration, **kw: Any) -> Any:
    return run_migration(migrator, migration, options={}, **kw)


def _segments(engine: Engine, doc: int) -> List[Any]:
    return _rows(
        engine,
        "select seq, text, start_ms, end_ms, voice_id, speaker_label, speaker_id, source_segment_id"
        " from corpus.segments where document_id=:d order by seq",
        d=doc,
    )


def test_apply_writes_exactly_the_cut_rows_and_nothing_else(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    fake = _cut(AD)
    _hooks(monkeypatch, fake)
    before = _snapshot(engine)
    old_segments = _segments(engine, w.docs["adfree"])
    outcome = _run(migrator, _migration(w))

    # The hook got the raw document's rows, in seq order, with the fields the spec names.
    assert fake.calls == [
        [(i, t, i * 1000, i * 1000 + 900, v, VOICES[v][0]) for i, (v, t) in enumerate(OLD)]
    ]

    # Segments: seqs 0..n-1, the joined prefix, the final newline, every other column as it was.
    after = _segments(engine, w.docs["adfree"])
    assert [r.seq for r in after] == list(range(len(NEW)))
    assert [r.text for r in after] == NEW
    kept = [old_segments[i] for i in sorted(NEW_OF)]
    for new, old in zip(after, kept):
        assert tuple(new)[2:] == tuple(old)[2:]
    assert _segments(engine, w.docs["raw"]) == [
        r for r in old_segments
    ], "the raw document is not touched"

    doc = _rows(
        engine,
        "select version, change_kind, body_sha256 from corpus.documents where document_id=:d",
        d=w.docs["adfree"],
    )[0]
    assert tuple(doc) == (2, "corrected", _sha(NEW))
    raw = _rows(
        engine,
        "select version, change_kind from corpus.documents where document_id=:d",
        d=w.docs["raw"],
    )[0]
    assert tuple(raw) == (1, "created")

    # Evidence: moved onto the new seqs and offsets, each slicing to its text; the one before the
    # cut was not written.
    ev = {
        r.natural_id: r
        for r in _rows(
            engine,
            "select natural_id, start_seq, start_offset, end_seq, end_offset, char_start,"
            " char_end, text, speaker_id from corpus.evidence where document_id=:d",
            d=w.docs["adfree"],
        )
    }
    body = "".join(NEW)
    for name, (old_anchors, new_anchors) in QUOTES.items():
        row = ev[f"{EP}:{name}"]
        want = _span(NEW, *new_anchors)
        assert (row.start_seq, row.start_offset, row.end_seq, row.end_offset) == (
            want.start_seq,
            want.start_offset,
            want.end_seq,
            want.end_offset,
        )
        assert (row.char_start, row.char_end) == (want.char_start, want.char_end)
        assert row.text == _span(OLD_TEXTS, *old_anchors).text == want.text
        assert body[row.char_start : row.char_end] == row.text
        assert row.speaker_id == w.ent["guest"]
    assert outcome.result["receipts_by_table"]["evidence"] == len(MOVED_QUOTES)

    # Chunks: re-bound, deleted, moved.
    chunks = {
        r.natural_id: r
        for r in _rows(
            engine,
            "select natural_id, start_seq, start_offset, end_seq, end_offset, speakers"
            " from corpus.search_chunks where document_id=:d",
            d=w.docs["adfree"],
        )
    }
    assert f"{EP}:wholly_cut" not in chunks
    assert len(chunks) == len(CHUNKS) - 1
    spans = {
        "spans_cut": (
            2,
            NEW[2].index("Thanks"),
            3,
            _span(NEW, 3, "the topic", 3, "the topic").end_offset,
        ),
        "starts_cut": (3, 0, 4, _span(NEW, 4, "Final", 4, "Final").end_offset),
        "ends_cut": (4, NEW[4].index("Final"), 4, len(NEW[4])),
    }
    for name, (_old, _before, new, after_speakers) in CHUNKS.items():
        if name == "wholly_cut":
            continue
        row = chunks[f"{EP}:{name}"]
        if new == "rebound":
            want_span = spans[name]
        else:
            s = _span(NEW, *new)
            want_span = (s.start_seq, s.start_offset, s.end_seq, s.end_offset)
        assert (row.start_seq, row.start_offset, row.end_seq, row.end_offset) == want_span, name
        assert list(row.speakers) == sorted(w.ent[p] for p in after_speakers), name

    # The ad map is the hook's; the cut entities' pairs are gone and their entities stay.
    ad_map = _rows(engine, "select body from corpus.podcast_ad_maps where item_id=:i", i=w.item)
    assert [r.body for r in ad_map] == [AD_MAP]
    assert [r.entity_id for r in _rows(engine, "select entity_id from corpus.item_nodes")] == [
        w.ent["keep"]
    ]
    assert [
        (r.entity_id, r.role, r.edge_props)
        for r in _rows(engine, "select entity_id, role, edge_props from corpus.item_entities")
    ] == [(w.ent["keep"], "mentions", [{"n": 2}])]
    assert _rows(engine, "select count(*) from corpus.entities")[0][0] == len(w.ent)

    # Sidecars: the context and the bridge lose the removed entities; turns does not move.
    sidecars = {
        r.kind: r.body for r in _rows(engine, "select kind, body from corpus.item_sidecars")
    }
    context = copy.deepcopy(CONTEXT)
    context["basic"]["guests"] = ["Guest Person"]
    context["people"] = ["Host Person", "Guest Person"]
    context["companies"] = ["Other Inc"]
    assert sidecars["context"] == context
    bridge = copy.deepcopy(BRIDGE)
    bridge["identities"] = [_ident("topic:keep")]
    assert sidecars["bridge"] == bridge
    assert sidecars["turns"] == {"turns": [1, 2], "source": {"transcript_ref": "raw.txt"}}

    stamped = _snapshot(engine)
    assert stamped["content_items"] != before["content_items"]
    assert (
        json.loads(stamped["content_items"][0])["updated_at"]
        != json.loads(before["content_items"][0])["updated_at"]
    )

    counts = outcome.result["counts"]
    assert counts == {
        "segments_deleted": 2,
        "segments_reinserted": 2,
        "segments_text_updated": 0,
        "documents_corrected": 1,
        "evidence_moved": 3,
        "chunks_rebounded": 3,
        "chunks_moved": 1,
        "chunks_deleted": 1,
        "chunks_start_in_removed_prefix": 0,
        "admaps": 1,
        "item_nodes": 2,
        "item_entities": 2,
        "context": 1,
        "bridge": 1,
        "evidence_deleted": 0,
        "insights_deleted": 0,
        "insight_support": 0,
        "insight_attribution": 0,
        "insight_mentions": 0,
        "cluster_members": 0,
        "clusters_lowered": 0,
    }
    assert outcome.result["receipts_by_table"] == _migration(w).expected_receipts
    assert hashlib.sha256(w.list_path.read_bytes()).hexdigest() in outcome.result["message"]
    assert outcome.result["verify"]["ok"] is True


def test_a_text_only_change_is_an_update_and_an_absent_ad_map_is_inserted(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the last segment is cut: the one before it keeps its seq and takes the final newline,
    so its row is updated in place, not deleted and inserted."""
    w = _seed(engine, tmp_path, "b")
    _hooks(monkeypatch, _cut({2}))
    outcome = _run(migrator, _migration(w))
    assert [(r.seq, r.text) for r in _segments(engine, w.docs["adfree"])] == [
        (0, "Host: One."),
        (1, "\nGuest: Two.\n"),
    ]
    assert outcome.result["counts"]["segments_text_updated"] == 1
    assert outcome.result["counts"]["segments_reinserted"] == 0
    assert outcome.result["counts"]["segments_deleted"] == 1
    assert outcome.result["receipts_by_table"]["segments"] == 2
    assert [
        r.body
        for r in _rows(engine, "select body from corpus.podcast_ad_maps where item_id=:i", i=w.item)
    ] == [AD_MAP]
    assert _rows(
        engine, "select body_sha256 from corpus.documents where document_id=:d", d=w.docs["adfree"]
    )[0][0] == _sha(["Host: One.", "\nGuest: Two.\n"])


def test_a_dry_run_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    before = _snapshot(engine)
    outcome = _run(migrator, _migration(w), dry_run=True)
    assert outcome.result["counts"]["segments_deleted"] == 2
    assert _snapshot(engine) == before


def test_undo_restores_every_row_of_every_touched_table(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    before = _snapshot(engine)
    outcome = _run(migrator, _migration(w))
    applied = _snapshot(engine)
    changed = {t for t in TOUCHED if applied[t] != before[t]}
    assert changed == set(TOUCHED) - {"entities"} - set(REVIEWED_TABLES)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == outcome.receipts
    restored = _snapshot(engine)
    assert {t: restored[t] for t in TOUCHED} == {t: before[t] for t in TOUCHED}


def test_a_second_apply_is_refused_while_applied(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    _run(migrator, _migration(w))
    applied = _snapshot(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, _migration(w))
    assert _snapshot(engine) == applied


def _refused(
    engine: Engine, migrator: Engine, migration: m.AdfreeCutOnRowsMigration, match: str
) -> str:
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match=match) as caught:
        _run(migrator, migration)
    assert _snapshot(engine) == before
    return str(caught.value)


def test_no_owner_of_the_hook_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, None)
    _refused(engine, migrator, _migration(w), "adfree_cut_from_rows")


def test_a_hook_that_answers_none_refuses_the_run_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, lambda rows: None)
    _refused(engine, migrator, _migration(w), "adfree_cut_from_rows")


@pytest.mark.parametrize("drop", [{3}, {3, 6, 1}])
def test_a_cut_whose_dropped_seqs_are_not_the_listed_ones_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drop: Any
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(drop))
    message = _refused(engine, migrator, _migration(w), "the list names")
    assert EP in message


def test_an_adfree_document_that_is_not_the_listed_one_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["items"][0]["adfree_sha256"] = "0" * 64
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    message = _refused(engine, migrator, _migration(w), "body_sha256")
    assert EP in message


def test_a_listed_item_that_is_not_in_the_rows_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["items"][0]["item"] = "no-such-item"
    doc["kg_removed"] = []
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    _refused(engine, migrator, _migration(w), "no-such-item")


def test_an_item_with_no_raw_document_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        c.execute(text("delete from corpus.documents where document_id=:d"), {"d": w.docs["raw"]})
    _refused(engine, migrator, _migration(w), "raw")


def test_evidence_that_reaches_a_dropped_segment_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    s = _span(OLD_TEXTS, 2, "Thanks", 4, "the topic")
    with engine.begin() as c:
        c.execute(
            insert(evidence).values(
                natural_id=f"{EP}:over-the-ad",
                item_id=w.item,
                document_id=w.docs["adfree"],
                start_seq=s.start_seq,
                start_offset=s.start_offset,
                end_seq=s.end_seq,
                end_offset=s.end_offset,
                char_start=s.char_start,
                char_end=s.char_end,
                text=s.text,
            )
        )
    _refused(engine, migrator, _migration(w), "evidence")


def test_a_listed_pair_with_no_item_node_is_refused(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["kg_removed"].append({"item": EP, "entity": "topic:lonely"})
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    _refused(engine, migrator, _migration(w), "topic:lonely")


@pytest.mark.parametrize(
    "over",
    [
        {"expected_receipts": {"segments": 7}},
        {"expected_items": 2},
        {"list_sha256": "0" * 64},
    ],
)
def test_verify_fails_and_nothing_lands_when_the_constants_differ(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    over: Dict[str, Any],
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    migration = _migration(w)
    if "expected_receipts" in over:
        over = {"expected_receipts": {**migration.expected_receipts, **over["expected_receipts"]}}
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _migration(w, **over))
    assert _snapshot(engine) == before


def test_verify_fails_when_a_document_no_longer_matches_its_segments(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify reads the rows back: a document whose hash is not its segments' fails."""
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    real = m.body_sha256
    monkeypatch.setattr(m, "body_sha256", lambda texts: real(list(texts) + ["x"]))
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _migration(w))
    assert _snapshot(engine) == before


def test_the_shipped_constants_are_the_shipped_list() -> None:
    raw = m.LIST_FILE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == m.LIST_SHA256
    items, kg = m.parse_list(raw)
    assert len(items) == m.EXPECTED_ITEMS == 263
    assert len(kg) == 76
    receipts = m.EXPECTED_RECEIPTS
    assert receipts["item_nodes"] == receipts["item_entities"] == len(kg)
    assert receipts["documents"] == receipts["podcast_ad_maps"] == receipts["content_items"] == 263
    evidence_rows, insight_names = m.parse_reviewed(raw)
    assert len(evidence_rows) == 7
    assert sum(len(v) for v in insight_names.values()) == 5
    # Every reviewed evidence row is deleted (7), on top of the ones moved; its support and its
    # insights go with it; the 6 member rows are those of the 3 clusters in two builds.
    assert receipts["insights"] == 5 and receipts["insight_support"] == 7
    assert receipts["cluster_members"] == receipts["clusters"] == 6
    assert sum(receipts.values()) == 369_933
    block = json.loads(raw.decode("utf-8"))["reviewed"]
    assert sorted(i["class"] for i in block["insights"]) == ["ad-derived"] * 4 + [
        "mis-grounded talk insight"
    ]


def _row(seq: int, body: str, label: str) -> SimpleNamespace:
    return SimpleNamespace(
        seq=seq,
        text=body,
        start_ms=seq * 1000,
        end_ms=seq * 1000 + 900,
        speaker_label=label,
        voice_id=label,
    )


#: Raw: a turn of SPEAKER_04, an ad turn of SPEAKER_02, then SPEAKER_00 opens a turn.
_RAW = [
    _row(0, "SPEAKER_04: Come back after.", "SPEAKER_04"),
    _row(1, "\nSPEAKER_02: This episode is sponsored.", "SPEAKER_02"),
    _row(2, "\nSPEAKER_00: When we talk about it.", "SPEAKER_00"),
    _row(3, " And that goes on.", "SPEAKER_00"),
]


def _adfree_after_the_ad(label_of_the_segment: str) -> List[Dict[str, Any]]:
    """The ad-free rows: the ad turn is gone and the segment after it is stored as a continuation
    that carries ``SPEAKER_00`` inline, as prod's item 305 seq 615 does."""
    rows = [
        _row(0, "SPEAKER_04: Come back after.", "SPEAKER_04"),
        _row(1, " SPEAKER_00: When we talk about it.", label_of_the_segment),
        _row(2, " And that goes on.", "SPEAKER_00"),
    ]
    for row, raw in zip(rows, (_RAW[0], _RAW[2], _RAW[3])):
        row.start_ms, row.end_ms = raw.start_ms, raw.end_ms
    return [dict(vars(r)) for r in rows]


def test_a_continuation_with_its_own_label_inline_is_not_a_dropped_segment() -> None:
    ns: Any = SimpleNamespace(raw_rows=_RAW, segs=_adfree_after_the_ad("SPEAKER_00"))
    assert m._ItemCut._dropped(ns, [0, 2, 3]) == []


def test_a_continuation_with_another_voices_label_inline_is_still_dropped() -> None:
    ns: Any = SimpleNamespace(raw_rows=_RAW, segs=_adfree_after_the_ad("SPEAKER_04"))
    assert m._ItemCut._dropped(ns, [0, 2, 3]) == [1]


# -- the reviewed rule: evidence read as ad copy goes with the cut, and what hangs on it

REVIEWED_ORDER = [*REVIEWED_TABLES, "evidence"]


def _quote(c: Any, w: World, name: str, seq: int, first: str, last: str) -> int:
    s = _span(OLD_TEXTS, seq, first, seq, last)
    return int(
        c.execute(
            insert(evidence)
            .values(
                natural_id=f"{EP}:{name}",
                item_id=w.item,
                document_id=w.docs["adfree"],
                speaker_id=w.ent["sponsor"],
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
    )


def _insight(c: Any, w: World, name: str, rank: int, supports: Sequence[int]) -> int:
    got = int(
        c.execute(
            insert(insights)
            .values(
                natural_id=f"{EP}:{name}",
                item_id=w.item,
                document_id=w.docs["adfree"],
                insight_type="claim",
                rank=rank,
                routing_tag="surface",
                text_origin="authored",
                text=f"An insight, {name}.",
            )
            .returning(insights.c.insight_id)
        ).scalar_one()
    )
    for ord_, evidence_id in enumerate(supports):
        c.execute(insert(insight_support).values(insight_id=got, evidence_id=evidence_id, ord=ord_))
    return got


def _seed_reviewed(engine: Engine, tmp_path: Path) -> Tuple[World, Dict[str, int]]:
    """Item A, and over its two cut segments two evidence rows ``ad1`` and ``ad2``, each the only
    support of an insight (``ad`` and ``ad_tail``); ``ad`` also has an attribution, a mention and a
    seat in a cluster of two, whose other seat is ``talk``, an insight on a quote that is kept. The
    list names the two evidence rows and the two insights as reviewed."""
    w = _seed(engine, tmp_path)
    ids: Dict[str, int] = {}
    with engine.begin() as c:
        ids["ad1"] = _quote(c, w, "ad1", 3, "Buy", "today.")
        ids["ad2"] = _quote(c, w, "ad2", 6, "Visit", "com.")
        kept = c.execute(
            select(evidence.c.evidence_id).where(evidence.c.natural_id == f"{EP}:before")
        ).scalar_one()
        ids["ad"] = _insight(c, w, "ad", 0, [ids["ad1"]])
        ids["ad_tail"] = _insight(c, w, "ad-tail", 1, [ids["ad2"]])
        ids["talk"] = _insight(c, w, "talk", 2, [int(kept)])
        ids["kept_quote"] = int(kept)
        c.execute(
            insert(insight_attribution).values(
                insight_id=ids["ad"], person_id=w.ent["host"], item_id=w.item
            )
        )
        c.execute(
            insert(insight_mentions).values(
                insight_id=ids["ad"], entity_id=w.ent["acme"], kind="ABOUT", item_id=w.item, rank=0
            )
        )
        build = c.execute(
            insert(cluster_builds)
            .values(rule_version="t", state="built")
            .returning(cluster_builds.c.build_id)
        ).scalar_one()
        cluster = c.execute(
            insert(cluster_ids)
            .values(kind="insight", natural_id="c-ad")
            .returning(cluster_ids.c.cluster_id)
        ).scalar_one()
        c.execute(
            insert(clusters).values(
                build_id=build,
                cluster_id=cluster,
                kind="insight",
                label="Ad",
                position=0,
                member_count=2,
            )
        )
        for insight_id in (ids["ad"], ids["talk"]):
            c.execute(
                insert(cluster_members).values(
                    build_id=build, cluster_id=cluster, insight_id=insight_id
                )
            )
        ids["build"], ids["cluster"] = int(build), int(cluster)
    review(
        w,
        evidence_rows=[("ad1", ids["ad1"]), ("ad2", ids["ad2"])],
        insight_names=["ad", "ad-tail"],
    )
    return w, ids


def review(
    w: World, evidence_rows: Sequence[Tuple[str, int]], insight_names: Sequence[str]
) -> None:
    """Write the world's list with its ``reviewed`` block."""
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["reviewed"] = {
        "evidence": [
            {"item": EP, "evidence_id": i, "natural_id": f"{EP}:{n}"} for n, i in evidence_rows
        ],
        "insights": [{"item": EP, "natural_id": f"{EP}:{n}"} for n in insight_names],
    }
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")


def _reviewed_migration(w: World) -> m.AdfreeCutOnRowsMigration:
    base = _migration(w).expected_receipts
    return _migration(
        w,
        expected_receipts={
            **base,
            "evidence": base["evidence"] + 2,
            "insights": 2,
            "insight_support": 2,
            "insight_attribution": 1,
            "insight_mentions": 1,
            "cluster_members": 1,
            "clusters": 1,
        },
    )


def test_reviewed_evidence_goes_with_the_cut_and_so_does_what_hangs_on_it(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    outcome = _run(migrator, _reviewed_migration(w))
    assert outcome.result["verify"]["ok"] is True

    def count(sql: str, **kw: Any) -> int:
        return int(_rows(engine, sql, **kw)[0][0])

    gone = [ids["ad1"], ids["ad2"]]
    assert count("select count(*) from corpus.evidence where evidence_id = any(:g)", g=gone) == 0
    assert (
        count(
            "select count(*) from corpus.insights where insight_id = any(:g)",
            g=[ids["ad"], ids["ad_tail"]],
        )
        == 0
    )
    assert (
        count("select count(*) from corpus.insight_support where evidence_id = any(:g)", g=gone)
        == 0
    )
    assert (
        count("select count(*) from corpus.insight_attribution where insight_id = :i", i=ids["ad"])
        == 0
    )
    assert (
        count("select count(*) from corpus.insight_mentions where insight_id = :i", i=ids["ad"])
        == 0
    )
    # The insight on a kept quote, and that quote, are untouched.
    assert count("select count(*) from corpus.insights where insight_id = :i", i=ids["talk"]) == 1
    assert (
        count("select count(*) from corpus.insight_support where insight_id = :i", i=ids["talk"])
        == 1
    )
    # The cluster's count is its members: it held the deleted insight and the kept one.
    seats = count(
        "select count(*) from corpus.cluster_members where build_id = :b and cluster_id = :c",
        b=ids["build"],
        c=ids["cluster"],
    )
    assert (
        seats
        == 1
        == count(
            "select member_count from corpus.clusters where build_id = :b and cluster_id = :c",
            b=ids["build"],
            c=ids["cluster"],
        )
    )
    counts = outcome.result["counts"]
    assert {
        k: counts[k]
        for k in (
            "evidence_deleted",
            "insights_deleted",
            "insight_support",
            "insight_attribution",
            "insight_mentions",
            "cluster_members",
            "clusters_lowered",
        )
    } == {
        "evidence_deleted": 2,
        "insights_deleted": 2,
        "insight_support": 2,
        "insight_attribution": 1,
        "insight_mentions": 1,
        "cluster_members": 1,
        "clusters_lowered": 1,
    }
    assert outcome.result["receipts_by_table"] == _reviewed_migration(w).expected_receipts

    # Receipted, and in cascade-safe order: dependents before the insight, the insight before its
    # evidence (evidence rows moved earlier are updates, before this phase).
    written = [
        r[0]
        for r in _rows(
            engine,
            "select target_table from corpus.migration_receipts where target_table = any(:t)"
            " order by seq",
            t=REVIEWED_ORDER,
        )
    ]
    collapsed = [t for i, t in enumerate(written) if i == 0 or written[i - 1] != t]
    assert collapsed[-len(REVIEWED_ORDER) :] == REVIEWED_ORDER


def test_undo_restores_the_reviewed_rows_byte_equal(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, _ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    before = _snapshot(engine)
    outcome = _run(migrator, _reviewed_migration(w))
    assert _snapshot(engine) != before
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == outcome.receipts
    restored = _snapshot(engine)
    assert {t: restored[t] for t in TOUCHED} == {t: before[t] for t in TOUCHED}


def test_evidence_over_a_dropped_segment_that_is_not_reviewed_still_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, _ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        _quote(c, w, "ad-unlisted", 3, "Acme", "today.")
    _refused(engine, migrator, _reviewed_migration(w), "includes a dropped segment")


def test_a_reviewed_evidence_row_that_is_not_over_a_dropped_segment_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    review(
        w,
        evidence_rows=[("ad1", ids["ad1"]), ("ad2", ids["ad2"]), ("before", ids["kept_quote"])],
        insight_names=["ad", "ad-tail"],
    )
    _refused(engine, migrator, _reviewed_migration(w), "not over a dropped segment")


def test_a_kept_insights_support_on_deleted_evidence_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        _insight(c, w, "two-supports", 3, [ids["ad1"], ids["kept_quote"]])
    _refused(engine, migrator, _reviewed_migration(w), "keep support")


def test_an_insight_that_loses_all_support_but_is_not_reviewed_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        _insight(c, w, "unreviewed", 3, [ids["ad2"]])
    _refused(engine, migrator, _reviewed_migration(w), "not the reviewed ones")


def test_verify_fails_when_a_clusters_count_is_not_its_members(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The write leaves the count two too high: the receipts still match, the count is not the
    cluster's members, and verify says so."""
    w, _ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    real = m._ItemCut._write_reviewed

    def two_too_high(self: Any, plan: Any) -> None:
        plan.old_count = {k: v + 2 for k, v in plan.old_count.items()}
        real(self, plan)

    monkeypatch.setattr(m._ItemCut, "_write_reviewed", two_too_high)
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match=r"cluster \d+/\d+: count 3"):
        _run(migrator, _reviewed_migration(w))
    assert _snapshot(engine) == before


@pytest.mark.parametrize("table, key", [("insights", "insight_id"), ("evidence", "evidence_id")])
def test_verify_fails_when_a_deleted_row_is_put_back(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    key: str,
) -> None:
    """A deleted insight or evidence row reappears after the write (outside the receipts): verify
    reads the receipts' deleted keys against the rows and fails."""
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    real = m._ItemCut._write_reviewed
    target = ids["ad"] if table == "insights" else ids["ad1"]

    def put_back(self: Any, plan: Any) -> None:
        schema_table = corpus_metadata.tables[f"corpus.{table}"]
        saved = (
            self.conn.execute(select(schema_table).where(schema_table.c[key] == target))
            .mappings()
            .one()
        )
        real(self, plan)
        self.conn.execute(insert(schema_table).values(**dict(saved)))

    monkeypatch.setattr(m._ItemCut, "_write_reviewed", put_back)
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match=f"a deleted {table} row is back"):
        _run(migrator, _reviewed_migration(w))
    assert _snapshot(engine) == before


def test_a_reviewed_block_naming_an_unlisted_item_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, _ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["reviewed"]["insights"].append({"item": "ep-not-listed", "natural_id": "ep-not-listed:x"})
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    _refused(engine, migrator, _reviewed_migration(w), "not listed")


def test_a_reviewed_evidence_row_listed_twice_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    review(
        w,
        evidence_rows=[("ad1", ids["ad1"]), ("ad1", ids["ad1"]), ("ad2", ids["ad2"])],
        insight_names=["ad", "ad-tail"],
    )
    _refused(engine, migrator, _reviewed_migration(w), "is listed twice")


def test_a_reviewed_insight_with_no_reviewed_evidence_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    review(w, evidence_rows=[], insight_names=["ad"])
    _refused(engine, migrator, _migration(w), "no reviewed evidence")


@pytest.mark.parametrize("kind", ["representative", "member"])
def test_a_canonical_insight_naming_a_deleted_insight_refuses(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        canonical = c.execute(
            insert(canonical_insight_ids)
            .values(natural_id="00000000-0000-4000-8000-000000000001")
            .returning(canonical_insight_ids.c.canonical_insight_id)
        ).scalar_one()
        c.execute(
            insert(canonical_insights).values(
                build_id=ids["build"],
                canonical_insight_id=canonical,
                representative_insight_id=ids["ad"] if kind == "representative" else ids["talk"],
                member_count=2,
                item_count=1,
                speaker_count=1,
                publisher_count=1,
            )
        )
        if kind == "member":
            c.execute(
                insert(canonical_insight_members).values(
                    build_id=ids["build"], insight_id=ids["ad"], canonical_insight_id=canonical
                )
            )
    _refused(
        engine,
        migrator,
        _reviewed_migration(w),
        "canonical_insights" if kind == "representative" else "canonical_insight_members",
    )


def test_a_cluster_whose_count_is_not_its_members_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        c.execute(
            clusters.update()
            .where(clusters.c.build_id == ids["build"], clusters.c.cluster_id == ids["cluster"])
            .values(member_count=3)
        )
    _refused(engine, migrator, _reviewed_migration(w), "has member_count 3 for 2")


def test_a_cluster_that_would_lose_all_its_members_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, ids = _seed_reviewed(engine, tmp_path)
    _hooks(monkeypatch, _cut(AD))
    with engine.begin() as c:
        c.execute(cluster_members.delete().where(cluster_members.c.insight_id == ids["talk"]))
        c.execute(
            clusters.update()
            .where(clusters.c.build_id == ids["build"], clusters.c.cluster_id == ids["cluster"])
            .values(member_count=1)
        )
    _refused(engine, migrator, _reviewed_migration(w), "has member_count 1 for 1")
