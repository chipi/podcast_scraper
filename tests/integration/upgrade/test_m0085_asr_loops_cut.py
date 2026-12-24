"""0085: ASR loops cut from the served raw and ad-free rows, with every surface built from them."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import pytest
from sqlalchemy import create_engine, insert, select, text, update
from sqlalchemy.engine import Engine

from podcast_scraper import stage_hooks
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    audio_fingerprints,
    canonical_insight_ids,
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
    item_sidecars,
    podcast_ad_maps,
    podcast_word_timings,
    search_chunks,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.stage_hooks import PipelineHooks
from podcast_scraper.transcription import asr_loops
from podcast_scraper.upgrade.migrations import m0085_asr_loops_cut as m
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

PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
TOUCHED = (
    "segments",
    "documents",
    "evidence",
    "search_chunks",
    "podcast_ad_maps",
    "podcast_word_timings",
    "item_sidecars",
    "content_items",
    "cluster_members",
    "clusters",
    "insight_mentions",
    "insight_attribution",
    "insight_support",
    "insights",
)

# One unit of a recogniser's loop, and another for the second loop of item D.
U = "we will see you next time"
V = "let us talk about boats later"

VOICES = {
    "SPEAKER_00": ("Host", "host"),
    "SPEAKER_01": ("Guest", "guest"),
    "SPEAKER_02": ("Sponsor", "sponsor"),
}


def _filler(n: int, tag: str) -> str:
    """``n`` distinct words: speech that repeats nothing, so only the planted loop is flagged."""
    return " ".join(f"{tag}{i:04d}" for i in range(n))


def _sha(texts: Sequence[str]) -> str:
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


# -- the four items. A row is (voice, text); the seq in the list is its raw seq.

# A: a mid-episode loop that starts inside seq 4 (trimmed) and runs over seqs 5 and 6 (dropped); an
# ad at seq 1 the ad-free document lacks, so its seqs differ from the raw ones; renumbering after
# the drop; evidence, chunks, insights, timings, an ad map, turns and an asr sidecar.
A_RAW: List[Tuple[str, str]] = [
    ("SPEAKER_00", "Host: Welcome to the show about rivers and cities, today we have a long talk."),
    ("SPEAKER_02", "\nSponsor: Buy Acme today, the best boots for every kind of weather."),
    (
        "SPEAKER_00",
        "\nHost: We start with the Danube and its history across many countries, said the host.",
    ),
    ("SPEAKER_01", "\nGuest: Thanks for having me, the Danube is a river I know very well indeed."),
    (
        "SPEAKER_01",
        f" It crosses ten countries and every one of them used it differently. And {U} {U}",
    ),
    ("SPEAKER_01", f" {U} {U} {U}"),
    ("SPEAKER_01", f" {U} {U}"),
    (
        "SPEAKER_00",
        "\nHost: And what about the Thames, which runs through London and then to the sea.",
    ),
    (
        "SPEAKER_01",
        "\nGuest: The Thames shaped the city for two thousand years, and still does today.",
    ),
    ("SPEAKER_00", "\nHost: Thank you all for listening to this long program about rivers.\n"),
]
A_TRIMMED_4 = f" It crosses ten countries and every one of them used it differently. And {U}"
A_ADFREE_OF = [0, 2, 3, 4, 5, 6, 7, 8, 9]  # the raw seq of each ad-free seq
A_RAW_NEW = [A_RAW[i][1] for i in (0, 1, 2, 3)] + [A_TRIMMED_4] + [A_RAW[i][1] for i in (7, 8, 9)]
A_ADFREE_OLD = [A_RAW[i][1] for i in A_ADFREE_OF]
A_ADFREE_NEW = [A_RAW[i][1] for i in (0, 2, 3)] + [A_TRIMMED_4] + [A_RAW[i][1] for i in (7, 8, 9)]
A_NEW_SEQ = {0: 0, 1: 1, 2: 2, 3: 3, 6: 4, 7: 5, 8: 6}  # old ad-free seq -> new

# B: the loop sits inside an ad the ad-free document already cut: its segments are not there.
B_RAW: List[Tuple[str, str]] = [
    (
        "SPEAKER_00",
        "Host: Welcome to the show about rivers and cities, today we have a long talk about the sea.",
    ),
    (
        "SPEAKER_02",
        f"\nSponsor: This episode is brought to you by Acme boots, now with {U} {U}",
    ),
    ("SPEAKER_02", f" {U} {U} {U}"),
    ("SPEAKER_02", f" {U} {U}"),
    (
        "SPEAKER_00",
        "\nHost: Back to the show about rivers and the long road to the sea, said the host.\n",
    ),
]
B_TRIMMED_1 = f"\nSponsor: This episode is brought to you by Acme boots, now with {U}"
B_RAW_NEW = [B_RAW[0][1], B_TRIMMED_1, B_RAW[4][1]]
B_ADFREE_OF = [0, 4]

# C: a loop at the end of a long episode (past 95% of its words): no untranscribed entry; an ad
# map that is stale (its source_length is not the raw length), so it is left as it is.
C_RAW: List[Tuple[str, str]] = [
    ("SPEAKER_00", "Host: " + _filler(30, "alpha")),
    ("SPEAKER_01", "\nGuest: " + _filler(800, "beta")),
    ("SPEAKER_00", f"\nHost: Goodbye for now and {U} {U}"),
    ("SPEAKER_00", f" {U} {U} {U}"),
    ("SPEAKER_00", f" {U} {U} {U}\n"),
]
C_TRIMMED_2 = f"\nHost: Goodbye for now and {U}"
# The old last segment, which ended the document with a newline, is dropped: the newline rides on
# the new last one.
C_RAW_NEW = [C_RAW[0][1], C_RAW[1][1], C_TRIMMED_2 + "\n"]

# D: two loops, so two rounds; no ad-free document, no timings, no ad map, no turns.
D_RAW: List[Tuple[str, str]] = [
    ("SPEAKER_00", "Host: " + _filler(30, "gamma")),
    ("SPEAKER_01", f"\nGuest: ok {U} {U} {U} {U}"),
    ("SPEAKER_01", f" {U} {U}"),
    ("SPEAKER_00", "\nHost: " + _filler(40, "delta")),
    ("SPEAKER_00", f"\nHost: well {V} {V} {V} {V} {V}"),
    ("SPEAKER_00", f" {V} {V}"),
    ("SPEAKER_01", "\nGuest: " + _filler(30, "eps") + "\n"),
]
D_RAW_NEW = [
    D_RAW[0][1],
    f"\nGuest: ok {U}",
    D_RAW[3][1],
    f"\nHost: well {V}",
    D_RAW[6][1],
]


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


def _tail(texts: Sequence[str], seq: int, anchor: str) -> Span:
    """From the last ``anchor`` of one segment to its end."""
    so = texts[seq].rindex(anchor)
    cs = sum(len(t) for t in texts[:seq]) + so
    ce = sum(len(t) for t in texts[: seq + 1])
    return Span(seq, so, seq, len(texts[seq]), cs, ce, "".join(texts)[cs:ce])


@dataclass
class Item:
    item: int
    natural: str
    docs: Dict[str, int]
    raw: List[str]
    adfree: List[str] = field(default_factory=list)


@dataclass
class World:
    items: Dict[str, Item]
    ent: Dict[str, int]
    list_path: Path
    ids: Dict[str, int] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Item:
        return self.items[name]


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


def _content_item(c: Any, source: int, natural: str, language: Optional[str] = "en") -> int:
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
                language=language,
                duration_s=100,
                type_attrs={"other": 1},
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
    )


def _document(
    c: Any,
    item: int,
    variant: str,
    rows: Sequence[Tuple[str, str]],
    raw_seqs: Sequence[int],
    ent: Dict[str, int],
) -> int:
    """A document whose row ``n`` is the raw segment ``raw_seqs[n]``: it keeps that segment's
    times, so an ad-free row matches its raw one by times and text."""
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
                "start_ms": raw * 1000,
                "end_ms": raw * 1000 + 900,
                "text": t,
                "speaker_label": VOICES[v][0],
                "speaker_role": VOICES[v][1],
                "voice_type": None,
                "voice_id": v,
                "speaker_id": speaker[v],
                "source_segment_id": f"s{raw}",
            }
            for seq, ((v, t), raw) in enumerate(zip(rows, raw_seqs))
        ],
    )
    return int(doc)


def _words(spoken: str) -> List[List[Any]]:
    """Timing words of one segment's spoken text: ``[start_ms, end_ms, text, probability]``."""
    return [[k * 100, k * 100 + 90, w, 0.9] for k, w in enumerate(spoken.split())]


def _spoken(t: str) -> str:
    return re.sub(r"^\n?[A-Za-z]+: ", "", t)


# A's timing words: seq 4 holds three empty ones (a punctuation token that normalises to no word):
# at the cut's edge (kept), inside it, and at the list's end (both removed).
A_TOKENS_4 = _spoken(A_RAW[4][1]).split()
A_TIMING_4 = _words(" ".join(A_TOKENS_4[:19]))
A_TIMING_4 += [[1900, 1990, "…", 0.5]]
A_TIMING_4 += [[2000, 2090, "we", 0.9], [2100, 2190, "…", 0.5]]
A_TIMING_4 += [[2200 + 100 * k, 2290 + 100 * k, w, 0.9] for k, w in enumerate(A_TOKENS_4[20:])]
A_TIMING_4 += [[3000, 3090, "…", 0.5]]
A_TIMINGS: List[List[List[Any]]] = [
    _words(_spoken(t)) if k != 4 else copy.deepcopy(A_TIMING_4) for k, (_, t) in enumerate(A_RAW)
]
A_TIMINGS_NEW = [A_TIMINGS[k] for k in (0, 1, 2, 3)] + [A_TIMING_4[:20]]
A_TIMINGS_NEW += [A_TIMINGS[k] for k in (7, 8, 9)]


# D's timing words, one list per raw segment. D is cut in two rounds, so which of the original
# words the second round removes depends on the first's: seq 1 keeps "ok" and one unit (7 words) of
# 25, seq 4 "well" and one unit of 31, and seqs 2 and 5 go.
D_TIMINGS: List[List[List[Any]]] = [_words(_spoken(t)) for _, t in D_RAW]
D_TIMINGS_NEW = [D_TIMINGS[0], D_TIMINGS[1][:7], D_TIMINGS[3], D_TIMINGS[4][:7], D_TIMINGS[6]]


def _seed(engine: Engine, tmp_path: Path) -> World:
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
        }
        items: Dict[str, Item] = {}
        for name, raw_rows, adfree_of in (
            ("a", A_RAW, A_ADFREE_OF),
            ("b", B_RAW, B_ADFREE_OF),
            ("c", C_RAW, list(range(len(C_RAW)))),
            ("d", D_RAW, None),
            ("e", D_RAW, None),  # a loop like D's, on an item the list does not name
        ):
            natural = f"ep-{name}"
            item = _content_item(c, source, natural)
            docs = {"raw": _document(c, item, "raw", raw_rows, range(len(raw_rows)), ent)}
            adfree: List[str] = []
            if adfree_of is not None:
                rows = [raw_rows[i] for i in adfree_of]
                docs["adfree"] = _document(c, item, "adfree", rows, adfree_of, ent)
                adfree = [t for _, t in rows]
            items[name] = Item(item, natural, docs, [t for _, t in raw_rows], adfree)
        w = World(items, ent, tmp_path / "0085.json")
        _seed_a(c, w)
        _seed_b(c, w)
        _seed_c(c, w)
        _seed_d(c, w)
    w.list_path.write_text(
        json.dumps(
            {
                "migration": m.MIGRATION_ID,
                "items": [
                    {"item_id": i.item, "natural_id": i.natural}
                    for name, i in w.items.items()
                    if name != "e"
                ],
            }
        ),
        encoding="utf-8",
    )
    return w


# name: (old ad-free span) for the evidence of A.
def _a_evidence_spans() -> Dict[str, Span]:
    old = A_ADFREE_OLD
    return {
        "before": _span(old, 1, "We start", 1, "history"),
        "in_trim_kept": _span(old, 3, "crosses ten", 3, "countries"),
        "after": _span(old, 6, "Thames", 6, "London"),
        "across": _span(old, 6, "which runs", 7, "city"),
        "loop_ruled": _span(old, 4, "we will", 5, "next time"),
        "loop_ruled_tail": _tail(old, 3, U),
    }


def _a_chunk_spans() -> Dict[str, Span]:
    old = A_ADFREE_OLD
    return {
        "c_before": _span(old, 0, "Welcome", 1, "start"),
        "c_trim_tail": Span(2, old[2].index("Thanks"), 3, len(old[3]), 0, 0, ""),
        "c_wholly": Span(5, 0, 5, len(old[5]), 0, 0, ""),
        "c_rebound": _span(old, 3, "crosses", 6, "London"),
        "c_after": _span(old, 7, "Thames shaped", 7, "two thousand"),
    }


A_TURNS_OLD = {"turns": [{"turn_id": "t0001", "segment_idx": [0, 1]}], "source": {"old": True}}
A_ASR_OLD = {
    "model": "m",
    "untranscribed_speech": [
        {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "duration_s": 1.0}
    ],
}


def _seed_a(c: Any, w: World) -> None:
    a, ent = w["a"], w.ent
    doc = a.docs["adfree"]
    ids = w.ids
    for name, s in _a_evidence_spans().items():
        ids[name] = int(
            c.execute(
                insert(evidence)
                .values(
                    natural_id=f"ep-a:{name}",
                    item_id=a.item,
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
                .returning(evidence.c.evidence_id)
            ).scalar_one()
        )
    speakers = {
        "c_before": ["host"],
        "c_trim_tail": ["guest"],
        "c_wholly": ["guest"],
        "c_rebound": ["guest", "host"],
        "c_after": ["guest"],
    }
    for name, s in _a_chunk_spans().items():
        ids[name] = int(
            c.execute(
                insert(search_chunks)
                .values(
                    natural_id=f"ep-a:{name}",
                    item_id=a.item,
                    document_id=doc,
                    start_seq=s.start_seq,
                    start_offset=s.start_offset,
                    end_seq=s.end_seq,
                    end_offset=s.end_offset,
                    speakers=sorted(ent[p] for p in speakers[name]),
                )
                .returning(search_chunks.c.chunk_id)
            ).scalar_one()
        )

    def insight(name: str, rank: int, supports: Sequence[str]) -> int:
        got = int(
            c.execute(
                insert(insights)
                .values(
                    natural_id=f"ep-a:{name}",
                    item_id=a.item,
                    document_id=doc,
                    insight_type="claim",
                    rank=rank,
                    routing_tag="surface",
                    text_origin="authored",
                    text=f"An insight, {name}.",
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
        )
        for ord_, ev in enumerate(supports):
            c.execute(insert(insight_support).values(insight_id=got, evidence_id=ids[ev], ord=ord_))
        return got

    ids["loop_only"] = insight("loop-only", 0, ["loop_ruled"])
    ids["shared"] = insight("shared", 1, ["loop_ruled_tail", "in_trim_kept"])
    ids["talk"] = insight("talk", 2, ["after"])
    c.execute(
        insert(insight_attribution).values(
            insight_id=ids["loop_only"], person_id=ent["host"], item_id=a.item
        )
    )
    c.execute(
        insert(insight_mentions).values(
            insight_id=ids["loop_only"], entity_id=ent["acme"], kind="ABOUT", item_id=a.item, rank=0
        )
    )
    build = c.execute(
        insert(cluster_builds)
        .values(rule_version="t", state="built")
        .returning(cluster_builds.c.build_id)
    ).scalar_one()
    cluster = c.execute(
        insert(cluster_ids)
        .values(kind="insight", natural_id="c-loop")
        .returning(cluster_ids.c.cluster_id)
    ).scalar_one()
    c.execute(
        insert(clusters).values(
            build_id=build,
            cluster_id=cluster,
            kind="insight",
            label="L",
            position=0,
            member_count=2,
        )
    )
    for insight_id in (ids["loop_only"], ids["talk"]):
        c.execute(
            insert(cluster_members).values(
                build_id=build, cluster_id=cluster, insight_id=insight_id
            )
        )
    ids["build"], ids["cluster"] = int(build), int(cluster)

    c.execute(
        insert(podcast_word_timings).values(
            item_id=a.item, document_id=a.docs["raw"], words=copy.deepcopy(A_TIMINGS)
        )
    )
    old_body = "".join(a.raw)
    ad = a.raw[1]
    start_ad = old_body.index(ad)
    c.execute(
        insert(podcast_ad_maps).values(
            item_id=a.item,
            document_id=doc,
            body=_a_map_old(old_body, start_ad, ad, a.raw),
        )
    )
    for kind, body in (
        ("turns", A_TURNS_OLD),
        ("asr", A_ASR_OLD),
    ):
        c.execute(insert(item_sidecars).values(item_id=a.item, kind=kind, body=copy.deepcopy(body)))
    c.execute(
        insert(audio_fingerprints),
        [
            {
                "source_id": _source_of(c, a.item),
                "digest": digest * 64,
                "identity": f"id-{digest}",
                "item_id": a.item,
                "transcript_path": path,
                "recorded_at": when,
            }
            for digest, path, when in (
                ("1", "old.txt", dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)),
                ("2", "new.txt", dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc)),
                ("3", "unknown-time.txt", None),
            )
        ],
    )


def _source_of(c: Any, item: int) -> int:
    return int(
        c.execute(
            select(content_items.c.source_id).where(content_items.c.item_id == item)
        ).scalar_one()
    )


def _a_map_old(old_body: str, start_ad: int, ad: str, raw: Sequence[str]) -> Dict[str, Any]:
    return {
        "source_length": len(old_body),
        "chars_removed": len(ad),
        "excised_ranges": [[start_ad, start_ad + len(ad)]],
        "excised_texts": [ad],
        "preroll_cut_end": None,
        "postroll_cut_start": len("".join(raw[:9])),
    }


def _seed_b(c: Any, w: World) -> None:
    b = w["b"]
    old = "".join(b.raw)
    a1 = len(b.raw[0])
    b3 = len("".join(b.raw[:4]))
    r0 = (b.raw[0].index("Welcome to the show"), b.raw[0].index("Welcome to the show") + 19)
    body = {
        "source_length": len(old),
        "chars_removed": (r0[1] - r0[0]) + (b3 - a1),
        "excised_ranges": [list(r0), [a1, b3]],
        "excised_texts": [old[r0[0] : r0[1]], old[a1:b3]],
        "preroll_cut_end": r0[1],
        "postroll_cut_start": None,
    }
    c.execute(
        insert(podcast_ad_maps).values(item_id=b.item, document_id=b.docs["adfree"], body=body)
    )
    c.execute(insert(item_sidecars).values(item_id=b.item, kind="asr", body={"model": "m"}))


STALE_MAP_C = {
    "source_length": 12345,
    "chars_removed": 5,
    "excised_ranges": [[0, 5]],
    "excised_texts": ["stale"],
    "preroll_cut_end": 5,
    "postroll_cut_start": None,
}
#: What the record names C's map rebuilt to: C's ad-free document is its raw one whole, so no
#: range (item 2974's case on the clone).
REBUILT_C: Dict[str, Any] = {
    "excised_ranges": [],
    "preroll_cut_end": None,
    "postroll_cut_start": None,
}


def _seed_c(c: Any, w: World) -> None:
    ci = w["c"]
    c.execute(
        insert(podcast_ad_maps).values(
            item_id=ci.item, document_id=ci.docs["adfree"], body=copy.deepcopy(STALE_MAP_C)
        )
    )
    c.execute(
        insert(item_sidecars).values(
            item_id=ci.item, kind="turns", body={"turns": [], "source": {"old": True}}
        )
    )


def _seed_d(c: Any, w: World) -> None:
    d = w["d"]
    c.execute(
        insert(item_sidecars).values(
            item_id=d.item,
            kind="asr",
            body={"model": "m", "untranscribed_speech": []},
        )
    )
    c.execute(
        insert(podcast_word_timings).values(
            item_id=d.item, document_id=d.docs["raw"], words=copy.deepcopy(D_TIMINGS)
        )
    )


def _migration(w: World, **over: Any) -> m.AsrLoopsCutMigration:
    """0085 with this world's list file, its ruled rows and the counts its run is expected to
    produce (derived by hand from the four items above)."""
    migration = m.AsrLoopsCutMigration()
    migration.list_file = w.list_path
    migration.list_sha256 = hashlib.sha256(w.list_path.read_bytes()).hexdigest()
    migration.expected_items = 4
    migration.expected_receipts = None
    migration.expected_counts = dict(WORLD_COUNTS)
    migration.ruled_evidence = {w["a"].item: [w.ids["loop_ruled"], w.ids["loop_ruled_tail"]]}
    migration.ruled_insights = {w["a"].item: [w.ids["loop_only"]]}
    migration.rebuilt_maps = {w["c"].item: dict(REBUILT_C)}
    migration.untouched_adfree = (w["b"].item,)
    migration.expected_flagged = ()
    migration.shrunk_range_items = (w["b"].item,)
    for k, v in over.items():
        setattr(migration, k, v)
    return migration


#: What the run over A, B, C and D counts (each integer worked out from the items' rows above).
WORLD_COUNTS: Dict[str, int] = {
    "items_cut": 4,
    "rounds": 5,
    "later_rounds": 1,
    "stretch_words": 36 + 36 + 42 + 36 + 30,
    "words_removed": 36 + 36 + 42 + 36 + 30,
    "raw_documents": 4,
    "raw_segments_dropped": 8,
    "raw_segments_trimmed": 5,
    "raw_segments_renumbered": 3 + 1 + 0 + 3,
    "adfree_documents": 2,
    "adfree_segments_dropped": 4,
    "adfree_segments_trimmed": 2,
    "adfree_segments_renumbered": 3,
    "evidence_over_cut": 3,
    "evidence_after_cut": 2,
    "evidence_deleted": 2,
    "chunks_over_cut": 3,
    "chunks_after_cut": 1,
    "insights_deleted": 1,
    "insight_support": 2,
    "insight_attribution": 1,
    "insight_mentions": 1,
    "cluster_members": 1,
    "clusters_lowered": 1,
    "untranscribed_entries": 4,
    "admaps_written": 3,
    "admaps_rebuilt": 1,
    "admap_ranges_shrunk": 1,
    "timing_lists_dropped": 4,
    "timing_lists_trimmed": 3,
    "timing_words_removed": 8 + 18 + 24,
    "turns_written": 2,
    "turns_absent": 2,
}


class _Turns:
    """A stand-in for the stage that owns the turns builder: one turn per row, and a record of
    what it was handed."""

    def __init__(self, answer: Optional[Tuple[Optional[Dict[str, Any]], str]] = None) -> None:
        self.calls: List[Tuple[List[Tuple[Any, ...]], Optional[str], Optional[str]]] = []
        self.answer = answer

    def __call__(
        self, rows: Sequence[Any], language: Optional[str], path: Optional[str]
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        self.calls.append(
            (
                [
                    (
                        r.item_id,
                        r.seq,
                        r.start_ms,
                        r.end_ms,
                        r.speaker_label,
                        r.text,
                        r.voice_id,
                        r.speaker_role,
                        r.voice_type,
                    )
                    for r in rows
                ],
                language,
                path,
            )
        )
        if self.answer is not None:
            return self.answer
        pos, turns = 0, []
        for r in rows:
            turns.append(
                {
                    "turn_id": f"t{r.seq + 1:04d}",
                    "segment_idx": [r.seq],
                    "char_start": pos,
                    "char_end": pos + len(r.text),
                }
            )
            pos += len(r.text)
        return {"turns": turns, "source": {"rows": len(rows)}}, "built"


def _no_shape_problems(body: Any, rows: Any) -> Set[str]:
    return set()


def _hooks(
    monkeypatch: pytest.MonkeyPatch,
    fake: Optional[Callable[..., Any]],
    shape: Optional[Callable[..., Set[str]]] = _no_shape_problems,
) -> None:
    hooks = PipelineHooks(name="t", turns_document_from_rows=fake, turns_shape_problems=shape)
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


def _run(migrator: Engine, migration: m.AsrLoopsCutMigration, **kw: Any) -> Any:
    return run_migration(migrator, migration, options={}, **kw)


def _texts(engine: Engine, doc: int) -> List[str]:
    return [
        r.text
        for r in _rows(
            engine, "select seq, text from corpus.segments where document_id=:d order by seq", d=doc
        )
    ]


@dataclass
class Applied:
    w: World
    outcome: Any
    before: Dict[str, List[str]]
    turns: _Turns
    migration: m.AsrLoopsCutMigration


@pytest.fixture
def applied(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Applied:
    w = _seed(engine, tmp_path)
    turns = _Turns()
    _hooks(monkeypatch, turns)
    before = _snapshot(engine)
    migration = _migration(w)
    outcome = _run(migrator, migration)
    return Applied(w, outcome, before, turns, migration)


# -- the cut itself


def test_the_raw_and_adfree_documents_are_cut_renumbered_and_their_hashes_follow(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w
    # A trim keeps the segment's label and every word outside the cut; the dropped ones are gone and
    # the later ones are renumbered, seq 0..n-1.
    assert _texts(engine, w["a"].docs["raw"]) == A_RAW_NEW
    assert _texts(engine, w["a"].docs["adfree"]) == A_ADFREE_NEW
    assert _texts(engine, w["b"].docs["raw"]) == B_RAW_NEW
    assert _texts(engine, w["c"].docs["raw"]) == C_RAW_NEW
    assert _texts(engine, w["c"].docs["adfree"]) == C_RAW_NEW
    assert _texts(engine, w["d"].docs["raw"]) == D_RAW_NEW
    for name, variant, want in (
        ("a", "raw", A_RAW_NEW),
        ("a", "adfree", A_ADFREE_NEW),
        ("b", "raw", B_RAW_NEW),
        ("c", "raw", C_RAW_NEW),
        ("d", "raw", D_RAW_NEW),
    ):
        doc = _rows(
            engine,
            "select version, change_kind, body_sha256 from corpus.documents where document_id=:d",
            d=w[name].docs[variant],
        )[0]
        assert tuple(doc) == (2, "corrected", _sha(want)), (name, variant)
    assert applied.outcome.result["verify"]["ok"] is True


def test_every_column_of_a_kept_segment_but_its_seq_and_text_is_as_it_was(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w
    rows = _rows(
        engine,
        "select seq, start_ms, end_ms, speaker_label, speaker_role, voice_id, speaker_id,"
        " source_segment_id from corpus.segments where document_id=:d order by seq",
        d=w["a"].docs["raw"],
    )
    kept = [0, 1, 2, 3, 4, 7, 8, 9]
    assert [tuple(r)[1:] for r in rows] == [
        (
            k * 1000,
            k * 1000 + 900,
            VOICES[A_RAW[k][0]][0],
            VOICES[A_RAW[k][0]][1],
            A_RAW[k][0],
            w.ent[VOICES[A_RAW[k][0]][1]],
            f"s{k}",
        )
        for k in kept
    ]
    assert [r.seq for r in rows] == list(range(len(kept)))


def test_the_adfree_document_of_an_item_whose_loop_the_ad_cut_removed_is_not_touched(
    engine: Engine, applied: Applied
) -> None:
    b = applied.w["b"]
    assert _texts(engine, b.docs["adfree"]) == b.adfree
    row = _rows(
        engine,
        "select version, change_kind, body_sha256 from corpus.documents where document_id=:d",
        d=b.docs["adfree"],
    )[0]
    assert tuple(row) == (1, "created", _sha(b.adfree))
    assert (
        _rows(
            engine,
            "select count(*) from corpus.migration_receipts where target_table = 'segments'"
            " and (before->>'document_id' = :d or after->>'document_id' = :d)",
            d=str(b.docs["adfree"]),
        )[0][0]
        == 0
    )


def test_an_item_the_list_does_not_name_keeps_every_row_though_it_holds_a_loop(
    engine: Engine, applied: Applied
) -> None:
    e = applied.w["e"]
    assert _texts(engine, e.docs["raw"]) == e.raw
    docs = _rows(
        engine,
        "select version, change_kind from corpus.documents where item_id=:i",
        i=e.item,
    )
    assert [tuple(r) for r in docs] == [(1, "created")]
    for table in ("segments", "documents", "content_items"):
        before = [r for r in applied.before[table] if json.loads(r).get("item_id") == e.item]
        after = [r for r in _snapshot(engine)[table] if json.loads(r).get("item_id") == e.item]
        assert before == after, table


# -- evidence and chunks


def test_evidence_over_and_after_a_cut_moves_and_the_ruled_rows_are_deleted(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w
    ev = {
        r.natural_id: r
        for r in _rows(
            engine,
            "select evidence_id, natural_id, start_seq, start_offset, end_seq, end_offset,"
            " char_start, char_end, text from corpus.evidence where document_id=:d",
            d=w["a"].docs["adfree"],
        )
    }
    assert set(ev) == {"ep-a:before", "ep-a:in_trim_kept", "ep-a:after", "ep-a:across"}
    body = "".join(A_ADFREE_NEW)
    new = {
        "before": _span(A_ADFREE_NEW, 1, "We start", 1, "history"),
        "in_trim_kept": _span(A_ADFREE_NEW, 3, "crosses ten", 3, "countries"),
        "after": _span(A_ADFREE_NEW, 4, "Thames", 4, "London"),
        "across": _span(A_ADFREE_NEW, 4, "which runs", 5, "city"),
    }
    for name, want in new.items():
        row = ev[f"ep-a:{name}"]
        assert (row.start_seq, row.start_offset, row.end_seq, row.end_offset) == (
            want.start_seq,
            want.start_offset,
            want.end_seq,
            want.end_offset,
        ), name
        assert (row.char_start, row.char_end) == (want.char_start, want.char_end), name
        assert body[row.char_start : row.char_end] == row.text == want.text, name
    assert applied.outcome.result["counts"]["evidence_moved"] == 2  # after, across
    assert not _rows(
        engine,
        "select 1 from corpus.evidence where evidence_id = any(:g)",
        g=[w.ids["loop_ruled"], w.ids["loop_ruled_tail"]],
    )


def test_chunks_over_a_cut_are_rebounded_or_deleted_and_those_after_it_move(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w
    chunks = {
        r.natural_id: r
        for r in _rows(
            engine,
            "select natural_id, start_seq, start_offset, end_seq, end_offset, speakers"
            " from corpus.search_chunks where document_id=:d",
            d=w["a"].docs["adfree"],
        )
    }
    assert set(chunks) == {"ep-a:c_before", "ep-a:c_trim_tail", "ep-a:c_rebound", "ep-a:c_after"}
    new = A_ADFREE_NEW
    want = {
        "c_before": _span(new, 0, "Welcome", 1, "start"),
        "c_trim_tail": Span(2, new[2].index("Thanks"), 3, len(new[3]), 0, 0, ""),
        "c_rebound": _span(new, 3, "crosses", 4, "London"),
        "c_after": _span(new, 5, "Thames shaped", 5, "two thousand"),
    }
    for name, s in want.items():
        row = chunks[f"ep-a:{name}"]
        assert (row.start_seq, row.start_offset, row.end_seq, row.end_offset) == (
            s.start_seq,
            s.start_offset,
            s.end_seq,
            s.end_offset,
        ), name
    assert list(chunks["ep-a:c_rebound"].speakers) == sorted([w.ent["guest"], w.ent["host"]])
    counts = applied.outcome.result["counts"]
    assert (counts["chunks_moved"], counts["chunks_rebounded"], counts["chunks_deleted"]) == (
        2,
        1,
        1,
    )


# -- insights


def test_the_ruled_insight_goes_with_what_hangs_on_it_and_a_shared_one_loses_only_its_support(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w

    def count(sql: str, **kw: Any) -> int:
        return int(_rows(engine, sql, **kw)[0][0])

    assert (
        count("select count(*) from corpus.insights where insight_id = :i", i=w.ids["loop_only"])
        == 0
    )
    for table, sql in {
        "insight_attribution": "select count(*) from corpus.insight_attribution where insight_id = :i",
        "insight_mentions": "select count(*) from corpus.insight_mentions where insight_id = :i",
        "insight_support": "select count(*) from corpus.insight_support where insight_id = :i",
        "cluster_members": "select count(*) from corpus.cluster_members where insight_id = :i",
    }.items():
        assert count(sql, i=w.ids["loop_only"]) == 0, table
    # The insight that shares the cut tail with a kept quote stays, with the kept support only.
    assert [
        r.evidence_id
        for r in _rows(
            engine,
            "select evidence_id from corpus.insight_support where insight_id = :i",
            i=w.ids["shared"],
        )
    ] == [w.ids["in_trim_kept"]]
    assert count("select count(*) from corpus.insights where insight_id = :i", i=w.ids["talk"]) == 1
    seats = count(
        "select count(*) from corpus.cluster_members where build_id = :b and cluster_id = :c",
        b=w.ids["build"],
        c=w.ids["cluster"],
    )
    assert (
        seats
        == 1
        == count(
            "select member_count from corpus.clusters where build_id = :b and cluster_id = :c",
            b=w.ids["build"],
            c=w.ids["cluster"],
        )
    )
    # Dependents go before the insight they hang on, the insight before its evidence.
    order = [
        r[0]
        for r in _rows(
            engine,
            "select target_table from corpus.migration_receipts where target_table = any(:t)"
            " order by seq",
            t=[
                "cluster_members",
                "insight_mentions",
                "insight_attribution",
                "insight_support",
                "insights",
                "evidence",
            ],
        )
    ]
    collapsed = [t for i, t in enumerate(order) if i == 0 or order[i - 1] != t]
    assert collapsed[-5:] == [
        "insight_mentions",
        "insight_attribution",
        "insight_support",
        "insights",
        "evidence",
    ]


# -- word timings


def test_timings_of_dropped_segments_go_and_a_trimmed_segments_cut_words_with_them(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w
    got = _rows(
        engine,
        "select words from corpus.podcast_word_timings where item_id=:i and document_id=:d",
        i=w["a"].item,
        d=w["a"].docs["raw"],
    )[0].words
    # 10 lists become 8, one per raw segment; the trimmed one lost its six cut words and the two
    # empty words inside and after the cut, and kept the empty word at the cut's edge.
    assert got == A_TIMINGS_NEW
    assert len(got) == len(_texts(engine, w["a"].docs["raw"]))
    assert [x[2] for x in got[4][-2:]] == ["time", "…"]
    counts = applied.outcome.result["counts"]
    assert (
        counts["timing_lists_dropped"],
        counts["timing_lists_trimmed"],
        counts["timing_words_removed"],
    ) == (4, 3, 8 + 18 + 24)
    # Only A and D have timings; B and C have none, so none is written for them.
    assert _rows(engine, "select count(*) from corpus.podcast_word_timings")[0][0] == 2


def test_the_timing_words_of_an_item_cut_in_two_rounds_are_the_ones_the_rounds_kept(
    engine: Engine, applied: Applied
) -> None:
    d = applied.w["d"]
    got = _rows(
        engine,
        "select words from corpus.podcast_word_timings where item_id=:i and document_id=:d",
        i=d.item,
        d=d.docs["raw"],
    )[0].words
    assert got == D_TIMINGS_NEW
    assert [x[2] for x in got[1]][:2] == ["ok", "we"]


# -- ad maps


def test_the_ad_map_after_a_cut_shifts_and_takes_the_new_raw_length(
    engine: Engine, applied: Applied
) -> None:
    a = applied.w["a"]
    got = _rows(
        engine,
        "select body from corpus.podcast_ad_maps where item_id=:i",
        i=a.item,
    )[0].body
    old = "".join(a.raw)
    start = old.index(a.raw[1])
    assert got == {
        "source_length": len("".join(A_RAW_NEW)),
        "chars_removed": len(a.raw[1]),
        "excised_ranges": [[start, start + len(a.raw[1])]],
        "excised_texts": [a.raw[1]],
        "preroll_cut_end": None,
        "postroll_cut_start": len("".join(A_RAW_NEW[:7])),
    }


def test_a_range_that_holds_the_cut_shrinks_with_its_text_and_chars_removed(
    engine: Engine, applied: Applied
) -> None:
    b = applied.w["b"]
    got = _rows(engine, "select body from corpus.podcast_ad_maps where item_id=:i", i=b.item)[
        0
    ].body
    new_raw = "".join(B_RAW_NEW)
    a1 = len(b.raw[0])
    r0 = (b.raw[0].index("Welcome to the show"), b.raw[0].index("Welcome to the show") + 19)
    assert got["source_length"] == len(new_raw)
    assert got["excised_ranges"] == [list(r0), [a1, a1 + len(B_TRIMMED_1)]]
    assert got["excised_texts"] == [new_raw[r0[0] : r0[1]], new_raw[a1 : a1 + len(B_TRIMMED_1)]]
    assert got["excised_texts"][1] == B_TRIMMED_1
    assert got["chars_removed"] == 19 + len(B_TRIMMED_1)
    assert got["preroll_cut_end"] == r0[1]
    assert applied.outcome.result["counts"]["admap_ranges_shrunk"] == 1


def test_a_stale_ad_map_the_record_names_is_rebuilt_from_the_documents(
    engine: Engine, applied: Applied
) -> None:
    c = applied.w["c"]
    got = _rows(engine, "select body from corpus.podcast_ad_maps where item_id=:i", i=c.item)[
        0
    ].body
    assert got == {
        "source_length": len("".join(C_RAW_NEW)),
        "chars_removed": 0,
        "excised_ranges": [],
        "excised_texts": [],
        "preroll_cut_end": None,
        "postroll_cut_start": None,
    }
    assert applied.outcome.result["counts"]["admaps_rebuilt"] == 1


def test_a_stale_ad_map_the_record_does_not_name_refuses_the_run(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    _refused(engine, migrator, _migration(w, rebuilt_maps={}), "stale")


def test_a_named_map_whose_ad_free_document_is_not_raw_less_its_ranges_refuses_the_run(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    spec = dict(REBUILT_C, excised_ranges=[[0, 3]], preroll_cut_end=3)
    _refused(engine, migrator, _migration(w, rebuilt_maps={w["c"].item: spec}), "without")


def test_verify_fails_when_a_rebuilt_map_is_not_the_record_s(
    engine: Engine, applied: Applied
) -> None:
    c = applied.w["c"].item
    applied.migration.rebuilt_maps = {c: dict(REBUILT_C, excised_ranges=[[0, 1]])}
    ok, message = _verify(engine, applied.migration)
    assert not ok and f"ad map of item {c}" in message


def test_verify_fails_when_a_rebuilt_maps_ad_free_body_is_not_raw_less_its_ranges(
    engine: Engine, applied: Applied
) -> None:
    c = applied.w["c"]
    _mutate(
        engine,
        "update corpus.segments set text = text || 'x' where document_id = :d and seq = 0",
        d=c.docs["adfree"],
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and f"ad map of item {c.item}: the ad-free body is not the raw body" in message


def test_verify_fails_when_a_map_the_record_rebuilds_was_not_written(
    engine: Engine, applied: Applied
) -> None:
    d = applied.w["d"].item
    applied.migration.rebuilt_maps = {**applied.migration.rebuilt_maps, d: dict(REBUILT_C)}
    ok, message = _verify(engine, applied.migration)
    assert (
        not ok and f"ad map of item {d}: the record rebuilds it, and it was not written" in message
    )


def test_verify_fails_when_a_rebuilt_maps_roll_point_is_not_the_records(
    engine: Engine, applied: Applied
) -> None:
    c = applied.w["c"].item
    _mutate(
        engine,
        "update corpus.podcast_ad_maps set body = jsonb_set(body, '{preroll_cut_end}', '3')"
        " where item_id = :i",
        i=c,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and f"ad map of item {c}: preroll_cut_end" in message


# Item 273 on the clone (admap_273.py): a pre-roll range [0, 88) built before 0080 renamed seq 0's
# label 6 characters longer; today's ad-free body is the raw one without its first 94.
_STALE_273 = {
    "source_length": 10,
    "chars_removed": 3,
    "excised_ranges": [[0, 3]],
    "excised_texts": ["A: "],
    "preroll_cut_end": 3,
    "postroll_cut_start": 8,
    "preroll_pattern_hits": 1,
}
_RAW_273 = "Ad: buy boots. Host: Real talk begins."
_ADFREE_273 = "Host: Real talk begins."
_SPEC_273 = {"excised_ranges": [[0, 15]], "preroll_cut_end": 15, "postroll_cut_start": None}


def test_rebuilt_map_takes_the_named_ranges_texts_and_points_from_the_current_raw() -> None:
    got = m.rebuilt_map(_STALE_273, _SPEC_273, _RAW_273, _ADFREE_273)
    assert got == {
        "source_length": len(_RAW_273),
        "chars_removed": 15,
        "excised_ranges": [[0, 15]],
        "excised_texts": ["Ad: buy boots. "],
        "preroll_cut_end": 15,
        "postroll_cut_start": None,
        "preroll_pattern_hits": 1,
    }
    assert _STALE_273["excised_ranges"] == [[0, 3]], "the stored body is not changed in place"


@pytest.mark.parametrize(
    ("body", "spec", "adfree", "why"),
    [
        (dict(_STALE_273, source_length=len(_RAW_273)), _SPEC_273, _ADFREE_273, "not stale"),
        (_STALE_273, _SPEC_273, "Host: Real talk begins!", "without"),
        (_STALE_273, dict(_SPEC_273, excised_ranges=[[0, 15], [10, 20]]), _ADFREE_273, "ranges"),
        (_STALE_273, dict(_SPEC_273, excised_ranges=[[30, 99]]), _ADFREE_273, "ranges"),
        (_STALE_273, dict(_SPEC_273, preroll_cut_end=14), _ADFREE_273, "preroll_cut_end"),
    ],
    ids=["not-stale", "adfree-differs", "overlap", "past-the-end", "preroll-off-a-range"],
)
def test_rebuilt_map_refuses_what_the_documents_do_not_bear_out(
    body: Dict[str, Any], spec: Dict[str, Any], adfree: str, why: str
) -> None:
    with pytest.raises(ValueError, match=why):
        m.rebuilt_map(body, spec, _RAW_273, adfree)


# -- the asr sidecar


def test_each_mid_episode_round_adds_one_untranscribed_speech_entry_and_an_end_loop_none(
    engine: Engine, applied: Applied
) -> None:
    w = applied.w

    def entries(name: str) -> Any:
        rows = _rows(
            engine,
            "select body from corpus.item_sidecars where item_id=:i and kind='asr'",
            i=w[name].item,
        )
        return rows[0].body if rows else None

    # A's window runs from the start of seq 4, where the stretch begins, to the end of seq 6.
    assert entries("a") == {
        "model": "m",
        "untranscribed_speech": [
            *A_ASR_OLD["untranscribed_speech"],
            {"start": 4.0, "end": 6.9, "speaker": "SPEAKER_01", "duration_s": 2.9},
        ],
    }
    # B's sidecar had no list: it is made.
    assert entries("b") == {
        "model": "m",
        "untranscribed_speech": [
            {"start": 1.0, "end": 3.9, "speaker": "SPEAKER_02", "duration_s": 2.9}
        ],
    }
    assert entries("c") is None, "an end-of-episode loop adds no entry (and C has no sidecar)"
    d = entries("d")["untranscribed_speech"]
    assert [(e["start"], e["end"]) for e in d] == [(4.0, 5.9), (1.0, 2.9)]
    assert applied.outcome.result["counts"]["untranscribed_entries"] == 4


# -- turns


def test_turns_are_rederived_through_the_hook_from_the_cut_rows_and_written_through_receipts(
    engine: Engine, applied: Applied
) -> None:
    w, turns = applied.w, applied.turns
    a_rows = [
        (
            w["a"].item,
            new,
            old * 1000,
            old * 1000 + 900,
            VOICES[A_RAW[old][0]][0],
            A_RAW_NEW[new],
            A_RAW[old][0],
            VOICES[A_RAW[old][0]][1],
            None,
        )
        for new, old in enumerate([0, 1, 2, 3, 4, 7, 8, 9])
    ]
    # A: the latest fingerprint with a time (a null time sorts last); C has none.
    assert [(c[1], c[2]) for c in turns.calls] == [("en", "new.txt"), ("en", None)]
    assert turns.calls[0][0] == a_rows
    assert [r[1] for r in turns.calls[1][0]] == [0, 1, 2]
    body = _rows(
        engine,
        "select body from corpus.item_sidecars where item_id=:i and kind='turns'",
        i=w["a"].item,
    )[0].body
    assert body["source"] == {"rows": 8}
    assert [t["segment_idx"] for t in body["turns"]] == [[k] for k in range(8)]
    # B and D had no turns document, and the hook is not asked to make one.
    for name in ("b", "d"):
        assert not _rows(
            engine,
            "select 1 from corpus.item_sidecars where item_id=:i and kind='turns'",
            i=w[name].item,
        )
    assert applied.outcome.result["counts"]["turns_written"] == 2
    assert applied.outcome.result["counts"]["turns_absent"] == 2


# -- counts, dry run, undo


def test_the_counts_are_the_ones_worked_out_from_the_rows(applied: Applied) -> None:
    counts = applied.outcome.result["counts"]
    assert {k: counts[k] for k in WORLD_COUNTS} == WORLD_COUNTS
    assert counts["items_clear"] == 0


def test_the_documents_whose_last_segment_was_cut_are_counted_but_not_expected(
    applied: Applied,
) -> None:
    # C's raw and ad-free documents lose their last segment; no other document's last is cut.
    assert applied.outcome.result["counts"]["last_segment_cut"] == 2
    assert "last_segment_cut" not in m.EXPECTED_COUNTS


def test_a_dry_run_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    before = _snapshot(engine)
    outcome = _run(migrator, _migration(w), dry_run=True)
    assert outcome.result["counts"]["raw_segments_dropped"] == 8
    assert _snapshot(engine) == before


def test_undo_restores_every_row_of_every_touched_table(
    engine: Engine, migrator: Engine, applied: Applied
) -> None:
    applied_state = _snapshot(engine)
    changed = {t for t in TOUCHED if applied_state[t] != applied.before[t]}
    assert changed == set(TOUCHED)
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == applied.outcome.receipts
    restored = _snapshot(engine)
    assert {t: restored[t] for t in TOUCHED} == {t: applied.before[t] for t in TOUCHED}


def test_a_second_apply_is_refused_while_applied(
    engine: Engine, migrator: Engine, applied: Applied
) -> None:
    state = _snapshot(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, _migration(applied.w))
    assert _snapshot(engine) == state


# -- refusals: each writes nothing


def _refused(
    engine: Engine, migrator: Engine, migration: m.AsrLoopsCutMigration, match: str
) -> str:
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match=match) as caught:
        _run(migrator, migration)
    assert _snapshot(engine) == before
    return str(caught.value)


def test_no_owner_of_the_turns_hook_refuses_the_run(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, None)
    _refused(engine, migrator, _migration(w), "turns_document_from_rows")


def test_an_item_whose_hook_answers_none_while_it_holds_turns_is_refused_with_how(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns((None, "no_such_shape")))
    message = _refused(engine, migrator, _migration(w), "no_such_shape")
    assert "ep-a" in message
    assert (
        _rows(
            engine,
            "select count(*) from corpus.item_sidecars where kind='turns'",
        )[
            0
        ][0]
        == 2
    ), "a turns sidecar is never deleted"


def test_a_none_answer_for_an_item_without_turns_is_not_a_refusal(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    with engine.begin() as c:
        c.execute(text("delete from corpus.item_sidecars where kind='turns'"))
    _hooks(monkeypatch, _Turns((None, "no_such_shape")))
    outcome = _run(migrator, _migration(w, expected_counts=None))
    assert outcome.result["counts"]["turns_absent"] == 4
    assert not _rows(engine, "select 1 from corpus.item_sidecars where kind='turns'")


@pytest.mark.parametrize("what", ["translation", "language", "rendered"])
def test_an_item_with_a_translation_sidecar_or_a_non_english_language_is_refused(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    what: str,
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        if what == "translation":
            c.execute(
                insert(item_sidecars).values(item_id=w["d"].item, kind="translation", body={})
            )
        elif what == "rendered":
            c.execute(
                insert(documents).values(
                    item_id=w["d"].item,
                    kind="transcript",
                    variant="en",
                    version=1,
                    change_kind="created",
                    body_sha256=_sha([]),
                )
            )
        else:
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == w["d"].item)
                .values(language="de")
            )
    message = _refused(engine, migrator, _migration(w), what)
    assert "ep-d" in message


def test_a_planner_that_cannot_place_an_items_words_refuses_with_the_item(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())

    def cannot(segments: Any, duration: float) -> Any:
        raise ValueError("segment 3: word positions do not reproduce norm_words")

    monkeypatch.setattr(asr_loops, "cut_until_clear", cannot)
    message = _refused(engine, migrator, _migration(w), "cannot be placed")
    assert "ep-a" in message and "word positions" in message


def test_timing_words_that_do_not_align_with_the_segment_refuse_the_item(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    broken = copy.deepcopy(A_TIMINGS)
    broken[4][3][2] = "different"
    with engine.begin() as c:
        c.execute(
            update(podcast_word_timings)
            .where(podcast_word_timings.c.item_id == w["a"].item)
            .values(words=broken)
        )
    message = _refused(engine, migrator, _migration(w), "do not align")
    assert "ep-a" in message


def test_timings_that_are_not_one_list_per_raw_segment_refuse_the_item(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        c.execute(
            update(podcast_word_timings)
            .where(podcast_word_timings.c.item_id == w["a"].item)
            .values(words=A_TIMINGS[:-1])
        )
    _refused(engine, migrator, _migration(w), "one list per")


def test_evidence_over_a_cut_that_is_not_ruled_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    s = _span(A_ADFREE_OLD, 4, "we will", 4, "next time")
    with engine.begin() as c:
        c.execute(
            insert(evidence).values(
                natural_id="ep-a:unruled",
                item_id=w["a"].item,
                document_id=w["a"].docs["adfree"],
                start_seq=s.start_seq,
                start_offset=s.start_offset,
                end_seq=s.end_seq,
                end_offset=s.end_offset,
                char_start=s.char_start,
                char_end=s.char_end,
                text=s.text,
            )
        )
    _refused(engine, migrator, _migration(w), "includes a dropped segment")


def test_a_ruled_evidence_row_that_is_not_over_a_cut_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    migration = _migration(w)
    migration.ruled_evidence = {
        w["a"].item: [w.ids["loop_ruled"], w.ids["loop_ruled_tail"], w.ids["before"]]
    }
    _refused(engine, migrator, migration, "not over a cut")


def test_a_ruled_insight_that_does_not_lose_all_support_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    migration = _migration(w)
    migration.ruled_insights = {w["a"].item: [w.ids["loop_only"], w.ids["shared"]]}
    _refused(engine, migrator, migration, "not the ruled ones")


@pytest.mark.parametrize("kind", ["representative", "member"])
def test_a_canonical_insight_naming_a_deleted_insight_refuses(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    from podcast_scraper.db.schema import canonical_insight_members

    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        canonical = c.execute(
            insert(canonical_insight_ids)
            .values(natural_id="00000000-0000-4000-8000-000000000001")
            .returning(canonical_insight_ids.c.canonical_insight_id)
        ).scalar_one()
        c.execute(
            insert(canonical_insights).values(
                build_id=w.ids["build"],
                canonical_insight_id=canonical,
                representative_insight_id=(
                    w.ids["loop_only"] if kind == "representative" else w.ids["talk"]
                ),
                member_count=2,
                item_count=1,
                speaker_count=1,
                publisher_count=1,
            )
        )
        if kind == "member":
            c.execute(
                insert(canonical_insight_members).values(
                    build_id=w.ids["build"],
                    insight_id=w.ids["loop_only"],
                    canonical_insight_id=canonical,
                )
            )
    _refused(
        engine,
        migrator,
        _migration(w),
        "canonical_insights" if kind == "representative" else "canonical_insight_members",
    )


def test_a_cluster_whose_count_is_not_its_members_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        c.execute(
            clusters.update()
            .where(clusters.c.build_id == w.ids["build"], clusters.c.cluster_id == w.ids["cluster"])
            .values(member_count=3)
        )
    _refused(engine, migrator, _migration(w), "has member_count 3 for 2")


def test_a_mid_episode_loop_with_no_asr_sidecar_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        c.execute(
            text("delete from corpus.item_sidecars where item_id=:i and kind='asr'"),
            {"i": w["d"].item},
        )
    message = _refused(engine, migrator, _migration(w), "asr sidecar")
    assert "ep-d" in message


def test_two_adfree_segments_with_the_same_times_and_text_refuse(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    with engine.begin() as c:
        c.execute(
            text(
                "update corpus.segments set start_ms = 4000, end_ms = 4900, text = :t"
                " where document_id = :d and seq = 4"
            ),
            {"t": A_ADFREE_OLD[3], "d": w["a"].docs["adfree"]},
        )
    _refused(engine, migrator, _migration(w), "more than one")


def test_a_listed_item_whose_natural_id_is_not_the_lists_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    doc["items"][0]["natural_id"] = "ep-other"
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    _refused(engine, migrator, _migration(w), "ep-other")


def test_a_listed_item_that_is_not_in_the_rows_or_is_listed_twice_refuses(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    doc = json.loads(w.list_path.read_text(encoding="utf-8"))
    twice = copy.deepcopy(doc)
    twice["items"].append(twice["items"][0])
    w.list_path.write_text(json.dumps(twice), encoding="utf-8")
    _refused(engine, migrator, _migration(w), "listed twice")
    doc["items"][-1]["item_id"] = 10**9
    w.list_path.write_text(json.dumps(doc), encoding="utf-8")
    _refused(engine, migrator, _migration(w), "no content_items row")


def test_counts_that_are_off_by_one_refuse_and_write_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    counts = dict(WORLD_COUNTS)
    counts["raw_segments_trimmed"] += 1
    message = _refused(
        engine, migrator, _migration(w, expected_counts=counts), "raw_segments_trimmed"
    )
    assert "5" in message and "6" in message


# -- verify


@pytest.mark.parametrize(
    "over",
    [
        lambda w: {"expected_receipts": {"segments": 7}},
        lambda w: {"expected_items": 5},
        lambda w: {"list_sha256": "0" * 64},
        lambda w: {"expected_flagged": (w["a"].item,)},
        lambda w: {"shrunk_range_items": ()},
        lambda w: {"shrunk_range_items": (w["a"].item, w["b"].item)},
        lambda w: {"untouched_adfree": (w["a"].item,)},
    ],
    ids=[
        "receipts",
        "items",
        "list",
        "flagged_item",
        "no_shrunk_range",
        "extra_shrunk_item",
        "untouched_adfree",
    ],
)
def test_verify_fails_and_nothing_lands_when_a_constant_differs(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    over: Callable[[World], Dict[str, Any]],
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed):
        _run(migrator, _migration(w, **over(w)))
    assert _snapshot(engine) == before


def _verify(engine: Engine, migration: m.AsrLoopsCutMigration) -> Tuple[bool, str]:
    with engine.connect() as c:
        ok, message = migration.verify_rows(c)
    return bool(ok), str(message)


def test_verify_passes_on_the_applied_rows(engine: Engine, applied: Applied) -> None:
    ok, message = _verify(engine, applied.migration)
    assert ok, message


def _mutate(engine: Engine, sql: str, **kw: Any) -> None:
    with engine.begin() as c:
        c.execute(text(sql), kw)


def test_verify_fails_when_a_documents_hash_is_not_its_segments(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.documents set body_sha256 = :s where document_id = :d",
        s="0" * 64,
        d=applied.w["a"].docs["raw"],
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "body_sha256" in message


def test_verify_fails_when_a_timing_list_count_is_not_the_raw_segment_count(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.podcast_word_timings set words = words - 3 where item_id = :i",
        i=applied.w["a"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "word timings" in message


def test_verify_fails_when_a_timing_word_outside_the_cut_changed(
    engine: Engine, applied: Applied
) -> None:
    changed = copy.deepcopy(A_TIMINGS_NEW)
    changed[0][0][0] += 1
    _mutate(
        engine,
        "update corpus.podcast_word_timings set words = cast(:w as jsonb) where item_id = :i",
        w=json.dumps(changed),
        i=applied.w["a"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "timing" in message


@pytest.mark.parametrize(
    "patch, match",
    [
        ({"source_length": 1}, "source_length"),
        ({"chars_removed": 1}, "chars_removed"),
        ({"excised_texts": ["x"]}, "excised"),
    ],
)
def test_verify_fails_when_an_ad_map_breaks_its_rule(
    engine: Engine, applied: Applied, patch: Dict[str, Any], match: str
) -> None:
    body = _rows(
        engine,
        "select body from corpus.podcast_ad_maps where item_id=:i",
        i=applied.w["a"].item,
    )[0].body
    body.update(patch)
    _mutate(
        engine,
        "update corpus.podcast_ad_maps set body = cast(:b as jsonb) where item_id = :i",
        b=json.dumps(body),
        i=applied.w["a"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and match in message


def _b_map(engine: Engine, applied: Applied) -> Dict[str, Any]:
    body: Dict[str, Any] = _rows(
        engine,
        "select body from corpus.podcast_ad_maps where item_id=:i",
        i=applied.w["b"].item,
    )[0].body
    return body


def _put_b_map(engine: Engine, applied: Applied, body: Dict[str, Any]) -> None:
    _mutate(
        engine,
        "update corpus.podcast_ad_maps set body = cast(:b as jsonb) where item_id = :i",
        b=json.dumps(body),
        i=applied.w["b"].item,
    )


def test_verify_fails_when_the_shrunk_range_is_not_the_one_that_holds_the_cut(
    engine: Engine, applied: Applied
) -> None:
    """The count of shrunk ranges stays one, but it is range 0, which does not hold the cut: the
    receipts' old ranges say range 1 was already as short as it is now."""
    b = applied.w["b"]
    a1 = len(b.raw[0])
    start = b.raw[0].index("Welcome to the show")
    old_raw = "".join(b.raw)
    with engine.connect() as c:
        before = c.execute(
            text(
                "select receipt_id, before from corpus.migration_receipts"
                " where target_table = 'podcast_ad_maps' and (before->>'item_id')::bigint = :i"
            ),
            {"i": b.item},
        ).one()
    row = copy.deepcopy(before.before)
    body = row["body"]
    body["excised_ranges"] = [[start, start + 20], [a1, a1 + len(B_TRIMMED_1)]]
    body["excised_texts"] = [old_raw[start : start + 20], B_TRIMMED_1]
    _mutate(
        engine,
        "update corpus.migration_receipts set before = cast(:b as jsonb) where receipt_id = :s",
        b=json.dumps(row),
        s=before.receipt_id,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "shrank but does not hold the cut" in message


def test_verify_fails_when_a_range_the_cut_did_not_touch_changed_a_byte_of_its_text(
    engine: Engine, applied: Applied
) -> None:
    body = _b_map(engine, applied)
    t = body["excised_texts"][0]
    body["excised_texts"][0] = t[:-1] + ("X" if t[-1] != "X" else "Y")
    _put_b_map(engine, applied, body)
    ok, message = _verify(engine, applied.migration)
    assert not ok and "range 0 is not unchanged" in message


def test_verify_fails_when_the_shrunk_range_ends_where_the_cut_does_not_put_it(
    engine: Engine, applied: Applied
) -> None:
    """The range and its text are cut one character short together, so each agrees with the other
    and with the new raw, and the count of shrunk ranges is still one."""
    body = _b_map(engine, applied)
    body["excised_ranges"][1][1] -= 1
    body["excised_texts"][1] = body["excised_texts"][1][:-1]
    body["chars_removed"] -= 1
    _put_b_map(engine, applied, body)
    ok, message = _verify(engine, applied.migration)
    assert not ok and "range 1 is not where the cut puts it" in message


def test_verify_fails_when_the_shrunk_ranges_text_is_not_the_new_raw_at_its_range(
    engine: Engine, applied: Applied
) -> None:
    body = _b_map(engine, applied)
    t = body["excised_texts"][1]
    body["excised_texts"][1] = t[:-1] + ("X" if t[-1] != "X" else "Y")
    _put_b_map(engine, applied, body)
    ok, message = _verify(engine, applied.migration)
    assert not ok and "range 1: its text is not the new raw text" in message


def test_verify_fails_when_a_turn_leaves_its_segments(engine: Engine, applied: Applied) -> None:
    body = _rows(
        engine,
        "select body from corpus.item_sidecars where item_id=:i and kind='turns'",
        i=applied.w["a"].item,
    )[0].body
    body["turns"][0]["char_end"] += 1
    _mutate(
        engine,
        "update corpus.item_sidecars set body = cast(:b as jsonb) where item_id = :i and kind='turns'",
        b=json.dumps(body),
        i=applied.w["a"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "turns" in message


def test_verify_fails_when_an_evidence_row_no_longer_slices_to_its_text(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.evidence set char_start = char_start + 1 where natural_id = 'ep-a:after'",
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "evidence" in message


def test_verify_fails_when_a_loop_is_left_in_a_cut_item(engine: Engine, applied: Applied) -> None:
    w = applied.w
    d = w["d"]
    with engine.begin() as c:
        c.execute(
            text("update corpus.segments set text = :t where document_id = :d and seq = 1"),
            {"t": f"\nGuest: ok {U} {U} {U} {U} {U} {U} {U}", "d": d.docs["raw"]},
        )
        c.execute(
            text("update corpus.documents set body_sha256 = :s where document_id = :d"),
            {
                "s": _sha(
                    [D_RAW_NEW[0], f"\nGuest: ok {U} {U} {U} {U} {U} {U} {U}", *D_RAW_NEW[2:]]
                ),
                "d": d.docs["raw"],
            },
        )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "still flagged" in message


def test_verify_fails_when_a_document_loses_its_final_newline(
    engine: Engine, applied: Applied
) -> None:
    a = applied.w["a"]
    texts = A_RAW_NEW[:-1] + [A_RAW_NEW[-1].rstrip("\n")]
    with engine.begin() as c:
        c.execute(
            text("update corpus.segments set text = :t where document_id = :d and seq = :s"),
            {"t": texts[-1], "d": a.docs["raw"], "s": len(texts) - 1},
        )
        c.execute(
            text("update corpus.documents set body_sha256 = :s where document_id = :d"),
            {"s": _sha(texts), "d": a.docs["raw"]},
        )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "final newline" in message


def test_verify_fails_when_a_document_gains_a_final_newline_it_did_not_have(
    engine: Engine, applied: Applied
) -> None:
    # A's old last segment (raw seq 9) is in the receipts as it was: without its newline, the
    # document did not end in one, and now does.
    _mutate(
        engine,
        "update corpus.migration_receipts set before = jsonb_set(before, '{text}',"
        " to_jsonb(rtrim(before->>'text', E'\\n'))) where target_table = 'segments'"
        " and before->>'document_id' = :d and before->>'seq' = '9'",
        d=str(applied.w["a"].docs["raw"]),
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "final newline" in message


def test_verify_fails_when_a_kept_timing_list_lost_a_word_the_cut_did_not_remove(
    engine: Engine, applied: Applied
) -> None:
    # D's second trimmed segment keeps 7 timing words; 6 is still one of the old list's words in
    # order, so only the segment's own text shows the loss.
    short = copy.deepcopy(D_TIMINGS_NEW)
    short[3] = short[3][:-1]
    _mutate(
        engine,
        "update corpus.podcast_word_timings set words = cast(:w as jsonb) where item_id = :i",
        w=json.dumps(short),
        i=applied.w["d"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "do not spell" in message and "[3]" in message


@pytest.mark.parametrize("before_too", [True, False], ids=["already-before", "only-after"])
def test_a_segment_whose_timings_did_not_spell_it_before_the_cut_is_not_the_cuts(
    engine: Engine, applied: Applied, before_too: bool
) -> None:
    """Eval, 2026-12-24: on the clone 24 cut items had segments whose timing words did not spell
    their text before 0085. D's old segment 3 is untouched by the cut and renumbered to 2: when its
    timing words already misspell it in the old list, the verify passes and counts it; when only
    the new list does, the cut broke it and the verify fails."""
    d = applied.w["d"]
    now = copy.deepcopy(D_TIMINGS_NEW)
    now[2][0][2] = "zzz"
    _mutate(
        engine,
        "update corpus.podcast_word_timings set words = cast(:w as jsonb) where item_id = :i",
        w=json.dumps(now),
        i=d.item,
    )
    if before_too:
        old = copy.deepcopy(D_TIMINGS)
        old[3][0][2] = "zzz"
        _mutate(
            engine,
            "update corpus.migration_receipts set before = jsonb_set(before, '{words}',"
            " cast(:w as jsonb)) where target_table = 'podcast_word_timings'"
            " and (before->>'item_id')::bigint = :i",
            w=json.dumps(old),
            i=d.item,
        )
    ok, message = _verify(engine, applied.migration)
    if before_too:
        assert ok, message
        assert "1 segment(s) on 1 item(s) whose timing words did not spell" in message
    else:
        assert not ok and "do not spell" in message and "[2]" in message


def test_verify_fails_when_a_chunk_leaves_its_segments_text(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.search_chunks set end_offset = 100000 where natural_id = 'ep-a:c_after'",
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "offsets leave" in message


def test_verify_fails_when_a_chunk_names_words_it_did_not_name_before(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.search_chunks set start_offset = start_offset + 1"
        " where natural_id = 'ep-a:c_after'",
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "words it did not name before" in message


def test_verify_fails_when_an_evidence_rows_seq_and_offsets_are_not_its_char_span(
    engine: Engine, applied: Applied
) -> None:
    # Its characters still slice to its text; only the seq and offset pair has moved.
    _mutate(
        engine,
        "update corpus.evidence set start_offset = start_offset + 1"
        " where natural_id = 'ep-a:after'",
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "seq and offsets" in message


def test_verify_fails_when_the_flagged_item_is_not_the_recorded_one(
    engine: Engine, applied: Applied
) -> None:
    # One item flagged, as expected in number, but D and not A.
    d = applied.w["d"]
    looped = f"\nGuest: ok {U} {U} {U} {U} {U} {U} {U}"
    texts = [D_RAW_NEW[0], looped, *D_RAW_NEW[2:]]
    _mutate(
        engine,
        "update corpus.segments set text = :t where document_id = :d and seq = 1",
        t=looped,
        d=d.docs["raw"],
    )
    _mutate(
        engine,
        "update corpus.documents set body_sha256 = :s where document_id = :d",
        s=_sha(texts),
        d=d.docs["raw"],
    )
    applied.migration.expected_flagged = (applied.w["a"].item,)
    ok, message = _verify(engine, applied.migration)
    assert not ok and f"[{d.item}]" in message and f"[{applied.w['a'].item}]" in message


def test_verify_fails_when_the_stamped_items_are_not_the_lists(
    engine: Engine, applied: Applied
) -> None:
    # The same number of items, one of them not the list's: E, in place of D.
    path = applied.w.list_path
    doc = json.loads(path.read_text(encoding="utf-8"))
    for entry in doc["items"]:
        if entry["item_id"] == applied.w["d"].item:
            entry.update(item_id=applied.w["e"].item, natural_id=applied.w["e"].natural)
    path.write_text(json.dumps(doc), encoding="utf-8")
    applied.migration.list_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    ok, message = _verify(engine, applied.migration)
    assert not ok and "not the list's" in message
    assert str(applied.w["d"].item) in message and str(applied.w["e"].item) in message


def test_verify_fails_when_an_items_served_or_unusable_flag_changed(
    engine: Engine, applied: Applied
) -> None:
    _mutate(
        engine,
        "update corpus.content_items set unusable = true, served = 0 where item_id = :i",
        i=applied.w["b"].item,
    )
    ok, message = _verify(engine, applied.migration)
    assert not ok and "served is not what it was" in message


def test_verify_runs_the_owners_shape_rules_on_each_cut_items_turns_and_rows(
    engine: Engine, applied: Applied, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: List[Tuple[Any, Any]] = []

    def shape(body: Any, rows: Any) -> Set[str]:
        calls.append((body, list(rows)))
        return set()

    _hooks(monkeypatch, applied.turns, shape)
    ok, message = _verify(engine, applied.migration)
    assert ok, message
    assert calls and all(isinstance(b.get("turns"), list) for b, _r in calls)
    assert all(rows and hasattr(rows[0], "voice_type") for _b, rows in calls)


def test_verify_fails_when_the_owners_shape_rules_find_a_broken_turn(
    engine: Engine, applied: Applied, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hooks(monkeypatch, applied.turns, lambda body, rows: {"slice"})
    ok, message = _verify(engine, applied.migration)
    assert not ok and "breaks the shape rules ['slice']" in message


def test_verify_fails_when_no_stage_owns_the_shape_hook(
    engine: Engine, applied: Applied, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hooks(monkeypatch, applied.turns, None)
    ok, message = _verify(engine, applied.migration)
    assert not ok and "turns_shape_problems" in message


def test_no_owner_of_the_shape_hook_refuses_the_run(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns(), None)
    _refused(engine, migrator, _migration(w), "turns_shape_problems")


@pytest.mark.parametrize("what", ["translation", "rendered"])
def test_verify_fails_when_a_cut_item_holds_a_translation_or_a_rendered_transcript(
    engine: Engine, applied: Applied, what: str
) -> None:
    item = applied.w["a"].item
    with engine.begin() as c:
        if what == "translation":
            c.execute(insert(item_sidecars).values(item_id=item, kind="translation", body={}))
        else:
            c.execute(
                insert(documents).values(
                    item_id=item,
                    kind="transcript",
                    variant="en",
                    version=1,
                    change_kind="created",
                    body_sha256=_sha([]),
                )
            )
    ok, message = _verify(engine, applied.migration)
    assert not ok and what in message.replace("translation sidecar", "translation")


@pytest.mark.parametrize("table, key", [("insights", "insight_id"), ("evidence", "evidence_id")])
def test_verify_fails_when_a_deleted_row_is_put_back(
    engine: Engine,
    migrator: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    key: str,
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    real = m._ItemCut._write_ruled
    target = w.ids["loop_only"] if table == "insights" else w.ids["loop_ruled"]

    def put_back(self: Any, plan: Any) -> None:
        schema_table = corpus_metadata.tables[f"corpus.{table}"]
        saved = (
            self.conn.execute(select(schema_table).where(schema_table.c[key] == target))
            .mappings()
            .one()
        )
        real(self, plan)
        self.conn.execute(insert(schema_table).values(**dict(saved)))

    monkeypatch.setattr(m._ItemCut, "_write_ruled", put_back)
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match=f"a deleted {table} row is back"):
        _run(migrator, _migration(w))
    assert _snapshot(engine) == before


def test_verify_fails_when_a_clusters_count_is_not_its_members(
    engine: Engine, migrator: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = _seed(engine, tmp_path)
    _hooks(monkeypatch, _Turns())
    real = m._ItemCut._write_ruled

    def two_too_high(self: Any, plan: Any) -> None:
        plan.old_count = {k: v + 2 for k, v in plan.old_count.items()}
        real(self, plan)

    monkeypatch.setattr(m._ItemCut, "_write_ruled", two_too_high)
    with pytest.raises(VerifyFailed, match=r"cluster \d+/\d+: count 3"):
        _run(migrator, _migration(w))


# -- the character map of a trimmed segment


def _round(
    segs: Sequence[asr_loops.Segment], first: int, last: int
) -> Tuple[asr_loops.CutRound, List[asr_loops.Word]]:
    """The planner's cut of words ``first`` to ``last`` as a round (the rule's reading is not
    needed here), with the segments' words."""
    plan = asr_loops.plan_cut(segs, first, last)
    removed = asr_loops.removed_words(segs, first, last)
    loop = asr_loops.Loop(0, 0.0, first, last, 0, 0, 0.0, 0.0, 0, 0.0, 0.0, 0.0)
    return asr_loops.CutRound(first, last, loop, plan, tuple(removed)), asr_loops.segment_words(
        segs
    )


def _edit_of_repeated_tail() -> m._Edit:
    """A segment of three copies of one unit, of which the cut removes the first two (it runs in
    from the segment before): what is kept, the third copy, is also what is removed, twice."""
    segs = [
        asr_loops.Segment(0, "Host: before the loop", 0, 900, "Host"),
        asr_loops.Segment(1, f" {U} {U} {U}", 1000, 1900, None),
        asr_loops.Segment(2, "\nHost: after the loop", 2000, 2900, "Host"),
    ]
    rnd, words = _round(segs, 3, 14)  # the words of the first two copies, after seg 0's three
    assert rnd.plan == {1: f" {U}"}
    return m._Edit("t", [s.text or "" for s in segs], rnd.plan, m.trim_blocks(segs, words, rnd))


def test_an_edit_keeps_the_third_copy_the_planner_kept_not_the_first_it_equals() -> None:
    cut = _edit_of_repeated_tail()
    base = cut.old_start[1]
    assert [cut.kept(base + i) for i in (0, 1, 25, 26, 52, 53, 77)] == [
        True,
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    assert cut.inside_removed(base + 30)


def test_chunk_offsets_in_the_kept_tail_of_an_edit_follow_the_kept_characters() -> None:
    cut = _edit_of_repeated_tail()
    assert cut.local_start(1, 53) == 1  # the third copy starts one character into the segment
    assert cut.local_end(1, 78) == 1 + len(U)
    assert cut.local_start(1, 30) == 1  # inside the removed copies: the first kept character after
    assert cut.local_end(1, 30) == 1  # ... and the last one before


def test_an_ad_map_range_and_point_in_the_kept_tail_of_an_edit_follow_the_kept_characters() -> None:
    cut = _edit_of_repeated_tail()
    base, new_base = cut.old_start[1], cut.new_start[1]
    assert cut.body_start(base + 53) == new_base + 1
    assert cut.body_end(base + 78) == new_base + 1 + len(U)
    # A range that is the kept tail alone keeps its length; one over the removed copies is cut away.
    assert cut.body_end(base + 78) - cut.body_start(base + 53) == len(U)
    assert cut.body_end(base + 53) == new_base + 1


def test_the_kept_characters_of_a_segment_trimmed_in_two_rounds_compose() -> None:
    body = (
        f"\nGuest: ok {U} {U} {U} {U} {U} {U} {_filler(40, 'h')} well {V} {V} {V} {V} {V} {V} end"
    )
    segs = [
        asr_loops.Segment(0, "Host: " + _filler(30, "g"), 0, 900, "Host"),
        asr_loops.Segment(1, body, 1000, 1900, "Guest"),
    ]
    result = asr_loops.cut_until_clear(segs, 1000.0)
    assert len(result.rounds) == 2 and result.left is None
    current, kept = list(segs), [(0, 0, len(body))]
    for rnd in result.rounds:
        words = asr_loops.segment_words(current)
        kept = m._compose(kept, m.trim_blocks(current, words, rnd)[1])
        current = asr_loops.apply_plan(current, rnd.plan)
    new = current[1].text or ""
    assert all(body[a : a + n] == new[b : b + n] for a, b, n in kept)
    # Every kept block is from the original, in order, and what the blocks leave out of the new
    # text is the spaces the joins put in.
    assert kept == sorted(kept) and kept[0][:2] == (0, 0)
    left_out = list(new)
    for _a, b, n in kept:
        left_out[b : b + n] = [""] * n
    assert set(left_out) <= {"", " "}
    assert "".join(body[a : a + n] for a, _b, n in kept).replace(" ", "") == new.replace(" ", "")
    assert new.count(U) == 1 and new.count(V) == 1


def _edit_ending_in_a_loop(trimmed_last: bool) -> m._Edit:
    """Segments whose last one ends the document with a newline, and is cut: dropped whole, or
    (``trimmed_last``) trimmed down to its first copy of the unit."""
    last = f" {U} {U} {U}\n" if trimmed_last else f" {U}\n"
    segs = [
        asr_loops.Segment(0, "Host: before the loop", 0, 900, "Host"),
        asr_loops.Segment(1, f" {U} {U} {U}", 1000, 1900, None),
        asr_loops.Segment(2, last, 2000, 2900, None),
    ]
    # The words: 3 before the loop, 3 copies of 6 in seg 1 (3-20), then seg 2's (21-26, or 21-38).
    rnd, words = _round(segs, *((27, 38) if trimmed_last else (9, 26)))
    assert (rnd.plan[2] is None) != trimmed_last
    return m._Edit("t", [s.text or "" for s in segs], rnd.plan, m.trim_blocks(segs, words, rnd))


@pytest.mark.parametrize("trimmed_last", [False, True], ids=["dropped", "trimmed"])
def test_the_final_newline_stays_on_the_documents_last_segment_after_a_cut(
    trimmed_last: bool,
) -> None:
    cut = _edit_ending_in_a_loop(trimmed_last)
    assert cut.old[-1].endswith("\n")
    assert cut.joined.endswith(f" {U}\n") and cut.joined.count("\n") == 1
    assert cut.new_text[-1] == f" {U}\n"
    # Appended, and outside every removed range: the kept characters keep their places, and the
    # end of the old text maps to just before it.
    assert cut.body_end(cut.old_len) == len(cut.joined) - 1


def test_an_ad_range_to_the_bodys_end_keeps_the_final_newline_when_its_segment_is_cut() -> None:
    """Item 503 on the clone: its last ad range ran to the end of the raw body, and the cut dropped
    the segment holding the final newline, one character after the cut. The newline rides on to
    the new last segment, so the range ends at the new body's end and its text still ends with
    it: the range covers the same raw text less the cut."""
    cut = _edit_ending_in_a_loop(trimmed_last=False)
    a, b = cut.old_start[1], cut.old_len
    na, nb = m._range_after_cut(cut, a, b)
    assert (na, nb) == (cut.new_start[1], len(cut.joined))
    assert cut.joined[na:nb].endswith("\n") and cut.old[-1].endswith("\n")
    # body_end alone stops before the carried newline (it maps kept characters, and evidence and
    # chunk ends use it), which is why a range to the body's end is mapped on its own.
    assert cut.body_end(b) == len(cut.joined) - 1
    # A range that ends before the body's end maps as body_end does.
    assert m._range_after_cut(cut, a, b - 1) == (na, cut.body_end(b - 1))


def test_a_final_newline_the_cut_does_not_remove_is_not_doubled_and_none_is_made() -> None:
    cut = m._Edit("t", ["Host: a", "\nGuest: b\n", "\nGuest: c"], {2: None}, {})
    assert cut.new_text == ["Host: a", "\nGuest: b\n"]
    cut = m._Edit("t", ["Host: a", "\nGuest: b", "\nGuest: c\n"], {2: None}, {})
    assert cut.new_text == ["Host: a", "\nGuest: b\n"]
    cut = m._Edit("t", ["Host: a", "\nGuest: b\n", "\nGuest: c"], {1: None}, {})
    assert cut.new_text == [
        "Host: a",
        "\nGuest: c",
    ], "a document that did not end in one gains none"


def test_a_trim_that_is_not_the_text_less_the_removed_words_is_refused_not_guessed() -> None:
    segs = [asr_loops.Segment(0, f"Host: {_filler(5, 'g')} {U} {U}", 0, 900, "Host")]
    rnd, words = _round(segs, 11, 16)
    with pytest.raises(ValueError, match="not the old text"):
        m.trim_blocks(
            segs, words, asr_loops.CutRound(11, 16, rnd.loop, {0: "Host: other"}, rnd.removed)
        )
    with pytest.raises(RowsRefused, match="kept characters"):
        m._Edit("t", ["abc"], {0: "ab"}, {0: [(0, 0, 3)]})


# -- the shipped constants and the list


def test_the_shipped_constants_are_the_records_integers_and_ids() -> None:
    assert m.EXPECTED_ITEMS == 134
    assert m.RULED_EVIDENCE == {
        787: [130326],
        1013: [288188],
        2958: [240689],
        3181: [152009],
        3407: [221456, 221458, 221483],
    }
    assert m.RULED_INSIGHTS == {1013: [147669], 3407: [113090]}
    assert m.REBUILT_MAPS == {
        273: {"excised_ranges": [[0, 94]], "preroll_cut_end": 94, "postroll_cut_start": None},
        2974: {"excised_ranges": [], "preroll_cut_end": None, "postroll_cut_start": None},
    }
    assert m.UNTOUCHED_ADFREE == (503, 2601)
    assert m.EXPECTED_FLAGGED == ()
    assert m.SHRUNK_RANGE_ITEMS == (503, 2601)
    expected = m.EXPECTED_COUNTS
    assert expected["stretch_words"] == 6890 and expected["words_removed"] == 6891
    assert (expected["raw_segments_dropped"], expected["raw_segments_trimmed"]) == (881, 56)
    assert (expected["adfree_segments_dropped"], expected["adfree_segments_trimmed"]) == (875, 54)
    assert (expected["raw_segments_renumbered"], expected["adfree_segments_renumbered"]) == (
        3189,
        3164,
    )
    assert (expected["raw_documents"], expected["adfree_documents"]) == (134, 132)
    assert (expected["evidence_over_cut"], expected["evidence_after_cut"]) == (8, 908)
    assert (expected["chunks_over_cut"], expected["chunks_after_cut"]) == (156, 360)
    assert (expected["evidence_deleted"], expected["insights_deleted"]) == (7, 2)
    assert (
        expected["insight_support"],
        expected["insight_attribution"],
        expected["insight_mentions"],
    ) == (7, 1, 20)
    assert expected["untranscribed_entries"] == 30
    assert (expected["admaps_written"], expected["admaps_rebuilt"]) == (134, 2)
    assert expected["items_left_at_cap"] == 0
    assert (expected["admap_ranges_shrunk"], expected["timing_words_removed"]) == (2, 2913)
    assert expected["later_rounds"] == 10
    assert sum(len(v) for v in m.RULED_EVIDENCE.values()) == 7


def test_parse_list_reads_item_ids_with_their_natural_ids_in_item_order() -> None:
    raw = json.dumps(
        {
            "items": [
                {"item_id": 9, "natural_id": "x"},
                {"item_id": 2},
                {"item_id": 5, "natural_id": "y"},
            ]
        }
    ).encode()
    assert m.parse_list(raw) == [(2, None), (5, "y"), (9, "x")]
    with pytest.raises(RowsRefused, match="listed twice"):
        m.parse_list(json.dumps({"items": [{"item_id": 1}, {"item_id": 1}]}).encode())


def test_the_planner_the_migration_uses_is_the_modules() -> None:
    from podcast_scraper.transcription import asr_loops

    assert m.asr_loops is asr_loops
