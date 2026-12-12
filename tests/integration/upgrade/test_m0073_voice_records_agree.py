"""0073: every record of a voice agrees with its segments on rows, and its type follows its name."""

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

from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    entities,
    evidence,
    insight_support,
    insights,
    item_sidecars,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.identity.slugify import person_id
from podcast_scraper.upgrade.migrations import m0073_voice_records_agree as m
from podcast_scraper.upgrade.rows import (
    migrator_engine,
    RowsRefused,
    run_migration,
    undo_migration,
)
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

EP = "ep73"
PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
TOUCHED = (
    "segments",
    "documents",
    "evidence",
    "insights",
    "item_sidecars",
    "content_items",
    "entities",
    "person_roles",
    "item_entities",
    "item_nodes",
    "insight_attribution",
)

# (voice, label, voice_type, text): every class the census found, one voice each.
SEGS: List[Tuple[str, Optional[str], Optional[str], str]] = [
    ("SPEAKER_00", "Alice Host", None, "Alice Host: Hello and welcome to the show."),
    ("SPEAKER_01", None, "unknown", "\nSPEAKER_01: An unnamed voice says something."),
    ("SPEAKER_02", "SPEAKER_02", None, "\nSPEAKER_02: A voice id label, never typed."),
    ("SPEAKER_03", "SPEAKER_03", "commercial", "\nSPEAKER_03: Buy the product today."),
    ("SPEAKER_05", "Acme Corp", None, "\nAcme Corp: We are a company speaking now."),
    ("SPEAKER_06", "Zed Old)", None, "\nZed Old): A guest with a stray parenthesis."),
    ("SPEAKER_00", "Alice Host", None, " And a closing remark."),
]
# Diagnostics as stored: each voice disagreeing with its segments in one census class.
DIAG = [
    ("SPEAKER_00", "Alice Host", True, "unknown"),  # J: named, typed non-person
    ("SPEAKER_01", "SPEAKER_01", False, "person"),  # K: unnamed, typed person
    ("SPEAKER_02", "SPEAKER_02", False, "unknown"),  # agrees once typed
    ("SPEAKER_03", "SPEAKER_03", False, "unknown"),  # m0016's 45: segments commercial
    ("SPEAKER_04", "SPEAKER_04", False, "cameo"),  # no segments: stays
    ("SPEAKER_05", "Acme Corp", True, "person"),
    ("SPEAKER_06", "Zed Old)", True, "person"),
]
LIST = [
    [EP, "SPEAKER_05", "Acme Corp", "", "", "operator: organisation unnaming"],
    [EP, "SPEAKER_06", "Zed Old)", "Zed New", "guest", "reviewer verdict RENAME"],
]


def _sha(texts: Sequence[str]) -> str:
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


@dataclass
class World:
    item: int
    docs: Dict[str, int]
    ins: int
    migration: m.VoiceRecordsAgreeMigration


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


def _list_file(directory: Path, rows: List[List[str]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "list.json"
    path.write_text(json.dumps({"voices": rows}), encoding="utf-8")
    return path


@pytest.fixture
def world(engine: Engine, tmp_path: Path) -> World:
    migration = m.VoiceRecordsAgreeMigration()
    migration.list_file = _list_file(tmp_path / "inputs", LIST)
    texts = [t for *_x, t in SEGS]
    with engine.begin() as c:
        source = ensure_source(
            c,
            {"feed": {"feed_id": generate_feed_id("https://a.example/feed.xml"), "title": "Show"}},
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id=EP,
                slug="ep73-slug",
                source_id=source,
                external_item_id="ext-73",
                content_type="podcast_episode",
                title="Episode 73",
                published_at=PUBLISHED,
                type_attrs={
                    "speakers": [
                        {"id": "", "name": "Alice Host", "role": "host", "placed": True,
                         "voices": ["SPEAKER_00"], "source": "detector"},
                        {"id": "", "name": "Zed Old)", "role": "guest", "placed": True,
                         "voices": ["SPEAKER_06"], "source": "detector"},
                    ],
                },  # fmt: skip
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
        for name in ("Alice Host", "Zed Old)"):
            eid = c.execute(
                insert(entities)
                .values(
                    natural_id=person_id(name),
                    type="person",
                    label=name,
                    normalized_label=name.lower(),
                    canonical_id=0,
                )
                .returning(entities.c.entity_id)
            ).scalar_one()
            c.execute(update(entities).where(entities.c.entity_id == eid).values(canonical_id=eid))
        docs: Dict[str, int] = {}
        for variant in ("raw", "adfree"):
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
            c.execute(
                insert(segments),
                [
                    {
                        "item_id": item,
                        "document_id": docs[variant],
                        "seq": seq,
                        "text": t,
                        "speaker_label": label,
                        "voice_type": vtype,
                        "voice_id": voice,
                    }
                    for seq, (voice, label, vtype, t) in enumerate(SEGS)
                ],
            )
        # One quote on the organisation's voice, first support of one shown insight.
        start = texts[4].index("We are")
        cs = sum(len(t) for t in texts[:4]) + start
        quote = "We are a company"
        ev = c.execute(
            insert(evidence)
            .values(
                natural_id=f"{EP}:q1",
                item_id=item,
                document_id=docs["adfree"],
                start_seq=4,
                start_offset=start,
                end_seq=4,
                end_offset=start + len(quote),
                char_start=cs,
                char_end=cs + len(quote),
                text=quote,
            )
            .returning(evidence.c.evidence_id)
        ).scalar_one()
        ins = c.execute(
            insert(insights)
            .values(
                natural_id=f"{EP}:i1",
                item_id=item,
                document_id=docs["adfree"],
                insight_type="claim",
                rank=0,
                salience=0.9,
                routing_tag="surface",
                surfaceable=None,
                grounded=True,
                tier=2,
                text_origin="authored",
                text="insight i1",
                speaker_voice_type=None,
            )
            .returning(insights.c.insight_id)
        ).scalar_one()
        c.execute(insert(insight_support).values(insight_id=ins, evidence_id=ev, ord=0))
        c.execute(
            insert(item_sidecars).values(
                item_id=item,
                kind="speaker_diagnostics",
                body={
                    "voices": [
                        {"voice": v, "resolved_name": n, "named": named, "voice_type": t,
                         "source": "detector", "role": "guest"}
                        for v, n, named, t in DIAG
                    ]
                },  # fmt: skip
            )
        )
    return World(item, docs, ins, migration)


def _snapshot(engine: Engine) -> Dict[str, List[str]]:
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


def _labels(engine: Engine, w: World) -> Dict[Tuple[str, str], set]:
    out: Dict[Tuple[str, str], set] = {}
    for variant, voice, label, vtype in _rows(
        engine,
        "select d.variant, s.voice_id, s.speaker_label, s.voice_type from corpus.segments s"
        " join corpus.documents d on d.document_id=s.document_id where s.item_id=:i",
        i=w.item,
    ):
        out.setdefault((variant, voice), set()).add((label, vtype))
    return out


def _diag(engine: Engine, w: World) -> Dict[str, Dict[str, Any]]:
    body = _rows(
        engine,
        "select body from corpus.item_sidecars where item_id=:i and kind='speaker_diagnostics'",
        i=w.item,
    )[0][0]
    return {v["voice"]: v for v in body["voices"]}


def test_apply_makes_every_record_of_every_voice_agree(
    engine: Engine, migrator: Engine, world: World
) -> None:
    out = _run(migrator, world)
    assert out.result["verify"]["ok"] is True, out.result
    labels = _labels(engine, world)
    for variant in ("raw", "adfree"):
        assert labels[(variant, "SPEAKER_00")] == {("Alice Host", None)}
        assert labels[(variant, "SPEAKER_01")] == {("SPEAKER_01", "unknown")}
        assert labels[(variant, "SPEAKER_02")] == {("SPEAKER_02", "unknown")}
        assert labels[(variant, "SPEAKER_03")] == {("SPEAKER_03", "commercial")}
        assert labels[(variant, "SPEAKER_05")] == {("SPEAKER_05", "unknown")}
        assert labels[(variant, "SPEAKER_06")] == {("Zed New", None)}
    diag = _diag(engine, world)
    assert (diag["SPEAKER_00"]["named"], diag["SPEAKER_00"]["voice_type"]) == (True, "person")
    assert (diag["SPEAKER_01"]["named"], diag["SPEAKER_01"]["voice_type"]) == (False, "unknown")
    assert diag["SPEAKER_03"]["voice_type"] == "commercial"
    assert diag["SPEAKER_04"] == {
        "voice": "SPEAKER_04", "resolved_name": "SPEAKER_04", "named": False,
        "voice_type": "cameo", "source": "detector", "role": "guest",
    }  # fmt: skip
    assert diag["SPEAKER_05"]["resolved_name"] == "SPEAKER_05"
    assert not diag["SPEAKER_05"]["named"]
    assert diag["SPEAKER_05"]["voice_type"] == "unknown"
    assert (diag["SPEAKER_06"]["resolved_name"], diag["SPEAKER_06"]["voice_type"]) == (
        "Zed New",
        "person",
    )


def test_the_organisation_s_quote_and_insight_follow_the_unnaming(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _run(migrator, world)
    texts = [
        r[0]
        for r in _rows(
            engine,
            "select text from corpus.segments where document_id=:d order by seq",
            d=world.docs["adfree"],
        )
    ]
    assert texts[4].startswith("\nSPEAKER_05: We are")
    assert texts[5].startswith("\nZed New: A guest")
    (row,) = _rows(engine, "select char_start, char_end, text from corpus.evidence")
    assert "".join(texts)[row.char_start : row.char_end] == row.text == "We are a company"
    (ins,) = _rows(
        engine,
        "select speaker_voice_type, surfaceable from corpus.insights where insight_id=:i",
        i=world.ins,
    )
    assert (ins.speaker_voice_type, ins.surfaceable) == ("unknown", False)


def test_a_reviewed_name_without_an_entity_is_minted_as_its_own_canonical(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _run(migrator, world)
    (row,) = _rows(
        engine,
        "select entity_id, canonical_id, label, type from corpus.entities where natural_id=:n",
        n=person_id("Zed New"),
    )
    assert (row.canonical_id, row.label, row.type) == (row.entity_id, "Zed New", "person")


def test_the_record_follows_the_segments(engine: Engine, migrator: Engine, world: World) -> None:
    _run(migrator, world)
    (attrs,) = _rows(
        engine, "select type_attrs from corpus.content_items where item_id=:i", i=world.item
    )[0]
    names = {e["name"]: e.get("voices") for e in attrs["speakers"]}
    assert names == {"Alice Host": ["SPEAKER_00"], "Zed New": ["SPEAKER_06"]}


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, world: World) -> None:
    before = _snapshot(engine)
    out = _run(migrator, world, dry_run=True)
    # SPEAKER_01 in raw and adfree, and the unnamed organisation, which the per-voice writer
    # leaves unlabelled before the rule labels it.
    assert out.result["counts"]["segments_label_set_to_voice"] == 4
    assert _snapshot(engine) == before


def test_undo_restores_every_touched_table_exactly(
    engine: Engine, migrator: Engine, world: World
) -> None:
    before = _snapshot(engine)
    _run(migrator, world)
    assert _snapshot(engine) != before
    undo_migration(migrator, m.MIGRATION_ID)
    after = _snapshot(engine)
    after["corpus_revision"] = before["corpus_revision"]
    assert after == before


def test_a_listed_voice_in_another_state_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(
        tmp_path / "other", [[EP, "SPEAKER_05", "Someone Else", "", "", "why"]]
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="not the listed"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_listed_voice_without_an_authority_is_refused(tmp_path: Path) -> None:
    path = _list_file(tmp_path, [[EP, "SPEAKER_05", "Acme Corp", "", "", " "]])
    with pytest.raises(RowsRefused, match="names no authority"):
        m.load_list(path)
