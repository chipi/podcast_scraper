"""0080: the host names Common's self-address guard reads again, with every surface, on rows."""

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
    person_roles,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.identity.slugify import person_id
from podcast_scraper.upgrade.migrations import m0080_host_names_guarded as m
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

EP, OTHER = "ep80", "ep80-other"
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
NAMES = ("Kim Abel", "Lee Brand", "Ann Cole", "Pat Dunn", "Ori Evans")

# (voice, label, voice_type, text): two hosts the old roster seated the wrong way round, a
# fragment named after a third host (her only voice), an unnamed guest, and a guest the list
# leaves alone.
SEGS: List[Tuple[str, Optional[str], Optional[str], str]] = [
    ("SPEAKER_00", "Kim Abel", None, "Kim Abel: Welcome back, Kim, to the show."),
    ("SPEAKER_01", "Lee Brand", None, "\nLee Brand: Thanks, Lee here, glad to be on."),
    ("SPEAKER_02", "Ann Cole", None, "\nAnn Cole: A short aside, Ann."),
    ("SPEAKER_03", "SPEAKER_03", "unknown", "\nSPEAKER_03: I am the guest today."),
    ("SPEAKER_04", "Ori Evans", None, "\nOri Evans: And I am the other guest."),
    ("SPEAKER_00", "Kim Abel", None, " So, Kim, what is next?"),
]
# The cleaned text merges and drops turns, as on prod (its turns never equal raw's): the guest's
# turn is folded into the first one and the closing remark is gone.
CLEANED = [
    "Kim Abel: Welcome back, Kim, to the show.\nSPEAKER_03: I am the guest today.",
    "\nLee Brand: Thanks, Lee here, glad to be on.",
    "\nAnn Cole: A short aside, Ann.",
    "\nOri Evans: And I am the other guest.",
]
CONTEXT_HOSTS = ("Kim Abel", "Lee Brand", "Ann Cole")
DIAG = [
    ("SPEAKER_00", "Kim Abel", True, "person", "host"),
    ("SPEAKER_01", "Lee Brand", True, "person", "host"),
    ("SPEAKER_02", "Ann Cole", True, "person", "host"),
    ("SPEAKER_03", "SPEAKER_03", False, "unknown", "guest"),
    ("SPEAKER_04", "Ori Evans", True, "person", "guest"),
]
WHY = "revision 3.2.2 host-name guard; read right"
LIST = [
    [EP, "SPEAKER_00", "Kim Abel", "Lee Brand", "host", WHY],
    [EP, "SPEAKER_01", "Lee Brand", "Kim Abel", "host", WHY],
    [EP, "SPEAKER_02", "Ann Cole", "", "", WHY],
    [EP, "SPEAKER_03", "", "Pat Dunn", "guest", WHY],
]


def _sha(texts: Sequence[str]) -> str:
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


@dataclass
class World:
    item: int
    other: int
    docs: Dict[str, int]
    ins_kim: int
    ins_aside: int
    migration: m.HostNamesGuardedMigration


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


def _list_file(
    directory: Path,
    rows: List[List[str]],
    dups: Optional[List[List[Any]]] = None,
    overrides: Optional[List[List[str]]] = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "list.json"
    body = {"voices": rows, "remaining_duplicates": dups or [], "role_overrides": overrides or []}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _item(c: Any, source: int, natural: str) -> int:
    item: int = c.execute(
        insert(content_items)
        .values(
            natural_id=natural,
            slug=f"{natural}-slug",
            source_id=source,
            external_item_id=f"ext-{natural}",
            content_type="podcast_episode",
            title=f"Episode {natural}",
            published_at=PUBLISHED,
            type_attrs={
                "speakers": [
                    {"id": "", "name": "Kim Abel", "role": "host", "placed": True,
                     "voices": ["SPEAKER_00"], "source": "detector"},
                    {"id": "", "name": "Lee Brand", "role": "host", "placed": True,
                     "voices": ["SPEAKER_01"], "source": "detector"},
                    {"id": "", "name": "Ann Cole", "role": "host", "placed": True,
                     "voices": ["SPEAKER_02"], "source": "detector"},
                    {"id": "", "name": "Ori Evans", "role": "guest", "placed": True,
                     "voices": ["SPEAKER_04"], "source": "detector"},
                ],
            },  # fmt: skip
        )
        .returning(content_items.c.item_id)
    ).scalar_one()
    return item


def _transcript(c: Any, item: int, variant: str, rows: Sequence[Dict[str, Any]]) -> int:
    doc: int = c.execute(
        insert(documents)
        .values(
            item_id=item,
            kind="transcript",
            variant=variant,
            version=1,
            change_kind="created",
            body_sha256=_sha([r["text"] for r in rows]),
        )
        .returning(documents.c.document_id)
    ).scalar_one()
    c.execute(
        insert(segments),
        [{"item_id": item, "document_id": doc, "seq": seq, **r} for seq, r in enumerate(rows)],
    )
    return doc


def _quote(c: Any, item: int, doc: int, seq: int, words: str, speaker: int, natural: str) -> int:
    texts = [t for *_x, t in SEGS]
    start = texts[seq].index(words)
    cs = sum(len(t) for t in texts[:seq]) + start
    ev = c.execute(
        insert(evidence)
        .values(
            natural_id=f"{EP}:{natural}",
            item_id=item,
            document_id=doc,
            start_seq=seq,
            start_offset=start,
            end_seq=seq,
            end_offset=start + len(words),
            char_start=cs,
            char_end=cs + len(words),
            text=words,
            speaker_id=speaker,
        )
        .returning(evidence.c.evidence_id)
    ).scalar_one()
    ins: int = c.execute(
        insert(insights)
        .values(
            natural_id=f"{EP}:i-{natural}",
            item_id=item,
            document_id=doc,
            insight_type="claim",
            rank=0,
            salience=0.9,
            routing_tag="surface",
            surfaceable=None,
            grounded=True,
            tier=2,
            text_origin="authored",
            text=f"insight {natural}",
            speaker_voice_type=None,
        )
        .returning(insights.c.insight_id)
    ).scalar_one()
    c.execute(insert(insight_support).values(insight_id=ins, evidence_id=ev, ord=0))
    return ins


@pytest.fixture
def world(engine: Engine, tmp_path: Path) -> World:
    migration = m.HostNamesGuardedMigration()
    migration.list_file = _list_file(tmp_path / "inputs", LIST)
    with engine.begin() as c:
        source = ensure_source(
            c,
            {"feed": {"feed_id": generate_feed_id("https://a.example/feed.xml"), "title": "Show"}},
        )
        ent: Dict[str, int] = {}
        for name in NAMES:
            ent[name] = c.execute(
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
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent[name])
                .values(canonical_id=ent[name])
            )
        item, other = _item(c, source, EP), _item(c, source, OTHER)
        docs: Dict[str, int] = {}
        for it in (item, other):
            for variant in ("raw", "adfree"):
                d = _transcript(
                    c,
                    it,
                    variant,
                    [
                        {"text": t, "speaker_label": label, "voice_type": vtype, "voice_id": v,
                         "speaker_role": "host" if label in CONTEXT_HOSTS else None,
                         "speaker_id": ent.get(label or "")}
                        for v, label, vtype, t in SEGS
                    ],  # fmt: skip
                )
                if it == item:
                    docs[variant] = d
            cleaned = _transcript(c, it, "cleaned", [{"text": t} for t in CLEANED])
            if it == item:
                docs["cleaned"] = cleaned
            c.execute(
                insert(item_sidecars).values(
                    item_id=it,
                    kind="speaker_diagnostics",
                    body={
                        "voices": [
                            {"voice": v, "resolved_name": n, "named": named, "voice_type": t,
                             "source": "detector", "role": role}
                            for v, n, named, t, role in DIAG
                        ]
                    },  # fmt: skip
                )
            )
            c.execute(
                insert(item_sidecars).values(
                    item_id=it, kind="context", body={"basic": {"hosts": list(CONTEXT_HOSTS)}}
                )
            )
            c.execute(
                insert(person_roles),
                [
                    {"item_id": it, "person_id": ent["Kim Abel"], "role": "host"},
                    {"item_id": it, "person_id": ent["Lee Brand"], "role": "host"},
                    {"item_id": it, "person_id": ent["Ann Cole"], "role": "host"},
                    {"item_id": it, "person_id": ent["Pat Dunn"], "role": "mentioned"},
                    {"item_id": it, "person_id": ent["Ori Evans"], "role": "guest"},
                ],
            )
        ins_kim = _quote(c, item, docs["adfree"], 1, "glad to be on", ent["Lee Brand"], "q1")
        ins_aside = _quote(c, item, docs["adfree"], 2, "A short aside", ent["Ann Cole"], "q2")
    return World(item, other, docs, ins_kim, ins_aside, migration)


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


def _labels(engine: Engine, item: int) -> Dict[Tuple[str, str], set]:
    out: Dict[Tuple[str, str], set] = {}
    for variant, voice, label, vtype in _rows(
        engine,
        "select d.variant, s.voice_id, s.speaker_label, s.voice_type from corpus.segments s"
        " join corpus.documents d on d.document_id=s.document_id where s.item_id=:i"
        " and d.variant in ('raw','adfree')",
        i=item,
    ):
        out.setdefault((variant, voice), set()).add((label, vtype))
    return out


def _texts(engine: Engine, doc: int) -> List[str]:
    return [
        r[0]
        for r in _rows(
            engine, "select text from corpus.segments where document_id=:d order by seq", d=doc
        )
    ]


def test_the_swap_the_unnaming_and_the_new_name_reach_every_variant(
    engine: Engine, migrator: Engine, world: World
) -> None:
    out = _run(migrator, world)
    assert out.result["verify"]["ok"] is True, out.result
    labels = _labels(engine, world.item)
    for variant in ("raw", "adfree"):
        assert labels[(variant, "SPEAKER_00")] == {("Lee Brand", None)}
        assert labels[(variant, "SPEAKER_01")] == {("Kim Abel", None)}
        assert labels[(variant, "SPEAKER_02")] == {("SPEAKER_02", "unknown")}
        assert labels[(variant, "SPEAKER_03")] == {("Pat Dunn", None)}
        assert labels[(variant, "SPEAKER_04")] == {("Ori Evans", None)}
        texts = _texts(engine, world.docs[variant])
        assert texts[0].startswith("Lee Brand: Welcome back, Kim")
        assert texts[1].startswith("\nKim Abel: Thanks, Lee")
        assert texts[2].startswith("\nSPEAKER_02: A short aside")
        assert texts[3].startswith("\nPat Dunn: I am")
        assert texts[4].startswith("\nOri Evans: And")


def test_the_cleaned_variant_follows_every_voice_though_its_turns_differ_from_raw(
    engine: Engine, migrator: Engine, world: World
) -> None:
    out = _run(migrator, world)
    assert out.result["counts"]["cleaned_prefixes_by_voice"] == 4
    assert _texts(engine, world.docs["cleaned"]) == [
        "Lee Brand: Welcome back, Kim, to the show.\nPat Dunn: I am the guest today.",
        "\nKim Abel: Thanks, Lee here, glad to be on.",
        "\nSPEAKER_02: A short aside, Ann.",
        "\nOri Evans: And I am the other guest.",
    ]


def test_a_cleaned_label_whose_voices_part_ways_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    # SPEAKER_04's raw segments also say "Kim Abel": a cleaned "Kim Abel:" turn could be either
    # voice, and only SPEAKER_00 becomes Lee Brand.
    with engine.begin() as c:
        c.execute(
            text(
                "update corpus.segments set speaker_label='Kim Abel' where document_id=:d"
                " and voice_id='SPEAKER_04'"
            ),
            {"d": world.docs["raw"]},
        )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="carry different names"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def _roles(engine: Engine, item: int) -> Dict[str, set]:
    out: Dict[str, set] = {}
    for label, role in _rows(
        engine,
        "select e.label, pr.role from corpus.person_roles pr join corpus.entities e"
        " on e.entity_id=pr.person_id where pr.item_id=:i",
        i=item,
    ):
        out.setdefault(label, set()).add(role)
    return out


def test_a_known_host_on_no_voice_after_keeps_host(
    engine: Engine, migrator: Engine, world: World
) -> None:
    out = _run(migrator, world)
    roles = _roles(engine, world.item)
    assert roles["Ann Cole"] == {"host"}
    assert out.result["counts"]["demotions_kept_known_host"] == 1
    assert out.result["counts"]["kg_persons_demoted"] == 0
    # The gained guest's mention is replaced by the role the list gives her.
    assert roles["Pat Dunn"] == {"guest"}


def test_demoting_a_host_no_stored_list_names_fails_verify_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World
) -> None:
    with engine.begin() as c:
        c.execute(
            text("update corpus.item_sidecars set body=:b where item_id=:i and kind='context'"),
            {"b": json.dumps({"basic": {"hosts": ["Kim Abel", "Lee Brand"]}}), "i": world.item},
        )
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match="not a replaced mention"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_quotes_slice_and_follow_their_voice(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _run(migrator, world)
    body = "".join(_texts(engine, world.docs["adfree"]))
    got = {
        r.text: r
        for r in _rows(
            engine,
            "select e.char_start, e.char_end, e.text, x.label from corpus.evidence e"
            " left join corpus.entities x on x.entity_id=e.speaker_id",
        )
    }
    for quote, r in got.items():
        assert body[r.char_start : r.char_end] == quote
    assert got["glad to be on"].label == "Kim Abel"
    assert got["A short aside"].label is None
    shown = dict(
        (r.insight_id, (r.speaker_voice_type, r.surfaceable))
        for r in _rows(
            engine, "select insight_id, speaker_voice_type, surfaceable from corpus.insights"
        )
    )
    assert shown[world.ins_kim] == (None, None)
    assert shown[world.ins_aside] == ("unknown", False)


def test_the_diagnostics_and_the_record_follow_the_segments(
    engine: Engine, migrator: Engine, world: World
) -> None:
    _run(migrator, world)
    body = _rows(
        engine,
        "select body from corpus.item_sidecars where item_id=:i and kind='speaker_diagnostics'",
        i=world.item,
    )[0][0]
    diag = {v["voice"]: v for v in body["voices"]}
    assert (diag["SPEAKER_00"]["resolved_name"], diag["SPEAKER_00"]["role"]) == (
        "Lee Brand",
        "host",
    )
    assert diag["SPEAKER_01"]["resolved_name"] == "Kim Abel"
    assert (diag["SPEAKER_02"]["named"], diag["SPEAKER_02"]["voice_type"]) == (False, "unknown")
    assert (diag["SPEAKER_03"]["resolved_name"], diag["SPEAKER_03"]["role"]) == (
        "Pat Dunn",
        "guest",
    )
    assert diag["SPEAKER_04"]["resolved_name"] == "Ori Evans"
    attrs = _rows(
        engine, "select type_attrs from corpus.content_items where item_id=:i", i=world.item
    )[0][0]
    placed = {v: e["name"] for e in attrs["speakers"] for v in e.get("voices") or []}
    assert placed == {
        "SPEAKER_00": "Lee Brand",
        "SPEAKER_01": "Kim Abel",
        "SPEAKER_03": "Pat Dunn",
        "SPEAKER_04": "Ori Evans",
    }


def test_an_item_outside_the_list_is_not_written(
    engine: Engine, migrator: Engine, world: World
) -> None:
    sql = "select to_jsonb(s) from corpus.segments s where item_id=:i order by document_id, seq"
    before = _rows(engine, sql, i=world.other)
    _run(migrator, world)
    assert _rows(engine, sql, i=world.other) == before
    assert _roles(engine, world.other)["Ann Cole"] == {"host"}


def test_a_dry_run_writes_nothing(engine: Engine, migrator: Engine, world: World) -> None:
    before = _snapshot(engine)
    out = _run(migrator, world, dry_run=True)
    # SPEAKER_02, unnamed, in raw and adfree: the per-voice writer leaves its label NULL and
    # 0073's rule labels it.
    assert out.result["counts"]["segments_label_set_to_voice"] == 2
    assert out.result["counts"]["voices_written"] == 4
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


def test_a_voice_already_as_listed_is_left(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(
        tmp_path / "done", LIST + [[EP, "SPEAKER_04", "Someone Else", "Ori Evans", "guest", WHY]]
    )
    out = _run(migrator, world)
    assert out.result["counts"]["voices_as_listed"] == 1
    assert out.result["counts"]["voices_written"] == 4


def test_a_listed_voice_in_another_state_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(
        tmp_path / "other", [[EP, "SPEAKER_04", "Someone Else", "Pat Dunn", "guest", WHY]]
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="neither"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_new_name_without_an_entity_is_refused(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(
        tmp_path / "noent", [[EP, "SPEAKER_03", "", "Nobody Known", "guest", WHY]]
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="no entity"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_a_duplicate_name_the_list_does_not_expect_fails_verify_and_writes_nothing(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    rows = [[EP, "SPEAKER_03", "", "Ori Evans", "guest", WHY]]
    world.migration.list_file = _list_file(tmp_path / "dup", rows)
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match="duplicate names"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_the_duplicate_name_the_list_expects_passes_verify(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    rows = [[EP, "SPEAKER_03", "", "Ori Evans", "guest", WHY]]
    world.migration.list_file = _list_file(
        tmp_path / "dup", rows, [[EP, "Ori Evans", ["SPEAKER_03", "SPEAKER_04"]]]
    )
    out = _run(migrator, world)
    assert out.result["verify"]["ok"] is True, out.result
    assert "Ori Evans" in out.result["verify"]["message"]


OVERRIDE = [[EP, "Kim Abel", "guest", "the read: a guest addressed as one"]]


def _edge(engine: Engine, item: int, name: str) -> Any:
    rows = _rows(
        engine,
        "select ie.edge_props from corpus.item_entities ie join corpus.entities e"
        " on e.entity_id=ie.entity_id where ie.item_id=:i and e.label=:n"
        " and ie.role='contributes_to'",
        i=item,
        n=name,
    )
    return rows[0][0] if rows else None


def test_a_listed_role_override_replaces_the_stored_role_and_the_edge(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(tmp_path / "ovr", LIST, overrides=OVERRIDE)
    out = _run(migrator, world)
    assert out.result["verify"]["ok"] is True, out.result
    assert out.result["counts"]["role_overrides"] == 1
    assert _roles(engine, world.item)["Kim Abel"] == {"guest"}
    assert _edge(engine, world.item, "Kim Abel") == [{"role": "guest"}]
    assert _roles(engine, world.other)["Kim Abel"] == {"host"}


def test_undo_restores_an_override_exactly(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(tmp_path / "ovr", LIST, overrides=OVERRIDE)
    before = _snapshot(engine)
    _run(migrator, world)
    undo_migration(migrator, m.MIGRATION_ID)
    after = _snapshot(engine)
    after["corpus_revision"] = before["corpus_revision"]
    assert after == before


@pytest.mark.parametrize(
    "how, match",
    [("roles", "does not hold the listed role"), ("edge", "edge says")],
)
def test_verify_names_an_override_left_undone(
    engine: Engine,
    migrator: Engine,
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    match: str,
) -> None:
    world.migration.list_file = _list_file(tmp_path / "ovr", LIST, overrides=OVERRIDE)
    apply = m.HostNamesGuardedMigration._role_overrides

    def half(self: Any, ctx: Any, counts: Any) -> None:
        apply(self, ctx, counts)
        for (item, pid), _role in self._overridden.items():
            if how == "roles":
                ctx.rows.insert("person_roles", {"item_id": item, "person_id": pid, "role": "host"})
            else:
                edge = {"item_id": item, "entity_id": pid, "role": "contributes_to"}
                ctx.rows.update("item_entities", edge, {"edge_props": [{"role": "host"}]})

    monkeypatch.setattr(m.HostNamesGuardedMigration, "_role_overrides", half)
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match=match):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_an_override_outside_the_listed_items_is_refused(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    world.migration.list_file = _list_file(
        tmp_path / "ovr", LIST, overrides=[[OTHER, "Kim Abel", "guest", "why"]]
    )
    before = _snapshot(engine)
    with pytest.raises(RowsRefused, match="not a listed item"):
        _run(migrator, world)
    assert _snapshot(engine) == before


def test_an_override_applies_on_an_item_whose_voices_are_all_as_listed(
    engine: Engine, migrator: Engine, world: World, tmp_path: Path
) -> None:
    done = [[EP, "SPEAKER_04", "Someone Else", "Ori Evans", "guest", WHY]]
    world.migration.list_file = _list_file(tmp_path / "ovr", done, overrides=OVERRIDE)
    out = _run(migrator, world)
    assert out.result["verify"]["ok"] is True, out.result
    assert (out.result["counts"]["voices_written"], out.result["counts"]["role_overrides"]) == (
        0,
        1,
    )
    assert _roles(engine, world.item)["Kim Abel"] == {"guest"}


def _break_after_write(monkeypatch: pytest.MonkeyPatch, action: Any) -> None:
    run = m._HostItemWrite.run

    def broken(self: Any) -> None:
        run(self)
        action(self)

    monkeypatch.setattr(m._HostItemWrite, "run", broken)


def _raw_seq(w: Any, seq: int) -> Dict[str, Any]:
    doc = w.q(
        "select document_id from corpus.documents where item_id=:i and variant='raw'"
        " and supersedes_id is null",
        i=w.item,
    )[0][0]
    return {"item_id": w.item, "document_id": doc, "seq": seq}


def _unlisted(w: Any) -> None:
    w.rows.update("segments", _raw_seq(w, 4), {"speaker_label": "Someone Else"})


def _unlisted_text(w: Any) -> None:
    w.rows.update("segments", _raw_seq(w, 4), {"text": "\nOri Evans: something else."})


def _outside(w: Any) -> None:
    other = w.q("select item_id from corpus.content_items where natural_id=:n", n=OTHER)[0][0]
    w.rows.update("content_items", {"item_id": other}, {"updated_at": dt.datetime(2030, 1, 1)})


def _label(w: Any) -> None:
    w.rows.update("segments", _raw_seq(w, 5), {"speaker_label": "Kim Abel"})


def _typed(w: Any) -> None:
    w.rows.update("segments", _raw_seq(w, 5), {"voice_type": "person"})


def _null(w: Any) -> None:
    w.rows.update("segments", _raw_seq(w, 4), {"speaker_label": None})


def _slice(w: Any) -> None:
    (eid,) = w.q("select evidence_id from corpus.evidence where item_id=:i limit 1", i=w.item)[0]
    w.rows.update("evidence", {"evidence_id": eid}, {"char_start": 0})


@pytest.mark.parametrize(
    "how, match",
    [
        ("demote", "known host"),
        ("unlisted", "an unlisted voice changed"),
        ("outside", "written outside"),
        ("cleaned", "cleaned prefixes do not follow their voices"),
        ("unlisted_text", "an unlisted voice changed"),
        ("prefix", "keeps the prefix 'Kim Abel'"),
        ("label", "label 'Kim Abel'"),
        ("typed", "typed 'person'"),
        ("null", "a null label"),
        ("diagnostics", "diagnostics disagree"),
        ("slice", "not its char slice"),
    ],
)
def test_verify_names_what_a_broken_writer_left_and_nothing_is_written(
    engine: Engine,
    migrator: Engine,
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    match: str,
) -> None:
    from podcast_scraper.upgrade.migrations import m0072_published_names_completed as m72

    if how == "demote":
        monkeypatch.setattr(m._HostItemWrite, "_demote_stale", m72._ItemWrite._demote_stale)
    elif how == "cleaned":
        monkeypatch.setattr(m._HostItemWrite, "_cleaned_document", lambda *a: None)
    elif how == "prefix":
        monkeypatch.setattr(m72, "rewrite_prefix", lambda t, old, new: (t, None))
    elif how == "diagnostics":
        monkeypatch.setattr(m.HostNamesGuardedMigration, "_diagnostics", lambda *a: None)
    else:
        actions = {"unlisted": _unlisted, "outside": _outside, "label": _label,
                   "typed": _typed, "null": _null, "slice": _slice,
                   "unlisted_text": _unlisted_text}  # fmt: skip
        _break_after_write(monkeypatch, actions[how])
    before = _snapshot(engine)
    with pytest.raises(VerifyFailed, match=match):
        _run(migrator, world)
    assert _snapshot(engine) == before
