"""0093: misattributed quotes, their voices and the episode's people, corrected on rows by a list."""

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

from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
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
    item_entities,
    item_nodes,
    item_sidecars,
    migration_receipts,
    person_roles,
    search_chunks,
    segments,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0093_misattributed_quotes_listed as m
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
#: ``(short name, natural id, label)``, all persons.
ENTITIES = [
    ("host", "person:kai-moreno", "Kai Moreno"),
    ("guest", "person:lena-ruiz", "Lena Ruiz"),
    ("host2", "person:ann-lee", "Ann Lee"),
    ("guest2", "person:bo-park", "Bo Park"),
    ("other", "person:other", "Other"),
]
#: Item ``a`` (2736's shape): the guest's voice SPEAKER_01 carries the host's name and role and is
#: bound to the host. Item ``b`` (2419's shape): the host's voice SPEAKER_00 is unbound and one of
#: its quotes is credited to the guest. ``u`` is ``a``'s unlisted twin.
#: Segments ``(voice, label, role, bound to)`` per item, seq 0.. on the raw and adfree documents.
SEGS: Dict[str, List[Tuple[str, str, str, Optional[str]]]] = {
    "a": [
        ("SPEAKER_00", "Kai Moreno", "host", "host"),
        ("SPEAKER_01", "Kai Moreno", "host", "host"),
        ("SPEAKER_01", "Kai Moreno", "host", "host"),
        ("SPEAKER_00", "Kai Moreno", "host", "host"),
        ("SPEAKER_01", "Kai Moreno", "host", "host"),
        ("SPEAKER_01", "Kai Moreno", "host", "host"),
    ],
    "b": [
        ("SPEAKER_00", "Ann Lee", "host", None),
        ("SPEAKER_01", "Bo Park", "guest", "guest2"),
        ("SPEAKER_00", "Ann Lee", "host", None),
        ("SPEAKER_01", "Bo Park", "guest", "guest2"),
    ],
}
SEGS["u"] = SEGS["a"]
#: Quotes ``(first, last seq, credited to)`` on the adfree document.
QUOTES: Dict[str, List[Tuple[int, int, str]]] = {
    "a": [(1, 2, "host"), (4, 5, "host"), (0, 0, "host"), (3, 3, "host")],
    "b": [(0, 0, "guest2"), (1, 1, "guest2")],
}
QUOTES["u"] = QUOTES["a"]
#: Insights' supporting quotes (indexes into QUOTES) in ``ord`` order.
INSIGHTS: Dict[str, Dict[str, List[int]]] = {
    "a": {"i0": [0], "i1": [1, 3], "i2": [2]},
    "b": {"i0": [0], "i1": [1]},
}
INSIGHTS["u"] = INSIGHTS["a"]
CHUNKS: Dict[str, List[Tuple[int, int]]] = {"a": [(0, 2), (3, 5)], "b": [(0, 1), (2, 3)]}
CHUNKS["u"] = CHUNKS["a"]
#: KG rows: person_roles ``(person, role)`` and contributes_to ``(entity, edge_props)``.
ROLES = {"a": [("host", "host"), ("guest", "mentioned")], "b": [("guest2", "guest")]}
ROLES["u"] = ROLES["a"]
EDGES = {
    "a": [("host", [{"role": "host"}, {"role": "guest"}])],
    "b": [("guest2", [{"role": "host"}, {"role": "guest"}])],
}
EDGES["u"] = EDGES["a"]
#: The KG nodes per item, in position order: every person with a role or an edge, as the KG
#: import writes them. Item ``b`` has none for ``host2``, whose edge 0093 adds (item 2419's shape).
NODES = {"a": ["host", "guest"], "b": ["guest2"]}
NODES["u"] = NODES["a"]
#: The turns sidecar per item: ``(turn_id, voice, label, role)``.
TURNS = {
    "a": [
        ("t0000", "SPEAKER_00", "Kai Moreno", "host"),
        ("t0001", "SPEAKER_01", "Kai Moreno", "host"),
        ("t0002", "SPEAKER_00", "Kai Moreno", "host"),
    ],
    "b": [("t0000", "SPEAKER_00", "Ann Lee", "host"), ("t0001", "SPEAKER_01", "Bo Park", "guest")],
}
TURNS["u"] = TURNS["a"]
ITEMS = ["a", "b", "u"]


@dataclass
class World:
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


def _seed(engine: Engine) -> World:
    world = World({}, {}, {}, {}, {})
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
                    normalized_label=label.lower(),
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
            for variant in ("raw", "adfree"):
                doc = int(
                    c.execute(
                        documents.insert()
                        .values(item_id=item_id, kind="transcript", variant=variant)
                        .returning(documents.c.document_id)
                    ).scalar_one()
                )
                world.docs[(key, variant)] = doc
                for seq, (voice, label, role, bound) in enumerate(SEGS[key]):
                    c.execute(
                        segments.insert().values(
                            item_id=item_id,
                            document_id=doc,
                            seq=seq,
                            text=f"{key} {variant} {seq}",
                            speaker_label=label,
                            speaker_role=role,
                            voice_id=voice,
                            speaker_id=ent[bound] if bound else None,
                        )
                    )
            adfree = world.docs[(key, "adfree")]
            ev_ids = []
            for n_ev, (first, last, who) in enumerate(QUOTES[key]):
                ev_ids.append(
                    c.execute(
                        evidence.insert()
                        .values(
                            natural_id=f"q:{key}:{n_ev}",
                            item_id=item_id,
                            document_id=adfree,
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
            for rank, (name, qs) in enumerate(INSIGHTS[key].items()):
                ins = int(
                    c.execute(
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
                        insight_id=ins, person_id=ent[QUOTES[key][qs[0]][2]], item_id=item_id
                    )
                )
            for start, end in CHUNKS[key]:
                speakers = sorted(
                    {ent[b] for _v, _l, _r, b in SEGS[key][start : end + 1] if b is not None}
                )
                c.execute(
                    search_chunks.insert().values(
                        natural_id=f"chunk:{key}:{start}-{end}",
                        item_id=item_id,
                        document_id=adfree,
                        start_seq=start,
                        start_offset=0,
                        end_seq=end,
                        end_offset=5,
                        speakers=speakers,
                    )
                )
            for who, role in ROLES[key]:
                c.execute(
                    insert(person_roles).values(item_id=item_id, person_id=ent[who], role=role)
                )
            for position, who in enumerate(NODES[key]):
                c.execute(
                    insert(item_nodes).values(
                        item_id=item_id,
                        entity_id=ent[who],
                        position=position,
                        props={"label": next(lab for s, _n, lab in ENTITIES if s == who)},
                    )
                )
            for who, props in EDGES[key]:
                c.execute(
                    insert(item_entities).values(
                        item_id=item_id,
                        entity_id=ent[who],
                        role="contributes_to",
                        content_type="podcast_episode",
                        edge_props=props,
                    )
                )
            turns = [
                {"turn_id": t, "speaker": v, "speaker_label": lab, "speaker_role": r, "x": 1}
                for t, v, lab, r in TURNS[key]
            ]
            c.execute(
                insert(item_sidecars).values(
                    item_id=item_id, kind="turns", body={"version": 1, "turns": turns}
                )
            )
    return world


def _doc(w: World) -> Dict[str, Any]:
    p = {short: nid for short, nid, _label in ENTITIES}
    a, b = w.items["a"], w.items["b"]
    return {
        "migration": m.MIGRATION_ID,
        "quotes": [
            {"item": a, "quote": "q:a:0", "credited": p["host"], "person": p["guest"]},
            {"item": a, "quote": "q:a:1", "credited": p["host"], "person": None},
            {"item": b, "quote": "q:b:0", "credited": p["guest2"], "person": p["host2"]},
        ],
        "voices": [
            {
                "item": a,
                "voice": "SPEAKER_01",
                "label_before": "Kai Moreno",
                "label": "Lena Ruiz",
                "role_before": "host",
                "role": "guest",
                "bound_before": p["host"],
                "person": p["guest"],
            },
            {
                "item": b,
                "voice": "SPEAKER_00",
                "label_before": "Ann Lee",
                "label": "Ann Lee",
                "role_before": "host",
                "role": "host",
                "bound_before": None,
                "person": p["host2"],
            },
        ],
        "person_roles": [
            {"item": a, "person": p["guest"], "before": "mentioned", "after": "guest"},
            {"item": b, "person": p["host2"], "before": None, "after": "host"},
        ],
        "contributes_to": [
            {"item": a, "entity": p["guest"], "before": None, "after": [{"role": "guest"}]},
            {
                "item": a,
                "entity": p["host"],
                "before": [{"role": "host"}, {"role": "guest"}],
                "after": [{"role": "host"}],
            },
            {"item": b, "entity": p["host2"], "before": None, "after": [{"role": "host"}]},
            {
                "item": b,
                "entity": p["guest2"],
                "before": [{"role": "host"}, {"role": "guest"}],
                "after": [{"role": "guest"}],
            },
        ],
    }


def _list(tmp_path: Path, doc: Dict[str, Any], name: str = "0093.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def _migration(list_file: Path, expected: Optional[Path] = None) -> Any:
    """0093 with ``list_file`` as its list, held to ``expected``'s counts and sha256 (the list
    itself unless given)."""
    migration = m.MisattributedQuotesListedMigration()
    migration.list_file = list_file
    listed = m.parse_list((expected or list_file).read_bytes())
    migration.expected_counts = m.counts_of(listed)
    migration.expected_sha256 = m.listed_sha256(listed)
    return migration


def _run(migrator: Engine, list_file: Path, expected: Optional[Path] = None, **kw: Any) -> Any:
    return run_migration(migrator, _migration(list_file, expected), options={}, **kw)


TABLES = [
    evidence,
    segments,
    item_sidecars,
    search_chunks,
    insight_attribution,
    person_roles,
    item_entities,
    item_nodes,
    content_items,
]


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
    "evidence": 3,
    "segments": 12,
    "item_sidecars": 1,
    "search_chunks": 4,
    "insight_attribution": 4,
    "person_roles": 3,
    "item_entities": 4,
    "item_nodes": 1,
    "content_items": 2,
}


def _state(engine: Engine, w: World) -> Dict[str, Any]:
    with engine.connect() as c:
        speakers = dict(c.execute(select(evidence.c.natural_id, evidence.c.speaker_id)).all())
        segs = {
            (r.item_id, r.document_id, r.seq): (r.speaker_label, r.speaker_role, r.speaker_id)
            for r in c.execute(select(segments)).all()
        }
        chunks = {
            r[0]: list(r[1])
            for r in c.execute(select(search_chunks.c.natural_id, search_chunks.c.speakers))
        }
        attribution = {
            (int(r[0]), int(r[1]))
            for r in c.execute(
                select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
            )
        }
        roles = {
            (int(r[0]), int(r[1]), r[2])
            for r in c.execute(
                select(person_roles.c.item_id, person_roles.c.person_id, person_roles.c.role)
            )
        }
        edges = {
            (int(r[0]), int(r[1])): r[2]
            for r in c.execute(
                select(
                    item_entities.c.item_id, item_entities.c.entity_id, item_entities.c.edge_props
                ).where(item_entities.c.role == "contributes_to")
            )
        }
        turns = {
            int(r[0]): r[1]["turns"]
            for r in c.execute(select(item_sidecars.c.item_id, item_sidecars.c.body))
        }
        stamps = dict(
            c.execute(select(content_items.c.natural_id, content_items.c.updated_at)).all()
        )
    return {
        "speakers": speakers,
        "segs": segs,
        "chunks": chunks,
        "attribution": attribution,
        "roles": roles,
        "edges": edges,
        "turns": turns,
        "stamps": stamps,
    }


def test_apply_corrects_the_listed_quotes_voices_and_people(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    ent, ids = w.ents, w.item_ids
    before = _state(engine, w)
    outcome = _run(migrator, _list(tmp_path, _doc(w)))
    after = _state(engine, w)
    assert after["speakers"]["q:a:0"] == ent["guest"]
    assert after["speakers"]["q:a:1"] is None
    assert after["speakers"]["q:b:0"] == ent["host2"]
    changed = {k for k in before["speakers"] if before["speakers"][k] != after["speakers"][k]}
    assert changed == {"q:a:0", "q:a:1", "q:b:0"}
    for (item, _doc_id, seq), value in after["segs"].items():
        if item == ids["a"] and SEGS["a"][seq][0] == "SPEAKER_01":
            assert value == ("Lena Ruiz", "guest", ent["guest"])
        elif item == ids["b"] and SEGS["b"][seq][0] == "SPEAKER_00":
            assert value == ("Ann Lee", "host", ent["host2"])
        else:
            assert value == before["segs"][(item, _doc_id, seq)]
    assert after["chunks"]["chunk:a:0-2"] == sorted([ent["host"], ent["guest"]])
    assert after["chunks"]["chunk:a:3-5"] == sorted([ent["host"], ent["guest"]])
    assert after["chunks"]["chunk:b:0-1"] == sorted([ent["host2"], ent["guest2"]])
    assert after["chunks"]["chunk:u:0-2"] == before["chunks"]["chunk:u:0-2"]
    ins = w.insights
    assert (ins[("a", "i0")], ent["guest"]) in after["attribution"]
    assert (ins[("a", "i1")], ent["host"]) in after["attribution"]
    assert (ins[("b", "i0")], ent["host2"]) in after["attribution"]
    assert after["attribution"] - before["attribution"] == {
        (ins[("a", "i0")], ent["guest"]),
        (ins[("b", "i0")], ent["host2"]),
    }
    assert after["roles"] - before["roles"] == {
        (ids["a"], ent["guest"], "guest"),
        (ids["b"], ent["host2"], "host"),
    }
    assert before["roles"] - after["roles"] == {(ids["a"], ent["guest"], "mentioned")}
    assert after["edges"][(ids["a"], ent["guest"])] == [{"role": "guest"}]
    assert after["edges"][(ids["a"], ent["host"])] == [{"role": "host"}]
    assert after["edges"][(ids["b"], ent["host2"])] == [{"role": "host"}]
    assert after["edges"][(ids["b"], ent["guest2"])] == [{"role": "guest"}]
    assert after["edges"][(ids["u"], ent["host"])] == before["edges"][(ids["u"], ent["host"])]
    with engine.connect() as c:
        added = c.execute(
            select(
                item_entities.c.published_at,
                item_entities.c.content_type,
                content_items.c.published_at,
                content_items.c.content_type,
            )
            .join(content_items, content_items.c.item_id == item_entities.c.item_id)
            .where(item_entities.c.item_id == ids["a"], item_entities.c.entity_id == ent["guest"])
        ).one()
    assert added[2] is not None and (added[0], added[1]) == (added[2], added[3])
    t1 = after["turns"][ids["a"]][1]
    assert (t1["speaker_label"], t1["speaker_role"], t1["x"]) == ("Lena Ruiz", "guest", 1)
    assert after["turns"][ids["a"]][0] == before["turns"][ids["a"]][0]
    assert after["turns"][ids["b"]] == before["turns"][ids["b"]]
    assert after["turns"][ids["u"]] == before["turns"][ids["u"]]
    stamped = {k for k in after["stamps"] if after["stamps"][k] != before["stamps"][k]}
    assert stamped == {w.items["a"], w.items["b"]}
    assert _receipts_by_table(engine) == RECEIPTS
    assert outcome.result["verify"]["ok"] is True, outcome.result["verify"]


def _nodes(engine: Engine, item: int) -> List[Tuple[int, int, Dict[str, Any]]]:
    with engine.connect() as c:
        return [
            (int(r[0]), int(r[1]), dict(r[2]))
            for r in c.execute(
                select(item_nodes.c.entity_id, item_nodes.c.position, item_nodes.c.props)
                .where(item_nodes.c.item_id == item)
                .order_by(item_nodes.c.position)
            )
        ]


def test_an_added_edge_to_a_person_with_no_node_writes_the_node_first(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    """Item 2419's shape: the list adds ``b``'s host edge, and ``b`` has no node for the host. The
    KG reader names each edge from the item's nodes (artifacts_from_rows.py:238), so an edge with
    no node failed every enrichment run with a KeyError."""
    w = _seed(engine)
    ent, ids = w.ents, w.item_ids
    a_before = _nodes(engine, ids["a"])
    outcome = _run(migrator, _list(tmp_path, _doc(w)))
    assert _nodes(engine, ids["b"]) == [
        (ent["guest2"], 0, {"label": "Bo Park"}),
        (ent["host2"], 1, {"label": "Ann Lee"}),
    ]
    assert _nodes(engine, ids["a"]) == a_before
    assert outcome.result["counts"]["kg_persons_added"] == 1
    with engine.connect() as c:
        kg = kg_artifacts_from_rows(c, [ids["a"], ids["b"]])
    assert set(kg) == {ids["a"], ids["b"]}


def _break(engine: Engine, w: World, case: str, doc: Dict[str, Any]) -> str:
    """Put the rows or the list in the state of one refusal; returns the words it names."""
    ent, a = w.ents, w.item_ids["a"]
    with engine.begin() as c:
        if case == "not_served":
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == a)
                .values(served=0, withheld=True)
            )
            return "is not served"
        if case == "credit_moved":
            c.execute(
                update(evidence)
                .where(evidence.c.natural_id == "q:a:0")
                .values(speaker_id=ent["other"])
            )
            return "is not credited to"
        if case == "no_quote":
            doc["quotes"][0]["quote"] = "q:a:none"
            return "no such quote"
        if case == "not_a_person":
            c.execute(
                update(entities).where(entities.c.entity_id == ent["guest"]).values(type="org")
            )
            return "is not a person"
        if case == "not_own_canonical":
            c.execute(
                update(entities)
                .where(entities.c.entity_id == ent["guest"])
                .values(canonical_id=ent["other"])
            )
            return "is not its own canonical"
        if case == "span_out_of_voice":
            c.execute(update(evidence).where(evidence.c.natural_id == "q:a:0").values(start_seq=0))
            return "does not lie in"
        if case == "second_label":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, segments.c.seq == 4)
                .values(speaker_label="K. Moreno")
            )
            return "is not the listed one"
        if case == "voice_type":
            c.execute(
                update(segments)
                .where(segments.c.item_id == a, segments.c.seq == 4)
                .values(voice_type="commercial")
            )
            return "voice_type"
        if case == "role_already":
            c.execute(insert(person_roles).values(item_id=a, person_id=ent["guest"], role="guest"))
            return "already holds"
        if case == "role_missing":
            c.execute(
                person_roles.delete().where(
                    person_roles.c.item_id == a, person_roles.c.person_id == ent["guest"]
                )
            )
            return "holds no"
        if case == "edge_props":
            c.execute(
                update(item_entities)
                .where(item_entities.c.item_id == a, item_entities.c.entity_id == ent["host"])
                .values(edge_props=[{"role": "host"}])
            )
            return "edge_props"
        if case == "edge_exists":
            c.execute(
                insert(item_entities).values(
                    item_id=a,
                    entity_id=ent["guest"],
                    role="contributes_to",
                    content_type="podcast_episode",
                    edge_props=[{"role": "guest"}],
                )
            )
            return "already has a contributes_to row"
        if case == "edge_not_a_person":
            c.execute(
                update(entities).where(entities.c.entity_id == ent["other"]).values(type="org")
            )
            doc["contributes_to"].append(
                {"item": w.items["a"], "entity": "person:other", "before": None, "after": []}
            )
            return "is not a person"
        if case == "edge_without_node":
            doc["contributes_to"].append(
                {"item": w.items["a"], "entity": "person:other", "before": None, "after": []}
            )
            return "has no node in the item and no listed voice to name one"
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case",
    [
        "not_served",
        "credit_moved",
        "no_quote",
        "not_a_person",
        "not_own_canonical",
        "span_out_of_voice",
        "second_label",
        "voice_type",
        "role_already",
        "role_missing",
        "edge_props",
        "edge_exists",
        "edge_not_a_person",
        "edge_without_node",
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
    assert reason in message and (w.items["a"] in message), message
    assert _digest(engine) == before
    assert _receipts_by_table(engine) == {}


@pytest.mark.parametrize("change", ["quote_missing", "quote_extra", "voice", "kg"])
def test_a_selection_that_is_not_the_list_is_refused_and_writes_nothing(
    engine: Engine, migrator: Engine, tmp_path: Path, change: str
) -> None:
    w = _seed(engine)
    shipped = _list(tmp_path, _doc(w), "shipped.json")
    doc = copy.deepcopy(_doc(w))
    if change == "quote_missing":
        doc["quotes"] = doc["quotes"][:2]
    elif change == "quote_extra":
        doc["quotes"].append(
            {
                "item": w.items["a"],
                "quote": "q:a:3",
                "credited": "person:kai-moreno",
                "person": None,
            }
        )
    elif change == "voice":
        doc["voices"][0]["label"] = "L. Ruiz"
    else:
        doc["contributes_to"] = doc["contributes_to"][:3]
    before = _digest(engine)
    with pytest.raises(RowsRefused, match="not the shipped list"):
        _run(migrator, _list(tmp_path, doc), expected=shipped)
    assert _digest(engine) == before and _receipts_by_table(engine) == {}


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
    applied = {k: v for k, v in _state(engine, w).items() if k != "stamps"}
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, path)
    # Rule 1 refuses it as well: the listed quotes no longer hold their stored credit.
    with engine.connect() as c:
        assert any(
            "is not credited to" in x for x in m._why_not(c, m.parse_list(path.read_bytes()))
        )
    undo = undo_migration(migrator, m.MIGRATION_ID)
    assert undo.receipts == sum(RECEIPTS.values())
    assert _digest(engine) == before
    _run(migrator, path)
    assert {k: v for k, v in _state(engine, w).items() if k != "stamps"} == applied


def test_verify_fails_before_the_apply_and_passes_after(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    with migrator.connect() as c:
        ok, message = _migration(path).verify_rows(c)
    assert ok is False and "does not carry" in message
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
        ("_write_kg", "person_roles"),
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


def test_the_derived_rows_are_the_writers_own(
    engine: Engine, migrator: Engine, tmp_path: Path
) -> None:
    from podcast_scraper.db.corpus_attribution import derive_attribution
    from podcast_scraper.db.search_chunks_writer import refresh_item_chunk_speakers

    w = _seed(engine)
    _run(migrator, _list(tmp_path, _doc(w)))
    stored = _state(engine, w)["attribution"]
    with engine.connect() as c:
        with c.begin():
            for key in ("a", "b"):
                assert refresh_item_chunk_speakers(c, w.item_ids[key]) == 0
            derive_attribution(c, [w.item_ids["a"], w.item_ids["b"]])
            got = {
                (int(r[0]), int(r[1]))
                for r in c.execute(
                    select(insight_attribution.c.insight_id, insight_attribution.c.person_id)
                )
            }
            assert got == stored
            c.rollback()


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("old_role_back", "person_roles are not the listed"),
        ("edge_props_back", "contributes_to edge_props are not"),
        ("node_gone", "has no item_nodes row"),
    ],
)
def test_verify_refuses_a_kg_row_that_is_not_the_lists_after_state(
    engine: Engine, migrator: Engine, tmp_path: Path, case: str, message: str
) -> None:
    w = _seed(engine)
    path = _list(tmp_path, _doc(w))
    _run(migrator, path)
    a, ent = w.item_ids["a"], w.ents
    with engine.begin() as c:
        if case == "old_role_back":
            c.execute(
                insert(person_roles).values(item_id=a, person_id=ent["guest"], role="mentioned")
            )
        elif case == "node_gone":
            b = w.item_ids["b"]
            c.execute(
                item_nodes.delete().where(
                    item_nodes.c.item_id == b, item_nodes.c.entity_id == ent["host2"]
                )
            )
        else:
            c.execute(
                update(item_entities)
                .where(item_entities.c.item_id == a, item_entities.c.entity_id == ent["host"])
                .values(edge_props=[{"role": "host"}, {"role": "guest"}])
            )
    with migrator.connect() as c:
        ok, said = _migration(path).verify_rows(c)
    assert ok is False and message in said, said


def _extra_receipt(engine: Engine, table: str, before: Dict[str, Any]) -> None:
    """One more receipt on the latest run of 0093, of the shape the framework writes."""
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
        ("unlisted_role", "a person_roles receipt the list does not name"),
        ("unlisted_node", "a item_nodes receipt the list does not name"),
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
        "unlisted_quote": ("evidence", {"item_id": a, "natural_id": "q:a:3"}),
        "other_voice": ("segments", {"item_id": a, "voice_id": "SPEAKER_00"}),
        "other_sidecar": ("item_sidecars", {"item_id": a, "kind": "context"}),
        "unlisted_chunk": ("search_chunks", {"item_id": u}),
        "unlisted_role": (
            "person_roles",
            {"item_id": a, "person_id": w.ents["other"], "role": "guest"},
        ),
        "unlisted_node": ("item_nodes", {"item_id": a, "entity_id": w.ents["other"]}),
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


#: 0093's three items on the clone, by natural id.
ITEMS_0093 = {
    "20177d24-05ee-4c8a-92ea-5e7dd479e3c0",
    "e0a83d5d-b6f0-45db-bc2a-aa953b43c296",
    "brilliantexperience.podbean.com/d38b8e68-6623-381a-ad55-d229941f82e8",
}


def test_the_shipped_list_is_the_records() -> None:
    listed = m.load_list()
    assert m.counts_of(listed) == m.EXPECTED_COUNTS
    assert m.listed_sha256(listed) == m.EXPECTED_SHA256
    assert m.EXPECTED_COUNTS == {
        "quotes": 129,
        "uncredits": 3,
        "voices": 3,
        "person_roles": 3,
        "contributes_to": 5,
    }
    assert {q.item for q in listed.quotes} == ITEMS_0093
