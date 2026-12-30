"""A corpus root's sources, items and documents as rows (db.importers.corpus_items)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, documents, sources
from podcast_scraper.publishers import Registry
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode, _news
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401

_REGISTRY = Registry(publishers=())


def _write(root: Path, run: str, base: str, doc: dict[str, Any], body: str | None = None) -> None:
    run_dir = root / "feeds" / "rss_example" / run
    (run_dir / "metadata").mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata" / f"{base}.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    if body is not None:
        (run_dir / "transcripts").mkdir(exist_ok=True)
        (run_dir / "transcripts" / f"{base}.txt").write_text(body, encoding="utf-8")


def _count(conn: Connection, table: Any) -> int:  # noqa: F811
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_a_corpus_becomes_one_source_its_items_and_their_documents(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\nWorld.\n")
    _write(
        tmp_path,
        "run_20261101-000000",
        "0002 - Two",
        _episode(episode_id="ep-2", guid="guid-2", title="Two"),
        "Second.\n",
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.sources, report.items, report.documents, report.refused) == (1, 2, 2, [])
    assert report.segments == 3
    assert (_count(conn, sources), _count(conn, content_items), _count(conn, documents)) == (
        1,
        2,
        2,
    )
    assert conn.execute(select(sources.c.title)).scalar_one() == "A show"
    conn.rollback()


def test_the_report_counts_the_segments_that_absorbed_entries_and_the_entries(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    run = "run_20261101-000000"
    _write(tmp_path, run, "0001 - One", _episode(), "Alpha. Beta. Gamma.\n")
    (
        tmp_path / "feeds" / "rss_example" / run / "transcripts" / "0001 - One.segments.json"
    ).write_text(
        json.dumps([{"text": "Alpha."}, {"text": "drifted"}, {"text": "lost"}, {"text": "Gamma."}]),
        encoding="utf-8",
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.segments, report.absorbed, report.absorbed_entries) == (2, 1, 2)
    conn.rollback()


def test_an_episode_gets_its_flags_on_its_row(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = _episode()
    doc["content"]["transcript_file_path"] = "transcripts/0001 - One.txt"
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc, "Hello.\n")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.flagged == 1
    item = conn.execute(select(content_items)).mappings().one()
    assert (item["title"], item["has_transcript"], item["served"], item["text_kept"]) == (
        "An episode",
        True,
        1,
        True,
    )
    conn.rollback()


def test_the_newest_run_of_an_episode_is_the_one_imported(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(title="Old"), "Old body.\n")
    _write(tmp_path, "run_20261102-000000", "0001 - One", _episode(title="New"), "New body.\n")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.documents) == (1, 1)
    assert conn.execute(select(content_items.c.title)).scalar_one() == "New"
    body = conn.execute(text("SELECT string_agg(text, '' ORDER BY seq) FROM corpus.segments"))
    assert body.scalar_one() == "New body.\n"
    conn.rollback()


def test_an_unusable_episode_is_written_not_served(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = _episode(unusable=True, unusable_reason="no English after translation")
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused) == (1, [])
    assert conn.execute(select(content_items.c.served)).scalar_one() == 0
    conn.rollback()


def test_a_refused_item_writes_nothing_and_the_rest_is_written(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    bad = "0002 - Two"
    _write(
        tmp_path,
        "run_20261101-000000",
        bad,
        _episode(episode_id="ep-2", guid="guid-2"),
        "Body.\n",
    )
    transcripts = tmp_path / "feeds" / "rss_example" / "run_20261101-000000" / "transcripts"
    (transcripts / f"{bad}.cleaned.adfree.txt").write_text("stacked\n", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 1
    assert [reason for _, reason in report.refused] == [f"{bad}: a stacked .cleaned.adfree.txt"]
    assert _count(conn, content_items) == 1 and _count(conn, documents) == 1
    conn.rollback()


def test_a_second_import_writes_nothing_new(conn: Connection, tmp_path: Path) -> None:  # noqa: F811
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (again.sources, again.items, again.refused) == (0, 1, [])
    assert (_count(conn, sources), _count(conn, content_items), _count(conn, documents)) == (
        1,
        1,
        1,
    )
    conn.rollback()


def _kg(item_id: str) -> dict[str, Any]:
    return {
        "schema_version": "3.0",
        "item_id": item_id,
        "content_type": "podcast_episode",
        "nodes": [
            {"id": f"episode:{item_id}", "type": "ContentItem", "properties": {"title": "One"}},
            {"id": "podcast:show", "type": "Source", "properties": {"title": "A show"}},
            {"id": "person:ann", "type": "Person", "properties": {"name": "Ann", "role": "host"}},
            {"id": "topic:ai", "type": "Topic", "properties": {"label": "AI"}},
            {"id": "topic:ml", "type": "Topic", "properties": {"label": "ML"}},
        ],
        "edges": [
            {
                "type": "HAS_ITEM",
                "from": "podcast:show",
                "to": f"episode:{item_id}",
                "properties": {},
            },
            {"type": "MENTIONS", "from": "topic:ai", "to": f"episode:{item_id}", "properties": {}},
            {
                "type": "MENTIONS",
                "from": "person:ann",
                "to": f"episode:{item_id}",
                "properties": {},
            },
            {
                "type": "CONTRIBUTES_TO",
                "from": "person:ann",
                "to": "podcast:show",
                "properties": {"role": "host"},
            },
        ],
    }


def _write_kg(root: Path, run: str, base: str, kg: dict[str, Any]) -> None:
    path = root / "feeds" / "rss_example" / run / "metadata" / f"{base}.kg.json"
    path.write_text(json.dumps(kg), encoding="utf-8")


def test_an_episodes_kg_gives_its_entities_edges_and_roles(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    natural_id = "examplecast:01"  # the root item_id; the ContentItem node is episode:<it>
    conn.rollback()
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", _kg(natural_id))
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.entities, report.entity_edges, report.person_roles) == (3, 3, 1)
    edges = conn.execute(
        text(
            "SELECT e.natural_id, ie.role FROM corpus.item_entities ie "
            "JOIN corpus.entities e USING (entity_id) ORDER BY 1, 2"
        )
    ).all()
    assert [tuple(r) for r in edges] == [
        ("person:ann", "contributes_to"),
        ("person:ann", "mentions"),
        ("topic:ai", "mentions"),
    ]
    roles = conn.execute(text("SELECT role FROM corpus.person_roles")).scalars().all()
    assert roles == ["host"]
    conn.rollback()


def test_each_edges_properties_are_kept_in_file_order_and_an_edge_no_row_holds_is_counted(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A host who is also a guest of the show is one ``contributes_to`` row with both edges'
    properties (7 items of snapshot-prod-20261129); an entity-to-entity edge has no row and is
    counted by type, not dropped unseen (0 in that snapshot). ``HAS_ITEM`` is rebuilt from the
    item and its source, so it is not counted."""
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    conn.rollback()
    kg = _kg("examplecast:01")
    kg["edges"] += [
        {
            "type": "CONTRIBUTES_TO",
            "from": "person:ann",
            "to": "podcast:show",
            "properties": {"role": "guest"},
        },
        {"type": "RELATED_TO", "from": "topic:ai", "to": "topic:ml", "properties": {"w": 1}},
        {"type": "RELATED_TO", "from": "topic:ml", "to": "topic:ai", "properties": {}},
    ]
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert dict(report.kg_edges_unstored) == {"RELATED_TO": 2}
    props = conn.execute(
        text(
            "SELECT e.natural_id, ie.role, ie.edge_props FROM corpus.item_entities ie "
            "JOIN corpus.entities e USING (entity_id) ORDER BY 1, 2"
        )
    ).all()
    assert [tuple(r) for r in props] == [
        ("person:ann", "contributes_to", [{"role": "host"}, {"role": "guest"}]),
        ("person:ann", "mentions", [{}]),
        ("topic:ai", "mentions", [{}]),
    ]
    conn.rollback()


def test_an_edge_with_no_stored_properties_is_served_with_none_not_its_nodes_role(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A row written before corpus_0024 has ``edge_props`` ``[]``: the KG rebuilt from rows
    serves its edge with ``{}``, not a role taken from the node (review of #2718, item 2)."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows

    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    conn.rollback()
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", _kg("examplecast:01"))
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    conn.execute(text("UPDATE corpus.item_entities SET edge_props = '[]'::jsonb"))
    item_id = conn.execute(select(content_items.c.item_id)).scalar_one()
    kg = kg_artifacts_from_rows(conn, [item_id])[item_id]
    ann = [n for n in kg["nodes"] if n["id"] == "person:ann"]
    assert ann[0]["properties"]["role"] == "host"
    served = sorted(
        (e["type"], json.dumps(e["properties"])) for e in kg["edges"] if e["from"] == "person:ann"
    )
    assert served == [("CONTRIBUTES_TO", "{}"), ("MENTIONS", "{}")]
    conn.rollback()


def test_a_bylines_properties_beyond_its_role_are_counted_as_not_stored(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A byline is kept as its author role (``person_roles``) only: any other property on its
    ``PARTICIPATES_IN`` edge is counted, not dropped unseen (review of #2718, item 8)."""
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    natural_id = "examplecast:01"
    kg = _kg(natural_id)
    kg["nodes"] += [
        {"id": "person:bo", "type": "Person", "properties": {"name": "Bo"}},
        {"id": "person:cy", "type": "Person", "properties": {"name": "Cy"}},
    ]
    kg["edges"] += [
        {
            "type": "PARTICIPATES_IN",
            "from": "person:bo",
            "to": f"episode:{natural_id}",
            "properties": {"role": "author", "order": 1},
        },
        {
            "type": "PARTICIPATES_IN",
            "from": "person:cy",
            "to": f"episode:{natural_id}",
            "properties": {"role": "author"},
        },
    ]
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert dict(report.kg_edges_unstored) == {"PARTICIPATES_IN properties": 1}
    assert _kg_rows(conn)["roles"] == [
        ("person:ann", "host"),
        ("person:bo", "author"),
        ("person:cy", "author"),
    ]
    conn.rollback()


def test_a_byline_author_is_a_person_role_from_its_participates_in_edge(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """corpus_0021: news/graph.py writes a byline author as a Person with no role and a
    PARTICIPATES_IN edge with role author, which news_items.item_kg reads. Only that shape is an
    author: another role on the edge, or a non-person source, is not."""
    from podcast_scraper.db import intents

    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    natural_id = "examplecast:01"
    kg = _kg(natural_id)
    item = f"episode:{natural_id}"
    kg["nodes"] += [
        {"id": "person:bo", "type": "Person", "properties": {"name": "Bo"}},
        {"id": "person:cy", "type": "Person", "properties": {"name": "Cy"}},
    ]
    kg["edges"] += [
        {
            "type": "PARTICIPATES_IN",
            "from": "person:bo",
            "to": item,
            "properties": {"role": "author"},
        },
        {
            "type": "PARTICIPATES_IN",
            "from": "person:cy",
            "to": item,
            "properties": {"role": "speaker"},
        },
        {
            "type": "PARTICIPATES_IN",
            "from": "topic:ai",
            "to": item,
            "properties": {"role": "author"},
        },
        {
            "type": "PARTICIPATES_IN",
            "from": "person:cy",
            "to": "podcast:show",
            "properties": {"role": "author"},
        },
    ]
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.person_roles == 2
    assert _kg_rows(conn)["roles"] == [("person:ann", "host"), ("person:bo", "author")]
    item_id = conn.execute(text("SELECT item_id FROM corpus.content_items")).scalar_one()
    carried = {
        (r["natural_id"], r["role"])
        for r in intents.item_entities_of(conn, [item_id], roles=["author"])
    }
    assert carried == {("person:bo", "author")}
    conn.rollback()


def _kg_rows(conn: Connection) -> dict[str, Any]:  # noqa: F811
    def rows(sql: str) -> list[tuple[Any, ...]]:
        return [tuple(r) for r in conn.execute(text(sql)).all()]

    return {
        "nodes": rows(
            "SELECT e.natural_id, n.position, n.props ->> 'label' FROM corpus.item_nodes n "
            "JOIN corpus.entities e USING (entity_id) ORDER BY n.position"
        ),
        "edges": rows(
            "SELECT e.natural_id, ie.role FROM corpus.item_entities ie "
            "JOIN corpus.entities e USING (entity_id) ORDER BY 1, 2"
        ),
        "roles": rows(
            "SELECT e.natural_id, r.role FROM corpus.person_roles r "
            "JOIN corpus.entities e ON e.entity_id = r.person_id ORDER BY 1, 2"
        ),
    }


def test_an_items_kg_nodes_keep_their_order_and_a_new_file_replaces_the_items_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """corpus_0019: every entity node is an ``item_nodes`` row with its index in the file (the
    extraction's strongest-first order) and its own properties, an edge or not. An item imported
    again is replaced (database, 2026-11-28): nodes, roles and edges the new file dropped go, the
    new order is taken, and the bridge's ``about`` rows, another writer's, stay."""
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    kg = _kg("examplecast:01")
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert _kg_rows(conn) == {
        "nodes": [("person:ann", 2, None), ("topic:ai", 3, "AI"), ("topic:ml", 4, "ML")],
        "edges": [
            ("person:ann", "contributes_to"),
            ("person:ann", "mentions"),
            ("topic:ai", "mentions"),
        ],
        "roles": [("person:ann", "host")],
    }
    conn.execute(
        text(
            "INSERT INTO corpus.item_entities (item_id, entity_id, role, content_type) "
            "SELECT i.item_id, e.entity_id, 'about', 'podcast' FROM corpus.content_items i, "
            "corpus.entities e WHERE e.natural_id = 'topic:ml'"
        )
    )
    kg["nodes"] = [kg["nodes"][0], kg["nodes"][1], kg["nodes"][4], kg["nodes"][3]]
    kg["edges"] = [e for e in kg["edges"] if e["from"] != "person:ann"]
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert _kg_rows(conn) == {
        "nodes": [("topic:ml", 2, "ML"), ("topic:ai", 3, "AI")],
        "edges": [("topic:ai", "mentions"), ("topic:ml", "about")],
        "roles": [],
    }
    conn.rollback()


@pytest.mark.parametrize(
    "change, reason",
    [
        pytest.param(
            lambda kg, ep: kg.update(schema_version="2.0"),
            "KG 0001 - One.kg.json is schema '2.0', not 3.0",
            id="a KG 2.x file",
        ),
        pytest.param(
            lambda kg, ep: kg.update(schema_version="3.1"),
            "KG 0001 - One.kg.json is schema '3.1', not 3.0",
            id="a KG version other than 3.0",
        ),
        pytest.param(
            lambda kg, ep: kg["edges"].append(
                {"type": "MENTIONS", "source": "topic:ml", "target": ep}
            ),
            "KG 0001 - One.kg.json is 3.0 but names an edge's ends source/target, not from/to",
            id="a 3.0 file with source/target edge ends",
        ),
        pytest.param(
            lambda kg, ep: kg["edges"].append({"type": "MENTIONS", "from": ep, "to": "topic:ml"}),
            "KG MENTIONS episode:examplecast:01 -> topic:ml is not from an entity to the item",
            id="MENTIONS from the item, the pipeline's before #2164",
        ),
        pytest.param(
            lambda kg, ep: kg["edges"].append(
                {"type": "MENTIONS", "from": "topic:ml", "to": "podcast:show"}
            ),
            "KG MENTIONS topic:ml -> podcast:show is not from an entity to the item",
            id="MENTIONS to the source",
        ),
    ],
)
def test_a_kg_in_no_shape_the_writer_writes_refuses_its_item(
    conn: Connection, tmp_path: Path, change: Any, reason: str  # noqa: F811
) -> None:
    """Every imported KG file is 3.0 with MENTIONS from the entity to the item (0051 on prod, the
    fixtures rewritten 2026-11-29): an older or other shape is refused, never adapted."""
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    kg = _kg("examplecast:01")
    change(kg, "episode:examplecast:01")
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0
    assert [r for _, r in report.refused] == [reason]
    assert _kg_rows(conn) == {"nodes": [], "edges": [], "roles": []}
    conn.rollback()


def test_a_kg_with_a_node_id_twice_refuses_its_item(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A node id twice would leave no one position and one set of properties for it (#2669's
    review): the item is refused, as the file's other faults are."""
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    kg = _kg("examplecast:01")
    kg["nodes"].append({"id": "topic:ai", "type": "Topic", "properties": {"label": "AI again"}})
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0
    assert [reason for _, reason in report.refused] == ["KG node topic:ai is in the file twice"]
    assert _kg_rows(conn) == {"nodes": [], "edges": [], "roles": []}
    conn.rollback()


def test_a_kg_node_with_no_label_refuses_its_item(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    kg = _kg("episode:x")
    kg["nodes"][3]["properties"] = {}  # topic:ai
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0 and len(report.refused) == 1
    assert "no label" in report.refused[0][1]
    assert _count(conn, content_items) == 0
    conn.rollback()


def test_an_episodes_transcripts_are_found_by_its_transcript_path_not_its_metadata_name(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # The metadata name truncates the title; the transcripts carry it whole, and the metadata
    # names them (content.transcript_file_path), as on snapshot-prod-20261124 (200 episodes).
    run = "run_20261101-000000"
    full = "0001 - How to Fund a Hospital in a Warzone_x"
    doc = _episode()
    doc["content"]["transcript_file_path"] = f"../{run}/transcripts/{full}.txt"
    _write(tmp_path, run, "0001 - How to Fund a Hospital in a Warz_x", doc)
    transcripts = tmp_path / "feeds" / "rss_example" / run / "transcripts"
    transcripts.mkdir()
    (transcripts / f"{full}.txt").write_text("Hello.\nWorld.\n", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.documents, report.refused) == (1, 1, [])
    conn.rollback()


def test_an_episode_reusing_an_earlier_runs_transcript_is_found_in_that_run(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # Two episodes of snapshot-prod-20261124 name a transcript in a sibling run of their feed.
    doc = _episode()
    doc["content"]["transcript_file_path"] = "../run_20261101-000000/transcripts/0001 - One.txt"
    _write(
        tmp_path,
        "run_20261101-000000",
        "0002 - Other",
        _episode(episode_id="ep-2", guid="g-2", title="Other"),
        "Other.\n",
    )
    _write(tmp_path, "run_20261102-000000", "0001 - One", doc)
    earlier = tmp_path / "feeds" / "rss_example" / "run_20261101-000000" / "transcripts"
    (earlier / "0001 - One.txt").write_text("Hello.\n", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.documents, report.refused) == (2, 2, [])
    conn.rollback()


def test_a_transcript_path_leading_out_of_the_feed_refuses_the_episode(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = _episode()
    doc["content"]["transcript_file_path"] = "../../../elsewhere/0001 - One.txt"
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0
    assert [reason for _, reason in report.refused] == [
        "its transcript path '../../../elsewhere/0001 - One.txt' leads out of its feed"
    ]
    conn.rollback()


def test_an_absolute_container_transcript_path_is_read_under_this_corpus_root(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # 121 episodes of snapshot-prod-20261124 state the path the pipeline wrote in its container.
    run = "run_20261101-000000"
    doc = _episode()
    doc["content"][
        "transcript_file_path"
    ] = f"/app/output/feeds/rss_example/{run}/transcripts/0001 - One.txt"
    _write(tmp_path, run, "0001 - One", doc, "Hello.\n")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.documents, report.refused) == (1, 1, [])
    conn.rollback()


def test_an_absolute_transcript_path_of_another_feed_refuses_the_episode(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    doc = _episode()
    doc["content"]["transcript_file_path"] = "/app/output/feeds/rss_other/run_1/transcripts/x.txt"
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc, "Hello.\n")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0 and len(report.refused) == 1
    assert "leads out of its feed" in report.refused[0][1]
    conn.rollback()


def test_an_items_has_transcript_follows_its_documents_not_its_metadata(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # The metadata names a transcript the run does not hold: the item says there is no
    # transcript document.
    doc = _episode()
    doc["content"]["transcript_file_path"] = "transcripts/0001 - One.txt"
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.documents, report.flagged) == (1, 0, 1)
    assert conn.execute(select(content_items.c.has_transcript)).scalar_one() is False


def test_an_unusable_episode_with_a_transcript_has_one(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    # No flags from the files (the catalog does not show it), so has_transcript comes from its
    # documents, as the pipeline's writer sets it (snapshot parity: 2 such items differed).
    doc = _episode(unusable=True, unusable_reason="no English after translation")
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc, "Hello.\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert conn.execute(select(content_items.c.has_transcript)).scalar_one() is True
    assert conn.execute(select(content_items.c.has_gi, content_items.c.has_kg)).one() == (
        False,
        False,
    )
    conn.rollback()


def test_an_unusable_episodes_gi_and_kg_flags_summarise_its_rows(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Plan row 20: the flags summarise the rows (check-corpus item_flags; ``served`` is what hides
    an item). Two unusable episodes on the 11-29 rehearsal held insights and KG nodes with both
    flags false, because the catalog, which does not show them, gave no flags. The KG nodes are
    this import's; the insights are the GI import's, written before ``import_derived``."""
    from podcast_scraper.db.importers.corpus_items import import_derived

    doc = _episode(unusable=True, unusable_reason="language_refused")
    run = "run_20261101-000000"
    _write(tmp_path, run, "0001 - One", doc, "Hello.\n")
    _write_kg(tmp_path, run, "0001 - One", _kg("examplecast:01"))
    import_corpus(conn, tmp_path, registry=_REGISTRY, derived=False, unlisted="review")
    flags = select(content_items.c.served, content_items.c.has_gi, content_items.c.has_kg)
    assert conn.execute(flags).one() == (0, False, True)
    # As the GI import would: one insight on the item's document.
    conn.execute(
        text(
            "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank,"
            " routing_tag, text_origin, text) SELECT 'insight:1', d.item_id, d.document_id,"
            " 'claim', 0, 'surface', 'authored', 'x' FROM corpus.documents d"
        )
    )
    import_derived(conn, tmp_path)
    assert conn.execute(flags).one() == (0, True, True)
    conn.rollback()


_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_FINGERPRINTS = "feeds/rss_example/.podcast_scraper/audio-fingerprints.json"


def _write_fingerprints(root: Path, index: dict[str, Any], feed: str = "rss_example") -> None:
    path = root / "feeds" / feed / ".podcast_scraper" / "audio-fingerprints.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding="utf-8")


def _fingerprint_rows(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return [
        tuple(r)
        for r in conn.execute(
            text(
                "SELECT f.digest, f.identity, i.external_item_id, f.episode_title, "
                "f.transcript_path, f.recorded_at IS NOT NULL, f.duplicates "
                "FROM corpus.audio_fingerprints f "
                "LEFT JOIN corpus.content_items i USING (item_id) ORDER BY f.digest"
            )
        ).all()
    ]


def test_a_feeds_fingerprint_file_gives_its_rows_under_the_feeds_source(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    _write_fingerprints(
        tmp_path,
        {
            _DIGEST_A: {
                "identity": "guid-1",
                "episode_title": "One",
                "transcript_path": "transcripts/0001 - One.txt",
                "recorded_at": "2026-10-18T06:59:10+00:00",
                "duplicates": ["guid-9", "guid-8", "guid-9"],
            },
            _DIGEST_B: {"identity": "https://cdn.example/two.mp3"},
        },
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.fingerprints, report.refused) == (2, [])
    assert _fingerprint_rows(conn) == [
        (
            _DIGEST_A,
            "guid-1",
            "guid-1",
            "One",
            "transcripts/0001 - One.txt",
            True,
            ["guid-8", "guid-9"],
        ),
        (_DIGEST_B, "https://cdn.example/two.mp3", None, None, None, False, []),
    ]
    source = conn.execute(select(sources.c.source_id)).scalar_one()
    scopes = conn.execute(text("SELECT DISTINCT source_id FROM corpus.audio_fingerprints"))
    assert scopes.scalars().all() == [source]
    conn.rollback()


def test_a_fingerprint_file_of_a_feed_with_no_item_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    _write_fingerprints(tmp_path, {_DIGEST_A: {"identity": "guid-1"}}, feed="rss_other")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.fingerprints == 0
    assert report.refused == [
        (
            "feeds/rss_other/.podcast_scraper/audio-fingerprints.json",
            "its feed directory holds items of 0 sources",
        )
    ]
    assert _fingerprint_rows(conn) == []
    conn.rollback()


def test_a_fingerprint_file_of_a_feed_directory_with_two_sources_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    other = _episode(episode_id="ep-2", guid="guid-2", title="Two")
    other["feed"] = {**other["feed"], "feed_id": "sha256:" + "c" * 64, "title": "Another show"}
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    _write(tmp_path, "run_20261101-000000", "0002 - Two", other, "Second.\n")
    _write_fingerprints(tmp_path, {_DIGEST_A: {"identity": "guid-1"}})
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.sources == 2
    assert (report.fingerprints, report.refused) == (
        0,
        [(_FINGERPRINTS, "its feed directory holds items of 2 sources")],
    )
    conn.rollback()


def test_a_fingerprint_entry_with_no_identity_or_a_bad_digest_is_refused_alone(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    _write_fingerprints(
        tmp_path,
        {
            _DIGEST_A: {"identity": "guid-1"},
            _DIGEST_B: {"episode_title": "x"},
            "nothex": {"identity": "g"},
        },
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.fingerprints == 1
    assert sorted(report.refused) == [
        (f"{_FINGERPRINTS}#{_DIGEST_B}", "the entry names no identity"),
        (f"{_FINGERPRINTS}#nothex", "the key is not a sha256 digest"),
    ]
    assert [r[0] for r in _fingerprint_rows(conn)] == [_DIGEST_A]
    conn.rollback()


def test_a_second_import_writes_no_fingerprint_twice(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write(tmp_path, "run_20261101-000000", "0001 - One", _episode(), "Hello.\n")
    _write_fingerprints(tmp_path, {_DIGEST_A: {"identity": "guid-1"}})
    assert import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review").fingerprints == 1
    assert import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review").fingerprints == 0
    assert len(_fingerprint_rows(conn)) == 1
    conn.rollback()


def test_an_import_sets_each_sources_publisher_after_its_kg(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``sources.publisher_id`` as the pipeline's writer sets it (corpus_writer.merge_source): the
    registry's publisher of the source, as its org entity the items' KG wrote. A restore no longer
    brings NULL back (batch 3, database 2026-12-11)."""
    from podcast_scraper.db.corpus_keys import source_natural_id
    from podcast_scraper.publishers import Publisher

    doc = _episode()
    natural_id = "examplecast:01"
    kg = _kg(natural_id)
    kg["nodes"].append({"id": "org:acme", "type": "Organization", "properties": {"name": "Acme"}})
    _write(tmp_path, "run_20261101-000000", "0001 - One", doc, "Hello.\n")
    _write_kg(tmp_path, "run_20261101-000000", "0001 - One", kg)
    acme = Publisher(id="org:acme", name="Acme", sources=(source_natural_id(doc),))
    import_corpus(conn, tmp_path, registry=Registry(publishers=(acme,)), unlisted="review")
    got = (
        conn.execute(
            text(
                "SELECT e.natural_id FROM corpus.sources s "
                "JOIN corpus.entities e ON e.entity_id = s.publisher_id"
            )
        )
        .scalars()
        .all()
    )
    assert got == ["org:acme"]
    conn.rollback()
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert conn.execute(text("SELECT publisher_id FROM corpus.sources")).scalars().all() == [None]
    conn.rollback()


def _write_news(root: Path, run: str, doc: dict[str, Any], suffix: str = ".json") -> str:
    meta = root / "sources" / "news_article" / "source_0001" / run / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    path = meta / f"0001.metadata{suffix}"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path.relative_to(root).as_posix()


def test_a_news_items_superseded_copy_is_skipped_and_its_deciding_copy_imported(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _write_news(tmp_path, "run_20261101-000000", _news(title="Old", fetched_at="2026-11-01"))
    _write_news(tmp_path, "run_20261102-000000", _news(title="New", fetched_at="2026-11-02"))
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused) == (1, [])
    assert conn.execute(select(content_items.c.title)).scalar_one() == "New"
    conn.rollback()


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"item_id": None}, "the metadata names no item id"),
        ({"item_id": "  "}, "the metadata names no item id"),
        ({"item_id": None, "source_id": None}, "no source key"),
    ],
)
def test_a_news_copy_with_no_item_id_is_refused_not_skipped(
    conn: Connection, tmp_path: Path, changed: dict[str, Any], reason: str  # noqa: F811
) -> None:
    """No copy decides an item with no ``item_id`` (``news_items.current_copies``), so none
    supersedes it: the importer refuses it as it refuses any metadata it cannot key."""
    doc = _news()
    for field, value in changed.items():
        if value is None:
            del doc[field]
        else:
            doc[field] = value
    relpath = _write_news(tmp_path, "run_20261101-000000", doc)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.items == 0
    assert [(path, reason in why) for path, why in report.refused] == [(relpath, True)]
    conn.rollback()


def test_a_news_copy_no_deciding_rule_reads_is_imported_as_any_other(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``current_copies`` reads ``.json`` copies only, so it never decides against a YAML one:
    a news item written only as YAML is imported, not skipped."""
    _write_news(tmp_path, "run_20261101-000000", _news(), suffix=".yaml")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.items, report.refused) == (1, [])
    conn.rollback()
