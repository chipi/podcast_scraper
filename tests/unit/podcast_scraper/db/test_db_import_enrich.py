"""The clustering's and the enrichers' files as rows (db.importers.corpus_groupings,
db.importers.corpus_enrichments, through import_corpus)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.importers.corpus_enrichments import (
    EnricherOutputs,
    publish_enrichments,
    read_enrichments,
)
from podcast_scraper.db.importers.corpus_groupings import (
    Groupings,
    HISTORY,
    INSIGHT_CLUSTERS,
    publish_groupings,
    read_groupings,
    STORYLINES,
    THEMES,
)
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, documents
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _kg, _REGISTRY, _write, _write_kg
from tests.unit.podcast_scraper.db.test_db_intents import _statements

_RUN = "run_20261101-000000"
_ITEM = "examplecast:01"
_EP = "ep-1"  # the item's natural id (episode.episode_id)


def _corpus(root: Path) -> None:
    _write(root, _RUN, "0001 - One", _episode(), "Hello.\n")
    _write_kg(root, _RUN, "0001 - One", _kg(_ITEM))


def _second_episode(root: Path) -> None:
    """A second served episode naming ``_corpus``'s topics: a theme on one served episode with no
    served news is not served (plan row 30 P1), so a test of what a served theme shows needs two."""
    _write(
        root, _RUN, "0002 - Two", _episode(episode_id="ep-2", guid="guid-2", title="Two"), "Hi.\n"
    )
    _write_kg(root, _RUN, "0002 - Two", _kg("examplecast:02"))


def _json(root: Path, relpath: str, doc: Any) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _envelope(enricher_id: str, data: Any, status: str = "ok") -> dict[str, Any]:
    return {
        "enricher_id": enricher_id,
        "enricher_version": "1.0.0",
        "computed_at": "2026-11-16T03:56:23Z",
        "schema_version": "1.0",
        "status": status,
        "data": data,
    }


def _rows(conn: Connection, sql: str) -> list[tuple[Any, ...]]:  # noqa: F811
    return [tuple(r) for r in conn.execute(text(sql)).all()]


def _groupings(root: Path) -> None:
    _json(
        root,
        "search/topic_clusters.json",
        {
            "schema_version": "3",
            "cluster_count": 1,
            "clusters": [
                {
                    "canonical_label": "ai",
                    "cil_alias_target_topic_id": "topic:ai",
                    "graph_compound_parent_id": "tc:ai",
                    "member_count": 3,
                    "members": [
                        {
                            "topic_id": "topic:ai",
                            "similarity_to_centroid": 0.9,
                            "episode_ids": [_ITEM],
                        },
                        {
                            "topic_id": "topic:ml",
                            "similarity_to_centroid": 0.8,
                            "episode_ids": [_ITEM],
                        },
                        {
                            "topic_id": "topic:nowhere",
                            "similarity_to_centroid": 0.7,
                            "episode_ids": [_ITEM],
                        },
                    ],
                    "news_members": [],
                }
            ],
            "id_history": {"successors": {"tc:old-ai": "tc:ai"}, "gone": ["tc:gone"]},
        },
    )
    _json(
        root,
        "enrichments/topic_theme_clusters.json",
        _envelope(
            "topic_theme_clusters",
            {
                "schema_version": "1",
                "cluster_count": 1,
                "clusters": [
                    {
                        "cluster_type": "theme",
                        "canonical_label": "machines",
                        "graph_compound_parent_id": "thc:machines",
                        "member_count": 2,
                        "members": [
                            {
                                "topic_id": "topic:ai",
                                "strength": 1.0,
                                "anchor": True,
                                "lift_to_cluster": 5.0,
                                "episode_ids": [_ITEM],
                                "news_item_ids": ["news:2", "news:1"],
                            },
                            {
                                "topic_id": "topic:ml",
                                "strength": 0.5,
                                "anchor": False,
                                "lift_to_cluster": 2.0,
                                "news_item_ids": [],
                            },
                        ],
                        "state": "active",
                        "aliases": ["thinking machines"],
                        "created_at": 1794801386,
                        "last_active_at": 1794801386,
                        "super_theme_id": "sth:tech",
                        "super_theme_label": "tech",
                        "super_theme_is_long_tail": False,
                        "renamed_from": "computers",
                    }
                ],
                "id_history": {"successors": {}, "gone": []},
                "registry": {
                    "as_of": 1794801386.8,
                    "entries": {},
                    "candidates": [],
                    "seeded_from": "x",
                },
                "registry_health": {"source": "artifact", "vanished": ["sl:gone"], "ok": False},
            },
        ),
    )


def test_the_clustering_files_become_one_published_build_of_groups(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _groupings(tmp_path)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.groups, report.group_members) == (3, 4)
    assert _rows(
        conn, "SELECT state, registry_state->>'seeded_from' FROM corpus.cluster_builds"
    ) == [("published", "x")]
    assert _rows(
        conn,
        "SELECT stats->'enrichments/topic_theme_clusters.json'->'registry_health'"
        " FROM corpus.cluster_builds",
    ) == [({"source": "artifact", "vanished": ["sl:gone"], "ok": False},)]
    groups = _rows(
        conn,
        "SELECT i.natural_id, c.kind, c.label, p.natural_id, a.natural_id, c.state, c.aliases,"
        " c.detail->>'renamed_from' FROM corpus.clusters c"
        " JOIN corpus.cluster_ids i USING (cluster_id)"
        " LEFT JOIN corpus.cluster_ids p ON p.cluster_id = c.parent_id"
        " LEFT JOIN corpus.entities a ON a.entity_id = c.anchor_entity_id ORDER BY 1",
    )
    assert groups == [
        ("sth:tech", "super_theme", "tech", None, None, None, [], None),
        ("tc:ai", "theme", "ai", None, "topic:ai", None, [], None),
        (
            "thc:machines",
            "storyline",
            "machines",
            "sth:tech",
            "topic:ai",
            "active",
            ["thinking machines"],
            "computers",
        ),
    ]
    members = _rows(
        conn,
        "SELECT i.natural_id, e.natural_id, m.is_anchor, round(m.strength::numeric, 2)::float8"
        " FROM corpus.cluster_members m JOIN corpus.cluster_ids i USING (cluster_id)"
        " JOIN corpus.entities e USING (entity_id) ORDER BY 1, 2",
    )
    assert members == [
        ("tc:ai", "topic:ai", False, 0.9),
        ("tc:ai", "topic:ml", False, 0.8),
        ("thc:machines", "topic:ai", True, 1.0),
        ("thc:machines", "topic:ml", False, 0.5),
    ]
    assert (
        "search/topic_clusters.json",
        "1 members name a topic the corpus has no row for, e.g. topic:nowhere",
    ) in report.refused
    history = _rows(
        conn,
        "SELECT old_natural_id, new_natural_id, change FROM corpus.cluster_id_history ORDER BY 1",
    )
    assert history == [("tc:gone", None, "gone"), ("tc:old-ai", "tc:ai", "successor")]
    conn.rollback()


def test_the_cluster_intents_read_the_files_clusters_with_their_members_lists(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _second_episode(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (
        publish_groupings(conn, read_groupings(tmp_path)).build_id is not None
    )  # a retired build stays beside
    stored = _rows(
        conn,
        "SELECT c.detail->'member_items' FROM corpus.clusters c JOIN corpus.cluster_ids i"
        " USING (cluster_id) JOIN corpus.cluster_builds b USING (build_id)"
        " WHERE b.state = 'published' AND i.natural_id = 'thc:machines'",
    )
    assert stored == [
        ({"topic:ai": {"episode_ids": [_ITEM], "news_item_ids": ["news:2", "news:1"]}},)
    ]
    with _statements(conn) as seen:
        storylines = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    # the groups, their members, the items their lists name, what their topics reach (plan row 30)
    assert len(seen) == 4
    [sl] = storylines
    assert {k: sl[k] for k in ("natural_id", "label", "member_count", "state", "aliases")} == {
        "natural_id": "thc:machines",
        "label": "machines",
        "member_count": 2,
        "state": "active",
        "aliases": ["thinking machines"],
    }
    assert (sl["anchor"], sl["parent"], sl["detail"]) == (
        "topic:ai",
        None,  # super themes are not served (plan row 30 P3)
        {"renamed_from": "computers"},
    )
    assert sl["last_active_at"] is not None and sl["created_at"] is not None
    assert [
        (m["topic_id"], m["is_anchor"], m["lift_to_cluster"], m["episode_ids"], m["news_item_ids"])
        for m in sl["members"]
    ] == [
        ("topic:ai", True, 5.0, [_ITEM], ["news:2", "news:1"]),
        ("topic:ml", False, 2.0, [], []),
    ]
    assert all(isinstance(m["label"], str) and m["label"] for m in sl["members"])
    [theme] = intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)
    assert (theme["natural_id"], theme["anchor"], theme["parent"]) == ("tc:ai", "topic:ai", None)
    assert theme["detail"] == {"news_members": []}
    assert [(m["topic_id"], m["episode_ids"]) for m in theme["members"]] == [
        ("topic:ai", [_ITEM]),
        ("topic:ml", [_ITEM]),
    ]
    assert intents.clusters_of_kind(conn, "super_theme", viewer=Viewer.ADMIN) == []
    [stored_super] = intents._clusters(conn, "super_theme", None, shown=False, viewer=Viewer.ADMIN)
    assert stored_super["natural_id"] == "sth:tech"
    with _statements(conn) as seen:
        by_topic = intents.clusters_of_topics(
            conn, "storyline", ["topic:ml", "topic:none"], viewer=Viewer.ADMIN
        )
        none = intents.clusters_of_topics(conn, "theme", ["topic:none"], viewer=Viewer.ADMIN)
        empty = intents.clusters_of_topics(conn, "theme", [], viewer=Viewer.ADMIN)
    assert len(seen) == 5  # four for the storyline found, one finding no theme, none for []
    assert [c["natural_id"] for c in by_topic] == ["thc:machines"]
    assert [m["topic_id"] for m in by_topic[0]["members"]] == ["topic:ai", "topic:ml"]
    assert (none, empty) == ([], [])
    with _statements(conn) as seen:
        history = intents.cluster_id_history(conn)
    assert len(seen) == 1
    assert [(h["old_natural_id"], h["new_natural_id"], h["change"]) for h in history] == [
        ("tc:gone", None, "gone"),
        ("tc:old-ai", "tc:ai", "successor"),
    ]
    with pytest.raises(ValueError):
        intents.clusters_of_kind(conn, "insight", viewer=Viewer.ADMIN)
    conn.rollback()


def test_the_cluster_intents_read_only_the_published_build(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    conn.execute(text("UPDATE corpus.cluster_builds SET state = 'retired'"))
    assert intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN) == []
    assert intents.clusters_of_topics(conn, "storyline", ["topic:ai"], viewer=Viewer.ADMIN) == []
    assert intents.cluster_id_history(conn) == []
    conn.rollback()


def test_derived_off_leaves_the_groupings_to_import_derived_which_sees_later_entities(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The cut-over's order: import_corpus with derived off, then the identity and GI imports
    write their entities, then import_derived publishes the groupings. A member that names an
    entity only those imports write is kept, not refused."""
    from sqlalchemy import insert

    from podcast_scraper.db.corpus_entities import entity_row
    from podcast_scraper.db.importers.corpus_items import import_derived
    from podcast_scraper.db.schema import entities

    _corpus(tmp_path)
    _groupings(tmp_path)
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, derived=False, unlisted="review")
    assert (report.groups, report.group_members, report.enrichment_outputs) == (0, 0, 0)
    assert _rows(conn, "SELECT count(*) FROM corpus.cluster_builds") == [(0,)]
    # As the identity or GI import would: the entity the topic clusters' file names.
    conn.execute(insert(entities).values(entity_row("topic:nowhere", "nowhere")))
    revision = "SELECT revision FROM corpus.corpus_revision"
    before = _rows(conn, revision)[0][0]
    derived = import_derived(conn, tmp_path)
    # What is served changed (groupings, flags): one bump, so the catalog token and the
    # projections' inputs see it (batch 3 item 43).
    assert _rows(conn, revision) == [(before + 1,)]
    assert (derived.items, derived.documents) == (0, 0)
    assert (derived.groups, derived.group_members) == (3, 5)
    assert not [r for r in derived.refused if "topic:nowhere" in r[1]]
    # With its row, the member's items are kept too.
    assert "topic:nowhere" in _member_items(conn, "tc:ai")
    assert ("tc:ai", "topic:nowhere") in _rows(
        conn,
        "SELECT i.natural_id, e.natural_id FROM corpus.cluster_members m"
        " JOIN corpus.cluster_ids i USING (cluster_id) JOIN corpus.entities e USING (entity_id)",
    )
    conn.rollback()


def test_a_second_import_writes_no_group_or_output_twice(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _groupings(tmp_path)
    _json(
        tmp_path,
        "enrichments/grounding_rate.json",
        _envelope("grounding_rate", {"corpus_rate": 0.9}),
    )
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    again = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (again.groups, again.group_members, again.enrichment_outputs) == (0, 0, 0)
    assert _rows(conn, "SELECT count(*) FROM corpus.clusters") == [(3,)]
    assert _rows(conn, "SELECT count(*) FROM corpus.enrichment_outputs") == [(1,)]
    conn.rollback()


def test_the_clustering_history_lines_become_events_with_their_kind(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    lines = [
        {"ts": 1791979247.5, "kind": "theme", "changes": {"gone": [{"id": "tc:q"}]}, "kept": 2},
        {"ts": 1791979300.0, "changes": {"created": [{"id": "thc:new"}]}, "active": 1},
        {"changes": {}},
    ]
    path = tmp_path / "enrichments" / "clustering_history.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    events = _rows(
        conn,
        "SELECT kind, changes->>'kept', changes->>'active', source FROM corpus.cluster_events"
        " ORDER BY at",
    )
    assert events == [
        ("theme", "2", None, "clustering_history.jsonl"),
        ("storyline", None, "1", "clustering_history.jsonl"),
    ]
    assert (
        "enrichments/clustering_history.jsonl:3",
        "the line names no time or no kind",
    ) in report.refused
    conn.rollback()


def test_an_insight_cluster_member_is_its_insight_row_and_one_with_no_row_is_refused(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    item_id = conn.execute(select(content_items.c.item_id)).scalar_one()
    document_id = conn.execute(select(documents.c.document_id)).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank,"
            " routing_tag, text_origin, text) VALUES ('insight:a', :i, :d, 'claim', 0, 'surface',"
            " 'authored', 'A claim.')"
        ),
        {"i": item_id, "d": document_id},
    )
    _json(
        tmp_path,
        "search/insight_clusters.json",
        {
            "clusters": [
                {
                    "cluster_id": "ic:a-claim",
                    "canonical_insight": "A claim.",
                    "member_count": 2,
                    "episode_count": 1,
                    "cross_episode": False,
                    "episode_ids": [_ITEM],
                    "members": [
                        {
                            "insight_id": "insight:a",
                            "similarity_to_centroid": 0.95,
                            "supporting_quotes": [],
                        },
                        {"insight_id": "insight:gone", "similarity_to_centroid": 0.9},
                        # A repeated member is one member (review of #2718, item 4).
                        {"insight_id": "insight:a", "similarity_to_centroid": 0.95},
                    ],
                }
            ]
        },
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.groups, report.group_members) == (1, 1)
    got = _rows(
        conn,
        "SELECT c.label, c.detail->>'cross_episode', i.natural_id FROM corpus.cluster_members m"
        " JOIN corpus.clusters c USING (build_id, cluster_id)"
        " JOIN corpus.insights i USING (insight_id)",
    )
    assert got == [("A claim.", "false", "insight:a")]
    counted = _rows(
        conn,
        "SELECT i.natural_id, c.member_count, count(m.insight_id) FROM corpus.clusters c"
        " JOIN corpus.cluster_ids i USING (cluster_id)"
        " JOIN corpus.cluster_members m USING (build_id, cluster_id)"
        " GROUP BY i.natural_id, c.member_count",
    )
    assert counted == [("ic:a-claim", 1, 1)]
    assert (
        "search/insight_clusters.json",
        "1 members name a insight the corpus has no row for, e.g. insight:gone",
    ) in report.refused
    conn.rollback()


def test_an_insight_cluster_with_no_member_row_is_not_written_and_is_refused_by_name(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Database's review R8: 429 insight clusters of snapshot-prod-20261128 name only insights the
    corpus has no row for, and were written with member_count 0. Such a cluster is no group: it is
    refused with its id and its missing members. A partial one keeps the members it has."""
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    item_id = conn.execute(select(content_items.c.item_id)).scalar_one()
    document_id = conn.execute(select(documents.c.document_id)).scalar_one()
    for n, natural_id in enumerate(("insight:a", "insight:b")):
        conn.execute(
            text(
                "INSERT INTO corpus.insights (natural_id, item_id, document_id, insight_type, rank,"
                " routing_tag, text_origin, text) VALUES (:n, :i, :d, 'claim', :r, 'surface',"
                " 'authored', 'A claim.')"
            ),
            {"n": natural_id, "i": item_id, "d": document_id, "r": n},
        )

    def cluster(natural_id: str, *members: str) -> dict[str, Any]:
        return {
            "cluster_id": natural_id,
            "canonical_insight": natural_id,
            "member_count": len(members),
            "members": [{"insight_id": m, "similarity_to_centroid": 0.9} for m in members],
        }

    _json(
        tmp_path,
        "search/insight_clusters.json",
        {
            "clusters": [
                cluster("ic:whole", "insight:a"),
                cluster("ic:empty", "insight:gone-2", "insight:gone-1"),
                cluster("ic:partial", "insight:b", "insight:gone-3"),
            ]
        },
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert (report.groups, report.group_members) == (2, 2)
    counted = _rows(
        conn,
        "SELECT i.natural_id, c.member_count, count(m.insight_id) FROM corpus.clusters c"
        " JOIN corpus.cluster_ids i USING (cluster_id)"
        " LEFT JOIN corpus.cluster_members m USING (build_id, cluster_id)"
        " WHERE c.kind = 'insight' GROUP BY i.natural_id, c.member_count ORDER BY 1",
    )
    assert counted == [("ic:partial", 1, 1), ("ic:whole", 1, 1)]
    assert _rows(conn, "SELECT 1 FROM corpus.cluster_ids WHERE natural_id = 'ic:empty'") == []
    refused = [r for rel, r in report.refused if rel == "search/insight_clusters.json"]
    assert refused == [
        "ic:empty has no member the corpus has a row for: insight:gone-2, insight:gone-1",
        "3 members name a insight the corpus has no row for, e.g. insight:gone-2",
    ]
    conn.rollback()


def test_enricher_outputs_are_written_per_corpus_entity_pair_and_item(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _json(
        tmp_path,
        "enrichments/grounding_rate.json",
        _envelope(
            "grounding_rate",
            {"corpus_rate": 0.98, "consensus": [{"person_a_id": "person:ann", "agree": 9}]},
        ),
    )
    _json(
        tmp_path,
        "enrichments/person_web.json",
        _envelope(
            "person_web",
            {
                "provider": "wikidata",
                "persons": [
                    {"person_id": "person:ann", "bio": "Ann writes."},
                    {"person_id": "person:nobody", "bio": "?"},
                ],
            },
        ),
    )
    _json(
        tmp_path,
        "enrichments/topic_similarity.json",
        _envelope(
            "topic_similarity",
            {
                "top_k": 7,
                "topics": [
                    {
                        "topic_id": "topic:ml",
                        "top_k": [{"topic_id": "topic:ai", "similarity": 0.6}],
                    },
                ],
            },
        ),
    )
    _json(
        tmp_path,
        "enrichments/topic_cooccurrence_corpus.json",
        _envelope(
            "topic_cooccurrence_corpus",
            {
                "episode_count": 1,
                "pairs": [
                    {
                        "topic_a_id": "topic:ml",
                        "topic_b_id": "topic:ai",
                        "episode_count": 1,
                        "lift": 2.5,
                        "pmi": 1.3,
                        "npmi": 0.4,
                    },
                ],
            },
        ),
    )
    _json(
        tmp_path,
        "enrichments/temporal_velocity.json",
        _envelope(
            "temporal_velocity",
            {
                "alpha": 3,
                "topics": [
                    {"topic_id": "topic:ai", "trend_score": 1.5, "total": 4},
                    {"topic_id": "topic:gone", "trend_score": 0.1, "total": 1},
                ],
            },
        ),
    )
    _json(
        tmp_path,
        "enrichments/topic_consensus.json",
        _envelope(
            "topic_consensus",
            {
                "consensus": [
                    {"person_a_id": "person:bob", "person_b_id": "person:ann", "agree": 2},
                    {"person_a_id": "person:bob", "person_b_id": "person:cy", "agree": 1},
                    {"person_a_id": "person:ann", "person_b_id": "person:cy", "agree": 3},
                ],
                "model": "nli",
            },
        ),
    )
    _json(tmp_path, "enrichments/topic_similarity.delta_cursor.json", {"x": 1})
    _json(tmp_path, "enrichments/broken.json", _envelope("broken", None, status="error"))
    _json(
        tmp_path,
        f"feeds/rss_example/{_RUN}/metadata/enrichments/0001 - One.insight_density.json",
        _envelope("insight_density", {"episode_id": _EP, "total_insights": 3}),
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    outputs = _rows(
        conn,
        "SELECT o.enricher_id, o.scope, i.natural_id, e.natural_id, o.output::text"
        " FROM corpus.enrichment_outputs o LEFT JOIN corpus.content_items i USING (item_id)"
        " LEFT JOIN corpus.entities e USING (entity_id) ORDER BY 1, 2",
    )
    consensus_text = conn.execute(
        text(
            "SELECT output::text FROM corpus.enrichment_outputs"
            " WHERE enricher_id = 'topic_consensus'"
        )
    ).scalar_one()
    assert outputs == [
        (
            "grounding_rate",
            "corpus",
            None,
            None,
            '{"consensus": [{"agree": 9, "person_a_id": "person:ann"}], "corpus_rate": 0.98}',
        ),
        ("insight_density", "episode", _EP, None, '{"episode_id": "ep-1", "total_insights": 3}'),
        ("person_web", "corpus", None, None, '{"provider": "wikidata"}'),
        (
            "person_web",
            "entity",
            None,
            "person:ann",
            '{"bio": "Ann writes."}',
        ),
        ("temporal_velocity", "corpus", None, None, '{"alpha": 3}'),
        (
            "temporal_velocity",
            "entity",
            None,
            "topic:ai",
            '{"total": 4, "trend_score": 1.5}',
        ),
        ("topic_consensus", "corpus", None, None, consensus_text),
        ("topic_cooccurrence_corpus", "corpus", None, None, '{"episode_count": 1}'),
    ]
    pairs = _rows(
        conn,
        "SELECT p.enricher_id, a.natural_id, b.natural_id, round(p.score::numeric, 1)::float8,"
        " p.detail->>'npmi'"
        " FROM corpus.entity_pairs p JOIN corpus.entities a ON a.entity_id = p.a"
        " JOIN corpus.entities b ON b.entity_id = p.b ORDER BY 1",
    )
    ai_first = (
        conn.execute(
            text(
                "SELECT natural_id FROM corpus.entities"
                " WHERE natural_id IN ('topic:ai', 'topic:ml')"
                " ORDER BY entity_id"
            )
        )
        .scalars()
        .first()
    )
    co_a, co_b = ("topic:ai", "topic:ml") if ai_first == "topic:ai" else ("topic:ml", "topic:ai")
    assert pairs == [
        ("topic_cooccurrence_corpus", co_a, co_b, 2.5, "0.4"),
    ]
    # topic_similarity.json is on disk above; its output is not imported (operator, 2026-11-30).
    assert _rows(conn, "SELECT enricher_id, state FROM corpus.enrichment_builds ORDER BY 1") == [
        ("grounding_rate", "published"),
        ("insight_density", "published"),
        ("person_web", "published"),
        ("temporal_velocity", "published"),
        ("topic_consensus", "published"),
        ("topic_cooccurrence_corpus", "published"),
    ]
    assert ("enrichments/broken.json", "status 'error'") in report.refused
    assert (
        "enrichments/person_web.json",
        "1 rows name an entity the corpus has no row for, e.g. person:nobody",
    ) in report.refused
    assert (
        "enrichments/temporal_velocity.json",
        "1 rows name an entity the corpus has no row for, e.g. topic:gone",
    ) in report.refused
    with _statements(conn) as seen:
        velocity = intents.entity_enrichments(conn, "temporal_velocity", ["topic:ai", "topic:ml"])
        consensus = intents.corpus_list_rows(conn, "topic_consensus", ["person:ann"])
    assert len(seen) == 2
    assert [(r["natural_id"], r["output"]["trend_score"]) for r in velocity] == [("topic:ai", 1.5)]
    with _statements(conn) as seen:
        every = intents.entity_enrichments(conn, "temporal_velocity", None)
    assert len(seen) == 1 and every == velocity
    assert intents.entity_enrichments(conn, "temporal_velocity", []) == []
    assert intents.entity_enrichments(conn, "no_such_enricher", None) == []
    assert [r["row"]["agree"] for r in consensus] == [2, 3]  # either side, in the file's order
    assert [
        r["row"]["agree"] for r in intents.corpus_list_rows(conn, "topic_consensus", ["person:cy"])
    ] == [1, 3]
    assert intents.corpus_list_rows(conn, "topic_consensus", []) == []
    assert intents.corpus_list_rows(conn, "topic_consensus", ["person:none"]) == []
    with pytest.raises(ValueError):
        intents.corpus_list_rows(conn, "person_web", ["person:ann"])
    conn.execute(text("UPDATE corpus.enrichment_builds SET state = 'retired'"))
    assert intents.corpus_list_rows(conn, "topic_consensus", ["person:ann"]) == []
    conn.rollback()


def test_an_episode_output_of_an_older_run_is_not_read(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    old = "run_20261001-000000"
    _write(tmp_path, old, "0001 - One", _episode(), "Hello.\n")
    _json(
        tmp_path,
        f"feeds/rss_example/{old}/metadata/enrichments/0001 - One.insight_density.json",
        _envelope("insight_density", {"episode_id": _EP, "total_insights": 1}),
    )
    report = import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert report.enrichment_outputs == 0
    assert _rows(conn, "SELECT count(*) FROM corpus.enrichment_builds") == [(0,)]
    conn.rollback()


def test_a_clustering_run_publishes_a_new_build_and_keeps_the_one_before(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    _groupings(tmp_path)
    history = tmp_path / "enrichments" / "clustering_history.jsonl"
    history.write_text(json.dumps({"ts": 1791979247.5, "kind": "theme", "changes": {}}) + "\n")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    tc_ai = _rows(conn, "SELECT cluster_id FROM corpus.cluster_ids WHERE natural_id = 'tc:ai'")
    for _ in range(3):
        written = publish_groupings(conn, read_groupings(tmp_path))
        assert written.build_id is not None
    builds = _rows(conn, "SELECT state FROM corpus.cluster_builds ORDER BY build_id")
    assert builds == [("retired",), ("published",)]
    assert (
        _rows(conn, "SELECT cluster_id FROM corpus.cluster_ids WHERE natural_id = 'tc:ai'") == tc_ai
    )
    published = _rows(
        conn,
        "SELECT count(*) FROM corpus.clusters c JOIN corpus.cluster_builds b USING (build_id)"
        " WHERE b.state = 'published'",
    )
    assert published == [(3,)]
    assert _rows(conn, "SELECT count(*) FROM corpus.cluster_events") == [(1,)]
    conn.rollback()


def test_an_enricher_run_publishes_only_its_own_build(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    _corpus(tmp_path)
    rate = tmp_path / "enrichments" / "grounding_rate.json"
    _json(tmp_path, "enrichments/grounding_rate.json", _envelope("grounding_rate", {"r": 1}))
    _json(tmp_path, "enrichments/topic_consensus.json", _envelope("topic_consensus", {"c": 1}))
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    rate.write_text(json.dumps(_envelope("grounding_rate", {"r": 2})), encoding="utf-8")
    publish_enrichments(conn, read_enrichments(tmp_path, []), "grounding_rate")
    assert publish_enrichments(conn, read_enrichments(tmp_path, []), "absent_enricher").builds == 0
    builds = _rows(
        conn, "SELECT enricher_id, state FROM corpus.enrichment_builds ORDER BY build_id"
    )
    assert builds == [
        ("grounding_rate", "retired"),
        ("topic_consensus", "published"),
        ("grounding_rate", "published"),
    ]
    outputs = _rows(
        conn,
        "SELECT o.enricher_id, o.output::text FROM corpus.enrichment_outputs o"
        " JOIN corpus.enrichment_builds b USING (build_id) WHERE b.state = 'published' ORDER BY 1",
    )
    assert outputs == [("grounding_rate", '{"r": 2}'), ("topic_consensus", '{"c": 1}')]
    conn.rollback()


def _revision(conn: Connection) -> int:  # noqa: F811
    return int(_rows(conn, "SELECT revision FROM corpus.corpus_revision WHERE id = 1")[0][0])


def test_a_publish_bumps_the_corpus_revision_and_one_that_publishes_nothing_does_not(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The catalog token and the graph's slices read the revision (DECISIONS rule 7): a publish
    changes what they serve, so a reader cached on the token must see it."""
    _corpus(tmp_path)
    _groupings(tmp_path)
    _json(tmp_path, "enrichments/grounding_rate.json", _envelope("grounding_rate", {"r": 1}))
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    before = _revision(conn)
    assert publish_groupings(conn, read_groupings(tmp_path)).build_id is not None
    assert _revision(conn) == before + 1
    publish_enrichments(conn, read_enrichments(tmp_path, []), "grounding_rate")
    assert _revision(conn) == before + 2
    assert publish_enrichments(conn, read_enrichments(tmp_path, []), "absent_enricher").builds == 0
    assert publish_groupings(conn, read_groupings(tmp_path / "empty")).build_id is None
    assert _revision(conn) == before + 2
    conn.rollback()


def _member_items(conn: Connection, natural_id: str) -> dict:  # noqa: F811
    kept = conn.execute(
        text(
            "SELECT c.detail->'member_items' FROM corpus.clusters c"
            " JOIN corpus.cluster_ids i USING (cluster_id) WHERE i.natural_id = :natural_id"
        ),
        {"natural_id": natural_id},
    ).scalar_one()
    return dict(kept)


def test_a_groups_member_items_keep_only_the_topics_its_member_rows_keep(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """One rule for a group's topics (plan row 20): ``topic:nowhere`` has no row, so it is no
    member row and its listed episodes are not kept in ``detail.member_items`` either (6 theme
    keys with no entity on the 11-29 rehearsal, check-corpus cluster_detail_ids)."""
    _corpus(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    assert set(_member_items(conn, "tc:ai")) == {"topic:ai", "topic:ml"}
    conn.rollback()


def test_a_groups_member_count_is_the_members_written_not_the_files_count(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """``tc:ai``'s file says 3 and lists ``topic:nowhere``, which has no row; an insight cluster
    lists one insight twice (29 such clusters on snapshot-prod-20261129). A served count must be
    the members a reader can list: 4,371 groups of drill 0059 said otherwise."""
    _corpus(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    counts = _rows(
        conn,
        "SELECT i.natural_id, c.member_count,"
        " (SELECT count(*) FROM corpus.cluster_members m"
        "  WHERE m.build_id = c.build_id AND m.cluster_id = c.cluster_id)"
        " FROM corpus.clusters c JOIN corpus.cluster_ids i USING (cluster_id)"
        " ORDER BY 1",
    )
    # A super-theme has no member rows; it states 0, so the column always holds the count
    # (8 super-themes stated NULL on the 11-29 rehearsal, plan row 20).
    assert counts == [("sth:tech", 0, 0), ("tc:ai", 2, 2), ("thc:machines", 2, 2)]
    conn.rollback()


def test_groups_are_read_in_their_files_order_not_by_id(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The order is the clustering's ranking (a storyline's first-match sibling pick reads it):
    two themes listed z before a come back z before a."""
    _corpus(tmp_path)
    _json(
        tmp_path,
        "search/topic_clusters.json",
        {
            "schema_version": "3",
            "cluster_count": 2,
            "clusters": [
                {"graph_compound_parent_id": "tc:zeta", "canonical_label": "z", "members": []},
                {"graph_compound_parent_id": "tc:alpha", "canonical_label": "a", "members": []},
            ],
        },
    )
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    # Memberless themes are not served (plan row 30 M4); the stored read keeps the file's order.
    got = [
        c["natural_id"]
        for c in intents._clusters(conn, "theme", None, shown=False, viewer=Viewer.ADMIN)
    ]
    assert got == ["tc:zeta", "tc:alpha"]
    conn.rollback()


def test_a_clusters_members_are_served_in_the_files_order_not_by_id(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The members listed against id order in both files: the theme and the storyline serve them
    in the file's order (``cluster_members.position``, corpus_0026), each at its index in the
    file's list (a member with no row keeps its index; none takes it)."""
    _corpus(tmp_path)
    _second_episode(tmp_path)
    _groupings(tmp_path)
    for rel, inner in (
        ("search/topic_clusters.json", False),
        ("enrichments/topic_theme_clusters.json", True),
    ):
        path = tmp_path / rel
        doc = json.loads(path.read_text(encoding="utf-8"))
        holder = doc["data"] if inner else doc
        for cluster in holder["clusters"]:
            cluster["members"] = list(reversed(cluster["members"]))
        path.write_text(json.dumps(doc), encoding="utf-8")
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    (theme,) = intents.clusters_of_kind(conn, "theme", viewer=Viewer.ADMIN)
    (storyline,) = intents.clusters_of_kind(conn, "storyline", viewer=Viewer.ADMIN)
    assert [m["topic_id"] for m in theme["members"]] == ["topic:ml", "topic:ai"]
    assert [m["topic_id"] for m in storyline["members"]] == ["topic:ml", "topic:ai"]
    assert _rows(
        conn,
        "SELECT i.natural_id, e.natural_id, m.position FROM corpus.cluster_members m"
        " JOIN corpus.cluster_ids i USING (cluster_id)"
        " JOIN corpus.entities e ON e.entity_id = m.entity_id ORDER BY 1, 3",
    ) == [
        ("tc:ai", "topic:ml", 1),
        ("tc:ai", "topic:ai", 2),
        ("thc:machines", "topic:ml", 0),
        ("thc:machines", "topic:ai", 1),
    ]


def test_a_groupings_files_envelope_is_kept_in_its_builds_stats(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """The storyline file's enricher envelope (status, version, time; not its data) is kept in the
    build's stats, which /enrichment/stats judges the enricher by served from rows; the themes
    file, a bare document, keeps none."""
    _corpus(tmp_path)
    _groupings(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    meta = intents.cluster_build_meta(conn, "storyline")
    assert meta is not None
    assert meta["stats"]["envelope"] == {
        k: v for k, v in _envelope("topic_theme_clusters", None).items() if k != "data"
    }
    theme = intents.cluster_build_meta(conn, "theme")
    assert theme is not None and "envelope" not in theme["stats"]


def _payloads(root: Path) -> dict[str, Any]:
    return {
        rel: json.loads((root / rel).read_text(encoding="utf-8"))
        for rel in (THEMES, STORYLINES, INSIGHT_CLUSTERS)
        if (root / rel).is_file()
    }


def _published_groups(conn: Connection) -> list[tuple[Any, ...]]:  # noqa: F811
    return _rows(
        conn,
        "SELECT i.natural_id, c.kind, c.label, count(m.*) FROM corpus.clusters c"
        " JOIN corpus.cluster_builds b USING (build_id)"
        " JOIN corpus.cluster_ids i USING (cluster_id)"
        " LEFT JOIN corpus.cluster_members m ON m.build_id = c.build_id"
        " AND m.cluster_id = c.cluster_id"
        " WHERE b.state = 'published' GROUP BY 1, 2, 3 ORDER BY 1",
    )


def test_the_groupings_publish_from_payloads_as_from_the_files(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """Plan row 24 (6): a clustering run hands its documents, keyed as the files are; the publish
    reads no file. The files' reader is import-corpus's adapter, and gives the same build."""
    corpus, files = tmp_path / "corpus", tmp_path / "files"
    _corpus(corpus)
    import_corpus(conn, corpus, registry=_REGISTRY, unlisted="review")
    _groupings(files)
    line = {"ts": 1791979247.5, "kind": "theme", "changes": {}}
    written = publish_groupings(
        conn, Groupings(payloads=_payloads(files), history={HISTORY[1]: [line]})
    )
    assert written.build_id is not None
    # The fixture's one member with no topic row, refused as from the file.
    assert [rel for rel, _ in written.refused] == [THEMES]
    assert not (corpus / "search").exists() and not (corpus / "enrichments").exists()
    from_payloads = _published_groups(conn)
    assert len(from_payloads) == 3
    assert _rows(conn, "SELECT count(*) FROM corpus.cluster_events") == [(1,)]
    publish_groupings(conn, read_groupings(files))
    assert _published_groups(conn) == from_payloads
    conn.rollback()


def test_an_enricher_publishes_from_its_envelopes_keyed_as_the_files(
    conn: Connection, tmp_path: Path  # noqa: F811
) -> None:
    """A corpus envelope is keyed ``enrichments/<file>``; an episode's sits in its metadata
    directory's ``enrichments/``. A failed envelope is refused and listed, as from a file."""
    _corpus(tmp_path)
    import_corpus(conn, tmp_path, registry=_REGISTRY, unlisted="review")
    episode = f"feeds/rss_example/{_RUN}/metadata/enrichments/0001 - One.grounding_rate.json"
    outputs = EnricherOutputs(
        envelopes={
            "enrichments/grounding_rate.json": _envelope("grounding_rate", {"r": 3}),
            episode: _envelope("grounding_rate", {"episode_id": _EP, "r": 4}),
            "enrichments/topic_consensus.json": _envelope("topic_consensus", {"c": 1}, "failed"),
        }
    )
    written = publish_enrichments(conn, outputs, "grounding_rate")
    assert written.builds == 1
    assert written.refused == [("enrichments/topic_consensus.json", "status 'failed'")]
    assert not (tmp_path / "enrichments").exists()
    outputs_rows = _rows(
        conn,
        "SELECT o.scope, o.item_id IS NOT NULL, o.output::text FROM corpus.enrichment_outputs o"
        " JOIN corpus.enrichment_builds b USING (build_id)"
        " WHERE b.state = 'published' AND o.enricher_id = 'grounding_rate' ORDER BY 1",
    )
    assert outputs_rows == [
        ("corpus", False, '{"r": 3}'),
        ("episode", True, '{"r": 4, "episode_id": "ep-1"}'),
    ]
    conn.rollback()
