"""0096: each insight keeps its best 2 ABOUT edges at a cosine of 0.25 or more, the cosine as the
edge's confidence, and loses the rest (Common #222; record ``docs/changes/0096_about_edges_ranked.md``).

The cosine is the one between the insight's stored vector and the topic's stored ``kg_topic``
vector. An insight with no stored vector, or an edge to a topic with none, is left as it is.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import pytest
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper.config_constants import DEFAULT_EMBEDDING_MODEL
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.embeddings import text_hash
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    embeddings,
    entities,
    insight_mentions,
    insights,
    item_nodes,
    migration_receipts,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.upgrade.migrations import m0096_about_edges_ranked as m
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

PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
#: Topic name: its stored kg_topic vector (None: the item stored none). Against [1, 0]: cosines.
TOPICS: Dict[str, Any] = {
    "t1": [2.0, 0.0],  # 1.0 (not unit length: the cosine, not the dot)
    "t2": [0.8, 0.6],  # 0.8
    "t3": [0.6, 0.8],  # 0.6
    "t4": [0.0, 1.0],  # 0.0
    "t5": [-1.0, 0.0],  # -1.0
    "t6": [0.2, 0.9798],  # about 0.2, under the floor
    "t7": None,
}
#: Insight: (stored vector or None, {topic: stored confidence}).
INSIGHTS: Dict[str, Any] = {
    "best": ([1.0, 0.0], {"t1": None, "t2": 0.5, "t3": None, "t4": 0.1}),
    "under": ([1.0, 0.0], {"t4": 0.4, "t5": None, "t6": 0.9}),
    "novec": (None, {"t1": None, "t2": 0.3, "t4": 0.2}),
    "notopicvec": ([1.0, 0.0], {"t1": None, "t7": None, "t4": None}),
    "ok": ([1.0, 0.0], {"t2": None}),
    "spaced": ([1.0, 0.0], {"t1": None, "t2": None, "t4": None}),
}
#: Insights whose stored text has whitespace around it; their vector and hash are of the stripped text.
PADDED = {"spaced": "insight spaced "}
FLOOR = 0.25
#: A topic's description in its item's KG node; the others have a label alone.
DESCRIPTIONS = {"t2": "second"}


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


def _topic_props(name: str) -> Dict[str, str]:
    return {
        "label": name,
        **({"description": DESCRIPTIONS[name]} if name in DESCRIPTIONS else {}),
    }


def _topic_text(name: str) -> str:
    """The text the index embeds for the topic's node: its label, then its description."""
    return " ".join(_topic_props(name).values())


def _vector(c: Any, kind: str, object_id: str, vec: Sequence[float], text: str) -> None:
    c.execute(
        insert(embeddings).values(
            kind=kind,
            object_id=object_id,
            model=DEFAULT_EMBEDDING_MODEL,
            text_hash=text_hash(text),
            dims=len(vec),
            vector=list(vec),
        )
    )


def _world(
    engine: Engine,
    only: Sequence[str] = tuple(INSIGHTS),
    *,
    topics: Dict[str, Any] = TOPICS,
    insight_specs: Dict[str, Any] = INSIGHTS,
) -> None:
    with engine.begin() as c:
        source = ensure_source(
            c,
            {
                "feed": {
                    "feed_id": generate_feed_id("https://b.example/f.xml"),
                    "title": "Show",
                }
            },
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id="ep96",
                slug="ep96-slug",
                source_id=source,
                external_item_id="ext-96",
                content_type="podcast_episode",
                title="Episode 96",
                published_at=PUBLISHED,
            )
            .returning(content_items.c.item_id)
        ).scalar_one()
        doc = c.execute(
            insert(documents)
            .values(
                item_id=item,
                kind="transcript",
                variant="adfree",
                version=1,
                change_kind="created",
                body_sha256="0" * 64,
            )
            .returning(documents.c.document_id)
        ).scalar_one()
        topic_ids: Dict[str, int] = {}
        for position, (name, vec) in enumerate(topics.items()):
            eid = c.execute(
                insert(entities)
                .values(
                    natural_id=f"topic:{name}",
                    type="topic",
                    label=name,
                    normalized_label=name,
                    canonical_id=0,
                )
                .returning(entities.c.entity_id)
            ).scalar_one()
            c.execute(entities.update().where(entities.c.entity_id == eid).values(canonical_id=eid))
            topic_ids[name] = eid
            c.execute(
                insert(item_nodes).values(
                    item_id=item,
                    entity_id=eid,
                    position=position,
                    props=_topic_props(name),
                )
            )
            if vec is not None:
                _vector(c, "kg_topic", f"ep96#topic:{name}", vec, _topic_text(name))
        for rank, name in enumerate(only):
            vec, edges = insight_specs[name]
            insight_id = c.execute(
                insert(insights)
                .values(
                    natural_id=f"insight:{name}",
                    item_id=item,
                    document_id=doc,
                    insight_type="claim",
                    rank=rank,
                    routing_tag="surface",
                    grounded=True,
                    text_origin="authored",
                    text=PADDED.get(name, f"insight {name}"),
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
            if vec is not None:
                _vector(c, "insight", f"insight:{name}", vec, f"insight {name}")
            for topic, confidence in edges.items():
                c.execute(
                    insert(insight_mentions).values(
                        insight_id=insight_id,
                        entity_id=topic_ids[topic],
                        kind="ABOUT",
                        item_id=item,
                        rank=rank,
                        confidence=confidence,
                    )
                )


def _edges(engine: Engine) -> Dict[str, Dict[str, Any]]:
    with engine.connect() as c:
        rows = c.execute(
            select(insights.c.natural_id, entities.c.label, insight_mentions.c.confidence)
            .select_from(
                insight_mentions.join(
                    insights, insights.c.insight_id == insight_mentions.c.insight_id
                ).join(entities, entities.c.entity_id == insight_mentions.c.entity_id)
            )
            .where(insight_mentions.c.kind == "ABOUT")
        ).all()
    out: Dict[str, Dict[str, Any]] = {n: {} for n in INSIGHTS}
    for r in rows:
        out[r.natural_id.split(":", 1)[1]][r.label] = r.confidence
    return out


def _receipts(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(func.count()).select_from(migration_receipts)).scalar_one())


def test_the_best_two_at_the_floor_are_kept_with_their_cosine(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    run_migration(migrator, m.AboutEdgesRankedMigration())
    best = _edges(engine)["best"]
    assert set(best) == {"t1", "t2"}
    assert best["t1"] == pytest.approx(1.0, abs=1e-6)
    assert best["t2"] == pytest.approx(0.8, abs=1e-6)


def test_edges_under_the_floor_are_removed_and_the_insight_keeps_none(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert _edges(engine)["under"] == {}
    with engine.connect() as c:
        assert c.execute(select(func.count()).select_from(insights)).scalar_one() == len(INSIGHTS)
    assert out.result["counts"]["emptied"] == 1


def test_an_insight_without_a_vector_is_untouched_and_counted(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    before = _edges(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    after = _edges(engine)
    assert after["novec"] == before["novec"] and len(after["novec"]) == 3
    counts = out.result["counts"]
    assert counts["no_vector"] == 1


def test_an_edge_to_a_topic_without_a_vector_leaves_its_insight_untouched(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    before = _edges(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert _edges(engine)["notopicvec"] == before["notopicvec"]
    assert out.result["counts"]["topic_vector_missing"] == 1


def test_rows_that_already_follow_the_rule_are_not_written(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine, only=["ok"])
    with engine.begin() as c:
        c.execute(insight_mentions.update().values(confidence=np.float32(0.8)))
    receipts = _receipts(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert out.receipts == 0 and _receipts(engine) == receipts


def test_a_second_apply_is_refused_and_writes_nothing(engine: Engine, migrator: Engine) -> None:
    _world(engine)
    run_migration(migrator, m.AboutEdgesRankedMigration())
    after, receipts = _edges(engine), _receipts(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        run_migration(migrator, m.AboutEdgesRankedMigration())
    assert _edges(engine) == after and _receipts(engine) == receipts


def test_undo_restores_every_edge_and_confidence_byte_for_byte(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)

    def snapshot() -> List[Tuple[Any, ...]]:
        with engine.connect() as c:
            return [
                tuple(r)
                for r in c.execute(
                    select(insight_mentions).order_by(
                        insight_mentions.c.insight_id, insight_mentions.c.entity_id
                    )
                ).all()
            ]

    before = snapshot()
    run_migration(migrator, m.AboutEdgesRankedMigration())
    assert snapshot() != before
    undo_migration(migrator, m.MIGRATION_ID)
    assert snapshot() == before


def test_verify_fails_on_a_third_edge_an_under_floor_edge_or_a_wrong_confidence(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    run_migration(migrator, m.AboutEdgesRankedMigration())
    check = m.AboutEdgesRankedMigration()
    with engine.connect() as c:
        assert check.verify_rows(c)[0]
    with engine.begin() as c:
        ids = {
            r.label: r.entity_id for r in c.execute(select(entities.c.label, entities.c.entity_id))
        }
        best = c.execute(
            select(insights.c.insight_id, insights.c.item_id).where(
                insights.c.natural_id == "insight:best"
            )
        ).one()
        c.execute(
            insert(insight_mentions).values(
                insight_id=best.insight_id,
                entity_id=ids["t3"],
                kind="ABOUT",
                item_id=best.item_id,
                rank=0,
                confidence=0.6,
            )
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and "more than 2" in message
    with engine.begin() as c:
        c.execute(
            insight_mentions.delete().where(
                (insight_mentions.c.insight_id == best.insight_id)
                & (insight_mentions.c.entity_id == ids["t3"])
            )
        )
        c.execute(
            insert(insight_mentions)
            .values(
                insight_id=best.insight_id,
                entity_id=ids["t4"],
                kind="ABOUT",
                item_id=best.item_id,
                rank=0,
                confidence=0.0,
            )
            .prefix_with("")
        )
        c.execute(
            insight_mentions.delete().where(
                (insight_mentions.c.insight_id == best.insight_id)
                & (insight_mentions.c.entity_id == ids["t2"])
            )
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and "under the floor" in message
    with engine.begin() as c:
        c.execute(
            insight_mentions.delete().where(
                (insight_mentions.c.insight_id == best.insight_id)
                & (insight_mentions.c.entity_id == ids["t4"])
            )
        )
        c.execute(
            insight_mentions.update()
            .where(
                (insight_mentions.c.insight_id == best.insight_id)
                & (insight_mentions.c.entity_id == ids["t1"])
            )
            .values(confidence=0.5)
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and "confidence" in message


def _common_rank(
    insight_vecs: List[List[float]],
    topic_specs: List[Tuple[str, List[float]]],
    top_k: int,
    floor: float,
) -> List[List[Tuple[str, float]]]:
    """Common's ``rank_about_edges`` (stages/gi/about_edges.py:81-128 at Common 72e9bf70), with
    the encoder's output given: normalised, one matmul, the
    floor on the float, a stable sort descending, the first ``top_k``."""
    topic_ids = [tid for tid, _ in topic_specs]

    def unit(v: List[float]) -> Any:
        a = np.asarray(v, dtype=np.float32)
        return a / np.linalg.norm(a)

    emb_i = np.stack([unit(v) for v in insight_vecs])
    emb_t = np.stack([unit(v) for _, v in topic_specs])
    sim = np.asarray(emb_i) @ np.asarray(emb_t).T
    results: List[List[Tuple[str, float]]] = []
    for row in sim:
        scored = [(topic_ids[j], float(row[j])) for j in range(len(row)) if float(row[j]) >= floor]
        scored.sort(key=lambda p: p[1], reverse=True)
        results.append(scored[:top_k])
    return results


def test_the_ranking_equals_commons_on_shared_fixtures() -> None:
    rng = np.random.default_rng(96)
    topics = [(f"t{i}", list(rng.normal(size=16))) for i in range(9)]
    vecs = [list(rng.normal(size=16)) for _ in range(40)]
    seen = []
    for top_k, floor in ((2, 0.25), (3, 0.0), (1, 0.5), (2, 0.99)):
        want = _common_rank(vecs, topics, top_k, floor)
        seen.append(want)
        got = [m.rank_about(v, topics, top_k=top_k, floor=floor) for v in vecs]
        # The same topics in the same order; the cosines differ by float32 rounding at most
        # (Common takes one matmul over all its insights, this one a row per insight).
        assert [[t for t, _ in r] for r in got] == [[t for t, _ in r] for r in want]
        for g, w in zip(got, want):
            assert [c for _, c in g] == pytest.approx([c for _, c in w], abs=1e-6)
    assert all(any(w) for w in seen[:3]) and not any(any(w) for w in seen[3])


def test_a_tie_keeps_the_topic_listed_first() -> None:
    # Exact ties only: float32 rounding can order two equal vectors either way in Common too.
    assert m.rank_about([1.0, 0.0], [("a", [1.0, 0.0]), ("b", [1.0, 0.0]), ("c", [0.0, 1.0])]) == [
        ("a", 1.0),
        ("b", 1.0),
    ]


def _unit32(v: Sequence[float]) -> Any:
    a = np.asarray(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def _encoder_like() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """10 topics of 384 float32 values and 8 insights, each a blend of 3 of them plus noise: the
    shape of a real encoder's output, where float32 rounding differs between a matmul and a dot.
    """
    rng = np.random.default_rng(96)
    topics = {f"t{i}": rng.normal(size=384).astype(np.float32).tolist() for i in range(10)}
    specs: Dict[str, Any] = {}
    for k in range(8):
        blend = sum(
            w * np.asarray(topics[f"t{(k + j) % 10}"]) for j, w in enumerate((1.0, 0.8, 0.5))
        )
        vec = (blend + 0.3 * rng.normal(size=384)).astype(np.float32).tolist()
        specs[f"i{k}"] = (vec, {name: None for name in topics})
    return topics, specs


def test_verify_passes_and_confidence_is_the_per_pair_dot_on_encoder_like_vectors(
    engine: Engine, migrator: Engine
) -> None:
    topics, specs = _encoder_like()
    _world(engine, only=list(specs), topics=topics, insight_specs=specs)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert out.result["counts"]["kept"] >= 8
    with engine.connect() as c:
        ok, message = m.AboutEdgesRankedMigration().verify_rows(c)
        kept = c.execute(
            select(insights.c.natural_id, entities.c.label, insight_mentions.c.confidence)
            .select_from(
                insight_mentions.join(
                    insights, insights.c.insight_id == insight_mentions.c.insight_id
                ).join(entities, entities.c.entity_id == insight_mentions.c.entity_id)
            )
            .where(insight_mentions.c.kind == "ABOUT")
        ).all()
    assert ok, message
    for r in kept:
        vec = specs[r.natural_id.split(":", 1)[1]][0]
        want = np.float32(np.dot(_unit32(vec), _unit32(topics[r.label])))
        assert np.float32(r.confidence) == want


def test_a_pairs_cosine_does_not_depend_on_the_other_topics_stacked_with_it() -> None:
    topics, specs = _encoder_like()
    listed = [(name, vec) for name, vec in topics.items()]
    for vec, _ in specs.values():
        together = dict(m.rank_about(vec, listed, top_k=10, floor=-1.0))
        for name, topic_vec in listed:
            assert m.rank_about(vec, [(name, topic_vec)], top_k=1, floor=-1.0) == [
                (name, together[name])
            ]


def test_an_insight_whose_text_changed_since_its_vector_is_untouched_and_counted(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine, only=["best"])
    with engine.begin() as c:
        c.execute(insights.update().values(text="insight best, reworded"))
    before = _edges(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert _edges(engine) == before
    assert out.result["counts"]["no_vector"] == 1 and out.receipts == 0


def test_an_edge_to_a_topic_whose_node_text_changed_leaves_its_insight_untouched(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine, only=["best"])
    with engine.begin() as c:
        c.execute(
            item_nodes.update()
            .where(
                item_nodes.c.entity_id
                == select(entities.c.entity_id).where(entities.c.label == "t2").scalar_subquery()
            )
            .values(props={"label": "t2", "description": "reworded"})
        )
    before = _edges(engine)
    out = run_migration(migrator, m.AboutEdgesRankedMigration())
    assert _edges(engine) == before
    assert out.result["counts"]["topic_vector_missing"] == 1 and out.receipts == 0


def test_an_insights_text_is_hashed_stripped_as_the_index_embeds_it(
    engine: Engine, migrator: Engine
) -> None:
    _world(engine)
    run_migration(migrator, m.AboutEdgesRankedMigration())
    spaced = _edges(engine)["spaced"]
    assert set(spaced) == {"t1", "t2"}


def test_a_cosine_exactly_at_the_floor_is_kept() -> None:
    insight = [1.0] + [0.0] * 15
    # Sixteen 0.25s have norm 1 exactly in float32, so the cosine is exactly 0.25.
    assert m.rank_about(insight, [("at", [0.25] * 16)]) == [("at", 0.25)]
