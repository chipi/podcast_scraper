"""0089: each ``insight_support`` row takes the score GI wrote on its ``SUPPORTED_BY`` edge, from the
GI files stored beside the corpus (batch 4 item A7; record ``docs/changes/0089_insight_support_nli_score.md``).

An edge maps to a row by ``insights.natural_id`` (its ``from``) and ``evidence.natural_id`` (its
``to``); both are unique, so an edge maps to one row or none. When a 4.0 and a 3.1 file both
match a row, the 4.0 file's score wins. Every edge not written is listed by hashed id and cause."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.engine import Engine

from podcast_scraper.db import intents
from podcast_scraper.db.corpus_writer import ensure_source
from podcast_scraper.db.schema import (
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    evidence,
    insight_support,
    insights,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.upgrade.migrations import m0089_insight_support_nli_score as m
from podcast_scraper.upgrade.rows import migrator_engine, RowsRefused, run_migration, undo_migration
from podcast_scraper.workflow.metadata_generation import generate_feed_id
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

PUBLISHED = dt.datetime(2026, 3, 1, 12, 0, tzinfo=dt.timezone.utc)
#: (insight, quote) support rows of the one episode.
SUPPORT = [("a", "qa1"), ("a", "qa2"), ("b", "qb1"), ("c", "qc1")]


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
def world(engine: Engine) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """One served episode with insights a, b, c and the support rows of :data:`SUPPORT`; insight
    ``a`` holds a ``grounding_confidence`` of 0.9."""
    out: Dict[Tuple[str, str], Tuple[int, int]] = {}
    with engine.begin() as c:
        source = ensure_source(
            c, {"feed": {"feed_id": generate_feed_id("https://b.example/f.xml"), "title": "Show"}}
        )
        item = c.execute(
            insert(content_items)
            .values(
                natural_id="ep89",
                slug="ep89-slug",
                source_id=source,
                external_item_id="ext-89",
                content_type="podcast_episode",
                title="Episode 89",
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
        ids: Dict[str, int] = {}
        for rank, name in enumerate("abc"):
            ids[name] = c.execute(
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
                    text=f"insight {name}",
                    grounding_confidence=0.9 if name == "a" else None,
                )
                .returning(insights.c.insight_id)
            ).scalar_one()
        for ord_, (name, quote) in enumerate(SUPPORT):
            ev = c.execute(
                insert(evidence)
                .values(
                    natural_id=f"quote:{quote}",
                    item_id=item,
                    document_id=doc,
                    start_seq=0,
                    start_offset=0,
                    end_seq=0,
                    end_offset=5,
                    text=f"quote {quote}",
                )
                .returning(evidence.c.evidence_id)
            ).scalar_one()
            c.execute(
                insert(insight_support).values(insight_id=ids[name], evidence_id=ev, ord=ord_)
            )
            out[(name, quote)] = (ids[name], ev)
    return out


def _gi(root: Path, name: str, version: str, edges: List[Tuple[str, str, Any]]) -> None:
    path = root / "feeds" / "f" / "run_1" / "metadata" / f"{name}.gi.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    body: Dict[str, Any] = {
        "schema_version": version,
        "nodes": [],
        "edges": [
            {
                "type": "SUPPORTED_BY",
                "from": f"insight:{i}",
                "to": f"quote:{q}",
                **({"properties": {"nli_score": s}} if s is not None else {}),
            }
            for i, q, s in edges
        ]
        + [{"type": "SPOKEN_BY", "from": "quote:qa1", "to": "person:x"}],
    }
    path.write_text(json.dumps(body))


def _scores(engine: Engine) -> Dict[Tuple[int, int], Any]:
    with engine.connect() as c:
        rows = c.execute(
            select(
                insight_support.c.insight_id,
                insight_support.c.evidence_id,
                insight_support.c.nli_score,
            )
        ).all()
    return {(r.insight_id, r.evidence_id): r.nli_score for r in rows}


def _support_rest(engine: Engine) -> List[Tuple[int, int, int]]:
    with engine.connect() as c:
        rows = c.execute(
            select(
                insight_support.c.insight_id, insight_support.c.evidence_id, insight_support.c.ord
            ).order_by(insight_support.c.insight_id, insight_support.c.evidence_id)
        ).all()
    return [tuple(r) for r in rows]


def _confidence(engine: Engine) -> List[Any]:
    with engine.connect() as c:
        return list(
            c.execute(
                select(insights.c.grounding_confidence).order_by(insights.c.insight_id)
            ).scalars()
        )


def _run(migrator: Engine, root: Path, **kw: Any) -> Any:
    return run_migration(
        migrator, m.InsightSupportNliScoreMigration(), options={"corpus_dir": str(root)}, **kw
    )


def test_an_edge_that_maps_to_one_row_writes_its_score(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9), ("a", "qa2", 0.25), ("b", "qb1", 0.5)])
    rest, confidence = _support_rest(engine), _confidence(engine)
    out = _run(migrator, tmp_path)
    assert out.result["verify"]["ok"], out.result["verify"]
    scores = _scores(engine)
    assert scores[world[("a", "qa1")]] == pytest.approx(0.9)
    assert scores[world[("a", "qa2")]] == pytest.approx(0.25)
    assert scores[world[("b", "qb1")]] == pytest.approx(0.5)
    assert scores[world[("c", "qc1")]] is None
    counts = out.result["counts"]
    assert counts["rows_written"] == 3 and counts["edges_mapped"] == 3
    assert counts["agree"] == 1 and counts["disagree"] == 0
    assert _support_rest(engine) == rest and _confidence(engine) == confidence


def test_an_edge_with_no_row_or_many_is_listed_and_not_written(
    engine: Engine,
    migrator: Engine,
    world: Dict[Tuple[str, str], Tuple[int, int]],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """No insight row, and an insight row with no support row for that quote. "Many" cannot
    happen: both natural ids are unique, so an edge names one row or none (``many_rows`` 0)."""
    _gi(
        tmp_path,
        "ep89",
        "4.0",
        [("a", "qa1", 0.9), ("gone", "qa1", 0.8), ("b", "qc1", 0.7), ("c", "qc1", None)],
    )
    caplog.set_level("INFO")
    out = _run(migrator, tmp_path)
    counts = out.result["counts"]
    assert counts["no_insight_row"] == 1 and counts["no_support_row"] == 1
    assert counts["many_rows"] == 0 and counts["unscored"] == 1
    assert counts["rows_written"] == 1
    listed = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("0089 not written")
    ]
    assert sorted(line.rsplit(" ", 1)[1] for line in listed) == [
        "no_insight_row",
        "no_support_row",
        "unscored",
    ]
    assert all("insight:" not in line and "quote:" not in line for line in listed)
    scores = _scores(engine)
    assert scores[world[("b", "qb1")]] is None and scores[world[("c", "qc1")]] is None


def test_the_current_file_wins_when_two_files_match_a_row(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9)])
    _gi(tmp_path, "ep89_old", "3.1", [("a", "qa1", 0.4), ("b", "qb1", 0.6)])
    out = _run(migrator, tmp_path)
    scores = _scores(engine)
    assert scores[world[("a", "qa1")]] == pytest.approx(0.9)
    assert scores[world[("b", "qb1")]] == pytest.approx(0.6)
    counts = out.result["counts"]
    assert counts["both_files"] == 1 and counts["both_files_differ"] == 1
    assert counts["rows_written"] == 2


def test_verify_refuses_a_row_whose_score_is_not_its_edges(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9), ("b", "qb1", 0.5)])
    _run(migrator, tmp_path)
    check = m.InsightSupportNliScoreMigration(corpus_dir=tmp_path)
    with engine.connect() as c:
        assert check.verify_rows(c)[0]
    insight_id, evidence_id = world[("b", "qb1")]
    with engine.begin() as c:
        c.execute(
            insight_support.update()
            .where(
                insight_support.c.insight_id == insight_id,
                insight_support.c.evidence_id == evidence_id,
            )
            .values(nli_score=0.1)
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and message.startswith("1 support row(s) do not hold their edge's score")
    insight_id, evidence_id = world[("c", "qc1")]
    with engine.begin() as c:
        c.execute(
            insight_support.update()
            .where(
                insight_support.c.insight_id == insight_id,
                insight_support.c.evidence_id == evidence_id,
            )
            .values(nli_score=0.3)
        )
    with engine.connect() as c:
        ok, message = check.verify_rows(c)
    assert ok is False and "2 support row(s)" in message


def test_undo_restores_null(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9), ("a", "qa2", 0.25), ("b", "qb1", 0.5)])
    rest = _support_rest(engine)
    out = _run(migrator, tmp_path)
    assert out.receipts == 3
    undo_migration(migrator, m.MIGRATION_ID)
    assert set(_scores(engine).values()) == {None}
    assert _support_rest(engine) == rest


def test_a_dry_run_writes_nothing_and_a_second_apply_is_refused(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9)])
    dry = _run(migrator, tmp_path, dry_run=True)
    assert dry.result["counts"]["rows_written"] == 1
    assert set(_scores(engine).values()) == {None}
    _run(migrator, tmp_path)
    after = _scores(engine)
    with pytest.raises(RowsRefused, match="applied already"):
        _run(migrator, tmp_path)
    assert _scores(engine) == after


def test_no_corpus_dir_is_refused(engine: Engine, migrator: Engine, world: Any) -> None:
    with pytest.raises(ValueError, match="--corpus-dir PATH"):
        run_migration(migrator, m.InsightSupportNliScoreMigration(), options={})
    assert set(_scores(engine).values()) == {None}


def test_the_artifact_served_from_rows_is_unchanged_by_the_score(
    engine: Engine, migrator: Engine, world: Dict[Tuple[str, str], Tuple[int, int]], tmp_path: Path
) -> None:
    """No read path serves the score: the served insight rows (what the GI file from rows is built
    from) are equal before and after the backfill."""
    from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows

    with engine.connect() as c:
        item = c.execute(text("select item_id from corpus.content_items")).scalar_one()
        before = intents.item_insights(c, [item], viewer=Viewer.ADMIN)
        gi_before = gi_artifacts_from_rows(c, [item], viewer=Viewer.ADMIN)
    _gi(tmp_path, "ep89", "4.0", [("a", "qa1", 0.9), ("b", "qb1", 0.5)])
    _run(migrator, tmp_path)
    with engine.connect() as c:
        assert intents.item_insights(c, [item], viewer=Viewer.ADMIN) == before
        assert json.dumps(
            gi_artifacts_from_rows(c, [item], viewer=Viewer.ADMIN), sort_keys=True, default=str
        ) == json.dumps(gi_before, sort_keys=True, default=str)
