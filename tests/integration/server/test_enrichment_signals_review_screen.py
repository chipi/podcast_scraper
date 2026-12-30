"""A show moved to review is gone from the stored corpus enrichment outputs a listener reads, at read
time, without the enrichers running again (RFC-138 §3; Player's audit and database's ruling,
2026-12-12).

A fresh enrichment run builds its corpus outputs over public shows only (``aggregate_inputs``), but
moving a show to review does not rerun them, so until the next run ``guest_coappearance``,
``topic_cooccurrence_corpus`` and the rest still name the people and topics only that show carries.
A listener's entity card (``filtered_entity_signals``, behind Player's ``/corpus/entity-signals``
and the operator ``/corpus/entity-signals``) and the operator ``/corpus/enrichments/{id}`` on the
public operator surface drop every row naming one; the admin's answers keep them.

The committed corpus with its biggest show in review, as ``test_audience_filter_routes`` puts it.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, func, select, update

from podcast_scraper import perf_cache
from podcast_scraper.db import graph
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.schema import content_items, corpus_revision, sources
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.search.corpus_search import shown_insight_ids_among  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from podcast_scraper.server.catalog_cache import cached_catalog  # noqa: E402
from podcast_scraper.server.corpus_signals import filtered_entity_signals  # noqa: E402
from tests._corpus_rows import corpus_rows_settled  # noqa: E402
from tests._database import worker_database_url  # noqa: E402

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"
_ID_FIELD = re.compile(r"(?:^|_)ids?$")


def _put_in_review(item_ids: list[int]) -> None:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            source_ids = {
                r.source_id
                for r in conn.execute(
                    select(content_items.c.source_id).where(content_items.c.item_id.in_(item_ids))
                )
            }
            conn.execute(
                update(sources).where(sources.c.source_id.in_(source_ids)).values(audience="review")
            )
            conn.execute(
                update(content_items)
                .where(content_items.c.source_id.in_(source_ids))
                .values(audience="review")
            )
            conn.execute(
                update(corpus_revision)
                .where(corpus_revision.c.id == 1)
                .values(revision=corpus_revision.c.revision + 1, updated_at=func.now())
            )
    finally:
        engine.dispose()
    perf_cache.clear()


@pytest.fixture
def root(monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    by_feed: dict[str, list[Any]] = defaultdict(list)
    for row in cached_catalog(_FIXTURE, viewer=Viewer.ADMIN):
        by_feed[row.feed_id].append(row)
    feed = sorted(by_feed, key=lambda f: (-len(by_feed[f]), f))[0]
    _put_in_review([r.item_id for r in by_feed[feed] if r.item_id is not None])
    with corpus_rows_settled():
        yield _FIXTURE


def _envelope(root: Path, enricher_id: str, posture: str) -> dict[str, Any]:
    app = create_app(root, static_dir=False)
    app.state.serve_posture = posture
    r = TestClient(app).get(f"/api/corpus/enrichments/{enricher_id}", params={"path": str(root)})
    assert r.status_code == 200, r.text
    data: dict[str, Any] = r.json()["data"]
    return data


def _ids(node: Any, out: set[str]) -> set[str]:
    if isinstance(node, dict):
        for k, v in node.items():
            if _ID_FIELD.search(k) and isinstance(v, str):
                out.add(v)
            elif _ID_FIELD.search(k) and isinstance(v, list):
                out.update(i for i in v if isinstance(i, str))
            else:
                _ids(v, out)
    elif isinstance(node, list):
        for it in node:
            _ids(it, out)
    return out


def _review_only(root: Path, ids: set[str]) -> set[str]:
    """Of ``ids``, the entities and insights only the show in review carries."""
    insights = {i for i in ids if i.startswith("insight:")}
    with read_connection(corpus_ro_engine()) as conn:
        every = graph.carried_by(conn, ids - insights, viewer=Viewer.ADMIN)
        hidden = every - graph.carried_by(conn, every, viewer=Viewer.PUBLIC)
    shown = shown_insight_ids_among(root, insights, viewer=Viewer.ADMIN)
    return hidden | (shown - shown_insight_ids_among(root, shown, viewer=Viewer.PUBLIC))


def _pair_across(
    root: Path, pairs: list[dict[str, Any]], a: str, b: str
) -> tuple[str, dict[str, Any], str]:
    """A pair naming something only the review show carries: (the side a card is asked for, the
    pair, the other side, which the show carries alone). The asked side is a public one when a
    pair has one; otherwise both are the show's, and the card is asked for one of them."""
    hidden = _review_only(root, {str(p[k]) for p in pairs for k in (a, b)})
    across = [p for p in pairs if (p[a] in hidden) != (p[b] in hidden)]
    within = [p for p in pairs if p[a] in hidden and p[b] in hidden]
    for p in across + within:
        return (str(p[b]), p, str(p[a])) if p[a] in hidden else (str(p[a]), p, str(p[b]))
    raise AssertionError("the stored output names nothing only the review show carries")


def test_a_listeners_person_card_names_no_partner_only_the_review_show_carries(
    root: Path,
) -> None:
    pairs = _envelope(root, "guest_coappearance", "full")["pairs"]
    person, pair, partner = _pair_across(root, pairs, "person_a_id", "person_b_id")
    name = pair["person_a_name"] if pair["person_a_id"] == partner else pair["person_b_name"]

    public = json.dumps(filtered_entity_signals(root, "person", person, viewer=Viewer.PUBLIC))
    admin = json.dumps(filtered_entity_signals(root, "person", person, viewer=Viewer.ADMIN))

    assert partner not in public and f'"{name}"' not in public
    assert partner in admin


def test_a_listeners_topic_card_names_no_partner_topic_only_the_review_show_carries(
    root: Path,
) -> None:
    pairs = _envelope(root, "topic_cooccurrence_corpus", "full")["pairs"]
    topic, pair, partner = _pair_across(root, pairs, "topic_a_id", "topic_b_id")
    label = pair["topic_a_label"] if pair["topic_a_id"] == partner else pair["topic_b_label"]

    public = json.dumps(filtered_entity_signals(root, "topic", topic, viewer=Viewer.PUBLIC))
    admin = json.dumps(filtered_entity_signals(root, "topic", topic, viewer=Viewer.ADMIN))

    assert partner not in public and f'"{label}"' not in public
    assert partner in admin


@pytest.mark.parametrize(
    ("kind", "enricher_id", "a", "b"),
    [
        ("person", "guest_coappearance", "person_a_id", "person_b_id"),
        ("topic", "topic_cooccurrence_corpus", "topic_a_id", "topic_b_id"),
    ],
)
def test_a_listeners_card_for_an_entity_only_the_review_show_carries_reads_as_an_unknown_id(
    root: Path, kind: str, enricher_id: str, a: str, b: str
) -> None:
    """A container the screen emptied still said the id was there (Player's reviewer, 2026-12-13:
    ``{"guest_coappearance": {"pairs": []}}`` where an unknown id answers ``{}``)."""
    pairs = _envelope(root, enricher_id, "full")["pairs"]
    hidden = sorted(_review_only(root, {str(p[k]) for p in pairs for k in (a, b)}))
    assert hidden, "the stored output names nothing only the review show carries: no case"
    unknown = filtered_entity_signals(root, kind, f"{kind}:no-such-entity", viewer=Viewer.PUBLIC)

    for entity in hidden:
        public = filtered_entity_signals(root, kind, entity, viewer=Viewer.PUBLIC)
        assert public == unknown, (entity, public)
    assert filtered_entity_signals(root, kind, hidden[0], viewer=Viewer.ADMIN)


# topic_consensus and topic_theme_clusters are screened the same way, but this corpus's review show
# carries none of their names, so they have no case here. topic_similarity is not served at all (the
# import keeps no rows of it), so it has nothing to screen.
@pytest.mark.parametrize(
    "enricher_id",
    [
        "guest_coappearance",
        "topic_cooccurrence_corpus",
        "temporal_velocity",
        "person_web",
    ],
)
def test_the_public_operator_surface_serves_no_enrichment_row_naming_only_the_review_show(
    root: Path, enricher_id: str
) -> None:
    admin = _envelope(root, enricher_id, "full")
    hidden = _review_only(root, _ids(admin, set()))
    assert hidden, f"{enricher_id} names nothing only the review show carries: no case"

    public = _ids(_envelope(root, enricher_id, "operator_public"), set())

    assert not (public & hidden), sorted(public & hidden)[:5]
    assert public, f"{enricher_id} lost every row, not only the review show's"


def test_a_community_whose_member_only_the_review_show_carries_is_dropped_whole() -> None:
    """A ``guest_coappearance`` community is labelled and slugged by its anchor member's name
    (``community_label``, ``community_id`` ``pco:<slug>``) and counts its members: taking the hidden
    person out of ``member_ids`` left the name and the count (the fable advisor's review,
    2026-12-14). A row whose ids list lost a hidden id and that carries a label or name is dropped;
    a row naming no hidden id is kept as it is."""
    from podcast_scraper.server.corpus_signals import _without

    data: dict[str, Any] = {
        "communities": [
            {
                "community_id": "pco:ana-review",
                "community_label": "Ana Review",
                "member_ids": ["person:ana-review", "person:bo-public"],
                "member_count": 2,
            },
            {
                "community_id": "pco:cy-public",
                "community_label": "Cy Public",
                "member_ids": ["person:cy-public", "person:di-public"],
                "member_count": 2,
            },
        ],
        "pairs": [{"person_a_id": "person:bo-public", "person_b_id": "person:cy-public"}],
    }
    out = _without(data, {"person:ana-review"})
    assert out["communities"] == [data["communities"][1]]
    assert out["pairs"] == data["pairs"]


def test_the_enrichment_lists_sizes_are_of_what_the_viewer_is_served(root: Path) -> None:
    """The list gave the stored envelope's size to everyone: a creator could tell a show in
    review was in an output by its size (the fable advisor's router sweep, 2026-12-14). Each
    size is that of the envelope ``/corpus/enrichments/{id}`` serves the viewer."""

    def sizes(posture: str) -> dict[str, int]:
        app = create_app(root, static_dir=False)
        app.state.serve_posture = posture
        r = TestClient(app).get("/api/corpus/enrichments", params={"path": str(root)})
        assert r.status_code == 200, r.text
        return {e["enricher_id"]: e["size_bytes"] for e in r.json()["enrichments"]}

    def served(posture: str) -> int:
        app = create_app(root, static_dir=False)
        app.state.serve_posture = posture
        r = TestClient(app).get(
            "/api/corpus/enrichments/guest_coappearance", params={"path": str(root)}
        )
        assert r.status_code == 200, r.text
        return len(json.dumps(r.json(), ensure_ascii=False).encode("utf-8"))

    admin, public = sizes("full"), sizes("operator_public")
    assert public["guest_coappearance"] < admin["guest_coappearance"]
    assert public["guest_coappearance"] == served("operator_public")
    assert admin["guest_coappearance"] == served("full")
