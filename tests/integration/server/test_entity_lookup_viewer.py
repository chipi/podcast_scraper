"""An admin's entity lookups find what only a show in review carries; a listener's never do (RFC-138
§3; Player's ask G5, 2026-12-12). ``resolve_entity`` and ``search_interests`` take the viewer,
public by default, as the cards do.

The committed corpus with its biggest show in review, as ``test_audience_filter_routes`` puts it.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Literal

import pytest
from sqlalchemy import create_engine, func, select, update

from podcast_scraper import perf_cache
from podcast_scraper.content_types import shown_types
from podcast_scraper.db.schema import content_items, corpus_revision, sources
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import relational_view
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.kg_index import get_kg_index
from podcast_scraper.server.schemas import AppTopShow
from podcast_scraper.server.slugs import slug_for_row
from tests._corpus_rows import corpus_rows_settled
from tests._database import worker_database_url

pytestmark = [pytest.mark.integration]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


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


def _review_only_spelling(root: Path, kind: str) -> str:
    every = set(get_kg_index(root, viewer=Viewer.ADMIN).spellings.get(kind, {}))
    public = set(get_kg_index(root, viewer=Viewer.PUBLIC).spellings.get(kind, {}))
    only = sorted(every - public)
    assert only, f"the review show carries no {kind} of its own: no case"
    return only[0]


@pytest.mark.parametrize("kind", ["person", "topic"])
def test_only_the_admin_resolves_an_entity_only_the_review_show_carries(
    root: Path, kind: Literal["person", "topic"]
) -> None:
    spelling = _review_only_spelling(root, kind)

    assert relational_view.resolve_entity(root, spelling) is None
    assert relational_view.resolve_entity(root, spelling, viewer=Viewer.PUBLIC) is None
    found = relational_view.resolve_entity(root, spelling, viewer=Viewer.ADMIN)
    assert found is not None and found.kind == kind


@pytest.mark.parametrize("kind", ["person", "topic"])
def test_only_the_admins_interest_search_finds_an_entity_only_the_review_show_carries(
    root: Path, kind: Literal["person", "topic"]
) -> None:
    spelling = _review_only_spelling(root, kind)
    own = get_kg_index(root, viewer=Viewer.ADMIN).resolve(kind, spelling, shown_types(news=False))
    assert own is not None

    admin = {
        h.id for h in relational_view.search_interests(root, kind, spelling, viewer=Viewer.ADMIN)
    }
    listener = {h.id for h in relational_view.search_interests(root, kind, spelling)}

    assert own.id in admin
    assert own.id not in listener


def test_a_person_cards_shows_carry_their_audience_for_the_admin_alone(root: Path) -> None:
    """RFC-138 §6.1 (Player's ask, 2026-12-13): each of ``/persons/{id}``'s shows says whether it
    is in review for an admin, by the show page's rule (in review until one episode is public), and
    says nothing to a listener."""
    feeds: dict[str, str] = {}
    for row in cached_catalog(root, viewer=Viewer.ADMIN):
        if feeds.get(row.feed_id) != "public":
            feeds[row.feed_id] = row.audience
    person = relational_view.resolve_entity(
        root, _review_only_spelling(root, "person"), viewer=Viewer.ADMIN
    )
    public_person = sorted(get_kg_index(root, viewer=Viewer.PUBLIC).spellings.get("person", {}))[0]
    listener_found = relational_view.resolve_entity(root, public_person)
    assert person is not None and listener_found is not None

    shows = []
    for pid in (person.id, listener_found.id):
        card = relational_view.build_person_card(root, pid, viewer=Viewer.ADMIN)
        assert card is not None
        shows += card.shows
    assert {s.audience for s in shows} == {"public", "review"}
    assert all(s.audience == feeds[s.feed_id] for s in shows), shows

    card = relational_view.build_person_card(root, listener_found.id, viewer=Viewer.PUBLIC)
    assert card is not None and card.shows
    assert all(s.audience is None for s in card.shows)


def test_an_entity_cards_episodes_carry_their_audience_for_the_admin_alone(root: Path) -> None:
    """RFC-138 §6.1 (player's G4 review, 2026-12-13): the person, topic and organisation cards'
    episode rows say each episode's audience to an admin, and nothing to a listener; a review-only
    topic's episodes read None for the admin before."""
    audience = {slug_for_row(r): r.audience for r in cached_catalog(root, viewer=Viewer.ADMIN)}
    index = get_kg_index(root, viewer=Viewer.ADMIN)
    seen: set[str | None] = set()
    for kind, build in (
        ("person", relational_view.build_person_card),
        ("topic", relational_view.build_topic_card),
        ("org", relational_view.build_org_card),
    ):
        spellings = sorted(index.spellings.get(kind, {}))
        if kind != "org":
            spellings = [_review_only_spelling(root, kind)] + spellings[:3]
        for spelling in spellings[:4]:
            found = relational_view.resolve_entity(root, spelling, viewer=Viewer.ADMIN)
            if found is None:
                continue
            card = build(root, found.id, viewer=Viewer.ADMIN)
            if card is None:
                continue
            for e in card.episodes:
                assert e.audience == audience[e.slug], (kind, found.id, e.slug)
                seen.add(e.audience)
            listener = build(root, found.id, viewer=Viewer.PUBLIC)
            if listener is not None:
                assert all(e.audience is None for e in listener.episodes)
    assert seen == {"public", "review"}


def test_show_audiences_names_each_show_by_the_show_rule_for_the_admin_alone(root: Path) -> None:
    """``top_shows`` is built by Player from a topic card's episodes; each show's audience is the
    show page's rule over all its episodes (in review until one is public), which this gives."""
    rule: dict[str, str] = {}
    for row in cached_catalog(root, viewer=Viewer.ADMIN):
        if rule.get(row.feed_id) != "public":
            rule[row.feed_id] = row.audience
    assert set(rule.values()) == {"public", "review"}
    assert relational_view.show_audiences(root, viewer=Viewer.ADMIN) == rule
    assert relational_view.show_audiences(root, viewer=Viewer.PUBLIC) == {}
    assert "audience" in AppTopShow.model_fields
