"""RFC-139 §1 and §6, the card contract (ADR-185, ADR-188): every entity card carries its counts per
source type (``counts: {content_type: items}``) whatever the listener's Show news setting, keeps
``episode_count`` as an alias of its episodes' count, and exists for an entity with any public
appearance: a card the setting hides is a card with no episodes and its articles counted, never
None. An entity only items in review name has no card for the public.

The corpus is ``test_entity_every_source``'s: the app-validation corpus with one article naming a
person, an organisation and a topic no episode names; over the files and over the rows."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from podcast_scraper import perf_cache
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache, relational_view
from podcast_scraper.server.schemas import (
    AppOrgCardWithNews,
    AppPersonCardWithNews,
    AppTopicCardWithNews,
)
from tests._corpus_rows import corpus_rows_settled
from tests.integration.conftest import APP_VALIDATION_CORPUS
from tests.integration.server.test_entity_every_source import (
    _corpus,
    _item_id,
    _NEWS,
    _review,
    NEWS_ONLY,
    ORG_BOTH,
    PERSON_BOTH,
)

pytestmark = [pytest.mark.integration]

EPISODE = "podcast_episode"
ARTICLE = "news_article"
WITH_NEWS = (AppPersonCardWithNews, AppOrgCardWithNews, AppTopicCardWithNews)


@pytest.fixture(params=["files", "rows"])
def corpus(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    root = _corpus(tmp_path)
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    if request.param == "rows":
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    perf_cache.clear()
    # As test_entity_every_source's fixture: read-only from here, so no corpus stamp per token read
    # (50 of this file's 96 s in the by-key cap job's set, 2026-12-15).
    with corpus_rows_settled():
        yield root
    perf_cache.clear()


def _card(
    kind: str, root: Path, entity_id: str, *, news: bool, viewer: Viewer = Viewer.PUBLIC
) -> object:
    build = {
        "person": relational_view.build_person_card,
        "organization": relational_view.build_org_card,
        "topic": relational_view.build_topic_card,
    }[kind]
    return build(root, entity_id, news=news, viewer=viewer)


@pytest.mark.parametrize("kind,entity_id", NEWS_ONLY)
def test_a_card_the_setting_hides_is_a_card_with_its_articles_counted(
    corpus: Path, kind: str, entity_id: str
) -> None:
    """Show news off: the card exists, lists no episode and no article, and counts the article
    the setting hides, so Player can say "1 article, hidden by your Show news setting"."""
    card = _card(kind, corpus, entity_id, news=False)
    assert card is not None, entity_id
    assert not isinstance(card, WITH_NEWS)
    assert card.counts == {ARTICLE: 1}  # type: ignore[attr-defined]
    assert card.episodes == [] and card.episode_count == 0  # type: ignore[attr-defined]


@pytest.mark.parametrize("kind,entity_id", NEWS_ONLY)
def test_with_news_shown_the_counts_are_the_same_and_the_articles_listed(
    corpus: Path, kind: str, entity_id: str
) -> None:
    hidden = _card(kind, corpus, entity_id, news=False)
    shown = _card(kind, corpus, entity_id, news=True)
    assert isinstance(shown, WITH_NEWS)
    assert shown.counts == hidden.counts == {ARTICLE: 1}  # type: ignore[attr-defined]
    assert shown.article_count == len(shown.articles) == 1


def test_an_entity_both_sources_name_counts_each_and_the_alias_holds(corpus: Path) -> None:
    for news in (False, True):
        person = relational_view.build_person_card(
            corpus, PERSON_BOTH, news=news, viewer=Viewer.PUBLIC
        )
        assert person is not None
        assert person.counts == {EPISODE: person.episode_count, ARTICLE: 2}
        assert person.episode_count == len(person.episodes) > 0
        org = relational_view.build_org_card(corpus, ORG_BOTH, news=news, viewer=Viewer.PUBLIC)
        assert org is not None
        assert org.counts == {EPISODE: org.episode_count} and org.episode_count == 1


def test_an_entity_only_episodes_name_counts_its_episodes_alone(corpus: Path) -> None:
    person = relational_view.build_person_card(corpus, PERSON_BOTH, viewer=Viewer.PUBLIC)
    assert person is not None
    topic_id = person.related_topics[0].id
    topic = relational_view.build_topic_card(corpus, topic_id, viewer=Viewer.PUBLIC)
    assert topic is not None
    assert topic.counts.get(EPISODE) == topic.episode_count > 0


def test_an_unknown_id_has_no_card(corpus: Path) -> None:
    for kind in ("person", "organization", "topic"):
        assert _card(kind, corpus, f"{kind}:nobody-at-all", news=False) is None


def test_an_entity_only_a_review_article_names_has_no_public_card_either_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audience is not the setting (RFC-139 §6): a review-only entity is the same 404 as an
    unknown id, whatever is asked, with no hidden line that would reveal the show."""
    root = _corpus(tmp_path)
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    perf_cache.clear()
    with corpus_rows_settled():
        _review(root, _item_id(root, _NEWS))
        for kind, entity_id in NEWS_ONLY:
            for news in (False, True):
                assert _card(kind, root, entity_id, news=news) is None, (entity_id, news)
    perf_cache.clear()


def test_an_admin_opens_the_card_of_an_entity_only_a_review_article_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC-138 W5 with P12 (database, 2026-12-12): the operator sees a show in review's own people,
    organisations and topics, so the card is built as the viewer sees it; the public's stays the
    unknown id's None."""
    root = _corpus(tmp_path)
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    perf_cache.clear()
    with corpus_rows_settled():
        _review(root, _item_id(root, _NEWS))
        for kind, entity_id in NEWS_ONLY:
            admin = _card(kind, root, entity_id, news=True, viewer=Viewer.ADMIN)
            assert isinstance(admin, WITH_NEWS), (entity_id, admin)
            assert admin.counts.get(ARTICLE) == 1, (entity_id, admin.counts)
            assert _card(kind, root, entity_id, news=True) is None, entity_id
    perf_cache.clear()


THIRD = "test_item"
THIRD_ONLY = "person:zed-thirdtype"


def _third_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test-only third source type (RFC-139 §8 goal 4), registered as an extension would be: one
    item naming a person no other type names, and the person both other types name."""
    from podcast_scraper import content_types as ct

    def items(_root: object, _viewer: object) -> list[tuple[str, dict]]:
        nodes = [
            {"id": THIRD_ONLY, "type": "Person", "properties": {"label": "Zed Thirdtype"}},
            {"id": PERSON_BOTH, "type": "Person", "properties": {"label": "Skanda Amarnath"}},
        ]
        return [("item:test_item:1", {"nodes": nodes})]

    third = ct.ContentType(
        name=THIRD,
        id_scheme="item",
        stage_profile=ct.StageProfile(name=THIRD, stages=frozenset({ct.KG})),
        default_transport=ct.RSS_ENCLOSURE,
        source_kind="test",
        entity_items=items,
    )
    monkeypatch.setattr(ct, "_from_extensions", lambda: ([third], []))
    perf_cache.clear()


def test_a_third_source_type_runs_through_the_index_lookup_and_cards(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC-139 §8 goal 4: a type no entity reader names is read by all of them."""
    _third_type(monkeypatch)
    ref = relational_view.resolve_entity(corpus, "Zed Thirdtype")
    assert ref is not None and ref.id == THIRD_ONLY
    card = relational_view.build_person_card(corpus, THIRD_ONLY, viewer=Viewer.PUBLIC)
    assert card is not None and card.label == "Zed Thirdtype"
    assert card.counts == {THIRD: 1} and card.episodes == []
    both = relational_view.build_person_card(corpus, PERSON_BOTH, news=True, viewer=Viewer.PUBLIC)
    assert both is not None
    assert both.counts == {EPISODE: both.episode_count, ARTICLE: 2, THIRD: 1}
    assert both.article_count == 2


def test_a_spelling_names_the_entity_most_items_name_under_it(corpus: Path) -> None:
    """One resolution order over every type (RFC-139 §4): no type's spelling wins by being that
    type's; the entity most of the shown items name under the spelling does, ties by id."""
    from podcast_scraper.content_types import entity_types
    from podcast_scraper.server import kg_index

    index = kg_index.get_kg_index(corpus, viewer=Viewer.PUBLIC)
    norm = kg_index.normalize_label("Skanda Amarnath")
    ref = index.resolve("person", norm, entity_types())
    assert ref is not None and ref.id == PERSON_BOTH
    assert index.resolve("person", norm, {ARTICLE}) is not None
    assert index.resolve("person", "no such spelling", entity_types()) is None


@pytest.fixture
def _groupings_installed() -> Iterator[None]:
    """Rows give themes and storylines only while an installed extension provides groupings."""
    from podcast_scraper.extensions import Extension, use_extensions
    from podcast_scraper.search.groupings import TopicGroupings

    with use_extensions([Extension(name="groupings-provider", groupings=TopicGroupings())]):
        yield


@pytest.mark.usefixtures("_groupings_installed")
def test_a_grouping_only_articles_give_has_its_card_from_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RFC-139 §6 over the rows, as prod serves it (Player's repro, tc:wire-desks and
    thc:wire-stories): a theme and a storyline whose member topics only an article names have a
    card counting the article, with news shown or not."""
    from sqlalchemy import create_engine

    from podcast_scraper.db.importers.corpus_groupings import (
        Groupings,
        publish_groupings,
        STORYLINES,
        THEMES,
    )
    from tests._database import worker_database_url
    from tests.integration.server.test_entity_every_source import _add_nodes, TOPIC

    root = _corpus(tmp_path)
    second = "topic:wire-desk"
    _add_nodes(
        root / _NEWS,
        [
            {
                "id": second,
                "type": "Topic",
                "properties": {"label": "Wire Desk", "slug": "wire-desk"},
            }
        ],
    )
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    article = _item_id(root, _NEWS)
    members = [{"topic_id": TOPIC}, {"topic_id": second}]
    engine = create_engine(worker_database_url() or "")
    try:
        with engine.begin() as conn:
            publish_groupings(
                conn,
                Groupings(
                    payloads={
                        THEMES: {
                            "schema_version": "3",
                            "clusters": [
                                {
                                    "graph_compound_parent_id": "tc:wire-desks",
                                    "canonical_label": "Wire desks",
                                    "member_count": 2,
                                    "members": [
                                        {**m, "episode_ids": [], "news_item_ids": [article]}
                                        for m in members
                                    ],
                                }
                            ],
                        },
                        STORYLINES: {
                            "clusters": [
                                {
                                    "graph_compound_parent_id": "thc:wire-stories",
                                    "canonical_label": "Wire stories",
                                    "member_count": 2,
                                    "members": [
                                        {**m, "anchor": n == 0, "lift_to_cluster": 2.0 - n}
                                        for n, m in enumerate(members)
                                    ],
                                    "news_scores": {article: 0.9},
                                }
                            ]
                        },
                    }
                ),
            )
    finally:
        engine.dispose()
    perf_cache.clear()
    with corpus_rows_settled():
        for build, grouping in (
            (relational_view.build_theme_card, "tc:wire-desks"),
            (relational_view.build_storyline_card, "thc:wire-stories"),
        ):
            hidden = build(root, grouping, viewer=Viewer.PUBLIC)
            assert hidden is not None, grouping
            assert hidden.episodes == [] and hidden.counts == {ARTICLE: 1}, grouping
            shown = build(root, grouping, news=True, viewer=Viewer.PUBLIC)
            assert shown is not None and shown.article_count == 1, grouping  # type: ignore[attr-defined]
    perf_cache.clear()
