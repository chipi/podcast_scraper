"""Every entity, every source (batch 3 item 3, W1; W5 for W1's readers): a person, an organisation
or a topic only news articles name is an entity like any other. Its page, its lookup and its search,
its scoped graph and its share card exist (its page whatever the setting: ADR-188), an entity an episode also
names keeps the episodes' own count, and an article in review is shown to the admin only.

The corpus is the app-validation corpus copied, with one article (``soil-report``) naming a person,
an organisation and a topic no episode names, a written id of an organisation an episode names, and
one episode naming that organisation. Run over the files (the index reads each KG file) and over
the rows (``ENV_SERVED_FROM_ROWS``): the two readers of one corpus."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterator

import pytest
from sqlalchemy import create_engine, update

from podcast_scraper import perf_cache
from podcast_scraper.content_types import entity_types
from podcast_scraper.db.schema import content_items
from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache, kg_index, news_access, relational_view
from tests._corpus_rows import corpus_rows_settled
from tests._database import worker_database_url
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration]

#: Named by the one article ``soil-report`` and no episode.
PERSON = "person:ines-newsonly"
ORG = "org:globex-newsonly"
TOPIC = "topic:news-only-topic"
#: An organisation an episode names, and the id an article writes it under (joined by the identity
#: build).
ORG_BOTH = "org:acme-both"
ORG_WRITTEN = "org:acme-written"
#: A person both an episode and two articles name.
PERSON_BOTH = "person:skanda-amarnath"
#: A byline author of ``soil-report``: no page, no search hit (the operator, 2026-12-10).
AUTHOR = "person:cy-example"

_NEWS = "sources/news_article/daily-example/run_20261117-090000/metadata/soil-report.kg.json"


def _add_nodes(path: Path, nodes: list[dict]) -> None:
    """The nodes in the KG file, each mentioning the item as the file's own topics do (the rows'
    ``item_entities`` come from those edges)."""
    kg = json.loads(path.read_text("utf-8"))
    item = next(e["to"] for e in kg["edges"] if e["type"] == "MENTIONS")
    kg["nodes"].extend(nodes)
    kg["edges"].extend({"type": "MENTIONS", "from": n["id"], "to": item} for n in nodes)
    path.write_text(json.dumps(kg, indent=2), encoding="utf-8")


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    shutil.copytree(APP_VALIDATION_CORPUS, root)
    _add_nodes(
        root / _NEWS,
        [
            {"id": PERSON, "type": "Person", "properties": {"name": "Ines Newsonly"}},
            {"id": ORG, "type": "Organization", "properties": {"name": "Globex Newsonly"}},
            {
                "id": TOPIC,
                "type": "Topic",
                "properties": {"label": "News Only Topic", "slug": "news-only-topic"},
            },
            {"id": ORG_WRITTEN, "type": "Organization", "properties": {"name": "Acme Written"}},
        ],
    )
    episode = next(
        p
        for p in sorted((root / "feeds").rglob("*.kg.json"))
        if PERSON_BOTH in p.read_text("utf-8")
    )
    _add_nodes(
        episode, [{"id": ORG_BOTH, "type": "Organization", "properties": {"name": "Acme Both"}}]
    )
    return root


def _item_id(root: Path, relpath: str) -> str:
    return str(json.loads((root / relpath).read_text("utf-8"))["item_id"])


@pytest.fixture(params=["files", "rows"])
def corpus(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    root = _corpus(tmp_path)
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    # The harness imports the root on this first catalog read.
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    if request.param == "rows":
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    perf_cache.clear()
    # Imported above and only read from here: unsettled, every token read re-stamps the corpus on
    # disk (73 of this file's 131 s in the by-key cap job's set, 2026-12-15).
    with corpus_rows_settled():
        yield root
    perf_cache.clear()


@pytest.fixture
def rows_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The corpus served from rows, no file of it read."""
    root = _corpus(tmp_path)
    monkeypatch.setenv(
        "PODCAST_PUBLISHERS_FILE", str(APP_VALIDATION_CORPUS.parent / "publishers.fixture.yaml")
    )
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    perf_cache.clear()
    with corpus_rows_settled():
        yield root
    perf_cache.clear()


def _card(kind: str, root: Path, entity_id: str, *, news: bool) -> object:
    build = {
        "person": relational_view.build_person_card,
        "organization": relational_view.build_org_card,
        "topic": relational_view.build_topic_card,
    }[kind]
    return build(root, entity_id, news=news, viewer=Viewer.PUBLIC)


NEWS_ONLY = [("person", PERSON), ("organization", ORG), ("topic", TOPIC)]


@pytest.mark.parametrize("kind,entity_id", NEWS_ONLY)
def test_an_entity_only_news_names_has_its_page_whatever_the_setting(
    corpus: Path, kind: str, entity_id: str
) -> None:
    """One entity whatever the source: the listener's Show news setting (``news=``) decides what
    the page lists, never whether it exists (ADR-188; RFC-139 §7 row 10 supersedes W1's None)."""
    hidden = _card(kind, corpus, entity_id, news=False)
    assert hidden is not None and hidden.episodes == []  # type: ignore[attr-defined]
    card = _card(kind, corpus, entity_id, news=True)
    assert card is not None
    assert card.id == entity_id and card.label  # type: ignore[attr-defined]
    assert card.episodes == [] and card.episode_count == 0  # type: ignore[attr-defined]
    assert card.article_count == 1 == len(card.articles)  # type: ignore[attr-defined]


def test_a_byline_author_has_no_page_and_is_not_found(corpus: Path) -> None:
    assert (
        relational_view.build_person_card(corpus, AUTHOR, news=True, viewer=Viewer.PUBLIC) is None
    )
    assert relational_view.resolve_entity(corpus, "Cy Example", news=True) is None
    assert relational_view.search_interests(corpus, "person", "Cy Example", news=True) == []


def test_resolve_entity_finds_an_entity_only_news_names_with_news_on(corpus: Path) -> None:
    resolve = relational_view.resolve_entity
    for label, kind, entity_id in (
        ("Ines Newsonly", "person", PERSON),
        ("Globex Newsonly", "organization", ORG),
        ("News Only Topic", "topic", TOPIC),
    ):
        assert resolve(corpus, label) is None, label
        found = resolve(corpus, label, news=True)
        assert found is not None and (found.kind, found.id) == (kind, entity_id), label


def test_resolve_entity_with_news_answers_an_episode_entity_as_without(corpus: Path) -> None:
    resolve = relational_view.resolve_entity
    plain = resolve(corpus, "Skanda Amarnath")
    assert plain is not None and plain.id == PERSON_BOTH
    assert resolve(corpus, "Skanda Amarnath", news=True) == plain


def test_search_interests_finds_a_person_and_a_topic_only_news_names(corpus: Path) -> None:
    search = relational_view.search_interests
    assert search(corpus, "person", "newsonly") == []
    assert [h.id for h in search(corpus, "person", "newsonly", news=True)] == [PERSON]
    assert search(corpus, "topic", "news only") == []
    assert [h.id for h in search(corpus, "topic", "news only", news=True)] == [TOPIC]


def test_search_interests_with_news_keeps_what_it_found_without(corpus: Path) -> None:
    search = relational_view.search_interests
    plain = [h.id for h in search(corpus, "person", "a")]
    assert plain and [h.id for h in search(corpus, "person", "a", news=True)][: len(plain)]
    assert set(plain) <= {h.id for h in search(corpus, "person", "a", news=True, limit=10_000)}


def test_an_entity_both_sources_name_keeps_the_episodes_own_count(corpus: Path) -> None:
    """The articles count in ``article_count`` alone: ``episode_count`` and the episodes are the
    same asked with news and without."""
    plain = relational_view.build_person_card(corpus, PERSON_BOTH, viewer=Viewer.PUBLIC)
    card = relational_view.build_person_card(corpus, PERSON_BOTH, news=True, viewer=Viewer.PUBLIC)
    assert plain is not None and card is not None
    assert plain.episode_count == card.episode_count > 0
    assert [e.slug for e in card.episodes] == [e.slug for e in plain.episodes]
    assert card.article_count == 2

    plain_org = relational_view.build_org_card(corpus, ORG_BOTH, viewer=Viewer.PUBLIC)
    org = relational_view.build_org_card(corpus, ORG_BOTH, news=True, viewer=Viewer.PUBLIC)
    assert plain_org is not None and org is not None
    assert plain_org.episode_count == org.episode_count == 1
    assert org.article_count == 0 and org.articles == []

    index = kg_index.get_kg_index(corpus, viewer=Viewer.PUBLIC)
    assert len(index.person_to_eps[PERSON_BOTH]) == plain.episode_count
    assert len(index.person_articles(PERSON_BOTH)) == 2
    assert len(index.org_to_eps[ORG_BOTH]) == 1


def test_the_index_keeps_episodes_and_articles_apart_at_the_canonical_level(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An article writes an organisation under a second id the identity build joined to the one an
    episode names: one card with the episode's own count and the article, whichever id is asked."""
    monkeypatch.setattr(kg_index, "_canonical_topic_org_ids", lambda: {ORG_WRITTEN: ORG_BOTH})
    perf_cache.clear()
    by_canonical = relational_view.build_org_card(corpus, ORG_BOTH, news=True, viewer=Viewer.PUBLIC)
    by_written = relational_view.build_org_card(
        corpus, ORG_WRITTEN, news=True, viewer=Viewer.PUBLIC
    )
    assert by_canonical is not None and by_written is not None
    assert by_canonical.episode_count == 1 and by_canonical.article_count == 1
    assert by_written.model_dump() == by_canonical.model_dump()
    index = kg_index.get_kg_index(corpus, viewer=Viewer.PUBLIC)
    assert len(index.org_to_eps[ORG_BOTH]) == 1
    assert len(index.org_articles(ORG_WRITTEN)) == len(index.org_articles(ORG_BOTH)) == 1


def test_the_episode_surfaces_do_not_see_the_articles(corpus: Path) -> None:
    """The catalog, an entity's episodes and the graph's episode lookup stay about listening."""
    from podcast_scraper.server.routes.corpus_library import node_episodes as _kg_node_episodes

    rows = catalog_cache.cached_catalog(corpus, viewer=Viewer.PUBLIC)
    assert rows and all(r.episode_id for r in rows)
    index = kg_index.get_kg_index(corpus, viewer=Viewer.PUBLIC)
    assert {e.row.item_id for e in index.episodes} <= {r.item_id for r in rows}
    for entity_id in (PERSON, ORG, TOPIC):
        assert not index.person_episodes(entity_id)
        assert not index.topic_episodes(entity_id)
        assert not index.org_episodes(entity_id)
        _canon, found, _more, total = _kg_node_episodes(
            corpus, entity_id, None, viewer=Viewer.PUBLIC
        )
        assert found == [] and total == 0, entity_id
    assert "ines newsonly" not in index.person_ref_by_norm


def test_a_scoped_graph_reads_the_articles_kg(rows_corpus: Path) -> None:
    from podcast_scraper.search import scoped_graph

    for entity_id in (PERSON, ORG, TOPIC):
        graph, truncated = scoped_graph.scoped_corpus_graph(
            rows_corpus, viewer=Viewer.PUBLIC, entity_ids=[entity_id]
        )
        assert not truncated
        assert graph.get_node(entity_id) is not None, entity_id
    graph, _ = scoped_graph.scoped_corpus_graph(
        rows_corpus, viewer=Viewer.PUBLIC, entity_ids=[PERSON_BOTH]
    )
    assert graph.get_node(PERSON_BOTH) is not None


def test_the_og_card_of_an_entity_only_news_names(corpus: Path) -> None:
    from podcast_scraper.server.og.build import build_og_model

    # A topic's card counts its related people as voices; since W1-a its article's person is one.
    expected = {"person": "1 article", "organization": "1 article", "topic": "1 article · 1 voice"}
    for kind, entity_id in NEWS_ONLY:
        model = build_og_model(corpus, kind, entity_id, with_art=False)
        assert model is not None, entity_id
        assert model.stats == expected[kind], model.stats
    both = build_og_model(corpus, "person", PERSON_BOTH, with_art=False)
    plain = relational_view.build_person_card(corpus, PERSON_BOTH, viewer=Viewer.PUBLIC)
    assert both is not None and both.stats is not None and plain is not None
    assert both.stats.split(" · ")[0] == f"{plain.episode_count} episodes"


# W5 (RFC-138): an article in review is shown to the admin only.


def _review(root: Path, natural_id: str) -> None:
    engine = create_engine(worker_database_url() or "")
    try:
        with engine.begin() as conn:
            conn.execute(
                update(content_items)
                .where(content_items.c.natural_id == natural_id)
                .values(audience="review")
            )
    finally:
        engine.dispose()
    perf_cache.clear()


def test_an_entity_only_a_review_article_names_is_not_found_by_the_public(
    rows_corpus: Path,
) -> None:
    from podcast_scraper.search import scoped_graph

    news_item = _item_id(rows_corpus, _NEWS)
    with corpus_rows_settled():
        _review(rows_corpus, news_item)
        for kind, entity_id in NEWS_ONLY:
            assert _card(kind, rows_corpus, entity_id, news=True) is None, entity_id
            graph, _ = scoped_graph.scoped_corpus_graph(
                rows_corpus, viewer=Viewer.PUBLIC, entity_ids=[entity_id]
            )
            assert graph.get_node(entity_id) is None, entity_id
            admin_graph, _ = scoped_graph.scoped_corpus_graph(
                rows_corpus, entity_ids=[entity_id], viewer=Viewer.ADMIN
            )
            assert admin_graph.get_node(entity_id) is not None, entity_id
        for label in ("Ines Newsonly", "Globex Newsonly", "News Only Topic"):
            assert relational_view.resolve_entity(rows_corpus, label, news=True) is None
        assert relational_view.search_interests(rows_corpus, "person", "newsonly", news=True) == []
        assert relational_view.search_interests(rows_corpus, "topic", "news only", news=True) == []
        from podcast_scraper.server.og.build import build_og_model

        assert build_og_model(rows_corpus, "person", PERSON, with_art=False) is None

        public = kg_index.get_kg_index(rows_corpus, viewer=Viewer.PUBLIC)
        admin = kg_index.get_kg_index(rows_corpus, viewer=Viewer.ADMIN)
        for entity_id in (PERSON, ORG, TOPIC):
            assert not (
                public.person_articles(entity_id)
                or public.org_articles(entity_id)
                or public.topic_articles(entity_id)
            ), entity_id
        assert admin.person_articles(PERSON) == [news_item]
        assert admin.org_articles(ORG) == [news_item]
        assert admin.topic_articles(TOPIC) == [news_item]
        every = entity_types()
        admin_ref = admin.resolve("person", "ines newsonly", every)
        assert admin_ref is not None and admin_ref.id == PERSON
        assert public.resolve("person", "ines newsonly", every) is None
        assert [
            i["item_id"]
            for i in news_access.articles_naming(rows_corpus, [PERSON], viewer=Viewer.ADMIN)
        ] == [news_item]
        assert news_access.articles_naming(rows_corpus, [PERSON], viewer=Viewer.PUBLIC) == []


def test_an_article_in_review_is_not_on_the_public_card_of_an_entity_with_episodes(
    rows_corpus: Path,
) -> None:
    """Two articles name ``PERSON_BOTH``; the one in review is not on the public card, and the
    episodes are the episodes' own whichever the articles."""
    risk_desks = _item_id(rows_corpus, _NEWS.replace("soil-report", "risk-desks"))
    with corpus_rows_settled():
        before = relational_view.build_person_card(
            rows_corpus, PERSON_BOTH, news=True, viewer=Viewer.PUBLIC
        )
        assert before is not None and before.article_count == 2
        _review(rows_corpus, risk_desks)
        person = relational_view.build_person_card(
            rows_corpus, PERSON_BOTH, news=True, viewer=Viewer.PUBLIC
        )
        assert person is not None and person.article_count == 1
        assert person.episode_count == before.episode_count > 0
        assert [a.item_id for a in person.articles] != [a.item_id for a in before.articles]
        admin = news_access.articles_naming(rows_corpus, [PERSON_BOTH], viewer=Viewer.ADMIN)
        assert len(admin) == 2


@pytest.mark.parametrize("from_rows", [False, True])
def test_the_news_cache_is_not_served_under_another_publisher_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, from_rows: bool
) -> None:
    """The KG index reads every corpus's articles, so a registry other than the one a later reader
    uses can fill the cache first; two registry files older than the folders must not share a
    token (the news test of a corpus with its publishers read none, 2026-12-11)."""
    import os

    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text("publishers: []\n", encoding="utf-8")
        os.utime(tmp_path / name, (1, 1))
    if from_rows:
        monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    else:
        monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    tokens = []
    for name in ("a.yaml", "b.yaml"):
        monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(tmp_path / name))
        tokens.append(news_access._token(APP_VALIDATION_CORPUS))
    assert tokens[0] != tokens[1]


#: ``soil-report``'s own publisher; the article's KG names it, as a built article's does.
PUBLISHER = "org:daily-example"


def test_an_articles_own_publisher_is_not_an_entity_it_names(corpus: Path) -> None:
    """Who published an article is not who it names, as its byline author is not: Player's Who &
    what leaves both out (``app_news_rail.article_nodes``). Otherwise every publisher has an
    organisation page listing its whole output."""
    assert (
        relational_view.build_org_card(corpus, PUBLISHER, news=True, viewer=Viewer.PUBLIC) is None
    )
    assert relational_view.resolve_entity(corpus, "Daily Example", news=True) is None
    index = kg_index.get_kg_index(corpus, viewer=Viewer.ADMIN)
    assert PUBLISHER not in index.org_to_arts


def _ids(entities: object) -> set[str]:
    return {e.id for e in entities}  # type: ignore[attr-defined]


@pytest.mark.parametrize("news", [False, True])
def test_a_news_only_entitys_card_lists_what_its_articles_also_name(
    corpus: Path, news: bool
) -> None:
    """W1-a (database, 2026-12-13): a card's related people, organisations and topics count every
    item that names the entity, articles too, so an entity only articles name has them. Never a
    byline author or the article's own publisher. The Show news setting decides what is listed, not
    what is counted (ADR-188)."""
    person = _card("person", corpus, PERSON, news=news)
    org = _card("organization", corpus, ORG, news=news)
    topic = _card("topic", corpus, TOPIC, news=news)
    assert {TOPIC, "topic:erosion-soil"} <= _ids(person.related_topics)  # type: ignore[attr-defined]
    assert PERSON in _ids(org.related_people)  # type: ignore[attr-defined]
    assert ORG_WRITTEN in _ids(org.related_orgs)  # type: ignore[attr-defined]
    assert TOPIC in _ids(org.related_topics)  # type: ignore[attr-defined]
    assert PERSON in _ids(topic.related_people)  # type: ignore[attr-defined]
    for card in (person, org, topic):
        listed = _ids(card.related_people) | _ids(getattr(card, "related_orgs", []))  # type: ignore[attr-defined]
        assert not listed & {AUTHOR, "person:ana-example", PUBLISHER}, listed


def test_an_entity_with_episodes_also_counts_its_articles_but_not_a_review_one(
    rows_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One rule for every entity: an organisation episodes name lists who its articles name too
    (``soil-report`` names it as ``ORG_WRITTEN``, joined to ``ORG_BOTH``). With that article in
    review, the public's card leaves its people out and the admin's keeps them (W5)."""
    monkeypatch.setattr(kg_index, "_canonical_topic_org_ids", lambda: {ORG_WRITTEN: ORG_BOTH})
    perf_cache.clear()
    with corpus_rows_settled():
        before = relational_view.build_org_card(rows_corpus, ORG_BOTH, viewer=Viewer.PUBLIC)
        assert before is not None and PERSON in _ids(before.related_people)
        _review(rows_corpus, _item_id(rows_corpus, _NEWS))
        public = relational_view.build_org_card(rows_corpus, ORG_BOTH, viewer=Viewer.PUBLIC)
        admin = relational_view.build_org_card(rows_corpus, ORG_BOTH, viewer=Viewer.ADMIN)
    assert public is not None and PERSON not in _ids(public.related_people)
    assert admin is not None and PERSON in _ids(admin.related_people)
