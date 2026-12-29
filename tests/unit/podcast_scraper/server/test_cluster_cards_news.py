"""Theme and storyline cards with their news articles (the news release's piece F).

The grouping files are Common's; here a copy of the app validation corpus gets ``news_item_ids`` on
one theme member and one storyline member, and the groupings an extension provides are stood in
for by maps read from the same files.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import pytest

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import groupings
from podcast_scraper.server import catalog_cache, relational_view as rv
from podcast_scraper.server.schemas import AppClusterCard, AppClusterCardWithNews

_FIXTURE = Path("tests/fixtures/app-validation-corpus")
_THEME = "tc:alerting-actionability"
_STORYLINE = "thc:managing-risk"
_SUMMARY_NEW = "item:news_article:a8d6e89ce92ef7521ed5"  # serveable summary, 2026-11-17
_METADATA_OLD = "item:news_article:6f5ab0dc6a7c03409dbf"  # soil-report: metadata, 2026-11-16
_NONE = "item:news_article:2043d8230c86beddfb95"  # serveable none


def _clusters(doc: Dict[str, Any]) -> list:
    holder = doc["data"] if isinstance(doc.get("data"), dict) else doc
    return list(holder["clusters"])


def _add_news(path: Path, cluster_id: str, per_member: list) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    cluster = next(c for c in _clusters(doc) if c["graph_compound_parent_id"] == cluster_id)
    for member, ids in zip(cluster["members"], per_member):
        member["news_item_ids"] = sorted(ids)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _map(path: Path, id_key: str, label_key: str) -> Dict[str, Dict[str, Any]]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, Any]] = {}
    for c in _clusters(doc):
        for m in c["members"]:
            out[m["topic_id"]] = {
                id_key: c["graph_compound_parent_id"],
                label_key: c.get("canonical_label") or "",
            }
    return out


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "v3"
    shutil.copytree(_FIXTURE / "v3", root)
    themes = root / "search" / "topic_clusters.json"
    storylines = root / "enrichments" / "topic_theme_clusters.json"
    # Two members name the same item; the card lists it once.
    _add_news(themes, _THEME, [[_METADATA_OLD, _NONE], [_SUMMARY_NEW, _METADATA_OLD]])
    _add_news(storylines, _STORYLINE, [[_SUMMARY_NEW], []])
    stand_in = groupings.TopicGroupings(
        theme_map_by_topic=lambda r: _map(
            r / "search" / "topic_clusters.json", "cluster_id", "cluster_label"
        ),
        storyline_map_by_topic=lambda r: _map(
            r / "enrichments" / "topic_theme_clusters.json", "storyline_id", "storyline_label"
        ),
    )
    monkeypatch.setattr(groupings, "installed", lambda: stand_in)
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(_FIXTURE / "publishers.fixture.yaml"))
    # The rows hold one corpus root at a time: reading the catalog imports this copy.
    catalog_cache.cached_catalog(root, viewer=Viewer.ADMIN)
    return root


def test_without_news_the_card_lists_no_articles(corpus: Path) -> None:
    card = rv.build_theme_card(corpus, _THEME, viewer=Viewer.PUBLIC)
    assert type(card) is AppClusterCard
    assert "articles" not in card.model_dump() and "article_count" not in card.model_dump()


def test_a_theme_card_lists_its_members_articles_newest_first_without_none(corpus: Path) -> None:
    plain = rv.build_theme_card(corpus, _THEME, viewer=Viewer.PUBLIC)
    card = rv.build_theme_card(corpus, _THEME, news=True, viewer=Viewer.PUBLIC)
    assert isinstance(card, AppClusterCardWithNews) and plain is not None
    assert [a.item_id for a in card.articles] == [_SUMMARY_NEW, _METADATA_OLD]
    assert card.article_count == 2
    assert card.episode_count == plain.episode_count
    assert card.model_dump(exclude={"articles", "article_count"}) == plain.model_dump()
    by_id = {a.item_id: a for a in card.articles}
    assert by_id[_SUMMARY_NEW].summary and not by_id[_METADATA_OLD].summary
    assert "body" not in json.dumps(card.model_dump())


def _score(path: Path, cluster_id: str, scores: Dict[str, float]) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    cluster = next(c for c in _clusters(doc) if c["graph_compound_parent_id"] == cluster_id)
    cluster["news_scores"] = scores
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_a_storylines_news_is_its_scored_set_served_only(corpus: Path) -> None:
    """Plan row 30 P2 (operator 2026-12-02): a storyline's news is its scored set
    (``news_scores``), served items only, not the union over its member topics' articles that
    brought off-subject news in through one peripheral topic (l3-review W1)."""
    _score(
        corpus / "enrichments" / "topic_theme_clusters.json",
        _STORYLINE,
        {_METADATA_OLD: 1.0, _NONE: 3.0, "item:news_article:nowhere": 2.0},
    )
    card = rv.build_storyline_card(corpus, _STORYLINE, news=True, viewer=Viewer.PUBLIC)
    assert isinstance(card, AppClusterCardWithNews)
    assert [a.item_id for a in card.articles] == [_METADATA_OLD] and card.article_count == 1


def test_a_file_without_news_item_ids_gives_no_articles(corpus: Path) -> None:
    card = rv.build_storyline_card(corpus, "thc:" + "nothing", news=True, viewer=Viewer.PUBLIC)
    assert card is None
    other = next(
        c["graph_compound_parent_id"]
        for c in _clusters(json.loads((corpus / "search" / "topic_clusters.json").read_text()))
        if c["graph_compound_parent_id"] != _THEME
    )
    card = rv.build_theme_card(corpus, other, news=True, viewer=Viewer.PUBLIC)
    assert card is not None and card.articles == [] and card.article_count == 0


def test_a_theme_lists_the_articles_of_its_news_only_topics(corpus: Path) -> None:
    """Themes schema 3: news-only topics that joined by meaning sit in ``news_members`` with their
    own ``news_item_ids``; the card takes the union with the podcast members' items."""
    path = corpus / "search" / "topic_clusters.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    other = next(c for c in _clusters(doc) if c["graph_compound_parent_id"] != _THEME)
    other["news_members"] = [
        {
            "topic_id": "topic:only-in-the-news",
            "label": "Only in the news",
            "news_item_ids": [_SUMMARY_NEW, _NONE],
            "similarity": 0.9,
        }
    ]
    path.write_text(json.dumps(doc), encoding="utf-8")
    card = rv.build_theme_card(
        corpus, other["graph_compound_parent_id"], news=True, viewer=Viewer.PUBLIC
    )
    assert isinstance(card, AppClusterCardWithNews)
    assert [a.item_id for a in card.articles] == [_SUMMARY_NEW]


def test_a_grouping_card_counts_its_articles_whatever_is_asked(corpus: Path) -> None:
    """RFC-139 §1, §6: ``counts`` per source type with news shown or not; the articles are listed
    only when asked."""
    plain = rv.build_theme_card(corpus, _THEME, viewer=Viewer.PUBLIC)
    card = rv.build_theme_card(corpus, _THEME, news=True, viewer=Viewer.PUBLIC)
    assert plain is not None and isinstance(card, AppClusterCardWithNews)
    assert (
        plain.counts == card.counts == {"podcast_episode": plain.episode_count, "news_article": 2}
    )
    assert plain.episode_count > 0


@pytest.mark.parametrize("kind,grouping", [("theme", _THEME), ("storyline", _STORYLINE)])
def test_a_rails_counts_are_its_cards(corpus: Path, kind: str, grouping: str) -> None:
    build = rv.build_theme_card if kind == "theme" else rv.build_storyline_card
    card = build(corpus, grouping, viewer=Viewer.PUBLIC)
    assert card is not None
    assert rv.grouping_counts(corpus, grouping, kind) == card.counts  # type: ignore[arg-type]
    assert rv.grouping_counts(corpus, "tc:" + "nothing", "theme") == {}


def _articles_only(corpus: Path) -> None:
    """Player's repro: a theme and a storyline whose member topics no episode names, one article
    giving both (O2 lets news topics form groupings)."""
    members = [{"topic_id": f"topic:wire-{n}", "label": f"Wire {n}"} for n in range(4)]
    # The groupings import refuses a member with no entity row: the article's KG names these topics.
    kg = next(corpus.glob("sources/news_article/**/risk-desks.kg.json"))
    graph = json.loads(kg.read_text(encoding="utf-8"))
    for m in members:
        graph["nodes"].append(
            {"id": m["topic_id"], "type": "Topic", "properties": {"label": m["label"]}}
        )
        graph["edges"].append({"type": "MENTIONS", "from": m["topic_id"], "to": _SUMMARY_NEW})
    kg.write_text(json.dumps(graph), encoding="utf-8")
    themes = corpus / "search" / "topic_clusters.json"
    doc = json.loads(themes.read_text(encoding="utf-8"))
    holder = doc["data"] if isinstance(doc.get("data"), dict) else doc
    holder["clusters"].append(
        {
            "graph_compound_parent_id": "tc:wire-desks",
            "canonical_label": "Wire desks",
            "members": [{**m, "episode_ids": [], "news_item_ids": [_SUMMARY_NEW]} for m in members],
        }
    )
    themes.write_text(json.dumps(doc), encoding="utf-8")
    storylines = corpus / "enrichments" / "topic_theme_clusters.json"
    doc = json.loads(storylines.read_text(encoding="utf-8"))
    holder = doc["data"] if isinstance(doc.get("data"), dict) else doc
    holder["clusters"].append(
        {
            "graph_compound_parent_id": "thc:wire-stories",
            "canonical_label": "Wire stories",
            "members": members,
            "news_scores": {_SUMMARY_NEW: 0.9},
        }
    )
    storylines.write_text(json.dumps(doc), encoding="utf-8")
    # A file changed since the import: reading the catalog imports the corpus again.
    catalog_cache.cached_catalog(corpus, viewer=Viewer.ADMIN)


@pytest.mark.parametrize(
    "kind,grouping", [("theme", "tc:wire-desks"), ("storyline", "thc:wire-stories")]
)
def test_a_grouping_only_articles_give_has_its_card_whatever_the_setting(
    corpus: Path, kind: str, grouping: str
) -> None:
    """RFC-139 §6: theme and storyline pages follow the entity rule, never not found."""
    _articles_only(corpus)
    build = rv.build_theme_card if kind == "theme" else rv.build_storyline_card
    hidden = build(corpus, grouping, viewer=Viewer.PUBLIC)
    assert hidden is not None and type(hidden) is AppClusterCard
    assert hidden.episodes == [] and hidden.episode_count == 0
    assert hidden.counts == {"news_article": 1}
    shown = build(corpus, grouping, news=True, viewer=Viewer.PUBLIC)
    assert isinstance(shown, AppClusterCardWithNews)
    assert [a.item_id for a in shown.articles] == [_SUMMARY_NEW]
    assert rv.grouping_counts(corpus, grouping, kind) == hidden.counts  # type: ignore[arg-type]


def test_a_grouping_with_no_episode_and_no_article_has_no_card(corpus: Path) -> None:
    _articles_only(corpus)
    path = corpus / "search" / "topic_clusters.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    holder = doc["data"] if isinstance(doc.get("data"), dict) else doc
    for c in holder["clusters"]:
        if c["graph_compound_parent_id"] == "tc:wire-desks":
            for m in c["members"]:
                m["news_item_ids"] = []
    path.write_text(json.dumps(doc), encoding="utf-8")
    catalog_cache.cached_catalog(corpus, viewer=Viewer.ADMIN)
    assert rv.build_theme_card(corpus, "tc:wire-desks", viewer=Viewer.PUBLIC) is None
