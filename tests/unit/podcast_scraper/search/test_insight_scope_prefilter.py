"""A speaker or topic scope served from rows is one SQL prefilter
(``intents.insight_scope_matches``), not a build of every episode's GI (review of #2721, finding 4).

The oracle is the whole build it replaces: every episode's GI built from rows, read by
``corpus_search._insight_scopes_from_gi`` as ``_cached_insight_scopes`` reads it, kept where the
insight is shown (``attributed``) and the scope's keys match as ``_tier_scope`` matches them. The
prefilter must return the same ``(episode, insight)`` pairs for every speaker and topic of the
fixture, and for fragments of their ids and labels."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Set, Tuple

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.corpus_attribution import derive_attribution
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import corpus_search
from podcast_scraper.search.episode_gi import RowsEpisodeGi, topic_key
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _mention,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote, _typed

Pair = Tuple[str, str]


def _fixture(conn: Connection) -> RowsEpisodeGi:  # noqa: F811
    source = _source(conn)
    ada = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    ada_alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=ada)
    countess = _typed(conn, "person:countess", "person", "The Countess", canonical_id=ada)
    babbage = _typed(conn, "person:charles-babbage", "person", "Charles Babbage")
    raw = _typed(conn, "person:speaker-07", "person", "SPEAKER_07")
    host = _typed(conn, "person:host", "person", "Host")
    open_models = _typed(
        conn, "topic:fine-tuning-open-source-models", "topic", "fine-tuning open-source models"
    )
    _typed(conn, "topic:model-tuning", "topic", "model   tuning", canonical_id=open_models)
    climate = _typed(conn, "topic:climate-change", "topic", "Climate Change")
    diet = _typed(conn, "topic:diet", "topic", "Diet")
    _typed(conn, "topic:unlabelled", "topic", "")
    org_named = _typed(conn, "org:openai", "org", "OpenAI")

    items: Dict[str, int] = {}

    def episode(n: str, **kw: Any) -> tuple[int, int]:
        item = _item(conn, source, n, served=kw.pop("served", 1), **{"has_gi": True, **kw})
        if kw.get("has_gi", True) and item:
            items[f"item:{n}"] = item
        return item, _document(conn, item)

    # (insight, speakers of its quotes, topics ABOUT, insight columns)
    def insight(
        item: int, doc: int, n: str, speakers: list[Optional[int]], topics: list[int], **kw
    ):
        i = _insight(conn, item, doc, n, int(n[-1]) if n[-1].isdigit() else 1, **kw)
        for k, spk in enumerate(speakers, 1):
            _quote(conn, item, doc, f"{n}-{k}", i, k, speaker_id=spk)
        for t in topics:
            _mention(conn, i, t, item)
        return i

    one, d1 = episode("1")
    insight(one, d1, "a1", [ada_alias], [open_models, diet])
    insight(one, d1, "a2", [countess, babbage], [climate])
    insight(one, d1, "a3", [None], [diet])  # no named speaker, no raw one: shown
    insight(one, d1, "a4", [raw], [diet])  # only a raw label: not shown
    insight(one, d1, "a5", [raw, babbage], [diet])  # a raw and a named: shown, by the named
    insight(one, d1, "a6", [host], [])  # no topic
    # Not shown: the writer stores surfaceable false exactly where GI routed it connect.
    insight(one, d1, "a7", [ada], [open_models], surfaceable=False, routing_tag="connect")
    insight(one, d1, "a8", [ada], [open_models], visible=False)  # not an insight at all
    insight(one, d1, "a9", [ada], [open_models], routing_tag="drop")
    two, d2 = episode("2")
    newer = _document(conn, two, version=2, supersedes_id=d2)
    insight(two, d2, "b1", [ada], [diet])  # on a superseded document
    insight(two, newer, "b2", [babbage, ada_alias], [climate, open_models])
    insight(two, newer, "b3", [babbage], [])
    _mention(conn, insight(two, newer, "b4", [host], []), org_named, two)  # ABOUT an org
    _mention(conn, insight(two, newer, "b5", [host], []), diet, two, kind="MENTIONS_OBJECT")
    news, dn = episode("3", content_type="news_article")
    insight(news, dn, "c1", [babbage], [climate])
    unserved, du = episode("4", served=0)
    insight(unserved, du, "d1", [babbage], [climate])
    nogi, dg = episode("5", has_gi=False)
    insight(nogi, dg, "e1", [babbage], [climate])

    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    # What every evidence writer stores for the items it touched (corpus_attribution).
    derive_attribution(conn)
    served = {n: i for n, i in items.items() if n not in ("item:4", "item:5")}
    return RowsEpisodeGi(served, intents.topic_group_labels(conn), connect, viewer=Viewer.ADMIN)


def _old(
    gi: RowsEpisodeGi,
    conn: Connection,  # noqa: F811
    speaker: Optional[str],
    topic: Optional[str],
):
    """The whole build's matches, as ``_tier_scope`` reads ``_cached_insight_scopes``."""
    id_map = intents.entity_id_map(conn, ("person",))
    s_key, t_key = (speaker or "").lower(), topic_key(topic or "")
    found: Set[Pair] = set()
    for episode, art in gi.items():
        for r in corpus_search._insight_scopes_from_gi(
            episode, art, id_map, rows=True, group_labels=gi.topic_labels
        ):
            if (
                r.visible
                and (not speaker or any(s_key in s for s in r.speakers))
                and (not topic or any(t_key in t for t in r.topics))
            ):
                found.add((r.episode_id, r.insight_id))
    return found


def _new(gi: RowsEpisodeGi, speaker: Optional[str], topic: Optional[str]) -> Set[Pair]:
    return gi.scope_matches(
        speaker_key=(speaker or "").lower() if speaker else None,
        topic_key=topic_key(topic) if topic else None,
    )


SPEAKERS = [
    "person:ada-lovelace",
    "person:ada",
    "person:countess",
    "person:charles-babbage",
    "person:speaker-07",
    "person:host",
    "ada",
    "Lovelace",
    "countess",
    "BABBAGE",
    "speaker",
    "host",
    "person:",
    "7",
    "nobody",
]
TOPICS = [
    "topic:fine-tuning-open-source-models",
    "topic:model-tuning",
    "topic:climate-change",
    "topic:diet",
    "fine-tuning open-source models",
    "model   tuning",
    "Climate Change",
    "open source models",
    "Open-Source  Models",
    "model tuning",
    "fine-tuning",
    "tuning",
    "climate",
    "diet",
    "topic:",
    "openai",
    "unlabelled",
    "nothing like it",
]


def test_the_prefilter_matches_the_whole_build_for_every_speaker_and_topic(
    conn: Connection,  # noqa: F811
) -> None:
    gi = _fixture(conn)
    checked = 0
    for speaker, topic in [
        *[(s, None) for s in SPEAKERS],
        *[(None, t) for t in TOPICS],
        *[(s, t) for s in SPEAKERS for t in TOPICS],
    ]:
        assert _new(gi, speaker, topic) == _old(gi, conn, speaker, topic), (speaker, topic)
        checked += 1
    assert checked == len(SPEAKERS) + len(TOPICS) + len(SPEAKERS) * len(TOPICS)
    conn.rollback()


def test_the_fixture_exercises_the_rules(conn: Connection) -> None:  # noqa: F811
    """The parity above is not trivially empty: the visibility, group and normalisation rules
    each change an answer."""
    gi = _fixture(conn)
    ada = _new(gi, "person:ada-lovelace", None)
    # a1 and a2's first named quotes are the group's; b2's is babbage's, so b2 is not ada's (plan
    # row 22 H1); a7 is not shown, a8 and a9 are no insights.
    both = {("item:1", "insight:a1"), ("item:1", "insight:a2")}
    assert ("item:2", "insight:b2") in _new(gi, "babbage", None)
    assert ("item:1", "insight:a2") not in _new(gi, "babbage", None)
    assert ada == both, ada
    assert _new(gi, "countess", None) == both
    # a raw label is no speaker: a4 is not shown, a5 is, by its first named quote.
    assert _new(gi, "speaker", None) == set()
    assert ("item:1", "insight:a5") in _new(gi, "babbage", None)
    assert ("item:1", "insight:a4") not in _new(gi, "babbage", None)
    # a topic by any label in its group, hyphen- and whitespace-insensitively.
    assert _new(gi, None, "Model Tuning") == _new(gi, None, "open-source  models")
    assert ("item:1", "insight:a1") in _new(gi, None, "model tuning")
    # an unserved item, an item without GI, a mention that is not ABOUT, or an org: none.
    assert not {e for e, _ in _new(gi, None, "climate")} & {"item:4", "item:5"}
    assert _new(gi, None, "openai") == set()
    assert ("item:3", "insight:c1") in _new(gi, None, "climate")
    assert _new(gi, None, None) == set()
    conn.rollback()


def test_a_speaker_or_topic_scope_is_two_statements_and_both_three(
    conn: Connection,  # noqa: F811
) -> None:
    from sqlalchemy import event

    gi = _fixture(conn)
    seen: list[str] = []

    def count(_conn: Any, _cur: Any, statement: str, *_a: Any) -> None:
        seen.append(statement)

    event.listen(conn, "before_cursor_execute", count)
    try:
        _new(gi, None, "diet")
        topic_statements, seen[:] = len(seen), []
        _new(gi, "ada", "diet")
        both_statements = len(seen)
    finally:
        event.remove(conn, "before_cursor_execute", count)
    # Each scope counts its canonicals first (MAX_SCOPE_CANONICALS), then one read of the insights.
    assert (topic_statements, both_statements) == (2, 3)
    conn.rollback()


@pytest.mark.parametrize("keys", [{}, {"speaker_key": None, "topic_key": None}])
def test_no_scope_matches_nothing_and_reads_nothing(
    conn: Connection,  # noqa: F811
    keys: dict,
) -> None:
    assert intents.insight_scope_matches(conn, **keys, viewer=Viewer.ADMIN) == set()


def test_the_search_scope_builds_no_episode_gi(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    from pathlib import Path

    gi = _fixture(conn)

    def no_build(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("an episode's GI was built to resolve a scope")

    monkeypatch.setattr(gi, "_build", no_build)
    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _root, **_k: gi)
    scope = corpus_search._tier_scope(
        Path("/nowhere"), speaker="countess", topic="diet", viewer=Viewer.ADMIN
    )
    assert scope is not None
    assert scope["insight"] == {
        "episode_id__in": ["item:1"],
        "source_id__in": ["insight:a1"],
    }
    assert corpus_search._tier_scope(
        Path("/nowhere"), speaker="nobody", topic=None, viewer=Viewer.ADMIN
    ) == {"insight": None}
    conn.rollback()


def test_a_topic_scope_reads_the_kg_topic_rows_of_every_matching_group_by_its_canonical(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Plan row 22, M1: the index names a topic by its canonical, so "model tuning" (a member's
    label) finds its group's row, ``topic:fine-tuning-open-source-models``, whose id holds no
    "model-tuning"; the result filter keeps that row by the group's labels."""
    from pathlib import Path

    from podcast_scraper.search.cli_handlers import _hit_passes_topic_filter

    gi = _fixture(conn)
    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _root, **_k: gi)
    scope = corpus_search._tier_scope(
        Path("/nowhere"), speaker=None, topic="model tuning", viewer=Viewer.ADMIN
    )
    assert scope is not None
    assert scope["aux"] == {
        "doc_type": "kg_topic",
        "source_id__in": ["topic:fine-tuning-open-source-models"],
    }
    assert intents.topic_scope_canonicals(conn, topic_key("climate")) == ["topic:climate-change"]
    assert intents.topic_scope_canonicals(conn, topic_key("nothing such")) == []
    row = {"doc_type": "kg_topic", "source_id": "topic:fine-tuning-open-source-models"}
    assert _hit_passes_topic_filter(row, "model tuning", gi)
    assert not _hit_passes_topic_filter(row, "climate", gi)
    conn.rollback()


def test_a_scope_matching_more_canonicals_than_the_cap_is_refused_before_the_insights_are_read(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Plan row 38: speaker=a matched 11,545 people on the prod snapshot and its insights read
    passed the 5 s statement timeout, a 500. Over :data:`intents.MAX_SCOPE_CANONICALS` the scope is
    refused (``ScopeTooBroad``, the route's 400) by the cheap canonical lookup alone; at the cap it
    is searched."""
    from sqlalchemy import event

    gi = _fixture(conn)
    # "person:" names 4 canonical people (ada's group, babbage, speaker-07, host); "topic:" 4
    # canonical topics (open models' group, climate, diet, unlabelled).
    monkeypatch.setattr(intents, "MAX_SCOPE_CANONICALS", 4)
    assert _new(gi, "person:", None) == _old(gi, conn, "person:", None)
    assert _new(gi, None, "topic:") == _old(gi, conn, None, "topic:")
    monkeypatch.setattr(intents, "MAX_SCOPE_CANONICALS", 3)
    seen: list[str] = []

    def count(_conn: Any, _cur: Any, statement: str, *_a: Any) -> None:
        seen.append(statement)

    event.listen(conn, "before_cursor_execute", count)
    try:
        for speaker, topic, scope in [
            ("person:", None, "speaker"),
            (None, "topic:", "topic"),
            ("ada", "topic:", "topic"),
        ]:
            seen[:] = []
            with pytest.raises(intents.ScopeTooBroad) as refused:
                _new(gi, speaker, topic)
            assert (refused.value.scope, refused.value.matched) == (scope, 4)
            assert not [s for s in seen if "insight_mentions" in s or "insight_attribution" in s]
    finally:
        event.remove(conn, "before_cursor_execute", count)
    assert _new(gi, "babbage", "climate") == _old(gi, conn, "babbage", "climate")
    conn.rollback()


def test_the_word_check_before_the_topic_key_match_never_changes_it(
    conn: Connection,  # noqa: F811
) -> None:
    """``intents._topic_key_contains`` runs the regular expression only where every word of the
    key is in the lowered value (database's review R4); the answer is the bare match's for ids,
    labels, hyphens, whitespace runs, case, accents and keys that are no topic key at all."""
    from sqlalchemy import func, literal, select

    values = [
        "topic:acqui-hire-strategy",
        "acqui-hire strategies",
        "Fine-Tuning  Open-Source\tModels",
        "Kraków mass shooting",
        "AI",
        "",
        "50% growth_rate",
    ]
    keys = [
        "acqui hire",
        "hire strategy",
        "tuning open",
        "open source models",
        "kraków",
        "ai",
        "AI",
        "a-b",
        "",
        " ",
        "%",
        "_",
        "growth_rate",
        "50% growth",
        "model  tuning",
    ]
    checked = 0
    for value in values:
        for key in keys:
            bare = func.strpos(intents._topic_key_of(literal(value)), key) > 0
            new = intents._topic_key_contains(literal(value), key)
            assert conn.execute(select(bare, new)).one() in [(True, True), (False, False)], (
                value,
                key,
            )
            checked += 1
    assert checked == len(values) * len(keys)
    assert conn.execute(
        select(intents._topic_key_contains(literal("Open-Source  Models"), "source models"))
    ).scalar_one()
