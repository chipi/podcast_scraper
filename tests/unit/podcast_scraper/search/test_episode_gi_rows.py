"""Search's GI served from rows (``search.episode_gi``): the result filters, the speaker and topic
scopes, the visibility rule and a hit's supporting quotes read each episode's GI built from rows,
by the stated differences (database, 2026-11-30): an insight is shown when its row is
``attributed``, a quote's speaker is the canonical's id and a speaker scope finds the whole group,
and a topic scope matches the labels of the topic's canonical group, hyphen- and
whitespace-insensitively (in file mode too)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import pytest
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search import cli_handlers, corpus_search
from podcast_scraper.search.cli_handlers import (
    _enrich_hit,
    _hit_passes_cli_filters,
    _insight_passes_topic_filter,
)
from podcast_scraper.search.episode_gi import (
    episode_gi,
    file_gi_paths,
    gi_view,
    RowsEpisodeGi,
    shown_insight_ids,
    speaker_ids,
    topic_key,
)
from podcast_scraper.search.protocol import SearchResult
from tests._corpus_rows import corpus_rows_settled
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _mention,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote, _typed

ID_MAP = {"person:ada": "person:ada-lovelace", "person:countess": "person:ada-lovelace"}


def _corpus(conn: Connection) -> tuple[str, RowsEpisodeGi]:  # noqa: F811
    source = _source(conn)
    item = _item(conn, source, "1", served=1, has_gi=True)
    doc = _document(conn, item)
    canon = _typed(conn, "person:ada-lovelace", "person", "Ada Lovelace")
    alias = _typed(conn, "person:ada", "person", "Ada", canonical_id=canon)
    _typed(conn, "person:countess", "person", "The Countess", canonical_id=canon)
    topic = _typed(
        conn, "topic:fine-tuning-open-source-models", "topic", "fine-tuning open-source models"
    )
    _typed(conn, "topic:model-tuning", "topic", "model tuning", canonical_id=topic)
    shown = _insight(conn, item, doc, "a", 1)
    hidden = _insight(conn, item, doc, "b", 2, surfaceable=False, routing_tag="connect")
    _quote(conn, item, doc, "q1", shown, 1, speaker_id=alias, start_ms=1000, end_ms=1500)
    _quote(conn, item, doc, "q2", hidden, 1, speaker_id=alias)
    _mention(conn, shown, topic, item)
    episode = "item:1"

    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    labels = intents.topic_group_labels(conn)
    return str(episode), RowsEpisodeGi({str(episode): item}, labels, connect, viewer=Viewer.ADMIN)


def _hit(episode: str, source_id: str, doc_type: str = "insight") -> SearchResult:
    return SearchResult(
        doc_id=f"{doc_type}:{source_id}",
        score=1.0,
        metadata={"doc_type": doc_type, "episode_id": episode, "source_id": source_id},
    )


def _passes(hit: SearchResult, gi: Any, **kw: Any) -> bool:
    args: Dict[str, Any] = {
        "feed_substr": None,
        "since_dt": None,
        "speaker_substr": None,
        "topic_substr": None,
        "grounded_only": False,
        "gi_by_episode": gi,
        "id_map": ID_MAP,
        **kw,
    }
    return bool(_hit_passes_cli_filters(hit, **args))


def test_the_topic_group_labels_are_every_label_of_the_canonical_group(
    conn: Connection,  # noqa: F811
) -> None:
    _corpus(conn)
    labels = intents.topic_group_labels(conn)
    both = ["fine-tuning open-source models", "model tuning"]
    assert labels["topic:fine-tuning-open-source-models"] == both
    assert labels["topic:model-tuning"] == both
    conn.rollback()


def test_the_filters_read_the_rows_gi_by_the_stated_rules(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    hit = _hit(episode, "insight:a")
    # Speaker: the quote names the canonical; a scope by any id in the group finds it.
    for scope in ("ada-lovelace", "person:ada", "countess"):
        assert _passes(hit, gi, speaker_substr=scope), scope
    assert not _passes(hit, gi, speaker_substr="babbage")
    # Topic: id, label and the group's labels, hyphen- and whitespace-insensitive.
    for scope in ("open source models", "Open-Source  Models", "model tuning", "fine-tuning"):
        assert _passes(hit, gi, topic_substr=scope), scope
    assert not _passes(hit, gi, topic_substr="climate")
    # A quote hit's speaker is read from the episode's GI.
    assert _passes(_hit(episode, "quote:q1", "quote"), gi, speaker_substr="countess")
    assert not _passes(_hit("no-such-episode", "insight:a"), gi, speaker_substr="ada")
    conn.rollback()


def test_the_scopes_and_visibility_from_rows(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    scopes = {
        s.insight_id: s
        for e, art in gi.items()
        for s in corpus_search._insight_scopes_from_gi(
            e, art, ID_MAP, rows=True, group_labels=gi.topic_labels
        )
    }
    assert (scopes["insight:a"].visible, scopes["insight:b"].visible) == (True, False)
    assert set(scopes["insight:a"].speakers) == {
        "person:ada-lovelace",
        "person:ada",
        "person:countess",
    }
    assert "open source models" not in scopes["insight:a"].topics
    assert any("open source models" in t for t in scopes["insight:a"].topics)
    assert "model tuning" in scopes["insight:a"].topics
    visible = corpus_search._VisibleInsights(gi)
    assert (episode, "insight:a") in visible and (episode, "insight:b") not in visible
    assert list(visible) == [(episode, "insight:a")]
    conn.rollback()


def test_a_hits_supporting_quotes_come_from_rows(conn: Connection) -> None:  # noqa: F811
    episode, gi = _corpus(conn)
    row = _enrich_hit(_hit(episode, "insight:a"), gi, docs={})
    assert [
        (q["quote_id"], q["speaker_id"], q["timestamp_start_ms"]) for q in row["supporting_quotes"]
    ] == [("quote:q1", "person:ada-lovelace", 1000)]
    assert file_gi_paths(gi) == {}
    assert episode_gi(gi, "no-such-episode") is None
    conn.rollback()


def test_a_file_topic_scope_is_hyphen_and_whitespace_insensitive(tmp_path: Path) -> None:
    art = {
        "nodes": [
            {"id": "insight:i", "type": "Insight", "properties": {}},
            {
                "id": "topic:fine-tuning-open-source-models",
                "type": "Topic",
                "properties": {"label": "fine-tuning open source models"},
            },
        ],
        "edges": [
            {"type": "ABOUT", "from": "insight:i", "to": "topic:fine-tuning-open-source-models"}
        ],
    }
    for scope in ("open-source models", "open source models", "OPEN   SOURCE"):
        assert _insight_passes_topic_filter(art, "insight:i", scope), scope
    assert not _insight_passes_topic_filter(art, "insight:i", "closed source")
    path = tmp_path / "e.gi.json"
    path.write_text(json.dumps(art), encoding="utf-8")
    hit = _hit("e", "insight:i")
    assert _passes(hit, {"e": path}, topic_substr="open-source models")
    assert not _passes(hit, {"e": tmp_path / "missing.gi.json"}, topic_substr="open")
    (tmp_path / "bad.gi.json").write_text("{", encoding="utf-8")
    assert gi_view(tmp_path / "bad.gi.json") is None
    assert topic_key(" Open-Source\tModels ") == "open source models"
    # A kg_topic hit's slug and label compare the same way.
    kg = SearchResult(
        doc_id="kg",
        score=1.0,
        metadata={"doc_type": "kg_topic", "source_id": "topic:open-source-models"},
    )
    assert _passes(kg, {}, topic_substr="open source models")


def test_a_speaker_scope_finds_the_group_only_served_from_rows() -> None:
    assert speaker_ids("person:ada", ID_MAP) == (
        "person:ada",
        "person:ada-lovelace",
        "person:countess",
    )
    assert speaker_ids("person:x", {}) == ("person:x",)
    # In file mode a sibling's id does not find the quote: the files' rule is unchanged.
    art = {
        "nodes": [
            {"id": "insight:i", "type": "Insight", "properties": {}},
            {"id": "quote:q", "type": "Quote", "properties": {"speaker_id": "person:ada"}},
        ],
        "edges": [{"type": "SUPPORTED_BY", "from": "insight:i", "to": "quote:q"}],
    }
    scopes = corpus_search._insight_scopes_from_gi("e", art, ID_MAP)
    assert set(scopes[0].speakers) == {"person:ada", "person:ada-lovelace"}


class _BuiltGi(RowsEpisodeGi):
    """A rows GI map over artifacts already built (the rows' shape, through the read view)."""

    def __init__(self, built: Dict[str, Dict[str, Any]]) -> None:
        super().__init__({e: n for n, e in enumerate(built)}, {}, viewer=Viewer.ADMIN)
        self._built = built

    def __getitem__(self, episode_id: str) -> Dict[str, Any]:
        return self._built[episode_id]

    def items(self) -> Iterator[tuple[str, Dict[str, Any]]]:  # type: ignore[override]
        return iter(self._built.items())


def test_served_from_rows_the_speaker_groups_are_the_rows_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Served from rows the speaker scope's groups come from the rows' joins
    (``kg_index.served_entity_id_map``), not the file hook, which has none without Common or a
    ledger (review of #2721, item 6)."""
    from podcast_scraper import perf_cache, read_hooks
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
    from podcast_scraper.server import catalog_cache, kg_index

    art = {
        "nodes": [
            {"id": "insight:i", "type": "Insight", "properties": {"attributed": True}},
            {"id": "quote:q", "type": "Quote", "properties": {"speaker_id": "person:ada-lovelace"}},
        ],
        "edges": [{"type": "SUPPORTED_BY", "from": "insight:i", "to": "quote:q"}],
    }
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(
        corpus_search, "cached_episode_gi_paths", lambda _root, **_k: _BuiltGi({"e": art})
    )
    monkeypatch.setattr(read_hooks, "entity_id_map", lambda _root: {})
    asked: list[tuple[str, ...]] = []

    def served(types: tuple[str, ...]) -> Dict[str, str]:
        asked.append(types)
        return dict(ID_MAP)

    monkeypatch.setattr(kg_index, "served_entity_id_map", served)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: 7.0)
    # The id map is cached stale_ok: another test's entry would be served in place of this one's.
    perf_cache.clear()
    try:
        scopes = corpus_search._cached_insight_scopes(Path("/nowhere"), viewer=Viewer.ADMIN)
    finally:
        perf_cache.clear()
    assert [(s.insight_id, "person:countess" in s.speakers) for s in scopes] == [
        ("insight:i", True)
    ]
    assert asked == [("person",)]


def test_prefetch_builds_the_candidates_gi_in_one_connection(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 22 search M6: the visibility rule and the result filters read a candidate's GI
    one episode at a time, each a GI build from rows. ``prefetch`` builds the candidates' GI in one
    connection first, and the reads after it open none."""
    source = _source(conn)
    item_ids = {}
    for n in ("1", "2", "3"):
        item = _item(conn, source, n, served=1, has_gi=True)
        doc = _document(conn, item)
        shown = _insight(conn, item, doc, f"i{n}", 1)
        _quote(conn, item, doc, f"q{n}", shown, 1)
        item_ids[f"item:{n}"] = item
    opened = []

    @contextmanager
    def connect() -> Iterator[Connection]:
        opened.append(1)
        yield conn

    gi = RowsEpisodeGi(item_ids, {}, connect, viewer=Viewer.ADMIN)
    gi.prefetch(["item:1", "item:2", "item:3", "item:9"])
    assert len(opened) == 1
    assert all(gi[e].get("nodes") for e in item_ids)
    gi.prefetch(["item:2"])
    assert len(opened) == 1


def test_the_search_filters_prefetch_the_candidates_gi(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Under a topic filter, which reads an insight hit's GI, ``_filter_and_enrich`` asks a rows
    GI map for those hits' episodes once, before the filter reads them."""
    asked = []

    class Spy(RowsEpisodeGi):
        def prefetch(self, episode_ids: Any) -> None:
            asked.append(list(episode_ids))

        def __getitem__(self, episode_id: str) -> Dict[str, Any]:
            raise KeyError(episode_id)

    spy = Spy(
        {"item:1": 1, "item:2": 2},
        {},
        lambda: None,  # type: ignore[arg-type,return-value]
        viewer=Viewer.ADMIN,
    )
    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _d, **_k: spy)
    monkeypatch.setattr(corpus_search, "_speaker_id_map", lambda _d: {})
    monkeypatch.setattr(corpus_search, "_visible_insights", lambda _d, **_k: set())
    monkeypatch.setattr(corpus_search, "_enrich_lift_and_slice", lambda filtered, *a, **k: ([], {}))
    hits = [_hit("item:2", "i1"), _hit("item:1", "i2"), _hit("item:2", "i3", "quote")]
    corpus_search._filter_and_enrich(
        hits,
        tmp_path,
        types_norm=None,
        feed=None,
        since=None,
        speaker=None,
        topic="design",
        episode_id=None,
        grounded_only=False,
        top_k=10,
        dedupe_kg_surfaces=False,
        collect_cap=10,
        viewer=Viewer.ADMIN,
    )
    assert asked == [["item:2", "item:1"]]


def test_served_from_rows_the_insight_scopes_read_rows_with_the_corpus_dir_empty(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Plan row 22, the Search family: the speaker and topic scopes' GI (the result filters' scopes,
    the visibility rule and the SQL prefilter) come from rows through ``cached_episode_gi_paths``,
    with the corpus dir empty and the file map never asked for."""
    from podcast_scraper import perf_cache
    from podcast_scraper.db import engines
    from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
    from podcast_scraper.server import catalog_cache, kg_index

    episode, _ = _corpus(conn)

    @contextmanager
    def hold(_engine: Any = None) -> Iterator[Connection]:
        yield conn

    def refuse(*_a: Any) -> Any:
        raise AssertionError("served from rows, the GI file map was asked for")

    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
    monkeypatch.setattr(kg_index, "served_entity_id_map", lambda _types: dict(ID_MAP))
    monkeypatch.setattr(cli_handlers, "merged_episode_gi_paths", refuse)
    perf_cache.clear()
    try:
        scopes = {
            s.insight_id: s
            for s in corpus_search._cached_insight_scopes(tmp_path, viewer=Viewer.ADMIN)
        }
        assert (scopes["insight:a"].visible, scopes["insight:b"].visible) == (True, False)
        assert "person:countess" in scopes["insight:a"].speakers
        visible = corpus_search._visible_insights(tmp_path, viewer=Viewer.ADMIN)
        assert (episode, "insight:a") in visible and (episode, "insight:b") not in visible
        scope = corpus_search._tier_scope(
            tmp_path, speaker=None, topic="model tuning", viewer=Viewer.ADMIN
        )
        assert scope is not None
        assert scope["insight"] == {"episode_id__in": [episode], "source_id__in": ["insight:a"]}
        assert list(tmp_path.iterdir()) == []
    finally:
        perf_cache.clear()
        conn.rollback()


def test_a_prefetch_past_the_cap_keeps_the_kept_episodes_it_was_asked_for(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Plan row 38: ``prefetch`` left out the episodes already kept, then cleared the kept set
    when the rest did not fit, so those episodes were rebuilt one connection each when the
    filters read them (61 statements for one search on a dry0066 clone)."""
    from podcast_scraper.search import episode_gi

    monkeypatch.setattr(episode_gi, "_KEPT", 2)
    source = _source(conn)
    item_ids = {}
    for n in ("1", "2", "3"):
        item = _item(conn, source, n, served=1, has_gi=True)
        doc = _document(conn, item)
        _insight(conn, item, doc, f"i{n}", 1)
        item_ids[f"item:{n}"] = item
    opened = []

    @contextmanager
    def connect() -> Iterator[Connection]:
        opened.append(1)
        yield conn

    gi = RowsEpisodeGi(item_ids, {}, connect, viewer=Viewer.ADMIN)
    gi.prefetch(["item:1", "item:2"])
    gi.prefetch(["item:1", "item:3"])
    assert len(opened) == 2
    assert gi["item:1"].get("nodes") and gi["item:3"].get("nodes")
    assert len(opened) == 2, "an asked-for episode was built again after the prefetch"


@pytest.mark.parametrize(
    "speaker, asked",
    [(None, []), ("ann", [["item:2", "item:4", "item:1"]])],
)
def test_the_search_prefetches_only_the_episodes_whose_gi_a_hit_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, speaker: Any, asked: Any
) -> None:
    """Plan row 38: the filters read an insight hit's GI under a speaker or topic filter and a
    quote hit's under a speaker filter; a KG hit never, and a transcript hit only when it lifts,
    which the lift prefetches itself. The prefetch built every candidate's episode, 93-140 whole
    GI builds and 1.0-1.6 s of a new query on a dry0066 clone. With no filter nothing is built
    to judge the hits: their visibility is read for their insights alone, and the page's
    supporting quotes build their own episodes (batch 1, 2026-12-09)."""
    got = []

    class Spy(RowsEpisodeGi):
        def prefetch(self, episode_ids: Any) -> None:
            got.append(list(episode_ids))

        def __getitem__(self, episode_id: str) -> Dict[str, Any]:
            raise KeyError(episode_id)

    ids = {f"item:{n}": n for n in range(1, 6)}
    spy = Spy(ids, {}, lambda: None, viewer=Viewer.ADMIN)  # type: ignore[arg-type,return-value]
    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _d, **_k: spy)
    monkeypatch.setattr(corpus_search, "_speaker_id_map", lambda _d: {})
    monkeypatch.setattr(corpus_search, "_visible_insights", lambda _d, **_k: set())
    monkeypatch.setattr(corpus_search, "_enrich_lift_and_slice", lambda filtered, *a, **k: ([], {}))
    hits = [
        _hit("item:3", "t1", "transcript"),
        _hit("item:2", "i1"),
        _hit("item:4", "q1", "quote"),
        _hit("item:5", "topic:x", "kg_topic"),
        _hit("item:1", "i2"),
    ]
    corpus_search._filter_and_enrich(
        hits,
        tmp_path,
        types_norm=None,
        feed=None,
        since=None,
        speaker=speaker,
        topic=None,
        episode_id=None,
        grounded_only=False,
        top_k=10,
        dedupe_kg_surfaces=False,
        collect_cap=10,
        viewer=Viewer.ADMIN,
    )
    assert got == asked


def test_the_transcript_lift_builds_the_lifted_episodes_gi_in_one_connection(
    conn: Connection,  # noqa: F811
) -> None:
    """Plan row 38: a lifted transcript hit's insight is checked against the episode view, which
    reads that episode's GI. The search no longer prefetches a transcript hit's episode, so each
    lifted one was built in its own connection (19 on one cold query on an R13 dry0066 clone)."""
    source = _source(conn)
    item_ids = {}
    for n in ("1", "2", "3"):
        item = _item(conn, source, n, served=1, has_gi=True)
        doc = _document(conn, item)
        _insight(conn, item, doc, f"i{n}", 1)
        item_ids[f"item:{n}"] = item
    opened = []

    @contextmanager
    def connect() -> Iterator[Connection]:
        opened.append(1)
        yield conn

    visible = corpus_search._VisibleInsights(
        RowsEpisodeGi(item_ids, {}, connect, viewer=Viewer.ADMIN)
    )
    rows = [
        {"doc_id": f"transcript:t{n}", "metadata": {"doc_type": "transcript", "episode_id": e}}
        for n, e in enumerate(item_ids)
    ]
    lifts = {f"transcript:t{n}": {"insight": {"id": f"i{n + 1}"}} for n in range(3)}
    corpus_search._lift_transcript_hits(
        rows, visible, fetch=lambda _ids: lifts, viewer=Viewer.ADMIN
    )
    assert len(opened) == 1, f"{len(opened)} connections for 3 lifted episodes"


def _shown_and_not(conn: Connection) -> RowsEpisodeGi:  # noqa: F811
    """Two mapped items and one outside the map, with one insight of each kind the episode view
    hides: unattributed (routed ``connect``, or only a raw-label speaker), hidden, ungrounded,
    with no quote."""
    source = _source(conn)
    one = _item(conn, source, "1", served=1, has_gi=True)
    two = _item(conn, source, "2", served=1, has_gi=True)
    out = _item(conn, source, "3", served=1, has_gi=True)
    named = _typed(conn, "person:ada", "person", "Ada")
    raw = _typed(conn, "person:speaker-07", "person", "SPEAKER_07")
    docs = {item: _document(conn, item) for item in (one, two, out)}
    cases: list[tuple[int, str, dict[str, Any], int | None]] = [
        (one, "a", {}, named),
        (one, "connect", {"surfaceable": False, "routing_tag": "connect"}, named),
        (one, "raw", {}, raw),
        (one, "hidden", {"visible": False}, named),
        (one, "ungrounded", {"grounded": False}, named),
        (one, "unquoted", {}, None),
        (two, "g", {}, named),
        (out, "out", {}, named),
    ]
    for rank, (item, n, kw, speaker) in enumerate(cases, start=1):
        insight = _insight(conn, item, docs[item], n, rank, **kw)
        if n != "unquoted":
            _quote(conn, item, docs[item], f"q-{n}", insight, 1, speaker_id=speaker)

    @contextmanager
    def connect() -> Iterator[Connection]:
        yield conn

    return RowsEpisodeGi({"item:1": one, "item:2": two}, {}, connect, viewer=Viewer.ADMIN)


_ASKED = [
    f"insight:{n}"
    for n in ("a", "connect", "raw", "hidden", "ungrounded", "unquoted", "g", "out", "missing")
]


def test_the_shown_insights_among_some_ids_agree_with_the_episode_view(
    conn: Connection,  # noqa: F811
) -> None:
    """``shown_among`` reads only the asked insights, and finds the set the per-episode build
    (``_VisibleInsights``) does: unattributed, hidden, ungrounded and unquoted insights and an
    insight of an item outside the map are not shown."""
    gi = _shown_and_not(conn)
    per_episode = {iid for _episode, iid in corpus_search._VisibleInsights(gi)}
    assert per_episode == {"insight:a", "insight:g"}
    assert gi.shown_among(_ASKED) == per_episode
    assert gi.shown_among(["insight:g", "insight:hidden"]) == {"insight:g"}
    conn.rollback()


def test_consensus_pairs_served_from_rows_never_build_the_visible_set(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    """Database, 2026-12-03: building every episode's visible insights for a person card took
    105 s cold on a full-size corpus. Served from rows the consensus filter asks for the pairs'
    insights alone."""
    from podcast_scraper.server import shown_enrichments

    gi = _shown_and_not(conn)

    def refuse(_self: Any) -> Any:
        raise AssertionError("served from rows, the whole visible-insight set was built")

    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _d, **_k: gi)
    monkeypatch.setattr(corpus_search._VisibleInsights, "__iter__", refuse)
    pairs = [
        {"insight_a_id": "insight:a", "insight_b_id": "insight:g"},
        {"insight_a_id": "insight:a", "insight_b_id": "insight:raw"},
        {"insight_a_id": "insight:ungrounded", "insight_b_id": "insight:g"},
    ]
    assert shown_enrichments.shown_pairs(pairs, tmp_path, viewer=Viewer.ADMIN) == pairs[:1]
    assert corpus_search.shown_insight_ids_among(tmp_path, _ASKED, viewer=Viewer.ADMIN) == {
        "insight:a",
        "insight:g",
    }
    conn.rollback()


def _many(conn: Connection, n: int, opened: list[int]) -> RowsEpisodeGi:  # noqa: F811
    """``n`` items, each with a shown insight ``insight:s<k>`` and a hidden ``insight:h<k>``."""
    source = _source(conn)
    named = _typed(conn, "person:ada", "person", "Ada")
    item_ids = {}
    for k in range(1, n + 1):
        item = _item(conn, source, str(k), served=1, has_gi=True)
        doc = _document(conn, item)
        shown = _insight(conn, item, doc, f"s{k}", 1)
        hidden = _insight(conn, item, doc, f"h{k}", 2, visible=False)
        _quote(conn, item, doc, f"q-s{k}", shown, 1, speaker_id=named)
        _quote(conn, item, doc, f"q-h{k}", hidden, 1, speaker_id=named)
        item_ids[f"item:{k}"] = item

    @contextmanager
    def connect() -> Iterator[Connection]:
        opened.append(1)
        yield conn

    return RowsEpisodeGi(item_ids, {}, connect, viewer=Viewer.ADMIN)


def _gi_builds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """How many items each GI build from rows was asked for."""
    from podcast_scraper.db import artifacts_from_rows

    sizes: list[int] = []
    real = artifacts_from_rows.gi_artifacts_from_rows

    def counted(conn: Connection, keys: Any, **kw: Any) -> Any:  # noqa: F811
        sizes.append(len(keys))
        return real(conn, keys, **kw)

    monkeypatch.setattr(artifacts_from_rows, "gi_artifacts_from_rows", counted)
    return sizes


def test_a_search_judges_its_insight_hits_without_building_their_episodes_gi(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path  # noqa: F811
) -> None:
    """Batch 1, 2026-12-09: More like this timed out on prod after the cut-over. Its search
    (``run_corpus_search``, as ``/api/search``'s) judged every hit, and to judge an insight hit's
    visibility it built the GI of every episode behind one: 343 episodes and 2.3-2.7 s on the X3
    for one related query, past the api's 5 s statement timeout on prod. The visibility of the hit
    insights is read for them alone; a page's GI is built for the page."""
    gi = _many(conn, 6, [])
    built = _gi_builds(monkeypatch)
    judged: dict[str, list[str]] = {}

    def page(filtered: list[SearchResult], *_a: Any, **_k: Any) -> Any:
        judged["kept"] = [str(h.metadata["source_id"]) for h in filtered]
        return [], {}

    hits = [_hit(f"item:{k}", f"insight:{p}{k}") for k in range(1, 7) for p in ("s", "h")]
    monkeypatch.setattr(corpus_search, "hybrid_candidates", lambda *_a, **_k: list(hits))
    monkeypatch.setattr(corpus_search, "cached_episode_gi_paths", lambda _d, **_k: gi)
    monkeypatch.setattr(corpus_search, "_speaker_id_map", lambda _d: {})
    monkeypatch.setattr(
        corpus_search, "_visible_insights", lambda _d, **_k: corpus_search._VisibleInsights(gi)
    )
    monkeypatch.setattr(corpus_search, "_enrich_lift_and_slice", page)
    outcome = corpus_search.run_corpus_search(tmp_path, "design", top_k=2, viewer=Viewer.ADMIN)
    assert outcome.error is None
    assert built == [], f"judging the hits built GI for {built} items"
    assert judged["kept"] == [f"insight:s{k}" for k in range(1, 7)]
    conn.rollback()


def _serve_from(conn: Connection, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from podcast_scraper.db import engines
    from podcast_scraper.server import catalog_cache

    @contextmanager
    def hold(_engine: Any = None) -> Iterator[Connection]:
        yield conn

    monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
    monkeypatch.setattr(engines, "read_connection", hold)
    monkeypatch.setattr(catalog_cache, "catalog_token", lambda: "token")
    monkeypatch.setattr(
        corpus_search,
        "_canonical_rows",
        lambda ids, *, viewer: intents.canonical_of(conn, ids, viewer=viewer),
    )


@pytest.mark.parametrize("dedupe", [False, True])
def test_the_page_builds_its_insight_hits_gi_in_one_connection(
    conn: Connection, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, dedupe: bool  # noqa: F811
) -> None:
    """The page's insight hits read their episode's GI for their supporting quotes: built for the
    page's episodes together, not one connection per episode. With the KG surface dedupe
    (``/api/search``'s default) the whole list is enriched before the page is cut, and the GI of
    every insight hit's episode was built for it (database's review of #2764): only the page's
    is."""
    opened: list[int] = []
    gi = _many(conn, 6, opened)
    built = _gi_builds(monkeypatch)
    hits = [_hit(f"item:{k}", f"insight:s{k}") for k in range(1, 7)]
    # A summary hit on the page reads no GI, whatever its episode.
    hits.insert(1, _hit("item:6", "summary:6", "summary"))
    # The page's own reads (catalog, canonicals, audience) go to this test's connection; the
    # harness would import the empty corpus dir over its rows and leave them to the next test.
    _serve_from(conn, monkeypatch)
    with corpus_rows_settled():
        page, _stats = corpus_search._enrich_lift_and_slice(
            hits, tmp_path, gi, {}, top_k=4, dedupe_kg_surfaces=dedupe, viewer=Viewer.ADMIN
        )
    assert [row["metadata"]["source_id"] for row in page] == [
        "insight:s1",
        "summary:6",
        "insight:s2",
        "insight:s3",
    ]
    # In chunks of the intents' by-key cap: CI runs this set with the cap at 2 as well.
    chunks = [min(intents.MAX_KEYS, 3 - start) for start in range(0, 3, intents.MAX_KEYS)]
    assert built == chunks, f"GI built for {built} items for a page of 3 insight episodes"
    assert len(opened) == 1, f"{len(opened)} connections for the page's 3 insight episodes"
    assert [len(row.get("supporting_quotes") or []) for row in page] == [1, 0, 1, 1]
    conn.rollback()


def test_the_transcript_lift_judges_its_insights_without_building_their_episodes_gi(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """Batch 3 item 22: the lift judged each lifted insight by building its episode's GI, the cost
    the search's insight hits stopped paying in batch 1. The lifted insights are judged alone."""
    opened: list[int] = []
    gi = _many(conn, 3, opened)
    built = _gi_builds(monkeypatch)
    visible = corpus_search._VisibleInsights(gi)
    rows: list[dict[str, Any]] = [
        {"doc_id": f"transcript:t{k}", "metadata": {"doc_type": "transcript", "episode_id": e}}
        for k, e in enumerate(gi._item_ids, start=1)
    ]
    lifts = {
        "transcript:t1": {"insight": {"id": "insight:s1"}},
        "transcript:t2": {"insight": {"id": "insight:h2"}},
        "transcript:t3": {"insight": {"id": "insight:s3"}},
    }
    corpus_search._lift_transcript_hits(
        rows, visible, fetch=lambda _ids: lifts, viewer=Viewer.ADMIN
    )
    assert [r.get("lifted", {}).get("insight", {}).get("id") for r in rows] == [
        "insight:s1",
        None,
        "insight:s3",
    ]
    assert built == [], f"the lift built GI for {built} items"
    assert len(opened) == 1, f"{len(opened)} connections for 3 lifted episodes"
    conn.rollback()


def test_the_hit_answers_agree_with_the_episode_view(conn: Connection) -> None:  # noqa: F811
    """The visibility a search reads for its hit insights alone is the episode view's: each
    episode's GI read view (``gi_view``) and its shown insights (``shown_insight_ids``), for every
    pair asked, an insight asked under another item's episode and one outside the map included."""
    gi = _shown_and_not(conn)
    episodes = ("item:1", "item:2")
    pairs = [(e, iid) for e in episodes for iid in _ASKED]
    view = {(e, i) for e in episodes for i in shown_insight_ids(gi_view(gi[e]) or {}, True)}
    assert view == {("item:1", "insight:a"), ("item:2", "insight:g")}
    answered = corpus_search._VisibleInsights(gi)
    answered.answer(pairs)
    assert {p for p in pairs if p in answered} == view
    assert answered._by_episode == {}, "an answered pair built its episode's GI"
    per_episode = corpus_search._VisibleInsights(gi)
    assert {p for p in pairs if p in per_episode} == view
    conn.rollback()
