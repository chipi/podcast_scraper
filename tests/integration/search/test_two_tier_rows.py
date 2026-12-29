"""The two-tier index built from rows (search.two_tier_rows): incremental by ``index_fingerprints``,
vectors through ``embeddings``, an exact prune, and withdrawal of what is no longer served.

Each case imports a small corpus with ``import_corpus``, builds into a temporary LanceDB with a
counting fake embedder, and asserts what was embedded (compute) and what is stored (rows).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, List, Sequence

import pytest
from sqlalchemy import create_engine, delete, event, insert, select, update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.db.schema import (  # noqa: E402
    content_items,
    corpus_meta,
    corpus_metadata,
    corpus_revision,
    documents,
    embeddings,
    entities,
    index_fingerprints,
    search_chunks,
    segments,
)
from podcast_scraper.db.settings import normalize_url  # noqa: E402
from podcast_scraper.search import two_tier_rows  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from podcast_scraper.search.two_tier_indexer import (  # noqa: E402
    _TierWriter,
    DEFAULT_OVERLAP_TOKENS,
    DEFAULT_TARGET_TOKENS,
)
from podcast_scraper.search.two_tier_rows import (  # noqa: E402
    build_two_tier_index_from_rows,
    embedding_key,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.search.test_rows_source import (  # noqa: E402
    _full_doc,
    _REGISTRY,
    _SPANISH,
    _transcript,
    _write,
)

_DIM = 8


class _Embed:
    """A deterministic fake model that records every text it is asked to embed."""

    def __init__(self) -> None:
        self.texts: List[str] = []

    def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
        self.texts.extend(texts)
        return [
            [b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:_DIM]] for t in texts
        ]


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


def _corpus(engine: Engine, root: Path, episodes: int = 2) -> None:
    for n in range(1, episodes + 1):
        _write(
            root,
            f"000{n} - Episode {n}",
            _full_doc(episode_id=f"ep-{n}", guid=f"guid-{n}", title=f"Episode {n}"),
            body=_transcript(),
        )
    with engine.begin() as c:
        report = import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    assert [r for r in report.refused if r[0].startswith("feeds/")] == []


def _build(engine: Engine, root: Path, lance: Path, embed: _Embed, **kw: Any) -> Any:
    return build_two_tier_index_from_rows(root, lance, engine=engine, embed=embed, **kw)


def _ids(lance: Path, tier: str, episode_id: str) -> set:
    backend = LanceDBBackend(str(lance), embed_dim=_DIM)
    table = backend._open_if_exists(tier)
    if table is None:
        return set()
    ep = backend._sql_str(episode_id)
    return {r["id"] for r in table.search().where(f"episode_id = '{ep}'").limit(100000).to_list()}


def _keys(engine: Engine, natural_id: str) -> set:
    """The ``embeddings`` keys of the item's documents as its rows make them now."""
    with engine.connect() as c:
        rows = two_tier_rows.item_docs_from_rows(
            c,
            _item_id(engine, natural_id),
            target_tokens=DEFAULT_TARGET_TOKENS,
            overlap_tokens=DEFAULT_OVERLAP_TOKENS,
        )
    return {k for d, _t, m in rows if (k := embedding_key(d, m, natural_id)) is not None}


def _vectors(engine: Engine) -> set:
    with engine.connect() as c:
        return set(c.execute(select(embeddings.c.kind, embeddings.c.object_id)).tuples().all())


def _item_id(engine: Engine, natural_id: str) -> int:
    with engine.connect() as c:
        return int(
            c.execute(
                select(content_items.c.item_id).where(content_items.c.natural_id == natural_id)
            ).scalar_one()
        )


def _unserve(engine: Engine, natural_id: str) -> None:
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == natural_id)
            .values(served=0, unusable=True)
        )


def _fingerprints(engine: Engine) -> dict:
    with engine.connect() as c:
        return dict(
            c.execute(select(index_fingerprints.c.object_id, index_fingerprints.c.fingerprint))
            .tuples()
            .all()
        )


def test_a_second_build_of_unchanged_rows_embeds_and_writes_nothing(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    first = _build(engine, root, lance, embed)
    assert first.episodes == 2 and first.episodes_skipped_unchanged == 0
    assert embed.texts and set(_fingerprints(engine)) == {"ep-1", "ep-2"}
    assert _ids(lance, "segment", "ep-1") and _ids(lance, "aux", "ep-1")
    embedded = len(embed.texts)

    second = _build(engine, root, lance, embed)
    assert second.episodes_skipped_unchanged == 2
    assert len(embed.texts) == embedded


class _OpenTransactions:
    """The connections of ``engine`` with a transaction open now (engine events)."""

    def __init__(self, engine: Engine) -> None:
        self.open: set = set()
        event.listen(engine, "begin", lambda conn: self.open.add(id(conn)))
        event.listen(engine, "commit", lambda conn: self.open.discard(id(conn)))
        event.listen(engine, "rollback", lambda conn: self.open.discard(id(conn)))


class _EmbedOutsideTransactions(_Embed):
    """The fake model, refusing to run while any connection of the build has a transaction open."""

    def __init__(self, watched: _OpenTransactions) -> None:
        super().__init__()
        self.watched = watched

    def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
        assert not self.watched.open, "embed() called with a transaction open"
        return super().__call__(texts)


def test_the_model_runs_with_no_transaction_open(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Database's review R14: the item is read in its REPEATABLE READ transaction, which is closed
    before the model embeds; the vectors are written in a short transaction after. The storylines
    too."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    rows = [("storyline:a", "Rates arc", {"doc_type": "storyline", "text": "Rates arc"})]
    monkeypatch.setattr(two_tier_rows, "storyline_index_rows", lambda _conn: list(rows))
    embed = _EmbedOutsideTransactions(_OpenTransactions(engine))
    _build(engine, root, lance, embed)
    assert "Rates arc" in embed.texts and len(embed.texts) > 1
    assert ("storyline", "storyline:a") in _vectors(engine)
    assert {k for k in _vectors(engine) if k[0] != "storyline"} == _keys(engine, "ep-1") | _keys(
        engine, "ep-2"
    )


def test_a_new_build_reuses_the_stored_vectors_and_embeds_nothing(
    engine: Engine, tmp_path: Path
) -> None:
    """The embeddings table is the vector store: a full rebuild into a new index (or with every
    fingerprint gone) finds each text already embedded."""
    root = tmp_path / "corpus"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, tmp_path / "a" / "lance", embed)
    embedded = len(embed.texts)
    with engine.begin() as c:
        c.execute(index_fingerprints.delete())
    rebuilt = _build(engine, root, tmp_path / "b" / "lance", embed)
    assert rebuilt.episodes_skipped_unchanged == 0 and rebuilt.segments > 0
    assert len(embed.texts) == embedded


def test_an_index_that_was_deleted_is_built_again_though_its_fingerprints_are_stored(
    engine: Engine, tmp_path: Path
) -> None:
    """``index --rebuild`` removes the directory; the fingerprints, being rows, stay. Reading them
    as current would skip every item and leave an empty index."""
    import shutil

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    embedded = len(embed.texts)
    shutil.rmtree(lance)
    rebuilt = _build(engine, root, lance, embed)
    assert rebuilt.episodes_skipped_unchanged == 0
    assert _ids(lance, "segment", "ep-1") and _ids(lance, "segment", "ep-2")
    assert len(embed.texts) == embedded


def test_a_changed_item_is_the_only_one_reindexed_and_only_its_new_text_embedded(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    before = dict(_fingerprints(engine))
    embed.texts.clear()
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-2")
            .values(title="Episode 2, retitled")
        )
    again = _build(engine, root, lance, embed)
    assert again.episodes_skipped_unchanged == 1
    assert embed.texts == ["Episode 2, retitled"]
    after = _fingerprints(engine)
    assert after["ep-1"] == before["ep-1"] and after["ep-2"] != before["ep-2"]


def test_an_item_that_emits_nothing_in_a_tier_loses_every_row_it_had_there(
    engine: Engine, tmp_path: Path
) -> None:
    """An empty set is a real set too: an item whose transcript documents are gone keeps none of
    its chunks, where the file build never prunes an episode it emitted nothing for."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root, episodes=1)
    embed = _Embed()
    _build(engine, root, lance, embed)
    assert _ids(lance, "segment", "ep-1")
    with engine.begin() as c:
        item_id = c.execute(
            select(content_items.c.item_id).where(content_items.c.natural_id == "ep-1")
        ).scalar_one()
        for table in (search_chunks, segments, documents):
            c.execute(delete(table).where(table.c.item_id == item_id))
    _build(engine, root, lance, embed)
    assert _ids(lance, "segment", "ep-1") == set()
    assert _ids(lance, "aux", "ep-1")


def test_a_reindexed_item_is_pruned_to_exactly_what_it_emitted(
    engine: Engine, tmp_path: Path
) -> None:
    """No partial-artifact guard: an item read in one transaction emits its real set, so an item
    that lost most of its rows loses them from the index too (the file build refused this, #2158,
    and the stale rows stayed searchable)."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root, episodes=1)
    embed = _Embed()
    _build(engine, root, lance, embed)
    aux = _ids(lance, "aux", "ep-1")
    assert {i for i in aux if i.startswith("bullet:")}
    with engine.begin() as c:
        attrs = c.execute(
            select(content_items.c.type_attrs).where(content_items.c.natural_id == "ep-1")
        ).scalar_one()
        kept = {k: v for k, v in attrs.items() if k not in ("summary_bullets", "summary_short")}
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-1")
            .values(type_attrs=kept, title="(untitled)")
        )
    stats = _build(engine, root, lance, embed)
    assert stats.stale_rows_pruned >= 3
    # "(untitled)" emits no title row either, so its vector goes with the bullets'.
    vectors = _vectors(engine)
    assert not {(k, o) for k, o in vectors if k in ("summary", "summary_short", "episode_title")}
    assert ("episode_description", "ep-1") in vectors
    left = _ids(lance, "aux", "ep-1")
    assert not {i for i in left if i.startswith(("bullet:", "summary_short:", "episode_title:"))}
    assert left < aux


def _drop_bullets(engine: Engine, natural_id: str) -> None:
    with engine.begin() as c:
        attrs = c.execute(
            select(content_items.c.type_attrs).where(content_items.c.natural_id == natural_id)
        ).scalar_one()
        kept = {k: v for k, v in attrs.items() if k != "summary_bullets"}
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == natural_id)
            .values(type_attrs=kept)
        )


@pytest.mark.parametrize("lost", ["deleted", "cleared"])
def test_a_dropped_objects_vector_goes_though_the_index_that_held_it_is_gone(
    engine: Engine, tmp_path: Path, lost: str
) -> None:
    """The sweep reads the live keys from the rows, not the old index: a rebuild into a deleted
    index, or one ``index-two-tier`` clears (``drop_existing``), leaves no dead vector behind."""
    import shutil

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    bullets = {(k, o) for k, o in _vectors(engine) if k == "summary" and o.startswith("ep-1#")}
    assert bullets
    _drop_bullets(engine, "ep-1")
    if lost == "deleted":
        shutil.rmtree(lance)
    stats = _build(engine, root, lance, embed, drop_existing=lost == "cleared")
    assert stats.stale_vectors_deleted == len(bullets)
    assert not bullets & _vectors(engine)
    assert _keys(engine, "ep-1") | _keys(engine, "ep-2") <= _vectors(engine)


def test_the_sweep_leaves_another_model_and_another_writers_kinds_alone(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    others = [
        ("transcript", "chunk:gone:0", "another/model"),
        ("topic_label", "topic:t", two_tier_rows.DEFAULT_MODEL),
    ]
    with engine.begin() as c:
        for kind, object_id, model in others:
            c.execute(
                embeddings.insert().values(
                    kind=kind,
                    object_id=object_id,
                    model=model,
                    text_hash="h",
                    dims=_DIM,
                    vector=[0.1] * _DIM,
                )
            )
    _unserve(engine, "ep-2")
    _build(engine, root, lance, embed)
    left = _vectors(engine)
    assert {(k, o) for k, o, _m in others} <= left
    assert not _keys(engine, "ep-2") & left


def test_a_vector_stored_after_the_build_started_is_not_swept(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another writer may store a vector of a build kind for an item this walk has not seen."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    real = two_tier_rows._served_items

    def _served_then_written(eng: Engine, **kw: Any) -> Any:
        with eng.begin() as c:
            c.execute(
                embeddings.insert().values(
                    kind="transcript",
                    object_id="chunk:new:0",
                    model=two_tier_rows.DEFAULT_MODEL,
                    text_hash="h",
                    dims=_DIM,
                    vector=[0.1] * _DIM,
                )
            )
        return real(eng, **kw)

    monkeypatch.setattr(two_tier_rows, "_served_items", _served_then_written)
    _build(engine, root, lance, embed)
    assert ("transcript", "chunk:new:0") in _vectors(engine)


def test_an_item_whose_rows_a_tier_lost_is_written_again_with_no_new_embedding(
    engine: Engine, tmp_path: Path
) -> None:
    """Its fingerprint is stored, but the index no longer has its rows in a tier: trusting the
    fingerprint would leave the item out of that tier for good."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    aux = _ids(lance, "aux", "ep-1")
    embedded = len(embed.texts)
    LanceDBBackend(str(lance), embed_dim=_DIM).prune_episode_rows("aux", "ep-1", set())
    assert _ids(lance, "aux", "ep-1") == set()
    stats = _build(engine, root, lance, embed)
    assert stats.episodes_skipped_unchanged == 1
    assert _ids(lance, "aux", "ep-1") == aux
    assert len(embed.texts) == embedded


def test_the_storylines_vectors_are_live_and_kept_while_their_rows_are_unchanged(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Storylines are an installed grouping's rows; an unchanged set buffers nothing, and its
    vectors must outlive the sweep of that build all the same."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    rows = [
        ("storyline:a", "Rates arc", {"doc_type": "storyline", "text": "Rates arc"}),
        ("storyline:b", "Tariffs arc", {"doc_type": "storyline", "text": "Tariffs arc"}),
    ]
    monkeypatch.setattr(two_tier_rows, "storyline_index_rows", lambda _conn: list(rows))
    embed = _Embed()
    _build(engine, root, lance, embed)
    stored = {(k, o) for k, o in _vectors(engine) if k == "storyline"}
    assert stored == {("storyline", "storyline:a"), ("storyline", "storyline:b")}
    _build(engine, root, lance, embed)
    assert stored <= _vectors(engine)
    rows.pop()
    _build(engine, root, lance, embed)
    assert {(k, o) for k, o in _vectors(engine) if k == "storyline"} == {
        ("storyline", "storyline:a")
    }


def test_the_storylines_are_built_from_the_published_cluster_build_with_the_corpus_dir_empty(
    engine: Engine, tmp_path: Path
) -> None:
    """Plan row 22, item 1: the storyline rows come from the published cluster build
    (``intents.clusters_of_kind``), not ``enrichments/topic_theme_clusters.json``: the build runs
    with the corpus dir gone."""
    import shutil

    from podcast_scraper.db.importers.corpus_groupings import publish_groupings, read_groupings
    from tests.unit.podcast_scraper.db.test_db_import_enrich import _groupings
    from tests.unit.podcast_scraper.db.test_db_intents import _typed

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    with engine.begin() as c:
        _typed(c, "topic:ai", "topic", "artificial intelligence")
        _typed(c, "topic:ml", "topic", "machine learning")
        _groupings(root)
        assert publish_groupings(c, read_groupings(root)).build_id is not None
    shutil.rmtree(root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    backend = LanceDBBackend(str(lance), embed_dim=_DIM)
    aux = backend._open_if_exists("aux")
    assert aux is not None
    found = {
        r["id"]: r["text"]
        for r in aux.search().where("doc_type = 'storyline'").limit(100).to_list()
    }
    assert found == {
        "storyline:thc:machines": "machines thinking machines artificial intelligence machine learning"
    }
    assert ("storyline", "storyline:thc:machines") in _vectors(engine)


def test_the_walk_logs_its_key_set_size_and_peak_rss_for_the_rehearsal(
    engine: Engine, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    with caplog.at_level("INFO", logger=two_tier_rows.__name__):
        _build(engine, root, lance, _Embed())
    keys = len(_keys(engine, "ep-1") | _keys(engine, "ep-2"))
    lines = [r.getMessage() for r in caplog.records if "current vector key(s)" in r.getMessage()]
    assert len(lines) == 1
    assert f"walked 2 item(s); {keys} current vector key(s); peak RSS " in lines[0]


def test_a_walk_that_fails_after_an_item_was_embedded_sweeps_nothing(
    engine: Engine, tmp_path: Path
) -> None:
    """The sweep runs only once the whole walk is through: a failure partway leaves every vector,
    the dead ones included, for the next build that finishes."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _build(engine, root, lance, _Embed())
    _drop_bullets(engine, "ep-1")
    before = _vectors(engine)
    for natural_id, title in (("ep-1", "Episode 1, retitled"), ("ep-2", "Episode 2, retitled")):
        with engine.begin() as c:
            c.execute(
                update(content_items)
                .where(content_items.c.natural_id == natural_id)
                .values(title=title)
            )

    class _FailsOnTheSecond(_Embed):
        def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
            if "Episode 2, retitled" in texts:
                raise RuntimeError("the model went away")
            return super().__call__(texts)

    embed = _FailsOnTheSecond()
    with pytest.raises(RuntimeError, match="went away"):
        _build(engine, root, lance, embed)
    assert embed.texts == ["Episode 1, retitled"]
    assert before <= _vectors(engine)


def test_a_limited_walk_sweeps_no_vector(engine: Engine, tmp_path: Path) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    before = _vectors(engine)
    _unserve(engine, "ep-2")
    stats = _build(engine, root, lance, embed, limit_episodes=1)
    assert stats.stale_vectors_deleted == 0
    assert _vectors(engine) == before


def test_an_item_no_longer_served_loses_its_rows_and_fingerprint_when_nothing_else_changed(
    engine: Engine, tmp_path: Path
) -> None:
    """The build that withdraws it writes nothing else, so no backend is open from a flush; the
    rows are still deleted, not left searchable behind a forgotten fingerprint."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    assert _ids(lance, "segment", "ep-2")
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-2")
            .values(served=0, unusable=True)
        )
    stats = _build(engine, root, lance, embed)
    assert stats.episodes == 1 and stats.episodes_skipped_unchanged == 1
    for tier in ("segment", "insight", "aux"):
        assert _ids(lance, tier, "ep-2") == set(), tier
    assert _ids(lance, "segment", "ep-1")
    assert set(_fingerprints(engine)) == {"ep-1"}


def test_a_withdrawn_item_loses_every_vector_and_the_others_keep_theirs(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    gone, kept = _keys(engine, "ep-2"), _keys(engine, "ep-1")
    assert gone and kept and gone <= _vectors(engine)
    _unserve(engine, "ep-2")
    _build(engine, root, lance, embed)
    assert not gone & _vectors(engine)
    assert kept <= _vectors(engine)


def test_an_item_withdrawn_after_a_first_build_that_wrote_no_fingerprint_loses_its_rows(
    engine: Engine, tmp_path: Path
) -> None:
    """Its rows are in the index with no fingerprint (a build that failed after the flush)."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    with engine.begin() as c:
        c.execute(index_fingerprints.delete().where(index_fingerprints.c.object_id == "ep-2"))
    _unserve(engine, "ep-2")
    _build(engine, root, lance, embed)
    for tier in ("segment", "insight", "aux"):
        assert _ids(lance, tier, "ep-2") == set(), tier


def test_a_withdrawal_whose_index_cannot_be_opened_keeps_the_fingerprints(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forgetting them would leave the rows searchable with nothing left to say they are there."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    _unserve(engine, "ep-2")
    monkeypatch.setattr(_TierWriter, "open_existing", lambda self: None)
    _build(engine, root, lance, embed)
    assert set(_fingerprints(engine)) == {"ep-1", "ep-2"}
    assert _ids(lance, "segment", "ep-2")


def test_a_limited_walk_withdraws_nothing(engine: Engine, tmp_path: Path) -> None:
    """It has not seen what is served, so an item outside it is not taken for withdrawn."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    _unserve(engine, "ep-2")
    stats = _build(engine, root, lance, embed, limit_episodes=1)
    assert stats.episodes == 1
    assert _ids(lance, "segment", "ep-2")
    assert set(_fingerprints(engine)) == {"ep-1", "ep-2"}


def test_a_changed_item_that_now_emits_nothing_loses_every_row_and_vector_with_nothing_flushed(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one re-indexed item emits nothing in any tier, so no flush opens the index; the prune
    still runs before its new fingerprint is written."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    embed = _Embed()
    _build(engine, root, lance, embed)
    old = _keys(engine, "ep-2")
    assert old
    emptied = _item_id(engine, "ep-2")
    real = two_tier_rows.item_docs_from_rows

    def _docs(conn: Any, item_id: int, **kw: Any) -> Any:
        return [] if item_id == emptied else real(conn, item_id, **kw)

    monkeypatch.setattr(two_tier_rows, "item_docs_from_rows", _docs)
    stats = _build(engine, root, lance, embed)
    assert stats.episodes_skipped_unchanged == 1
    assert stats.stale_rows_pruned > 0
    # Its transcript chunks' vectors go with its chunks in the walk (review M3); the sweep takes
    # the rest.
    chunks = {k for k in old if k[0] == "transcript"}
    assert chunks
    assert stats.stale_vectors_deleted == len(old - chunks)
    for tier in ("segment", "insight", "aux"):
        assert _ids(lance, tier, "ep-2") == set(), tier
    assert not old & _vectors(engine)


def test_each_item_is_read_in_one_repeatable_read_transaction(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    seen: List[str] = []
    real = two_tier_rows.item_docs_from_rows

    def _docs(conn: Any, item_id: int, **kw: Any) -> Any:
        seen.append(conn.get_isolation_level())
        return real(conn, item_id, **kw)

    monkeypatch.setattr(two_tier_rows, "item_docs_from_rows", _docs)
    _build(engine, root, lance, _Embed())
    assert seen == ["REPEATABLE READ", "REPEATABLE READ"]


def test_a_failed_index_write_writes_no_fingerprint(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The vectors are stored, but the rows never reached LanceDB: the next build must index the
    items again, so their fingerprints are written only after the flush."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)

    def _refuse(self: Any, tier: str, rows: Any) -> None:
        raise OSError("LanceDB is full")

    monkeypatch.setattr(LanceDBBackend, "_upsert_many", _refuse)
    monkeypatch.setattr(LanceDBBackend, "_replace_many", _refuse)
    with pytest.raises(OSError, match="LanceDB is full"):
        _build(engine, root, lance, _Embed())
    assert _fingerprints(engine) == {}
    assert _vectors(engine)


def test_a_reindexed_item_in_another_language_keeps_its_untranslated_rows(
    engine: Engine, tmp_path: Path
) -> None:
    """Its chunks are ``segment_nonen`` rows, recorded as the item's segments: re-indexing it for
    a new title prunes nothing it still emits."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _write(
        root,
        "0001 - Episode 1",
        _full_doc(episode_id="ep-1", guid="guid-1", title="Episodio 1", language="es"),
        body=_SPANISH,
    )
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    embed = _Embed()
    _build(engine, root, lance, embed)
    nonen = _ids(lance, "segment_nonen", "ep-1")
    assert nonen
    with engine.begin() as c:
        c.execute(
            update(content_items)
            .where(content_items.c.natural_id == "ep-1")
            .values(title="Episodio 1, otra vez")
        )
    stats = _build(engine, root, lance, embed)
    assert stats.episodes_skipped_unchanged == 0
    assert _ids(lance, "segment_nonen", "ep-1") == nonen


def test_a_build_that_fails_writes_no_fingerprint_for_what_it_did_not_index(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)

    class _Broken(_Embed):
        def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
            raise RuntimeError("the model is down")

    with pytest.raises(RuntimeError, match="the model is down"):
        _build(engine, root, lance, _Broken())
    assert _fingerprints(engine) == {}
    with engine.connect() as c:
        assert c.execute(select(embeddings.c.object_id)).all() == []


def test_each_row_kind_has_the_object_id_of_databases_verdicts() -> None:
    item = "ep-1"
    assert embedding_key("chunk:s:0", {"doc_type": "transcript"}, item) == (
        "transcript",
        "chunk:s:0",
    )
    assert embedding_key("chunk:s:0", {"doc_type": "transcript", "language": "es"}, item) is None
    assert embedding_key("x", {"doc_type": "insight", "source_id": "insight:a"}, item) == (
        "insight",
        "insight:a",
    )
    assert embedding_key("x", {"doc_type": "quote", "source_id": "quote:b"}, item) == (
        "quote",
        "quote:b",
    )
    assert embedding_key("bullet:s:2", {"doc_type": "summary", "source_id": "2"}, item) == (
        "summary",
        "ep-1#b2",
    )
    for kind in ("summary_short", "episode_title", "episode_description"):
        assert embedding_key("x", {"doc_type": kind}, item) == (kind, item)
    # A translated episode's source title and description, beside its English ones (#2776).
    for kind, field in (
        ("episode_title", "title_original"),
        ("episode_description", "description_original"),
    ):
        meta = {"doc_type": kind, "matched_field": field}
        assert embedding_key("x", meta, item) == (kind, "ep-1#original")
    assert embedding_key("x", {"doc_type": "kg_topic", "source_id": "topic:t"}, item) == (
        "kg_topic",
        "ep-1#topic:t",
    )
    with pytest.raises(ValueError, match="has no embeddings kind"):
        embedding_key("x", {"doc_type": "mystery"}, item)


def test_a_translated_episode_stores_a_vector_for_its_english_and_its_original_title(
    engine: Engine, tmp_path: Path
) -> None:
    """#2776: the index holds the source title and description beside the English ones, each with
    its own vector; one object id for both raised in ``lookup_vectors``."""
    base = "0001 - Episode 1"
    doc = _full_doc(episode_id="ep-1", guid="guid-1", title="Senderos que duran", language="es")
    doc["episode"]["description"] = "La reseña del editor."
    root = tmp_path / "corpus"
    _write(root, base, doc, body=_transcript())
    transcripts = next(root.glob("feeds/*/*/transcripts"))
    (transcripts / f"{base}.es.txt").write_text(_SPANISH, encoding="utf-8")
    # A ledger whose swap happened: units, status translated.
    english = {
        "status": "translated",
        "units": [{"unit_id": "t0000.u01"}],
        "title_en": "Trails that last.",
        "description_en": "The publisher's review.",
    }
    (transcripts / f"{base}.translation.json").write_text(json.dumps(english), encoding="utf-8")
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    _build(engine, root, tmp_path / "lance", _Embed())
    stored = _vectors(engine)
    for kind in ("episode_title", "episode_description"):
        assert {(kind, "ep-1"), (kind, "ep-1#original")} <= stored, kind


def _with_hooks(*hooks: Any) -> Any:
    from contextlib import ExitStack
    from unittest.mock import patch

    from podcast_scraper import builtin_stage_hooks, stage_hooks
    from podcast_scraper.extensions import Extension, use_extensions

    stack = ExitStack()
    stack.enter_context(
        patch.object(builtin_stage_hooks, "BUILTIN", stage_hooks.PipelineHooks(name="b"))
    )
    owner = Extension(
        name="gi", pipeline_hooks=stage_hooks.PipelineHooks(name="gi", index_rows_from_rows=hooks)
    )
    stack.enter_context(use_extensions([owner] if hooks else []))
    return stack


def _one_insight(engine: Engine) -> None:
    from tests.unit.podcast_scraper.search.test_rows_source import _add_insight

    with engine.begin() as c:
        item = c.execute(select(content_items.c.item_id).limit(1)).scalar_one()
        _add_insight(c, item, "insight:one", 0.5)


def test_a_corpus_with_gi_rows_and_no_hook_for_them_is_refused_before_anything_is_written(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _one_insight(engine)
    embed = _Embed()
    with _with_hooks(), pytest.raises(two_tier_rows.MissingInsightRowsHook, match="index_rows"):
        _build(engine, root, lance, embed)
    assert embed.texts == [] and not lance.exists()


def test_a_corpus_with_gi_rows_builds_when_a_stage_adds_their_rows(
    engine: Engine, tmp_path: Path
) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _one_insight(engine)

    def _no_rows(conn: Any, item_id: int, **kw: Any) -> list:
        return []

    with _with_hooks(_no_rows):
        assert _build(engine, root, lance, _Embed()).episodes == 2


def test_a_corpus_with_no_gi_rows_builds_with_no_hook(engine: Engine, tmp_path: Path) -> None:
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    with _with_hooks():
        assert _build(engine, root, lance, _Embed()).episodes == 2


def _chunks(engine: Engine) -> list:
    columns = ("natural_id", "start_seq", "start_offset", "end_seq", "end_offset", "speakers")
    with engine.connect() as c:
        return sorted(tuple(r) for r in c.execute(select(*(search_chunks.c[k] for k in columns))))


def test_the_build_writes_every_items_search_chunks_as_the_file_walk_cuts_them(
    engine: Engine, tmp_path: Path
) -> None:
    """Plan row 22, H1: the rows build writes each walked item's ``search_chunks``, so a corpus
    served from rows has a row for every transcript chunk it indexes; the same rows the file
    walk (``import_search_chunks``) writes. An item whose chunks were lost while its documents
    did not change (skipped by its fingerprint) has them written again."""
    from podcast_scraper.search.two_tier_indexer import import_search_chunks

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    with engine.connect() as c:
        with c.begin() as tx:
            import_search_chunks(c, root)
            files = sorted(
                tuple(r)
                for r in c.execute(
                    select(
                        *(
                            search_chunks.c[k]
                            for k in (
                                "natural_id",
                                "start_seq",
                                "start_offset",
                                "end_seq",
                                "end_offset",
                                "speakers",
                            )
                        )
                    )
                )
            )
            tx.rollback()
    assert files and _chunks(engine) == []
    _build(engine, root, lance, _Embed())
    assert _chunks(engine) == files
    indexed = _ids(lance, "segment", "ep-1") | _ids(lance, "segment", "ep-2")
    assert indexed == {r[0] for r in files}

    with engine.begin() as c:
        c.execute(delete(search_chunks).where(search_chunks.c.item_id == _item_id(engine, "ep-1")))
    again = _build(engine, root, lance, _Embed())
    assert again.episodes_skipped_unchanged == 2
    assert _chunks(engine) == files


def _interest(engine: Engine) -> Any:
    with engine.connect() as c:
        return c.execute(
            select(corpus_meta.c.value).where(corpus_meta.c.key == "interest_index")
        ).scalar_one_or_none()


def _revision(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(corpus_revision.c.revision)).scalar_one())


def test_the_build_stores_the_interest_index_the_file_build_writes_by_canonical_id(
    engine: Engine, tmp_path: Path
) -> None:
    """Plan row 22 (database, 2026-12-01): ``corpus_meta.interest_index`` had no rows-era writer,
    so the value import-corpus copied once went stale (keys a rename moved). The rows build
    stores the map the file build writes for the same corpus, its keys the canonical ids, and
    replaces whatever was stored; the revision moves only when the value does."""
    from podcast_scraper.search.corpus_scope import episode_root_from_metadata_path
    from podcast_scraper.search.indexer import _collect_docs_for_episode
    from podcast_scraper.search.interest_index import build_interest_index
    from tests.unit.podcast_scraper.search.test_rows_source import _kg

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    trails = {"id": "topic:trails", "type": "Topic", "properties": {"label": "Trails"}}
    for n, person in ((1, "person:ann"), (2, "person:ann-b")):
        node = {"id": person, "type": "Person", "properties": {"name": "Ann"}}
        _write(
            root,
            f"000{n} - Episode {n}",
            _full_doc(episode_id=f"ep-{n}", guid=f"guid-{n}", title=f"Episode {n}"),
            body=_transcript(),
            kg=_kg(f"ep-{n}", [trails, node]),
        )
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY, unlisted="review")
        c.execute(
            update(entities)
            .where(entities.c.natural_id == "person:ann-b")
            .values(
                canonical_id=select(entities.c.entity_id)
                .where(entities.c.natural_id == "person:ann")
                .scalar_subquery()
            )
        )
        c.execute(insert(corpus_meta).values(key="interest_index", value={"person:gone": ["x"]}))

    metas: dict = {}
    for path in sorted(root.glob("feeds/*/*/metadata/*.metadata.json")):
        for doc_id, _t, meta in _collect_docs_for_episode(
            episode_root_from_metadata_path(path),
            path,
            json.loads(path.read_text(encoding="utf-8")),
            target_tokens=DEFAULT_TARGET_TOKENS,
            overlap_tokens=DEFAULT_OVERLAP_TOKENS,
            metadata_relative_path=path.relative_to(root).as_posix(),
        ):
            canonical = {"person:ann-b": "person:ann"}.get(str(meta.get("source_id")))
            metas[doc_id] = {**meta, "source_id": canonical} if canonical else meta
    expected = build_interest_index(metas)
    assert set(expected) == {"person:ann", "topic:trails"}
    assert all(len(paths) == 2 for paths in expected.values())

    _build(engine, root, lance, _Embed(), limit_episodes=1)
    assert _interest(engine) == {"person:gone": ["x"]}
    before = _revision(engine)
    _build(engine, root, lance, _Embed())
    assert _interest(engine) == expected
    # One move for the interest index, one for the host facts the full build stores first.
    assert _revision(engine) == before + 2
    _build(engine, root, lance, _Embed())
    assert _revision(engine) == before + 2


def test_a_full_build_stores_the_host_facts_and_a_limited_one_leaves_them(
    engine: Engine, tmp_path: Path
) -> None:
    """Fix (a) of the 2026-12-08 statement timings: the full rows build stores the host facts
    (``scoped_graph.store_host_facts``), so a scoped graph's read never runs their whole-corpus
    statement; a limited walk has not read every item and stores nothing."""
    from podcast_scraper.search import scoped_graph

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)

    def stored() -> Any:
        with engine.connect() as c:
            return c.execute(
                select(corpus_meta.c.value).where(corpus_meta.c.key == scoped_graph.HOST_FACTS_KEY)
            ).scalar_one_or_none()

    _build(engine, root, lance, _Embed(), limit_episodes=1)
    assert stored() is None
    _build(engine, root, lance, _Embed())
    value = stored()
    assert value is not None and set(value) == {"identity_build", "catalog_token", "facts"}
    assert set(value["facts"]) == {"roles", "demoted", "merges", "names", "notes", "shows"}


def test_a_host_facts_failure_keeps_the_stored_row_and_the_build_still_writes_the_news_index(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nightly's full build is the only one: a failed store of the host facts (database
    review of #2760) costs it neither the news index nor the row an earlier build stored."""
    from podcast_scraper.search import scoped_graph

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)

    def stored() -> Any:
        with engine.connect() as c:
            return c.execute(
                select(corpus_meta.c.value).where(corpus_meta.c.key == scoped_graph.HOST_FACTS_KEY)
            ).scalar_one_or_none()

    _build(engine, root, lance, _Embed())
    before = stored()
    assert before is not None

    def fail(engine: Any, root: Path) -> bool:
        raise RuntimeError("canceling statement due to statement timeout")

    news: list[int] = []
    build_news = two_tier_rows._build_news_rows

    def counted_news(*a: Any, **kw: Any) -> Any:
        news.append(1)
        return build_news(*a, **kw)

    monkeypatch.setattr(scoped_graph, "store_host_facts", fail)
    monkeypatch.setattr(two_tier_rows, "_build_news_rows", counted_news)
    _build(engine, root, lance, _Embed())
    assert news == [1]
    assert stored() == before


def test_a_topic_0066_re_ids_moves_its_index_rows_and_interest_key_with_no_new_embedding(
    engine: Engine, tmp_path: Path
) -> None:
    """CADR-003 decision 11 step 3 and decision 13.3. 0066 leaves the old KG id as an alias row of
    the new topic and copies each ``<item>#topic:<old>`` vector to ``<item>#topic:<new>`` (insert
    only, database's ruling). The next rows build then names the topic by its new id in the index
    and in ``corpus_meta.interest_index``, embeds nothing, and its sweep drops the old keys."""
    from tests.unit.podcast_scraper.search.test_rows_source import _kg

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    old = {"id": "topic:trails-old", "type": "Topic", "properties": {"label": "Trails"}}
    for n in (1, 2):
        _write(
            root,
            f"000{n} - Episode {n}",
            _full_doc(episode_id=f"ep-{n}", guid=f"guid-{n}", title=f"Episode {n}"),
            body=_transcript(),
            kg=_kg(f"ep-{n}", [old]),
        )
    with engine.begin() as c:
        import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    _build(engine, root, lance, _Embed())
    old_keys = {k for k in _vectors(engine) if k[1].endswith("#topic:trails-old")}
    assert old_keys == {
        ("kg_topic", "ep-1#topic:trails-old"),
        ("kg_topic", "ep-2#topic:trails-old"),
    }
    assert "topic:trails-old" in (_interest(engine) or {})

    with engine.begin() as c:
        row = c.execute(select(entities).where(entities.c.natural_id == "topic:trails-old")).one()
        new_id = c.execute(
            insert(entities)
            .values(
                natural_id="topic:trails",
                type="topic",
                label=row.label,
                normalized_label=row.normalized_label,
                canonical_id=0,
            )
            .returning(entities.c.entity_id)
        ).scalar_one()
        c.execute(
            update(entities).where(entities.c.entity_id == new_id).values(canonical_id=new_id)
        )
        c.execute(
            update(entities)
            .where(entities.c.entity_id == row.entity_id)
            .values(canonical_id=new_id)
        )
        for kind, object_id in old_keys:
            stored = c.execute(
                select(embeddings).where(
                    embeddings.c.kind == kind, embeddings.c.object_id == object_id
                )
            ).one()
            c.execute(
                insert(embeddings).values(
                    kind=kind,
                    object_id=object_id.replace("#topic:trails-old", "#topic:trails"),
                    model=stored.model,
                    text_hash=stored.text_hash,
                    dims=stored.dims,
                    vector=stored.vector,
                )
            )

    embed = _Embed()
    _build(engine, root, lance, embed)
    assert embed.texts == []
    for ep in ("ep-1", "ep-2"):
        aux = _ids(lance, "aux", ep)
        assert any(i.endswith(":topic:trails") for i in aux), aux
        assert not any("topic:trails-old" in i for i in aux), aux
    assert not any(k[1].endswith("#topic:trails-old") for k in _vectors(engine))
    assert {("kg_topic", "ep-1#topic:trails"), ("kg_topic", "ep-2#topic:trails")} <= _vectors(
        engine
    )
    interest = _interest(engine)
    assert "topic:trails" in interest and "topic:trails-old" not in interest
    assert len(interest["topic:trails"]) == 2


class _Probe(str):
    """An ``episode_id`` equal to the row's own, that a weak reference can follow."""


def test_the_walks_metadata_is_released_before_the_news_build(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The walk's per-document metadata (about 550 MiB on rhx's 793,033 rows, 2026-12-24) is not
    held while the news build embeds and writes: by then nothing references any row it read."""
    import gc
    import weakref

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    probes: List[Any] = []
    item_docs = two_tier_rows.item_docs_from_rows

    def probed(*a: Any, **kw: Any) -> Any:
        rows = item_docs(*a, **kw)
        for _doc_id, _text, meta in rows:
            if isinstance(meta.get("episode_id"), str):
                meta["episode_id"] = _Probe(meta["episode_id"])
                probes.append(weakref.ref(meta["episode_id"]))
        return rows

    alive: List[int] = []
    build_news = two_tier_rows._build_news_rows

    def counted_news(*a: Any, **kw: Any) -> Any:
        gc.collect()
        alive.append(sum(1 for ref in probes if ref() is not None))
        return build_news(*a, **kw)

    monkeypatch.setattr(two_tier_rows, "item_docs_from_rows", probed)
    monkeypatch.setattr(two_tier_rows, "_build_news_rows", counted_news)
    _build(engine, root, lance, _Embed())
    assert probes
    assert alive == [0]


_NEWS_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus"


def _news_corpus(engine: Engine, root: Path) -> None:
    """The fixture's news items alone (7, with KG topics and a whole text's paragraphs)."""
    import shutil

    from podcast_scraper.publishers import load_registry

    shutil.copytree(_NEWS_FIXTURE / "v3" / "sources", root / "sources")
    registry = load_registry(_NEWS_FIXTURE / "publishers.fixture.yaml")
    with engine.begin() as c:
        report = import_corpus(c, root, registry=registry, unlisted="review")
    assert [r for r in report.refused if "news_article" in r[0]] == []


def _news_tables(lance: Path) -> dict:
    import lancedb

    from podcast_scraper.search.news_index import AUX_TABLE, TABLE

    db = lancedb.connect(str(lance))
    out = {}
    for name in (TABLE, AUX_TABLE):
        rows = db.open_table(name).to_arrow().to_pylist()
        out[name] = sorted(
            ({k: (list(v) if k == "embedding" else v) for k, v in r.items()} for r in rows),
            key=lambda r: r["id"],
        )
    return out


def test_an_unchanged_news_input_re_embeds_nothing_and_keeps_its_vectors(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The nightly rebuilt and re-embedded every news row (113,223 paragraphs and 34,626 topics
    on rhx: about 5 minutes and 2 GB on an unchanged corpus, 2026-12-24). A news row whose text is
    unchanged keeps its stored vector, as every podcast row does (``embeddings``)."""
    import numpy as np

    from podcast_scraper.search import two_tier_indexer

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _news_corpus(engine, root)
    embedded: List[str] = []

    def counted(texts: List[str], model_id: str, *, allow_download: bool, **_kw: Any) -> Any:
        embedded.extend(texts)
        return np.array(_Embed()(list(texts)), dtype=np.float32)

    monkeypatch.setattr(two_tier_indexer, "_embed_many", counted)
    _build(engine, root, lance, _Embed())
    first = len(embedded)
    before = _news_tables(lance)
    assert first and before
    _build(engine, root, lance, _Embed())
    assert embedded[first:] == []
    assert _news_tables(lance) == before
    # The sweep that follows keeps them, so the night after reuses them too.
    assert _news_keys(engine) <= _vectors(engine)


def _news_keys(engine: Engine) -> set:
    from podcast_scraper.search.news_index import news_index_rows_from_rows, news_key, topic_key

    with engine.connect() as c:
        news, topics = news_index_rows_from_rows(c)
    return {news_key(r) for r in news} | {topic_key(r) for r in topics}


def test_a_withdrawn_news_items_vectors_are_swept_and_the_others_kept(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The build owns the news rows' vectors as it owns the podcast rows': one no news row has any
    more (a withdrawn item's) is deleted, and every other stays."""
    import numpy as np

    from podcast_scraper.search import two_tier_indexer

    def fake(texts: List[str], model_id: str, *, allow_download: bool, **_kw: Any) -> Any:
        return np.array(_Embed()(list(texts)), dtype=np.float32)

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _news_corpus(engine, root)
    monkeypatch.setattr(two_tier_indexer, "_embed_many", fake)
    _build(engine, root, lance, _Embed())
    before = _news_keys(engine)
    assert before <= _vectors(engine)
    with engine.connect() as c:
        gone_item = (
            c.execute(
                select(content_items.c.natural_id)
                .where(content_items.c.natural_id.in_({o.split("#")[0] for _k, o in before}))
                .order_by(content_items.c.natural_id)
            )
            .scalars()
            .first()
        )
    assert isinstance(gone_item, str)
    _unserve(engine, gone_item)
    _build(engine, root, lance, _Embed())
    after = _news_keys(engine)
    gone = {k for k in before if k[1].split("#")[0] == gone_item}
    assert gone and after == before - gone
    left = _vectors(engine)
    assert after <= left
    assert not gone & left


def test_the_model_is_released_after_the_last_embed_and_before_compact(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch 5 row 48 (4c): the cached model (about 490 MiB on ing39) was held through compact
    and the index creation; it is released once the walk's last embed is done."""
    from podcast_scraper.providers.ml import embedding_loader

    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    order: List[str] = []

    class _Recorded(_Embed):
        def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
            order.append("embed")
            return super().__call__(texts)

    real_compact = LanceDBBackend.compact

    def compact(self: LanceDBBackend, *, only_if_due: bool = False) -> None:
        order.append("compact")
        real_compact(self, only_if_due=only_if_due)

    def release() -> bool:
        order.append("release")
        return True

    monkeypatch.setattr(LanceDBBackend, "compact", compact)
    monkeypatch.setattr(embedding_loader, "release_embedding_models", release)
    _build(engine, root, lance, _Recorded())
    assert "embed" in order and order.count("release") == 1
    assert order.index("release") > max(i for i, step in enumerate(order) if step == "embed")
    assert order.index("release") < order.index("compact")


def test_the_sidecar_is_streamed_with_each_doc_id_once_and_dropped_on_a_night_with_no_change(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batch 5 row 48 (1): the walk writes metadata.json as it goes, holding only the interest
    index's KG fields; an unchanged second build leaves the first build's sidecar in place."""
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    sinks: List[Any] = []
    real_init = two_tier_rows.IndexMetadataSink.__init__

    def spy(self: Any, path: Path) -> None:
        real_init(self, path)
        sinks.append(self)

    monkeypatch.setattr(two_tier_rows.IndexMetadataSink, "__init__", spy)
    _build(engine, root, lance, _Embed())
    sidecar = lance.parent / "metadata.json"
    pairs = json.loads(sidecar.read_text(encoding="utf-8"), object_pairs_hook=list)
    ids = [doc_id for doc_id, _ in pairs]
    assert ids and len(ids) == len(set(ids))
    assert len(sinks) == 1 and len(sinks[0]) == len(ids)
    assert len(sinks[0].kg_entries) < len(ids)
    first = sidecar.read_bytes()

    _build(engine, root, lance, _Embed())
    assert sidecar.read_bytes() == first
    assert not list(lance.parent.glob(".metadata.json*"))
