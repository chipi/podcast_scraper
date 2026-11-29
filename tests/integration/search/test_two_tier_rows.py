"""The two-tier index built from rows (search.two_tier_rows): incremental by ``index_fingerprints``,
vectors through ``embeddings``, an exact prune, and withdrawal of what is no longer served.

Each case imports a small corpus with ``import_corpus``, builds into a temporary LanceDB with a
counting fake embedder, and asserts what was embedded (compute) and what is stored (rows).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterator, List, Sequence

import pytest
from sqlalchemy import create_engine, delete, select, update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.db.schema import (  # noqa: E402
    content_items,
    corpus_metadata,
    corpus_revision,
    documents,
    embeddings,
    index_fingerprints,
    search_chunks,
    segments,
)
from podcast_scraper.db.settings import normalize_url  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from podcast_scraper.search.two_tier_rows import (  # noqa: E402
    build_two_tier_index_from_rows,
    embedding_key,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.search.test_rows_source import (  # noqa: E402
    _full_doc,
    _REGISTRY,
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
        report = import_corpus(c, root, registry=_REGISTRY)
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
    left = _ids(lance, "aux", "ep-1")
    assert not {i for i in left if i.startswith(("bullet:", "summary_short:", "episode_title:"))}
    assert left < aux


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
            update(content_items).where(content_items.c.natural_id == "ep-2").values(served=0)
        )
    stats = _build(engine, root, lance, embed)
    assert stats.episodes == 1 and stats.episodes_skipped_unchanged == 1
    for tier in ("segment", "insight", "aux"):
        assert _ids(lance, tier, "ep-2") == set(), tier
    assert _ids(lance, "segment", "ep-1")
    assert set(_fingerprints(engine)) == {"ep-1"}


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
    assert embedding_key("x", {"doc_type": "kg_topic", "source_id": "topic:t"}, item) == (
        "kg_topic",
        "ep-1#topic:t",
    )
    with pytest.raises(ValueError, match="has no embeddings kind"):
        embedding_key("x", {"doc_type": "mystery"}, item)
