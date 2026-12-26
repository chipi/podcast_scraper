"""A written type's part of the rows index build (#2835 WP6b, ``search.written_index``): its
passages and topics in tables of their own, with kinds of their own, rebuilt per type."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterator, List, Sequence

import pytest
from sqlalchemy import create_engine, select, update
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db.corpus_writer import sync_documents  # noqa: E402
from podcast_scraper.db.importers.corpus_documents import TranscriptFile  # noqa: E402
from podcast_scraper.db.importers.corpus_kg import import_kg  # noqa: E402
from podcast_scraper.db.schema import (  # noqa: E402
    content_items,
    corpus_metadata,
    corpus_revision,
    embeddings,
)
from podcast_scraper.db.settings import normalize_url  # noqa: E402
from podcast_scraper.extensions import Extension, use_extensions  # noqa: E402
from podcast_scraper.search import written_index  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from tests.unit.podcast_scraper.db.test_db_corpus import _item, _source, url  # noqa: E402,F401

FILINGS = "test_filing"
TRANSPORT = ct.Transport(name="test_filings_api", list_items=lambda source, cursor: ([], cursor))
_DIM = 8


class _Embed:
    def __init__(self) -> None:
        self.texts: List[str] = []

    def __call__(self, texts: List[str]) -> Sequence[Sequence[float]]:
        self.texts.extend(texts)
        return [
            [b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:_DIM]] for t in texts
        ]


def _filing(**spec: Any) -> ct.ContentType:
    return ct.ContentType(
        name=FILINGS,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="text", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        source_kind="report",
        text_shape=ct.WRITTEN,
        document_kinds=("primary", "attachment"),
        keeps_versions=True,
        index_spec=ct.IndexSpec(document_kinds=("primary",), **spec),
    )


def _installed(ctype: ct.ContentType) -> Any:
    return use_extensions(
        [Extension(name="filings", content_types=lambda: [ctype], transports=lambda: [TRANSPORT])]
    )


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


def _kg(natural_id: str, topic: str, label: str) -> dict[str, Any]:
    return {
        "schema_version": "3.0",
        "item_id": natural_id,
        "content_type": FILINGS,
        "nodes": [
            {"id": natural_id, "type": "ContentItem", "properties": {"title": natural_id}},
            {"id": topic, "type": "Topic", "properties": {"label": label, "slug": topic}},
            # Not a topic, with text a topic row would embed: it must not become one.
            {
                "id": "org:regulator",
                "type": "Organization",
                "properties": {"name": "A regulator", "label": "A regulator", "description": "x"},
            },
        ],
        "edges": [
            {"type": "MENTIONS", "from": topic, "to": natural_id},
            {"type": "MENTIONS", "from": "org:regulator", "to": natural_id},
        ],
    }


def _corpus(engine: Engine, tmp_path: Path) -> dict[str, int]:
    """Two filings, each with a primary document of paragraphs, an attachment, and a topic."""
    ids: dict[str, int] = {}
    with engine.begin() as conn:
        source = _source(conn, "source:filings", content_type=FILINGS)
        for n, (topic, label) in enumerate(
            [("topic:rates", "Interest rates"), ("topic:energy", "Energy prices")], start=1
        ):
            natural_id = f"item:{FILINGS}:{n}"
            item = _item(
                conn,
                source,
                str(n),
                natural_id=natural_id,
                content_type=FILINGS,
                title=f"Filing {n}",
            )
            ids[natural_id] = item
            for kind, body in (
                ("primary", f"Filing {n} opens.\n\nIt names {label}.\n\nIt closes.\n"),
                ("attachment", f"An exhibit of filing {n}.\n"),
            ):
                path = tmp_path / f"{n}-{kind}.txt"
                path.write_text(body, encoding="utf-8")
                sync_documents(
                    conn,
                    item,
                    [TranscriptFile(path=path, variant="raw", segments_path=None)],
                    change_kind="updated",
                    kind=kind,
                )
            import_kg(
                conn, item, _kg(natural_id, topic, label), published_at=None, content_type=FILINGS
            )
    return ids


def _table(lance: Path, name: str) -> List[dict[str, Any]]:
    import lancedb

    db = lancedb.connect(str(lance))
    if name not in db.table_names():
        return []
    return sorted(db.open_table(name).to_arrow().to_pylist(), key=lambda r: r["id"])


def _kinds(engine: Engine) -> set:
    with engine.connect() as c:
        return set(
            c.execute(
                select(embeddings.c.kind, embeddings.c.object_id).where(
                    embeddings.c.kind.in_((written_index.PASSAGE_KIND, written_index.TOPIC_KIND))
                )
            )
            .tuples()
            .all()
        )


def test_an_opted_in_written_type_is_indexed_in_its_own_tables_with_its_own_kinds(
    engine: Engine, tmp_path: Path
) -> None:
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=True, part=ct.written_index_part)):
        _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
    passages = _table(lance, written_index.TABLE)
    assert [r["id"] for r in passages] == [
        f"item:{FILINGS}:1#primary.p0",
        f"item:{FILINGS}:1#primary.p1",
        f"item:{FILINGS}:1#primary.p2",
        f"item:{FILINGS}:1#title",
        f"item:{FILINGS}:2#primary.p0",
        f"item:{FILINGS}:2#primary.p1",
        f"item:{FILINGS}:2#primary.p2",
        f"item:{FILINGS}:2#title",
    ]
    # Only the kinds the spec names: the attachment is stored, not indexed.
    assert not any("exhibit" in r["text"] for r in passages)
    assert {r["content_type"] for r in passages} == {FILINGS}
    topics = _table(lance, written_index.AUX_TABLE)
    assert [(r["episode_id"], r["source_id"], r["content_type"]) for r in topics] == [
        (f"item:{FILINGS}:1", "topic:rates", FILINGS),
        (f"item:{FILINGS}:2", "topic:energy", FILINGS),
    ]
    assert _kinds(engine) == {
        *((written_index.PASSAGE_KIND, r["id"]) for r in passages),
        (written_index.TOPIC_KIND, f"item:{FILINGS}:1#topic:rates"),
        (written_index.TOPIC_KIND, f"item:{FILINGS}:2#topic:energy"),
    }


def test_a_second_build_embeds_nothing_and_keeps_every_vector(
    engine: Engine, tmp_path: Path
) -> None:
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=True, part=ct.written_index_part)):
        _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
        before = _kinds(engine)
        again = _Embed()
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=again)
    assert again.texts == []
    assert _kinds(engine) == before
    assert len(_table(lance, written_index.TABLE)) == 8


def test_an_item_no_longer_served_loses_its_rows_and_vectors_and_the_other_keeps_its_own(
    engine: Engine, tmp_path: Path
) -> None:
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=True, part=ct.written_index_part)):
        ids = _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
        with engine.begin() as c:
            c.execute(
                update(content_items)
                .where(content_items.c.item_id == ids[f"item:{FILINGS}:2"])
                .values(served=0, unusable=True)
            )
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
    assert {r["item_id"] for r in _table(lance, written_index.TABLE)} == {f"item:{FILINGS}:1"}
    assert {r["episode_id"] for r in _table(lance, written_index.AUX_TABLE)} == {
        f"item:{FILINGS}:1"
    }
    assert {o.split("#")[0] for _k, o in _kinds(engine)} == {f"item:{FILINGS}:1"}


def test_a_type_that_is_not_searchable_gets_topic_rows_and_no_passages(
    engine: Engine, tmp_path: Path
) -> None:
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=False, part=ct.written_index_part)):
        _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
    assert _table(lance, written_index.TABLE) == []
    assert len(_table(lance, written_index.AUX_TABLE)) == 2


def test_a_type_that_does_not_opt_in_is_not_indexed(engine: Engine, tmp_path: Path) -> None:
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=True)):
        _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
    assert _table(lance, written_index.TABLE) == []
    assert _table(lance, written_index.AUX_TABLE) == []
    assert _kinds(engine) == set()


def test_a_long_document_is_capped(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(written_index, "MAX_PARAGRAPHS", 2)
    lance = tmp_path / "lance"
    with _installed(_filing(searchable=True, part=ct.written_index_part)):
        _corpus(engine, tmp_path)
        build_two_tier_index_from_rows(tmp_path, lance, engine=engine, embed=_Embed())
    ids = [r["id"] for r in _table(lance, written_index.TABLE)]
    assert f"item:{FILINGS}:1#primary.p1" in ids and f"item:{FILINGS}:1#primary.p2" not in ids
