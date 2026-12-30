"""The rows index of the app-validation corpus, podcasts and news, equals its golden (#2835): the
index seam changes how the build finds its types, not what it writes.

The golden (``tests/fixtures/index_golden/v3.json``) was written by this module at 2bfdc9782, the
build before the seam, with ``PODCAST_WRITE_INDEX_GOLDEN`` set. It holds a digest per LanceDB table
the podcast walk writes, per corpus table the build writes (``embeddings``, ``index_fingerprints``,
``search_chunks``), the build's counts, and the news part's paragraph and topic rows. The news
tables themselves are embedded by the configured model, which a test does not load, so the news
build is replaced by a recorder of the rows it is given.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterator, List, Sequence

import pytest
from sqlalchemy import create_engine, select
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
    entities,
    index_fingerprints,
    search_chunks,
)
from podcast_scraper.db.settings import normalize_url  # noqa: E402
from podcast_scraper.extensions import use_extensions  # noqa: E402
from podcast_scraper.publishers import load_registry  # noqa: E402
from podcast_scraper.search import two_tier_rows  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"
GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "index_golden" / "v3.json"
WRITE = "PODCAST_WRITE_INDEX_GOLDEN"
_DIM = 8


def _embed(texts: List[str]) -> Sequence[Sequence[float]]:
    return [[b / 255.0 for b in hashlib.sha256(t.encode("utf-8")).digest()[:_DIM]] for t in texts]


def _canon(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _canon(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if hasattr(value, "tolist"):
        return _canon(value.tolist())
    if hasattr(value, "isoformat"):
        return "<time>"
    return value


def _digest(rows: List[Any]) -> dict[str, Any]:
    ordered = sorted((_canon(r) for r in rows), key=lambda r: json.dumps(r, sort_keys=True))
    blob = json.dumps(ordered, sort_keys=True, default=str).encode("utf-8")
    return {"rows": len(ordered), "sha256": hashlib.sha256(blob).hexdigest()}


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


def _built(engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = tmp_path / "corpus"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("lance_index"))
    with engine.begin() as c:
        import_corpus(
            c,
            root,
            registry=load_registry(FIXTURE.parent / "publishers.fixture.yaml"),
            unlisted="review",
        )
    given: dict[str, Any] = {}

    def record_news(backend: Any, lance: Any, news: Any, topics: Any, *a: Any, **kw: Any) -> None:
        given["news"], given["topics"] = list(news), list(topics)

    monkeypatch.setattr(two_tier_rows, "_build_news_rows", record_news)
    lance = tmp_path / "lance"
    stats = two_tier_rows.build_two_tier_index_from_rows(root, lance, engine=engine, embed=_embed)
    out: dict[str, Any] = {"stats": _canon(vars(stats)), "lance": {}}
    backend = LanceDBBackend(str(lance), embed_dim=_DIM)
    for name in sorted(backend.db.table_names()):
        out["lance"][name] = _digest(backend.db.open_table(name).to_arrow().to_pylist())
    with engine.connect() as c:
        out["embeddings"] = _digest(
            [list(r) for r in c.execute(select(embeddings.c.kind, embeddings.c.object_id)).all()]
        )
        out["index_fingerprints"] = _digest(
            [
                list(r)
                for r in c.execute(
                    select(
                        index_fingerprints.c.scope,
                        index_fingerprints.c.object_id,
                        index_fingerprints.c.model,
                        index_fingerprints.c.fingerprint,
                    )
                ).all()
            ]
        )
        # Surrogate ids depend on what earlier tests left in the sequences, so a chunk is digested
        # by natural keys: its own, its document's item, kind and variant, its speakers' entities.
        entity = dict(c.execute(select(entities.c.entity_id, entities.c.natural_id)).tuples().all())
        chunk_rows = c.execute(
            select(
                search_chunks.c.natural_id,
                content_items.c.natural_id,
                documents.c.kind,
                documents.c.variant,
                search_chunks.c.start_seq,
                search_chunks.c.start_offset,
                search_chunks.c.end_seq,
                search_chunks.c.end_offset,
                search_chunks.c.speakers,
            )
            .join(documents, documents.c.document_id == search_chunks.c.document_id)
            .join(content_items, content_items.c.item_id == documents.c.item_id)
        ).all()
        out["search_chunks"] = _digest(
            [[*r[:-1], sorted(entity.get(s, "?") for s in (r[-1] or []))] for r in chunk_rows]
        )
    out["news_rows"] = _digest(given.get("news", []))
    out["news_topic_rows"] = _digest(given.get("topics", []))
    return out


def test_the_index_of_podcasts_and_news_equals_its_golden(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public's build: an installed extension's index doc types add tables and rows of their own."""
    with use_extensions([]):
        built = _built(engine, tmp_path, monkeypatch)
    if os.environ.get(WRITE):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(built, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert (
        built["lance"] and built["news_rows"]["rows"] and built["news_topic_rows"]["rows"]
    ), "the fixture builds podcast tiers and news rows"
    assert built == golden
