"""The podcast walk builds what podcast's ``IndexSpec`` declares (#2835): a spec that is not
searchable leaves the item's hit rows out and keeps its KG rows (ADR-185); a spec without the
transcript kind leaves its chunks out. Today's spec builds today's rows."""

from __future__ import annotations

from pathlib import Path
from typing import List

import pytest
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.search import two_tier_rows  # noqa: E402
from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend  # noqa: E402
from tests.integration.search.test_two_tier_rows import (  # noqa: E402,F401
    _build,
    _DIM,
    _Embed,
    _ids,
    engine,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.search.test_rows_source import (  # noqa: E402
    _full_doc,
    _kg,
    _REGISTRY,
    _transcript,
    _write,
)

#: Every aux doc type the fixture item gives with today's spec.
HITS = ["episode_description", "episode_title", "summary", "summary_short"]
KG = ["kg_entity", "kg_topic"]


def _corpus(engine: Engine, root: Path) -> None:  # noqa: F811
    kg = _kg(
        "ep-1",
        [
            {"id": "topic:trails", "type": "Topic", "properties": {"label": "Trails"}},
            {"id": "org:imba", "type": "Organization", "properties": {"name": "IMBA"}},
        ],
    )
    _write(root, "0001 - Episode 1", _full_doc(), body=_transcript(), kg=kg)
    with engine.begin() as c:
        report = import_corpus(c, root, registry=_REGISTRY, unlisted="review")
    assert [r for r in report.refused if r[0].startswith("feeds/")] == []


def _aux_types(lance: Path) -> List[str]:
    table = LanceDBBackend(str(lance), embed_dim=_DIM)._open_if_exists("aux")
    if table is None:
        return []
    rows = table.search().where("episode_id = 'ep-1'").limit(100000).to_list()
    return sorted({str(r["doc_type"]) for r in rows})


def _built(engine: Engine, tmp_path: Path) -> Path:  # noqa: F811
    root, lance = tmp_path / "corpus", tmp_path / "search" / "lance"
    _corpus(engine, root)
    _build(engine, root, lance, _Embed())
    return lance


def _spec(monkeypatch: pytest.MonkeyPatch, spec: ct.IndexSpec) -> None:
    monkeypatch.setattr(two_tier_rows, "index_spec_of", lambda _name: spec)


def test_todays_spec_builds_the_chunks_the_hits_and_the_kg(
    engine: Engine, tmp_path: Path  # noqa: F811
) -> None:
    lance = _built(engine, tmp_path)
    assert _ids(lance, "segment", "ep-1")
    assert _aux_types(lance) == sorted(HITS + KG)


def test_an_unsearchable_spec_keeps_only_the_kg_rows(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _spec(monkeypatch, ct.IndexSpec(document_kinds=(ct.TRANSCRIPT,), searchable=False))
    lance = _built(engine, tmp_path)
    assert _ids(lance, "segment", "ep-1") == set()
    assert _aux_types(lance) == KG


def test_a_spec_without_the_transcript_kind_has_no_chunks(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    _spec(monkeypatch, ct.IndexSpec(document_kinds=(), searchable=True))
    lance = _built(engine, tmp_path)
    assert _ids(lance, "segment", "ep-1") == set()
    assert _aux_types(lance) == sorted(HITS + KG)


def test_a_changed_spec_is_a_changed_item(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    # The fingerprint is of the kept rows, so the next build after a spec change reindexes.
    _spec(monkeypatch, ct.IndexSpec(document_kinds=(ct.TRANSCRIPT,), searchable=False))
    lance = _built(engine, tmp_path)
    monkeypatch.undo()
    _build(engine, tmp_path / "corpus", lance, _Embed())
    assert _ids(lance, "segment", "ep-1")
    assert _aux_types(lance) == sorted(HITS + KG)
