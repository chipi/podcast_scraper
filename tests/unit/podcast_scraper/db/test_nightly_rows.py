"""The nightly per-episode sync writes what the one-shot import writes for that episode (plan row
22, the seam review's blocker): its KG rows (``item_nodes``, ``item_entities``, ``person_roles``),
its ``item_sidecars`` (its bridge among them), its word timings and ad map, and ``has_kg`` from
the rows it wrote."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import create_engine, text

from podcast_scraper.db.corpus_writer import sync_episode
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.settings import normalize_url
from tests.unit.podcast_scraper.db.test_corpus_writer import (  # noqa: F401
    _empty_corpus,
    pipeline_db,
)
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

FIXTURE = Path(__file__).parents[3] / "fixtures" / "app-validation-corpus" / "v3"
RUN = "feeds/p10/run_20260101-000000"
EPISODE = "ep-7072d2e85dcd5233"

#: What an episode's module rows are, by natural keys, whichever writer wrote them.
_SNAPSHOT = {
    "item_nodes": """
        SELECT e.natural_id, n.position, n.props::text
        FROM corpus.item_nodes n JOIN corpus.entities e USING (entity_id)
        JOIN corpus.content_items i ON i.item_id = n.item_id WHERE i.natural_id = :item
        ORDER BY 1""",
    "item_entities": """
        SELECT e.natural_id, x.role, x.edge_props::text
        FROM corpus.item_entities x JOIN corpus.entities e USING (entity_id)
        JOIN corpus.content_items i ON i.item_id = x.item_id
        WHERE i.natural_id = :item AND x.role IN ('mentions', 'contributes_to') ORDER BY 1, 2""",
    "person_roles": """
        SELECT e.natural_id, r.role
        FROM corpus.person_roles r JOIN corpus.entities e ON e.entity_id = r.person_id
        JOIN corpus.content_items i ON i.item_id = r.item_id WHERE i.natural_id = :item
        ORDER BY 1, 2""",
    "item_sidecars": """
        SELECT s.kind, s.body::text
        FROM corpus.item_sidecars s JOIN corpus.content_items i USING (item_id)
        WHERE i.natural_id = :item ORDER BY 1""",
    "podcast_word_timings": """
        SELECT d.variant, w.words::text
        FROM corpus.podcast_word_timings w JOIN corpus.documents d USING (item_id, document_id)
        JOIN corpus.content_items i ON i.item_id = w.item_id WHERE i.natural_id = :item
        ORDER BY 1""",
    "podcast_ad_maps": """
        SELECT d.variant, a.body::text
        FROM corpus.podcast_ad_maps a JOIN corpus.documents d USING (item_id, document_id)
        JOIN corpus.content_items i ON i.item_id = a.item_id WHERE i.natural_id = :item
        ORDER BY 1""",
    "flags": """
        SELECT has_kg, has_transcript FROM corpus.content_items WHERE natural_id = :item""",
}


def _snapshot(engine: Any) -> dict[str, list[tuple[Any, ...]]]:
    with engine.connect() as db:
        return {
            name: [tuple(r) for r in db.execute(text(sql), {"item": EPISODE})]
            for name, sql in _SNAPSHOT.items()
        }


@pytest.fixture
def corpus(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "corpus"
    shutil.copytree(FIXTURE / RUN, root / RUN)
    yield root


def test_a_nightly_sync_writes_the_episodes_module_rows_as_the_import_does(
    pipeline_db: None, url: str, corpus: Path  # noqa: F811
) -> None:
    engine = create_engine(normalize_url(url))
    try:
        with engine.begin() as db:
            report = import_corpus(db, corpus, derived=False, unlisted="review")
        assert report.items == 3 and not report.refused
        imported = _snapshot(engine)
        _empty_corpus(url)

        meta = corpus / RUN / "metadata" / "p10_e01.metadata.json"
        transcript = corpus / RUN / "transcripts" / "p10_e01.txt"
        assert sync_episode(meta, transcript) == "written"
        synced = _snapshot(engine)
    finally:
        engine.dispose()
    for name in ("item_nodes", "item_entities", "person_roles", "podcast_ad_maps"):
        assert imported[name], f"the fixture episode has no {name} rows to compare"
    assert "bridge" in {kind for kind, _ in imported["item_sidecars"]}
    assert synced == imported
    assert synced["flags"] == [(True, True)]


def test_a_second_nightly_sync_of_changed_files_replaces_the_module_rows(
    pipeline_db: None, url: str, corpus: Path  # noqa: F811
) -> None:
    """A rerun (a rediarize, a new ad cut) rewrites its sidecars, ad map and KG: the nightly
    replaces what the one-shot import would refuse as a differing row."""
    meta = corpus / RUN / "metadata" / "p10_e01.metadata.json"
    transcript = corpus / RUN / "transcripts" / "p10_e01.txt"
    assert sync_episode(meta, transcript) == "written"
    admap = corpus / RUN / "transcripts" / "p10_e01.adfree.admap.json"
    admap.write_text('{"cuts": []}', encoding="utf-8")
    diagnostics = corpus / RUN / "transcripts" / "p10_e01.speakers.diagnostics.json"
    diagnostics.write_text('{"changed": true}', encoding="utf-8")
    meta.with_name("p10_e01.bridge.json").write_text('{"identities": []}', encoding="utf-8")
    written = [admap, diagnostics, meta.with_name("p10_e01.bridge.json")]
    assert sync_episode(meta, transcript, written=written) == "unchanged"
    engine = create_engine(normalize_url(url))
    try:
        got = _snapshot(engine)
    finally:
        engine.dispose()
    assert got["podcast_ad_maps"] == [("adfree", '{"cuts": []}')]
    assert ("speaker_diagnostics", '{"changed": true}') in got["item_sidecars"]
    assert ("bridge", '{"identities": []}') in got["item_sidecars"]
    # The KG file is the run's own to replace its rows with; this run wrote none, so they stay.
    assert got["item_nodes"] and got["person_roles"]
