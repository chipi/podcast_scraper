"""Served from rows, a library row's ``enrichments_available`` is the rows' answer, never a probe of
the envelope files: a row with no item id has none (review of #2721, item 9)."""

from __future__ import annotations

from pathlib import Path

import pytest

from podcast_scraper.server.routes import corpus_library

pytestmark = pytest.mark.unit


class _Row:
    def __init__(self, item_id: int | None, relpath: str) -> None:
        self.item_id = item_id
        self.metadata_relative_path = relpath


def _corpus(tmp_path: Path) -> str:
    meta = tmp_path / "feeds" / "f" / "run_1" / "metadata" / "e.metadata.json"
    meta.parent.mkdir(parents=True)
    meta.write_text("{}", encoding="utf-8")
    enrich = meta.parent / "enrichments"
    enrich.mkdir()
    for eid in corpus_library.episode_scope_enricher_ids():
        (enrich / f"e.{eid}.json").write_text("{}", encoding="utf-8")
    return meta.relative_to(tmp_path).as_posix()


def test_served_from_rows_a_row_without_an_item_id_has_no_enrichments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The registry lists none without an installed stage: two stand in.
    monkeypatch.setattr(corpus_library, "episode_scope_enricher_ids", lambda: ("a_one", "b_two"))
    relpath = _corpus(tmp_path)
    ids = corpus_library.episode_scope_enricher_ids()
    available = {7: {eid: True for eid in ids}}
    of = corpus_library._row_enrichments_available
    assert of(tmp_path, _Row(None, relpath), available) == {eid: False for eid in ids}
    assert of(tmp_path, _Row(7, relpath), available) == {eid: True for eid in ids}
    assert of(tmp_path, _Row(8, relpath), available) == {eid: False for eid in ids}
    # From files (no rows answer) the envelope files are probed, as before.
    assert of(tmp_path, _Row(None, relpath), None) == {eid: True for eid in ids}
