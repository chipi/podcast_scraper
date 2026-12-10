"""``podcast enrich --dry-run`` over rows: every staleness decision a run takes, no enricher run,
nothing written (rehearsal step 8b: the first nightly on the unchanged corpus has 0 stale)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection

from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment import cli
from podcast_scraper.enrichment.executor import EnrichmentExecutor
from podcast_scraper.enrichment.paths import discover_episode_bundles
from podcast_scraper.enrichment.protocol import EnricherResult, EnricherScope, STATUS_OK
from tests.unit.enrichment.test_executor import _build_executor, _manifest, _OkEnricher
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_corpus_writer import pipeline_db  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn, url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_enrichment_rows import (
    _imported,
    _NOTE_WRITES,
    _write,
    over_rows,
)
from tests.unit.podcast_scraper.db.test_db_import_corpus import _write as _write_episode
from tests.unit.podcast_scraper.db.test_db_import_enrich import _corpus, _RUN

_ = over_rows


_NATURAL_IDS = {"0001 - One": "ep-1", "0002 - Two": "ep-2"}


class _NoteEnricher(_OkEnricher):
    """Names its episode by the item's natural id, which the publish keys an output by."""

    async def enrich(self, *, bundle: Any = None, **_kw: Any) -> EnricherResult:
        return EnricherResult(status=STATUS_OK, data={"episode_id": _NATURAL_IDS[bundle.stem]})


def _state(root: Path, url: str) -> tuple[Any, ...]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as db:
        rows = tuple(
            tuple(db.execute(text(sql)).all())
            for sql in (
                "SELECT build_id, enricher_id, state FROM corpus.enrichment_builds ORDER BY 1",
                "SELECT build_id, item_id, output FROM corpus.enrichment_outputs ORDER BY 1, 2",
                "SELECT key, value FROM corpus.corpus_meta ORDER BY 1",
            )
        )
    engine.dispose()
    return rows, sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def _dry_run(
    root: Path, executor: EnrichmentExecutor, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> list[str]:
    monkeypatch.setattr(cli, "EnrichmentExecutor", lambda **_kw: executor)

    async def no_run(**_kw: Any) -> Any:
        raise AssertionError("a dry run ran the enrichers")

    monkeypatch.setattr(executor, "run", no_run)
    args = cli.build_arg_parser().parse_args(["--output-dir", str(root), "--dry-run"])
    assert asyncio.run(cli.run_cli(args)) == 0
    return [line for line in capsys.readouterr().out.splitlines() if line.startswith("dry-run:")]


def test_a_dry_run_after_a_run_finds_nothing_stale_and_then_exactly_the_touched_item(
    over_rows: None,
    url: str,  # noqa: F811
    conn: Connection,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    _corpus(tmp_path)
    _write_episode(
        tmp_path, _RUN, "0002 - Two", _episode(episode_id="ep-2", guid="guid-2"), "Hi.\n"
    )
    _imported(url, tmp_path)
    note = _NoteEnricher(
        _manifest("episode_note", scope=EnricherScope.EPISODE, writes=_NOTE_WRITES)
    )
    corpus_x = _OkEnricher(_manifest("corpus_x", scope=EnricherScope.CORPUS))

    executor = _build_executor(tmp_path, enrichers=[note, corpus_x])
    before = [
        (c.enricher_id, c.stale, c.reasons)
        for c in executor.staleness(
            episode_bundles=discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
        )
    ]
    assert before == [
        ("episode_note", 2, {"no_previous_output": 2}),
        ("corpus_x", None, {}),
    ]
    asyncio.run(
        _build_executor(tmp_path, enrichers=[note, corpus_x]).run(
            episode_bundles=discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
        )
    )

    state = _state(tmp_path, url)
    assert _dry_run(tmp_path, executor, monkeypatch, capsys) == [
        "dry-run: episode_note (episode): stale=0 of 2",
        "dry-run: corpus_x (corpus): not gated, a run redoes it whole",
        "dry-run: total stale=0",
    ]
    assert _state(tmp_path, url) == state

    # One item's input changes: an edge of ep-1's KG (ep-2 has none).
    _write(
        url,
        "UPDATE corpus.item_entities SET edge_props = '[{\"touched\": true}]'"
        " WHERE item_id = (SELECT item_id FROM corpus.content_items WHERE natural_id = 'ep-1')"
        " AND role IN ('mentions', 'contributes_to')",
    )
    state = _state(tmp_path, url)
    assert _dry_run(tmp_path, executor, monkeypatch, capsys) == [
        "dry-run: episode_note (episode): stale=1 of 2 (inputs_changed=1)",
        "dry-run: corpus_x (corpus): not gated, a run redoes it whole",
        "dry-run: total stale=1",
    ]
    [count, _corpus_count] = executor.staleness(
        episode_bundles=discover_episode_bundles(tmp_path, viewer=Viewer.ADMIN)
    )
    assert count.stale_items == ["guid-1"]  # ep-1's bundle, by its episode id
    assert _state(tmp_path, url) == state
