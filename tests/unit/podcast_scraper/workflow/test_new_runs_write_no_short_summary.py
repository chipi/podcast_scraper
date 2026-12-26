"""A new run writes no ``summary.short_summary``; a stored one still shows (batch 4 item A19).

``short_summary`` is the first two bullets joined, computed on ``SummaryMetadata``. New runs stop
writing it into ``metadata.json``. The computed field itself stays: landed migration 0068 builds
its summary blocks through ``SummaryMetadata`` and dumps ``short_summary``, so removing the field
would change what a landed migration reproduces. Items already stored keep the text, and the
readers that show it are unchanged.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

from podcast_scraper.server.corpus_catalog import _summary_body_text
from podcast_scraper.upgrade.migrations import m0068_summaries_from_stored_replies as m0068
from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

BULLETS = ["The first claim.", "The second claim.", "The third claim."]


def _doc() -> mg.EpisodeMetadataDocument:
    return mg.EpisodeMetadataDocument(
        feed=mg.FeedMetadata(feed_id="f", title="A feed", url="https://example.invalid/f.xml"),
        episode=mg.EpisodeMetadata(title="An episode", episode_id="e1"),
        content=mg.ContentMetadata(),
        processing=mg.ProcessingMetadata(
            processing_timestamp=datetime(2026, 12, 26, tzinfo=timezone.utc),
            output_directory="out",
        ),
        summary=mg.SummaryMetadata(
            generated_at=datetime(2026, 12, 26, tzinfo=timezone.utc),
            title="A title",
            summary="The prose summary.",
            bullets=list(BULLETS),
        ),
    )


def _write(tmp_path: Path, fmt: str) -> Any:
    path = tmp_path / f"e1.metadata.{fmt}"
    mg._serialize_metadata(_doc(), str(path), cast(Any, SimpleNamespace(metadata_format=fmt)))
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if fmt == "json" else yaml.safe_load(text)


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_a_new_run_writes_no_short_summary(tmp_path: Path, fmt: str) -> None:
    summary = _write(tmp_path, fmt)["summary"]
    assert "short_summary" not in summary


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_the_rest_of_the_summary_is_written_as_before(tmp_path: Path, fmt: str) -> None:
    summary = _write(tmp_path, fmt)["summary"]
    assert summary["bullets"] == BULLETS
    assert summary["summary"] == "The prose summary."
    assert summary["title"] == "A title"
    assert summary["schema_status"] == "valid"


def test_the_model_still_computes_it() -> None:
    """0068 reads it from the model, so the model keeps it."""
    summary = _doc().summary
    assert summary is not None
    assert summary.short_summary == "The first claim. The second claim."


def test_migration_0068_still_dumps_short_summary() -> None:
    block = m0068._block("A title", list(BULLETS), "valid", None)
    assert block == {
        "title": "A title",
        "bullets": BULLETS,
        "raw_text": None,
        "schema_status": "valid",
        "short_summary": "The first claim. The second claim.",
    }


def test_a_stored_short_summary_still_shows() -> None:
    stored = {"summary": {"bullets": BULLETS, "short_summary": "What the item stored."}}
    assert _summary_body_text(stored) == "What the item stored."
