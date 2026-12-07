"""The metadata stage syncs an episode's transcript documents (w-public), and a strict failure
fails the episode's metadata."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from podcast_scraper.db import corpus_writer
from podcast_scraper.workflow import metadata_generation

_tests_dir = Path(__file__).parent.parent.parent
if str(_tests_dir) not in sys.path:
    sys.path.insert(0, str(_tests_dir))
_spec = importlib.util.spec_from_file_location("parent_conftest", _tests_dir / "conftest.py")
assert _spec is not None and _spec.loader is not None
parent_conftest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent_conftest)

TRANSCRIPT = "transcripts/0001 - Episode_Title.txt"


def _generate(output_dir: Path, **overrides: object) -> object:
    cfg = parent_conftest.create_test_config(
        output_dir=str(output_dir), generate_metadata=True, metadata_format="json", **overrides
    )
    return metadata_generation.generate_episode_metadata(
        feed=parent_conftest.create_test_feed(),
        episode=parent_conftest.create_test_episode(),
        feed_url=parent_conftest.TEST_FEED_URL,
        cfg=cfg,
        output_dir=str(output_dir),
        transcript_file_path=TRANSCRIPT,
        transcript_source="whisper_transcription",
    )


@pytest.mark.integration
@pytest.mark.critical_path
def test_the_metadata_stage_syncs_the_written_metadata_and_its_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path, str, list]] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written: calls.append(
            (meta, transcript, change_kind, list(written))
        ),
    )
    metadata_path = _generate(tmp_path)
    assert calls == [(Path(str(metadata_path)), tmp_path / TRANSCRIPT, "retranscribed", [])]
    assert calls[0][0].is_file()


@pytest.mark.integration
@pytest.mark.critical_path
def test_the_context_digest_is_on_disk_when_the_sync_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sync stores the ``context`` sidecar only when the file beside the metadata exists
    (``podcast_modules.import_item_sidecars``): a digest written after it never reaches the rows
    (database, 2026-12-07: rh6's nightly episode aa8b54e2 had the file and no row)."""
    seen: list[bool] = []

    def sync(meta: Path, transcript: Path, change_kind: str, written: object) -> str:
        seen.append(meta.with_name(meta.name.replace(".metadata.json", ".context.json")).is_file())
        return "written"

    monkeypatch.setattr(corpus_writer, "sync_episode", sync)
    _generate(tmp_path)
    assert seen == [True]


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_strict_sync_failure_fails_the_episodes_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(meta: Path, transcript: Path, change_kind: str, written: object) -> str:
        raise corpus_writer.SyncFailed("corpus write refused")

    monkeypatch.setattr(corpus_writer, "sync_episode", fail)
    assert _generate(tmp_path) is None


@pytest.mark.integration
@pytest.mark.critical_path
def test_a_relabel_only_run_with_gi_and_kg_off_reports_no_artifact_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GI, KG and bridge files an earlier run left beside the metadata are not this run's: under
    rows the sync then keeps the item's rows (corpus_writer.sync_rows)."""
    seen: list[list[Path]] = []
    monkeypatch.setattr(
        corpus_writer,
        "sync_episode",
        lambda meta, transcript, change_kind, written=(): seen.append(list(written)),
    )
    metadata_path = Path(str(_generate(tmp_path)))
    for suffix in (".gi.json", ".kg.json", ".bridge.json"):
        metadata_path.with_name(metadata_path.name.replace(".metadata.json", suffix)).write_text(
            "{}", encoding="utf-8"
        )
    seen.clear()
    _generate(tmp_path, pipeline_stage="relabel_only", generate_gi=False, generate_kg=False)
    assert seen == [[]]
