"""The summary reads the ad-free text, and no commercial detector runs on it (C197, Part A).

The eval cup (2026-12-21) measured the summary path: it read the canonical body (TIMELINE), so the
pattern cleaner's CommercialDetector ran on text the ad cut had already cleaned, and cut real
content (5% or more of the words on about a quarter of the dev items). Registration:
``docs/wip/changes/summary_input_adfree.md`` in the platform repo, rows PA1, PA5, PA7, PA10 and
PA11.

- A1: the three reads that say TIMELINE today (the summary input and its two faithfulness checks)
  read ``SUMMARY_INPUT_PURPOSE`` = ANALYSIS, which falls back to the raw body.
- A2: ``input_is_adfree``, derived from the resolved file, skips the ``remove_commercials`` hook
  on the staged and bundled paths. Raw input runs the detector as before.
- A4: one ``summary_input`` INFO line per summary.

Every transcript here is synthetic.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, Dict, List, Optional

import pytest

from podcast_scraper import config, preprocessing, stage_hooks
from podcast_scraper.cleaning import PatternBasedCleaner
from podcast_scraper.config import resolve_profile_layers
from podcast_scraper.workflow import metadata_generation as mg, transcript_resolution as tr
from podcast_scraper.workflow.transcript_resolution import TranscriptPurpose

pytestmark = pytest.mark.unit

BODY = "We talk about rivers and deltas today, and the long history of the Nile basin.\n" * 4
AD = "This episode is brought to you by Acme. Use code RIVER for twenty percent off today.\n"
SEGMENTS = [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00", "text": "We talk about rivers"}]


class _Stop(BaseException):
    """Ends the summary function at the point under test; ``except Exception`` lets it through."""


@pytest.fixture
def detector_calls(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    calls: List[str] = []
    real = stage_hooks.remove_commercials

    def counting(text: str, **kwargs: Any) -> str:
        calls.append(text)
        return real(text, **kwargs)

    monkeypatch.setattr(stage_hooks, "remove_commercials", counting)
    return calls


@pytest.mark.parametrize(
    "path,expected",
    [
        ("out/ep.adfree.txt", True),
        ("out/EP.ADFREE.TXT", True),
        ("out/ep.txt", False),
        ("out/ep.cleaned.txt", False),
        ("out/adfree/ep.txt", False),
    ],
)
def test_the_body_is_adfree_by_its_file_name(path: str, expected: bool) -> None:
    assert tr.is_adfree_body(Path(path)) is expected


def test_the_summary_input_purpose_is_analysis() -> None:
    assert mg.SUMMARY_INPUT_PURPOSE is TranscriptPurpose.ANALYSIS


@pytest.mark.parametrize("adfree", [True, False])
def test_analysis_reads_the_adfree_body_and_falls_back_to_the_raw_one(
    tmp_path: Path, adfree: bool
) -> None:
    (tmp_path / "ep.txt").write_text(BODY + AD, encoding="utf-8")
    if adfree:
        (tmp_path / "ep.adfree.txt").write_text(BODY, encoding="utf-8")

    resolved = tr.resolve_text_path(str(tmp_path), "ep.txt", purpose=mg.SUMMARY_INPUT_PURPOSE)

    assert resolved is not None
    assert resolved.name == ("ep.adfree.txt" if adfree else "ep.txt")


class TestTheCleanersSkipTheDetectorOnAdfreeInput:
    def test_the_pattern_cleaner_skips_it(self, detector_calls: List[str]) -> None:
        PatternBasedCleaner().clean(BODY + AD, input_is_adfree=True)
        assert detector_calls == []

    def test_the_pattern_cleaner_runs_it_on_raw_input(self, detector_calls: List[str]) -> None:
        PatternBasedCleaner().clean(BODY + AD)
        assert len(detector_calls) == 1

    def test_clean_for_summarization_skips_it(self, detector_calls: List[str]) -> None:
        preprocessing.clean_for_summarization(BODY + AD, input_is_adfree=True)
        assert detector_calls == []

    def test_the_rest_of_the_pattern_clean_still_runs(self) -> None:
        text = "[00:01:02] SPEAKER_1: " + BODY
        assert "[00:01:02]" not in PatternBasedCleaner().clean(text, input_is_adfree=True)

    def test_raw_input_is_cleaned_as_before(self) -> None:
        raw = BODY + AD
        assert PatternBasedCleaner().clean(raw, input_is_adfree=False) == (
            PatternBasedCleaner().clean(raw)
        )


def _cfg(**fields: Any) -> config.Config:
    return config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "generate_summaries": True,
            "generate_metadata": True,
            **fields,
        }
    )


def _summary_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    adfree: bool,
    segments: Optional[list] = None,
    mode: str = "staged",
) -> Dict[str, Any]:
    """What the cleaner is handed: the text and its kwargs, on the staged or a bundled path."""
    (tmp_path / "ep.txt").write_text(BODY + AD, encoding="utf-8")
    if adfree:
        (tmp_path / "ep.adfree.txt").write_text(BODY, encoding="utf-8")
    seen: Dict[str, Any] = {}

    def staged(processor: Any, text: str, **kwargs: Any) -> str:
        seen.update(path="staged", text=text, kwargs=dict(kwargs.get("pattern_kwargs") or {}))
        raise _Stop

    def bundled(text: str, kwargs: Dict[str, Any]) -> str:
        seen.update(path="bundled", text=text, kwargs=dict(kwargs))
        raise _Stop

    monkeypatch.setattr(stage_hooks, "clean_for_summary", staged)
    monkeypatch.setattr(mg, "_pattern_pre_clean", bundled)
    monkeypatch.setattr(
        stage_hooks,
        "cleaning_context",
        lambda path: (segments, "SPEAKER_00" if segments else None),
    )
    if mode == "staged":
        provider: Any = SimpleNamespace()
    elif mode == "bundled":
        provider = SimpleNamespace(summarize_bundled=lambda **_: None)
    else:
        provider = SimpleNamespace(summarize_mega_bundled=lambda **_: None)
    with pytest.raises(_Stop):
        mg._generate_episode_summary(
            "ep.txt", str(tmp_path), _cfg(llm_pipeline_mode=mode), 1, summary_provider=provider
        )
    return seen


class TestTheSummaryIsHandedTheAdfreeBody:
    def test_with_no_diarization_context(self, monkeypatch, tmp_path) -> None:
        seen = _summary_input(monkeypatch, tmp_path, adfree=True)
        assert seen["text"] == BODY
        assert seen["kwargs"].get("input_is_adfree") is True

    def test_with_diarization_context(self, monkeypatch, tmp_path) -> None:
        seen = _summary_input(monkeypatch, tmp_path, adfree=True, segments=SEGMENTS)
        assert seen["kwargs"].get("input_is_adfree") is True
        assert seen["kwargs"]["diarization_segments"] == SEGMENTS

    def test_raw_fallback_keeps_the_detector(self, monkeypatch, tmp_path) -> None:
        seen = _summary_input(monkeypatch, tmp_path, adfree=False)
        assert seen["text"] == BODY + AD
        assert not seen["kwargs"].get("input_is_adfree", False)

    @pytest.mark.parametrize("mode", ["bundled", "mega_bundled"])
    def test_the_bundled_paths_too(self, monkeypatch, tmp_path, mode: str) -> None:
        seen = _summary_input(monkeypatch, tmp_path, adfree=True, mode=mode)
        assert seen["path"] == "bundled"
        assert seen["text"] == BODY
        assert seen["kwargs"].get("input_is_adfree") is True


def _purpose_at(monkeypatch: pytest.MonkeyPatch, call: Any) -> Any:
    """The purpose a site passes to the resolver; the site stops at its read."""
    purposes: List[Any] = []

    def recording(output_dir: Any, rel: Any, *, purpose: Any) -> Any:
        purposes.append(purpose)
        raise _Stop

    monkeypatch.setattr(mg, "resolve_text_path", recording)
    with pytest.raises(_Stop):
        call()
    return purposes[0]


class TestTheFaithfulnessReadsFollowTheSummary:
    def test_the_summary_read(self, monkeypatch, tmp_path) -> None:
        purpose = _purpose_at(
            monkeypatch,
            lambda: mg._generate_episode_summary(
                "ep.txt", str(tmp_path), _cfg(), 1, summary_provider=SimpleNamespace()
            ),
        )
        assert purpose is mg.SUMMARY_INPUT_PURPOSE

    def test_the_content_metadata_check(self, monkeypatch, tmp_path) -> None:
        purpose = _purpose_at(
            monkeypatch,
            lambda: mg._build_content_metadata(
                cast(Any, SimpleNamespace(idx=1, title="t")),
                [],
                None,
                "ep.txt",
                "whisper_transcription",
                None,
                [],
                summary_text="A summary.",
                output_dir=str(tmp_path),
            ),
        )
        assert purpose is mg.SUMMARY_INPUT_PURPOSE

    def test_the_entity_reconciliation_check(self, monkeypatch, tmp_path) -> None:
        purpose = _purpose_at(
            monkeypatch,
            lambda: mg._reconcile_entities_in_summary(
                cast(Any, SimpleNamespace(idx=1, title="t")),
                cast(Any, SimpleNamespace(summary_provider="transformers")),
                object(),
                "A summary.",
                "ep.txt",
                str(tmp_path),
                None,
                None,
                None,
                object(),
                None,
            ),
        )
        assert purpose is mg.SUMMARY_INPUT_PURPOSE


class _CountingCleaner:
    """A processor that says whether its LLM stage ran, the way HybridCleaner reports it."""

    def __init__(self, llm: bool) -> None:
        self.llm_clean_calls = 0
        self._llm = llm

    def clean(self, text: str, *args: Any, **kwargs: Any) -> str:
        if self._llm:
            self.llm_clean_calls += 1
        return text


def _summary_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    *,
    adfree: bool,
    llm: bool,
) -> List[str]:
    (tmp_path / "ep.txt").write_text(BODY + AD, encoding="utf-8")
    if adfree:
        (tmp_path / "ep.adfree.txt").write_text(BODY, encoding="utf-8")
    monkeypatch.setattr(stage_hooks, "cleaning_context", lambda path: (None, None))

    def stop(*_: Any, **__: Any) -> None:
        raise _Stop

    provider = SimpleNamespace(cleaning_processor=_CountingCleaner(llm), summarize=stop)
    with caplog.at_level(logging.INFO, logger=mg.__name__), pytest.raises(_Stop):
        mg._generate_episode_summary("ep.txt", str(tmp_path), _cfg(), 1, summary_provider=provider)
    return [r.getMessage() for r in caplog.records if "summary_input " in r.getMessage()]


class TestTheSummaryInputLine:
    def test_adfree_with_no_llm_pass(self, monkeypatch, tmp_path, caplog) -> None:
        lines = _summary_line(monkeypatch, tmp_path, caplog, adfree=True, llm=False)
        words = len(BODY.split())
        assert lines == [
            f"summary_input variant=adfree detector=skipped llm_clean=off "
            f"words_in={words} words_out={words}"
        ]

    def test_raw_with_the_llm_pass(self, monkeypatch, tmp_path, caplog) -> None:
        lines = _summary_line(monkeypatch, tmp_path, caplog, adfree=False, llm=True)
        assert len(lines) == 1
        assert lines[0].startswith("summary_input variant=raw detector=ran llm_clean=on ")


def test_only_prod_dgx_full_and_its_dev_twin_move_to_the_pattern_strategy() -> None:
    """PA11 as amended: the dev twin mirrors prod (test_dev_twin_profiles_track_prod)."""
    resolved = {
        p.stem: resolve_profile_layers(p.stem)[0].get("transcript_cleaning_strategy")
        for p in sorted(Path("config/profiles").glob("*.yaml"))
    }
    assert len(resolved) == 45
    assert {k: v for k, v in resolved.items() if v is not None} == {
        "dev_dgx_full": "pattern",
        "experiment_dgx_moss": "pattern",
        "experiment_dgx_only": "pattern",
        "prod_dgx_full": "pattern",
    }


@pytest.mark.parametrize("mode", ["staged", "bundled"])
def test_the_cleaned_file_keeps_the_canonical_name(monkeypatch, tmp_path, mode: str) -> None:
    """Only the text of `.cleaned.txt` moves to the ad-free body; its name stays the same."""
    (tmp_path / "ep.txt").write_text(BODY + AD, encoding="utf-8")
    (tmp_path / "ep.adfree.txt").write_text(BODY, encoding="utf-8")
    monkeypatch.setattr(stage_hooks, "cleaning_context", lambda path: (None, None))

    def stop(*_: Any, **__: Any) -> None:
        raise _Stop

    if mode == "staged":
        provider: Any = SimpleNamespace(cleaning_processor=_CountingCleaner(False), summarize=stop)
    else:
        provider = SimpleNamespace(
            summarize_bundled=lambda *_, **__: {"summary": "s"}, summarize=stop
        )
    cfg = _cfg(llm_pipeline_mode=mode, save_cleaned_transcript=True)
    try:
        mg._generate_episode_summary("ep.txt", str(tmp_path), cfg, 1, summary_provider=provider)
    except _Stop:
        pass

    assert (tmp_path / "ep.cleaned.txt").exists()
    assert not (tmp_path / "ep.adfree.cleaned.txt").exists()
    assert "Acme" not in (tmp_path / "ep.cleaned.txt").read_text(encoding="utf-8")
