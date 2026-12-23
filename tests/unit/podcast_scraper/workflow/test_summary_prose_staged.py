"""The staged paths make the summary in its own calls, beside the bullets call (summary_prose D2).

Record: ``docs/wip/changes/summary_prose.md``, the scenario table: ``staged`` and
``extraction_bundled`` take the summary from the summary call and the bullets from the bullets
call. Both forms ship (answer 4): one call per form.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper import config
from podcast_scraper.providers.common.megabundle_parser import MegaBundleResult
from podcast_scraper.providers.common.summary_use_case import use_case_from_params
from podcast_scraper.summarization.summary_prompt import summary_reply_tokens
from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

SHORT = "The guest explains why the ports moved north."
LONG = SHORT + " The host presses on the tax and the guest concedes it was a grab."
BULLETS = ["The river silted up over a decade.", "The crown taxed what was left."]
TRANSCRIPT = "Host: Why did the ports move? Guest: The river silted up. " * 40


def _cfg(**fields: Any) -> config.Config:
    return config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "generate_summaries": True,
            "generate_metadata": True,
            "summary_provider": "vllm",
            "vllm_api_base": "http://localhost:1/v1",
            **fields,
        }
    )


class _Provider:
    """Answers the bullets call with bullets JSON and each summary call with its form's prose."""

    def __init__(self, short: Any = SHORT, long: Any = LONG) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.replies = {"short": short, "long": long}

    def summarize(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        case = use_case_from_params(kwargs.get("params"))
        if case is None:
            return {"summary": json.dumps({"title": "T", "bullets": BULLETS})}
        form = "long" if case.max_length == summary_reply_tokens("long") else "short"
        reply = self.replies[form]
        if isinstance(reply, Exception):
            raise reply
        return {"summary": reply}


def _run(tmp_path: Path, provider: Any, mode: str = "staged") -> Any:
    (tmp_path / "ep.txt").write_text(TRANSCRIPT, encoding="utf-8")
    meta, _metrics = mg._generate_episode_summary(
        "ep.txt", str(tmp_path), _cfg(llm_pipeline_mode=mode), 1, summary_provider=provider
    )
    return meta


def _forms(provider: _Provider) -> List[int]:
    return [
        case.max_length
        for case in (use_case_from_params(c.get("params")) for c in provider.calls)
        if case is not None
    ]


def test_staged_makes_one_summary_call_per_form(tmp_path) -> None:
    provider = _Provider()
    meta = _run(tmp_path, provider)
    assert meta.summary == SHORT
    assert meta.summary_long == LONG
    assert meta.bullets == BULLETS
    assert len(provider.calls) == 3
    assert sorted(_forms(provider)) == [512, 1536]


def test_the_summary_calls_get_the_cleaned_transcript(tmp_path) -> None:
    provider = _Provider()
    _run(tmp_path, provider)
    assert len(provider.calls) == 3
    bullets_text = provider.calls[0]["text"]
    for call in provider.calls[1:]:
        case = use_case_from_params(call["params"])
        assert case is not None and call["text"] == bullets_text
        assert case.params["transcript"] == bullets_text


def test_extraction_bundled_makes_the_same_summary_calls(tmp_path) -> None:
    provider = _Provider()
    provider.summarize_extraction_bundled = lambda *a, **k: MegaBundleResult(  # type: ignore
        title="", summary="", bullets=[], insights=[{"text": "An insight."}], topics=[], entities=[]
    )
    meta = _run(tmp_path, provider, mode="extraction_bundled")
    assert meta.summary == SHORT and meta.summary_long == LONG and meta.bullets == BULLETS
    assert sorted(_forms(provider)) == [512, 1536]


def test_the_bundled_mode_makes_no_summary_call(tmp_path) -> None:
    reply = json.dumps({"title": "T", "summary": SHORT, "summary_long": LONG, "bullets": BULLETS})
    provider = _Provider()
    provider.summarize_bundled = lambda *a, **k: {"summary": reply}  # type: ignore
    meta = _run(tmp_path, provider, mode="bundled")
    assert meta.summary == SHORT
    assert provider.calls == []


@pytest.mark.parametrize("failure", [RuntimeError("endpoint down"), "", "   "])
def test_a_failed_summary_call_keeps_the_bullets_and_says_so(tmp_path, caplog, failure) -> None:
    provider = _Provider(short=failure)
    with caplog.at_level(logging.WARNING):
        meta = _run(tmp_path, provider)
    assert meta.summary is None
    assert meta.summary_long == LONG
    assert meta.bullets == BULLETS
    assert any(
        "summary call" in r.getMessage() and "short" in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize(
    "failure, key", [(RuntimeError("endpoint down"), "short:failed"), ("", "short:empty")]
)
def test_a_missing_form_is_counted_by_form_and_reason(tmp_path, failure, key) -> None:
    # Database's ruling, 2026-12-23: countable, so the first nightly can read how often it happens.
    from podcast_scraper.workflow.metrics import Metrics

    metrics = Metrics()
    (tmp_path / "ep.txt").write_text(TRANSCRIPT, encoding="utf-8")
    mg._generate_episode_summary(
        "ep.txt",
        str(tmp_path),
        _cfg(llm_pipeline_mode="staged"),
        1,
        summary_provider=_Provider(short=failure),
        pipeline_metrics=metrics,
    )
    assert metrics.llm_summary_form_missing == {key: 1}
    assert metrics.finish()["llm_summary_form_missing"] == {key: 1}
