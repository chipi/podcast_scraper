"""The episode summary is its own field, and the bundled replies keep it (summary_prose D1, D2).

Record: ``docs/wip/changes/summary_prose.md``. Both forms ship (answer 4): ``summary`` and
``summary_long``. Before this change a bundled reply's ``summary`` was dropped whenever the reply
also carried bullets, and the shown summary was two bullets joined.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest

from podcast_scraper import config
from podcast_scraper.providers.common.megabundle_parser import (
    MegaBundleResult,
    parse_megabundle_response,
)
from podcast_scraper.summarization.summary_prose import prose_fields
from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

PROSE = "The guest explains why the ports moved north and what the crown did about it."
LONG = PROSE + " " + "The host presses on the tax and the guest concedes it was a grab. " * 3
BULLETS = ["The river silted up over a decade.", "The crown taxed what was left."]
TRANSCRIPT = "Host: Why did the ports move? Guest: The river silted up. " * 40


def _cfg(**fields: Any) -> config.Config:
    return config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "generate_summaries": True,
            "generate_metadata": True,
            **fields,
        }
    )


def _run(tmp_path: Path, mode: str, provider: Any) -> Any:
    (tmp_path / "ep.txt").write_text(TRANSCRIPT, encoding="utf-8")
    meta, _metrics = mg._generate_episode_summary(
        "ep.txt", str(tmp_path), _cfg(llm_pipeline_mode=mode), 1, summary_provider=provider
    )
    return meta


class TestProseFields:
    def test_a_bundle_reply_gives_both_forms(self) -> None:
        reply = json.dumps(
            {"title": "T", "summary": f"  {PROSE} ", "summary_long": LONG, "bullets": BULLETS}
        )
        assert prose_fields(reply) == {"summary": PROSE, "summary_long": LONG.strip()}

    def test_a_fenced_reply(self) -> None:
        reply = "```json\n" + json.dumps({"summary": PROSE, "bullets": BULLETS}) + "\n```"
        assert prose_fields(reply) == {"summary": PROSE}

    def test_a_reply_with_trailing_text_keeps_the_first_object(self) -> None:
        reply = json.dumps({"summary": PROSE, "bullets": BULLETS}) + "\n---\nThanks!"
        assert prose_fields(reply) == {"summary": PROSE}

    @pytest.mark.parametrize(
        "reply",
        [
            json.dumps({"title": "T", "bullets": BULLETS}),
            json.dumps({"summary": "   ", "bullets": BULLETS}),
            json.dumps({"summary": ["not", "a", "string"], "bullets": BULLETS}),
            PROSE,
            "",
        ],
    )
    def test_no_prose_gives_nothing(self, reply: str) -> None:
        assert prose_fields(reply) == {}

    def test_a_truncated_summary_is_not_kept(self) -> None:
        # A repair that has to close an open string makes up the end of it.
        reply = '{"title": "T", "bullets": ["a", "b"], "summary": "The guest explains why the'
        assert prose_fields(reply) == {}


class TestSummaryMetadata:
    def test_the_dump_carries_both_forms(self) -> None:
        meta = mg.SummaryMetadata(
            generated_at=mg.utc_now(), bullets=BULLETS, summary=PROSE, summary_long=LONG
        )
        dumped = meta.model_dump()
        assert dumped["summary"] == PROSE
        assert dumped["summary_long"] == LONG

    def test_both_forms_default_to_none(self) -> None:
        dumped = mg.SummaryMetadata(generated_at=mg.utc_now(), bullets=BULLETS).model_dump()
        assert dumped["summary"] is None and dumped["summary_long"] is None


class TestMegaBundle:
    def test_the_parser_keeps_summary_long(self) -> None:
        reply = json.dumps(
            {
                "title": "T",
                "summary": PROSE,
                "summary_long": LONG,
                "bullets": BULLETS,
                "insights": [{"text": "An insight."}],
                "topics": ["Trade"],
                "entities": [],
            }
        )
        mr = parse_megabundle_response(reply)
        assert mr.summary_long == LONG.strip()
        assert mr.to_summary_artifact()["summary_long"] == LONG.strip()

    def test_a_result_built_without_summary_long_still_builds(self) -> None:
        mr = MegaBundleResult(
            title="T", summary=PROSE, bullets=BULLETS, insights=[], topics=[], entities=[]
        )
        assert mr.summary_long == ""
        assert "summary_long" not in mr.to_summary_artifact()


class TestTheBundledPathsStoreTheSummary:
    def test_bundled(self, tmp_path: Path) -> None:
        reply = json.dumps(
            {"title": "T", "summary": PROSE, "summary_long": LONG, "bullets": BULLETS}
        )
        provider = SimpleNamespace(summarize_bundled=lambda *a, **k: {"summary": reply})
        meta = _run(tmp_path, "bundled", provider)
        assert meta.summary == PROSE
        assert meta.summary_long == LONG.strip()
        assert meta.bullets == BULLETS

    def test_mega_bundled(self, tmp_path: Path) -> None:
        mr = MegaBundleResult(
            title="T",
            summary=PROSE,
            summary_long=LONG,
            bullets=BULLETS,
            insights=[],
            topics=[],
            entities=[],
        )
        provider = SimpleNamespace(summarize_mega_bundled=lambda *a, **k: mr)
        meta = _run(tmp_path, "mega_bundled", provider)
        assert meta.summary == PROSE
        assert meta.summary_long == LONG.strip()
        assert meta.bullets == BULLETS

    def test_a_reply_without_prose_stores_none(self, tmp_path: Path) -> None:
        reply = json.dumps({"title": "T", "bullets": BULLETS})
        provider = SimpleNamespace(summarize_bundled=lambda *a, **k: {"summary": reply})
        meta = _run(tmp_path, "bundled", provider)
        assert meta.summary is None and meta.summary_long is None
        assert meta.bullets == BULLETS


def test_a_prose_summary_that_copies_a_prompt_example_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: Dict[str, Any] = {}

    def guard(episode_idx: Any, title: Any, bullets: Any, *prose: Any) -> None:
        seen["texts"] = [title, *bullets, *prose]
        raise RuntimeError("leaked")

    monkeypatch.setattr(mg, "_reject_if_prompt_examples_leaked", guard)
    reply = json.dumps({"title": "T", "summary": PROSE, "summary_long": LONG, "bullets": BULLETS})
    provider = SimpleNamespace(summarize_bundled=lambda *a, **k: {"summary": reply})
    with pytest.raises(RuntimeError, match="leaked"):
        _run(tmp_path, "bundled", provider)
    assert PROSE in seen["texts"] and LONG.strip() in seen["texts"]
