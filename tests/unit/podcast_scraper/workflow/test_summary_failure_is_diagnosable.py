"""A summary the parser refuses logs why, so the next loss can be diagnosed from the log alone.

Prod nightly 2026-12-23 04:16Z: a news article's summary was lost after the ADR-148 re-roll, and
the log held only the error's wording and the reply's first 400 and last 200 characters. The
fault was in the 1,100 characters between them, and nothing said which step refused (the JSON
parse or the schema), where, or what. Attempt 1's reply was not logged at all.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

from podcast_scraper import config
from podcast_scraper.exceptions import RecoverableSummarizationError
from podcast_scraper.schemas.summary_schema import describe_summary_reply_failure
from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

TRANSCRIPT = "Host: What is TLA+? Guest: A language for specifying systems. " * 40
# Invalid JSON that no repair reads: a bare word where a bullet should be.
BROKEN = '{"title": "T", "bullets": ["one", "two' + " and more" * 200 + '", nope, "four"]}'


def _cfg() -> config.Config:
    return config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "generate_summaries": True,
            "generate_metadata": True,
            "llm_pipeline_mode": "bundled",
        }
    )


def test_the_description_names_the_json_error_where_it_is_and_the_reply() -> None:
    text = describe_summary_reply_failure(BROKEN)
    try:
        json.loads(BROKEN)
    except json.JSONDecodeError as err:
        assert "step=json" in text
        assert f"error={err.msg!r}" in text
        assert f"pos={err.pos}" in text
        assert repr(BROKEN[max(0, err.pos - 40) : err.pos + 40]) in text
    assert f"len={len(BROKEN)}" in text
    assert f"sha256={hashlib.sha256(BROKEN.encode('utf-8')).hexdigest()[:16]}" in text


def test_a_reply_that_is_json_but_no_summary_names_the_schema_step() -> None:
    reply = json.dumps({"title": "T", "note": "no bullets here"})
    text = describe_summary_reply_failure(reply)
    assert "step=schema" in text and "error=" not in text
    assert f"len={len(reply)}" in text
    assert f"sha256={hashlib.sha256(reply.encode('utf-8')).hexdigest()[:16]}" in text


def test_a_fenced_reply_is_described_as_the_parser_reads_it() -> None:
    text = describe_summary_reply_failure("```json\n" + BROKEN + "\n```")
    assert "step=json" in text


def test_both_attempts_log_the_description(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "ep.txt").write_text(TRANSCRIPT, encoding="utf-8")
    calls: List[int] = []

    def bundled(*_a: Any, **_k: Any) -> Any:
        calls.append(1)
        return {"summary": BROKEN}

    provider = SimpleNamespace(summarize_bundled=bundled)
    with caplog.at_level(logging.WARNING, logger=mg.logger.name):
        with pytest.raises(RecoverableSummarizationError):
            mg._generate_episode_summary(
                "ep.txt", str(tmp_path), _cfg(), 7, summary_provider=provider
            )
    assert len(calls) == 2, "one call and the ADR-148 re-roll"
    described = describe_summary_reply_failure(BROKEN)
    lines = [r.getMessage() for r in caplog.records if described in r.getMessage()]
    assert len(lines) == 2, [r.getMessage()[:120] for r in caplog.records]
    assert "re-roll" in lines[0]
    assert "Unparsable summary payload" in lines[1]


def test_a_stray_backslash_beside_the_fault_is_counted_not_blamed() -> None:
    reply = '{"title": "T", "bullets": ["x \\in S", nope, "three"]}'
    text = describe_summary_reply_failure(reply)
    assert "error='Expecting value'" in text
    assert "stray_backslashes=1" in text
    assert "near='" in text and "nope" in text
