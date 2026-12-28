"""What a reply's parse or re-roll did, counted on the run's metrics.

The backslash read and the bundle salvage only logged, and a re-roll is a second paid call that
showed nowhere: a run could pay for them on every item and its metrics would say nothing. The
parsers hold no metrics, so their counted variants return what happened for the caller to count;
the re-roll counts each re-roll on the metrics it is given before the call, so a re-roll whose own
call raises is counted too. The plain functions keep their signatures.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Iterator, List
from unittest.mock import Mock, patch

import pytest

from podcast_scraper.providers.common.bundle_extract_parser import (
    BundleExtractRead,
    parse_bundled_extract_response,
    parse_bundled_extract_response_read,
)
from podcast_scraper.providers.guardrails import GuardrailViolation, structured_call_with_reroll
from podcast_scraper.utils.json_parsing import loads_reply, loads_reply_counted
from podcast_scraper.workflow import metrics

pytestmark = pytest.mark.unit

#: One backslash before a letter, as a model writes TLA's ``\in``: no JSON escape.
STRAY = '{"0": ["x \\in S"]}'


def test_a_clean_reply_reads_no_backslash() -> None:
    assert loads_reply_counted('{"a": 1}') == ({"a": 1}, 0)


def test_a_reply_with_a_stray_backslash_says_how_many_it_read() -> None:
    value, read = loads_reply_counted(STRAY)
    assert value == {"0": ["x \\in S"]}
    assert read == 1
    assert loads_reply(STRAY) == value


def test_a_clean_bundle_was_neither_salvaged_nor_read_for_backslashes() -> None:
    out, how = parse_bundled_extract_response_read('{"0": ["a"], "1": ["b"]}', expected_count=2)
    assert out == {0: ["a"], 1: ["b"]}
    assert how == BundleExtractRead(salvaged=False, backslashes_read=0)


def test_a_bundle_with_text_after_its_document_was_salvaged() -> None:
    content = '{"0": ["a"]}\nAnd here is some prose the model kept writing.'
    out, how = parse_bundled_extract_response_read(content, expected_count=1)
    assert out == {0: ["a"]}
    assert how.salvaged is True
    assert parse_bundled_extract_response(content, expected_count=1) == out


def test_a_bundle_with_a_stray_backslash_says_so() -> None:
    out, how = parse_bundled_extract_response_read(STRAY, expected_count=1)
    assert out == {0: ["x \\in S"]}
    assert how == BundleExtractRead(salvaged=False, backslashes_read=1)


def test_a_salvaged_bundle_with_a_stray_backslash_says_both() -> None:
    out, how = parse_bundled_extract_response_read(STRAY + " trailing prose", expected_count=1)
    assert out == {0: ["x \\in S"]}
    assert how == BundleExtractRead(salvaged=True, backslashes_read=1)


def _reroll(run: Any, *replies: Any, max_reroll: int = 1) -> str:
    left: List[Any] = list(replies)

    def make_call() -> str:
        reply = left.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return str(reply)

    return structured_call_with_reroll(
        make_call, json.loads, service="vllm", max_reroll=max_reroll, pipeline_metrics=run
    )


def test_a_valid_first_reply_takes_no_reroll() -> None:
    run = metrics.Metrics()
    assert _reroll(run, '{"a": 1}') == '{"a": 1}'
    assert run.llm_structured_rerolls == 0


def test_a_reroll_that_recovers_is_counted() -> None:
    run = metrics.Metrics()
    assert _reroll(run, '{"a": [', '{"a": 1}') == '{"a": 1}'
    assert run.llm_structured_rerolls == 1


def test_the_rerolls_spent_before_the_violation_are_counted() -> None:
    run = metrics.Metrics()
    with pytest.raises(GuardrailViolation):
        _reroll(run, '{"a": [', '{"a": [', '{"a": [', max_reroll=2)
    assert run.llm_structured_rerolls == 2


def test_a_reroll_whose_own_call_raises_is_still_counted() -> None:
    run = metrics.Metrics()
    with pytest.raises(TimeoutError):
        _reroll(run, '{"a": [', TimeoutError("read timed out"))
    assert run.llm_structured_rerolls == 1


def test_a_first_call_that_raises_is_no_reroll() -> None:
    run = metrics.Metrics()
    with pytest.raises(TimeoutError):
        _reroll(run, TimeoutError("read timed out"))
    assert run.llm_structured_rerolls == 0


def test_without_metrics_the_reroll_still_recovers() -> None:
    assert _reroll(None, '{"a": [', '{"a": 1}') == '{"a": 1}'


@pytest.fixture(autouse=True)
def _unpriced() -> Iterator[None]:
    with patch("podcast_scraper.utils.provider_metrics.record_response_cost"):
        yield


def _openai(*replies: str) -> Any:
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider

    provider: Any = object.__new__(OpenAIProvider)
    provider._summarization_initialized = True
    provider.summary_model = "a-model"
    provider.cfg = SimpleNamespace()
    responses = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=r), finish_reason="stop")]
        )
        for r in replies
    ]
    provider._chat_create = Mock(side_effect=responses)
    provider._token_kwarg = lambda n: {"max_tokens": n}
    provider._emit_stage_cost = Mock()
    return provider


def test_complete_text_counts_its_reroll_on_the_runs_metrics() -> None:
    run = metrics.Metrics()
    out = _openai('{"a": [', '{"a": 1}').complete_text("who speaks?", pipeline_metrics=run)
    assert json.loads(out) == {"a": 1}
    assert run.llm_structured_rerolls == 1


def test_complete_text_counts_the_rerolls_it_spent_before_it_gives_up() -> None:
    run = metrics.Metrics()
    with pytest.raises(GuardrailViolation):
        _openai('{"a": [', '{"a": [').complete_text("who speaks?", pipeline_metrics=run)
    assert run.llm_structured_rerolls == 1


def test_complete_text_without_metrics_still_answers() -> None:
    assert json.loads(_openai('{"a": [', '{"a": 1}').complete_text("who speaks?")) == {"a": 1}
