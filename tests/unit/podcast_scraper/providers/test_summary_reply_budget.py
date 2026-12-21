"""A bullets summary is not lost to its 650-token reply cap (Common #193a).

Prod 12-11 and 12-16: two articles (6698, 7504) were summarized through the vLLM path with
max_tokens 650, the LED reduce default (config.py:319). Each reply was cut at 650 of 650
(finish_reason=length), the guardrail raised, and the item was served with no summary. The
bullets_json_v1 prompt asks for 6-8 bullets of about 45 words; stored replies since 12-08 run to
2,472 chars (13 bullets), 618-706 tokens, so the cap sat at the size of the ask.

The fix, inside OpenAICompatibleProvider.summarize, for that prompt only:
- the reply budget is at least SUMMARY_BULLETS_REPLY_TOKENS (1,536), applied before the clip;
- a length cut is retried once at twice the budget, unless the budget already covered the whole
  source, which makes the cut a run-on (logged with the reply's head, and failed as before).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List
from unittest.mock import MagicMock, Mock, patch

import pytest

from podcast_scraper.config import Config
from podcast_scraper.providers.common.summary_use_case import SummaryUseCase
from podcast_scraper.providers.guardrails.exceptions import GuardrailViolation
from podcast_scraper.providers.openai.openai_provider import _prompt_tokens_of

pytestmark = pytest.mark.unit

_MODEL = "NVFP4/Qwen3-30B-A3B-Instruct-2507-FP4"
#: About 7,600 tokens at the 3.15 estimate: larger than any budget here, so a cut is not a run-on.
_LONG = " ".join(f"word{i % 997}" for i in range(3_000))
#: About 760 tokens: under the 1,536 floor, so a cut at the floor is a run-on.
_SHORT = " ".join(f"word{i % 97}" for i in range(300))
_GOOD = '{"title": "T", "bullets": ["One complete point.", "Another complete point."]}'
_RUN_ON = '{"title": "T", "bullets": ["' + "again and " * 60


def _vllm() -> Any:
    from podcast_scraper.providers.vllm import VLLMProvider

    with patch("openai.OpenAI", return_value=MagicMock()):
        provider = VLLMProvider(
            Config(
                rss="https://example.com/feed.xml",
                summary_provider="vllm",
                speaker_detector_provider="vllm",
                generate_summaries=True,
                generate_metadata=True,
                vllm_api_base="http://dgx:8003/v1",
                vllm_summary_model=_MODEL,
                vllm_speaker_model=_MODEL,
                vllm_verify_served_model=False,
            )
        )
    provider.count_tokens = lambda *a, **k: None  # type: ignore[method-assign]
    provider.max_context_tokens = 65_536
    provider._summarization_initialized = True
    return provider


def _reply(content: str, finish: str) -> Mock:
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    response.choices[0].finish_reason = finish
    response.usage = Mock()
    response.usage.prompt_tokens = 2_458
    response.usage.completion_tokens = 650 if finish == "length" else 300
    response.usage.prompt_tokens_details = None
    response.model = _MODEL
    response.id = "r"
    return response


def _serve(provider: Any, *replies: Mock) -> List[Dict[str, Any]]:
    sent: List[Dict[str, Any]] = []
    queue = list(replies)

    def create(**kwargs: Any) -> Mock:
        sent.append(kwargs)
        return queue.pop(0)

    provider.client.chat.completions.create = create
    return sent


def _budget(kwargs: Dict[str, Any]) -> int:
    return int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)


def test_the_max_tokens_sent_is_the_floor() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider.summarize(text=_LONG, params={"max_length": 650})
    assert [_budget(k) for k in sent] == [1_536]


def test_the_floor_is_applied_before_the_clip() -> None:
    provider = _vllm()
    _serve(provider, _reply(_GOOD, "stop"))
    reserved = []
    clip = provider.clip_transcript_to_budget

    def spy(text: str, **kwargs: Any) -> str:
        reserved.append(kwargs["response_tokens"])
        return str(clip(text, **kwargs))

    provider.clip_transcript_to_budget = spy
    provider.summarize(text=_LONG, params={"max_length": 650})
    assert reserved == [1_536]


_HUGE = " ".join(f"word{i % 997}" for i in range(40_000))


def test_a_window_clipped_transcript_keeps_the_floored_budget() -> None:
    # The clip reserves the prompt it sends around the transcript, counted, plus the margin. The
    # fixed 1,024 reserve was under this prompt's overhead, so #192's clamp cut the floored reply
    # to 1,341 on exactly the transcripts long enough to be clipped. The limit is learned (as after
    # the model's first 400), so _chat_create clamps up front.
    provider = _vllm()
    provider._context_limits[_MODEL] = 65_536
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider.summarize(text=_HUGE, params={"max_length": 650})
    assert _budget(sent[0]) == 1_536
    assert _prompt_tokens_of(sent[0], None) + 96 + 1_536 <= 65_536


def test_a_retry_with_no_room_past_the_first_budget_is_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A transcript clipped to the window leaves the reply exactly the first budget; the clamp
    # would send that same budget again, a second paid call that cannot help.
    provider = _vllm()
    provider._context_limits[_MODEL] = 65_536
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    caplog.set_level(logging.WARNING)
    with pytest.raises(GuardrailViolation):
        provider.summarize(text=_HUGE, params={"max_length": 650})
    assert len(sent) == 1
    assert any("summary retry skipped: no room" in r.getMessage() for r in caplog.records)


def test_a_cut_with_no_known_window_is_still_retried() -> None:
    provider = _vllm()
    provider.max_context_tokens = None
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    provider.summarize(text=_LONG, params={"max_length": 650})
    assert [_budget(k) for k in sent] == [1_536, 3_072]


def test_a_retry_with_some_room_is_clamped_to_it_not_refused() -> None:
    probe = _vllm()
    probe.max_context_tokens = 1_000_000
    shape = _serve(probe, _reply(_GOOD, "stop"))
    probe.summarize(text=_LONG, params={"max_length": 650})
    prompt = _prompt_tokens_of(shape[0], None)

    # A learned limit, so _chat_create clamps up front. With only a declared window the 3,072 is
    # sent, refused with a 400, learned from and clamped there (#1893's path, #192's tests).
    provider = _vllm()
    provider.max_context_tokens = prompt + 96 + 2_300
    provider._context_limits[_MODEL] = prompt + 96 + 2_300
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    result = provider.summarize(text=_LONG, params={"max_length": 650})
    assert "Another complete point." in result["summary"]
    assert [_budget(k) for k in sent] == [1_536, 2_300]


def test_the_floor_does_not_lower_a_larger_budget() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider.summarize(text=_LONG, params={"max_length": 4_000})
    assert [_budget(k) for k in sent] == [4_000]


def test_a_summary_cut_once_is_retried_with_a_larger_budget() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    result = provider.summarize(text=_LONG, params={"max_length": 650})
    assert [_budget(k) for k in sent] == [1_536, 3_072]
    assert "Another complete point." in result["summary"]


def test_the_retry_budget_is_twice_the_first() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    provider.summarize(text=_LONG, params={"max_length": 4_000})
    assert [_budget(k) for k in sent] == [4_000, 8_000]


def test_a_summary_cut_twice_still_fails() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_RUN_ON, "length"))
    with pytest.raises(GuardrailViolation):
        provider.summarize(text=_LONG, params={"max_length": 650})
    assert len(sent) == 2


def test_a_run_on_is_not_retried(caplog: pytest.LogCaptureFixture) -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    caplog.set_level(logging.WARNING)
    with pytest.raises(GuardrailViolation):
        provider.summarize(text=_SHORT, params={"max_length": 650})
    assert len(sent) == 1
    warned = [r.getMessage() for r in caplog.records if "summary run-on" in r.getMessage()]
    assert len(warned) == 1 and _RUN_ON[:200] in warned[0]


def test_another_guardrail_violation_is_not_retried() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply("", "stop"), _reply(_GOOD, "stop"))
    with pytest.raises(GuardrailViolation):
        provider.summarize(text=_LONG, params={"max_length": 650})
    assert len(sent) == 1


def test_a_custom_prompt_keeps_its_budget() -> None:
    # Asserted on the floor decision, not through summarize: a custom prompt fails before the
    # call on the base already (get_prompt_metadata("custom"), openai_provider.py:1537).
    provider = _vllm()
    assert provider._summary_reply_floor("Summarize: {{ transcript }}", None) == 0
    assert provider._summary_reply_floor(None, None) == 1_536


def test_another_summary_prompt_keeps_its_budget() -> None:
    provider = _vllm()
    provider.cfg = provider.cfg.model_copy(
        update={"vllm_summary_user_prompt": "openai/summarization/long_v2"}
    )
    sent = _serve(provider, _reply("A summary in paragraphs.", "stop"))
    provider.summarize(text=_LONG, params={"max_length": 650})
    assert [_budget(k) for k in sent] == [650]


def test_a_use_case_keeps_its_budget() -> None:
    provider = _vllm()
    sent = _serve(provider, _reply(_GOOD, "stop"))
    case = SummaryUseCase(
        system_prompt="summarization/board_system_v1",
        user_prompt="summarization/board_user_v1",
        stage="board_summary",
        max_length=700,
        params={"document": _LONG},
    )
    provider.summarize(text="", params={"max_length": 650, "use_case": case})
    assert [_budget(k) for k in sent] == [700]


def test_each_real_call_writes_its_cost_row(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.utils import provider_metrics

    rows: List[Dict[str, Any]] = []
    real = provider_metrics.record_provider_call_cost

    def capture(*args: Any, **kwargs: Any) -> None:
        rows.append(kwargs)
        real(*args, **kwargs)

    monkeypatch.setattr(provider_metrics, "record_provider_call_cost", capture)
    provider = _vllm()
    _serve(provider, _reply(_RUN_ON, "length"), _reply(_GOOD, "stop"))
    pm = Mock(spec=["record_llm_summarization_call"])
    stage_metrics = provider_metrics.ProviderCallMetrics()
    result = provider.summarize(
        text=_LONG,
        params={"max_length": 650},
        pipeline_metrics=pm,
        call_metrics=stage_metrics,
    )
    assert (stage_metrics.prompt_tokens, stage_metrics.completion_tokens) == (4_916, 950)
    assert [r["triggered_guardrail"] for r in rows] == [True, False]
    assert [r["completion_tokens"] for r in rows] == [650, 300]
    assert [c.args[:2] for c in pm.record_llm_summarization_call.call_args_list] == [
        (2_458, 650),
        (2_458, 300),
    ]
    assert result["metadata"]["max_length"] == 1_536
    assert result["metadata"]["max_length_retry"] == 3_072


def _send_8000_token_prompt(provider: Any) -> Dict[str, Any]:
    # 25,200 chars: 6,300 tokens counted at 4 chars a token (the stub), 8,000 estimated at 3.15.
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider._chat_create(
        model=_MODEL, messages=[{"role": "user", "content": "x" * 25_200}], max_tokens=3_072
    )
    return sent[0]


def test_a_counted_prompt_is_clamped_up_front_against_the_declared_window() -> None:
    # Prod declares 65,536 and learns nothing until a 400, so the 2x summary retry with partial
    # room paid a 400 round trip before the clamp. A counted prompt now clamps on the first send.
    provider = _vllm()
    provider.max_context_tokens = 8_000
    provider.count_tokens = lambda text, **k: len(text) // 4  # type: ignore[method-assign]
    assert _budget(_send_8000_token_prompt(provider)) == 8_000 - 6_300 - 96


def test_an_estimated_prompt_is_not_clamped_against_the_declared_window() -> None:
    # The 3.15 estimate overcounts 20-25%: on a declared window it would cut budgets that fit, so
    # an uncounted prompt keeps learning the limit from a 400 (#1893), as before. Here the
    # estimate would leave 1,904 of the 3,072 asked.
    provider = _vllm()
    provider.max_context_tokens = 10_000
    assert _budget(_send_8000_token_prompt(provider)) == 3_072


def test_a_prompt_counted_only_in_part_is_not_clamped_against_the_declared_window() -> None:
    # The system message counts, the user message does not: part of the prompt is still the
    # estimate, so the call stays on learn-on-400 like a wholly estimated one.
    provider = _vllm()
    provider.max_context_tokens = 10_000
    provider.count_tokens = (  # type: ignore[method-assign]
        lambda text, **k: len(text) // 4 if text.startswith("S") else None
    )
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider._chat_create(
        model=_MODEL,
        messages=[
            {"role": "system", "content": "S" * 4_000},
            {"role": "user", "content": "x" * 21_200},
        ],
        max_tokens=3_072,
    )
    assert _budget(sent[0]) == 3_072


def test_a_call_that_fits_by_the_estimate_is_not_counted() -> None:
    # Prod declares 65,536 and nearly every call is far under it. The pessimistic estimate says
    # so for free; only a call it cannot clear costs a /tokenize round trip.
    provider = _vllm()
    asked: List[str] = []

    def count(text: str, **kwargs: Any) -> int:
        asked.append(text)
        return len(text) // 4

    provider.count_tokens = count  # type: ignore[method-assign]
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider._chat_create(
        model=_MODEL, messages=[{"role": "user", "content": "x" * 4_000}], max_tokens=1_536
    )
    assert asked == [] and _budget(sent[0]) == 1_536


def test_the_estimate_gate_leaves_the_margin_unspent() -> None:
    # Prompt 8,000 (counted = estimated here) + 1,536 asked fits a 9,586 window only by eating
    # the 96-token margin, so the gate must count it and the clamp leave the margin.
    from podcast_scraper.providers.common.token_budget import estimate_tokens

    provider = _vllm()
    provider.max_context_tokens = 8_000 + 1_536 + 50
    provider.count_tokens = lambda text, **k: estimate_tokens(text)  # type: ignore[method-assign]
    sent = _serve(provider, _reply(_GOOD, "stop"))
    provider._chat_create(
        model=_MODEL, messages=[{"role": "user", "content": "x" * 25_200}], max_tokens=1_536
    )
    assert _budget(sent[0]) == 1_536 + 50 - 96


def test_the_token_count_cache_keeps_the_most_recent_4096() -> None:
    from podcast_scraper.providers.vllm import VLLMProvider

    provider = _vllm()
    answer = MagicMock()
    answer.__enter__.return_value.read.return_value = b'{"count": 5}'
    with patch(
        "podcast_scraper.providers.vllm.vllm_provider.urllib.request.urlopen",
        return_value=answer,
    ) as urlopen:
        for i in range(4_096):
            VLLMProvider.count_tokens(provider, f"text {i}")
        VLLMProvider.count_tokens(provider, "text 0")  # a hit keeps it recent
        VLLMProvider.count_tokens(provider, "text 4096")  # evicts the oldest: "text 1"
        assert len(provider._token_count_cache) == 4_096
        before = urlopen.call_count
        VLLMProvider.count_tokens(provider, "text 0")
        assert urlopen.call_count == before
        VLLMProvider.count_tokens(provider, "text 1")
        assert urlopen.call_count == before + 1


def test_threads_sharing_the_token_count_cache_never_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The #193a review's reproduction: with a small cap, one thread evicts a key between another's
    # lookup and its move_to_end, and the KeyError escaped count_tokens and failed the stage.
    import sys
    import threading

    from podcast_scraper.providers.common import token_budget

    monkeypatch.setattr(token_budget, "TOKEN_COUNT_CACHE_MAX", 8)
    cache = token_budget.new_token_count_cache()
    errors: List[BaseException] = []

    def reader() -> None:
        try:
            for i in range(20_000):
                token_budget.cached_token_count(cache, ("m", i % 16, 1))
        except BaseException as exc:  # noqa: BLE001 - the race is what the test looks for
            errors.append(exc)

    def writer(step: int) -> None:
        # Opposite orders, so one writer updates a key the other is about to evict.
        try:
            for i in range(20_000):
                token_budget.remember_token_count(cache, ("m", i * step % 16, 1), i)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=reader) for _ in range(2)] + [
            threading.Thread(target=writer, args=(step,)) for step in (1, 15)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    assert errors == [] and len(cache) <= 8


@pytest.mark.parametrize("step", ["read", "write"])
def test_an_eviction_cannot_land_between_a_cache_step_and_its_move_to_end(
    step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The race above, forced rather than hoped for: between the lookup (or the store) and its
    # move_to_end, another thread tries to store a new key, which evicts the oldest, the one in
    # hand. Locked, that thread waits; unlocked, the key is gone and move_to_end raises.
    import threading
    from collections import OrderedDict

    from podcast_scraper.providers.common import token_budget

    monkeypatch.setattr(token_budget, "TOKEN_COUNT_CACHE_MAX", 2)
    oldest = ("m", 0, 1)
    others: List[threading.Thread] = []

    def evict_meanwhile() -> None:
        other = threading.Thread(
            target=token_budget.remember_token_count, args=(cache, ("m", 2, 1), 2)
        )
        others.append(other)
        other.start()
        other.join(timeout=0.5)

    class Hooked(OrderedDict):  # type: ignore[type-arg]
        armed = False

        def get(self, key: Any, default: Any = None) -> Any:
            found = super().get(key, default)
            if self.armed and step == "read":
                self.armed = False
                evict_meanwhile()
            return found

        def __setitem__(self, key: Any, value: Any) -> None:
            super().__setitem__(key, value)
            if self.armed and step == "write":
                self.armed = False
                evict_meanwhile()

    cache = Hooked()
    cache[oldest] = 0
    cache[("m", 1, 1)] = 1
    cache.armed = True
    if step == "read":
        assert token_budget.cached_token_count(cache, oldest) == 0
    else:
        token_budget.remember_token_count(cache, oldest, 10)  # an update keeps its place
    for other in others:
        other.join()
    assert len(others) == 1 and list(cache) == [oldest, ("m", 2, 1)]


def test_no_declared_window_leaves_the_budget_alone() -> None:
    provider = _vllm()
    provider.max_context_tokens = None
    provider.count_tokens = lambda text, **k: len(text) // 4  # type: ignore[method-assign]
    assert _budget(_send_8000_token_prompt(provider)) == 3_072


def test_the_local_ml_reduce_budget_is_unchanged() -> None:
    # Scope guard, green before the fix by design: the LED paths still read 650.
    cfg = Config(rss="https://example.com/feed.xml")
    assert cfg.summary_reduce_params["max_new_tokens"] == 650
