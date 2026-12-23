"""A KG reply cut at its budget keeps its complete topics and entities (Common #193d).

Prod, two events (12-14 00:14:57Z and 12-20 01:18:09Z): replies of 9,004 and 9,334 chars stopped
at the fixed 2,048-token budget inside the entities list, after the complete topics list. The
parser failed on the unclosed JSON and the item lost its whole KG (12-14 was item 7163). Now:

- the reply budget is sized to what the prompt asks for (kg_response_tokens), on all six
  providers and in clip_kg_text's reserve;
- a reply cut at the budget (each provider's own signal, normalised to finish_reason "length")
  keeps every complete topic and entity, drops the partial last one, and says so: a WARNING, a
  counter, and a kg_reply_salvaged show event where the episode is known;
- kg_extraction_failed says why: finish_reason and provider.

Every reply here is synthetic, in the shape of the prod tails; no prod text is copied.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import Mock

import pytest

from podcast_scraper.kg import llm_extract
from podcast_scraper.providers.extensible import ExtensibleProvider

pytestmark = pytest.mark.unit


class _Window(ExtensibleProvider):
    """A provider that serves ``window`` tokens and has no tokenizer: the base's three answers."""

    def __init__(self, window: int) -> None:
        self.max_context_tokens = window
        self.summary_model = "m"


def _topic(i: int) -> Dict[str, str]:
    return {"label": f"Topic number {i}", "description": f"What the hosts said about thing {i}."}


def _entity(i: int, description: Optional[str] = None) -> Dict[str, str]:
    return {
        "name": f"Entity Corp {i}",
        "entity_kind": "organization",
        "description": description or f"A firm called {i}.",
    }


def _full(topics: int = 10, entities: int = 5, **kw: Any) -> str:
    ents = [_entity(i, kw.get(f"d{i}")) for i in range(entities)]
    return json.dumps(
        {"topics": [_topic(i) for i in range(topics)], "entities": ents}, **kw.get("dumps", {})
    )


def _cut_after(reply: str, marker: str, extra: int = 0, nth: int = 1) -> str:
    at = -1
    for _ in range(nth):
        at = reply.index(marker, at + 1)
    return reply[: at + len(marker) + extra]


def _sink() -> Dict[str, Any]:
    return {llm_extract.KG_OUTCOME_PARAM: {}}


def _parse(
    raw: str, finish: Optional[str] = "length", params: Optional[Dict[str, Any]] = None
) -> Any:
    return llm_extract.parse_kg_reply(
        raw,
        finish_reason=finish,
        provider="vllm",
        max_topics=10,
        max_entities=15,
        params=params,
    )


def _labels(parsed: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    return [t["label"] for t in parsed["topics"]], [e["name"] for e in parsed["entities"]]


# --- the sized budget --------------------------------------------------------------------------


def test_the_reply_budget_covers_what_the_prompt_asks_for() -> None:
    # 491 and 653 chars are the largest stored topic and entity; 4.0 chars a token is below every
    # observed density (survivors >= 4.11, the cut replies 4.40 and 4.56).
    assert llm_extract.kg_response_tokens(10, 15) * 4.0 >= 10 * 491 + 15 * 653 + 64
    assert llm_extract.kg_response_tokens(10, 15) == 3_741


@pytest.mark.parametrize(
    "asked, sized_as", [((25, 80), (20, 50)), ((0, 0), (1, 1)), ((-3, 7), (1, 7))]
)
def test_the_reply_budget_holds_its_inputs_to_the_configs_bounds(
    asked: Tuple[int, int], sized_as: Tuple[int, int]
) -> None:
    assert llm_extract.kg_response_tokens(*asked) == llm_extract.kg_response_tokens(*sized_as)


def test_the_clip_reserves_the_sized_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.providers.common import token_budget

    budgets: List[int] = []

    def spy(text: str, budget: int, *args: Any, **kwargs: Any) -> str:
        budgets.append(budget)
        return text

    monkeypatch.setattr(token_budget, "fit_text_to_token_budget", spy)
    provider = _Window(65_536)
    for sized in (0, 12_345):
        monkeypatch.setattr(llm_extract, "kg_response_tokens", lambda t, e, s=sized: s)
        llm_extract.clip_kg_text(
            provider, "x" * 1_000, model="m", episode_title="T", max_topics=10, max_entities=15
        )
    assert budgets[0] - budgets[1] == 12_345


def test_a_window_that_leaves_little_text_names_the_settings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # (20, 50): a 10,766-token reply and a ~1,963-token prompt leave ~537 of a reply + 2,500 window.
    sized = llm_extract.kg_response_tokens(20, 50)
    provider = _Window(sized + 2_500)
    caplog.set_level(logging.WARNING)
    out = llm_extract.clip_kg_text(
        provider, "x" * 50_000, model="m", episode_title="T", max_topics=20, max_entities=50
    )
    assert out  # the call is still made
    warned = [r.getMessage() for r in caplog.records if "kg_max_topics" in r.getMessage()]
    assert len(warned) == 1 and "kg_max_entities" in warned[0] and "max_context_tokens" in warned[0]


# --- the salvage parser ------------------------------------------------------------------------


def test_a_reply_cut_inside_an_entity_string_keeps_what_was_complete() -> None:
    raw = _cut_after(_full(), "A firm called 3", -4)
    topics, entities = _labels(_parse(raw))
    assert topics == [f"Topic number {i}" for i in range(10)]
    assert entities == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]


def test_a_reply_cut_after_a_key_separator_keeps_what_was_complete() -> None:
    raw = _cut_after(_full(), '"entity_kind": "organization", "', nth=4)
    assert _labels(_parse(raw))[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]


def test_quotes_braces_and_brackets_inside_strings_do_not_end_an_object() -> None:
    tricky = 'He said "no" to {the deal} and [the rest], then \\ left.'
    raw = _cut_after(_full(d1=tricky), "A firm called 3", -4)
    parsed = _parse(raw)
    assert _labels(parsed)[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]
    assert parsed["entities"][1]["description"] == tricky


def test_unicode_escapes_survive_and_a_cut_inside_one_is_dropped() -> None:
    full = _full(d1="Café owner.", d3="Naïve café.", dumps={"ensure_ascii": True})
    assert "\\u00e9" in full
    raw = _cut_after(full, "Na\\u00ef", -2)  # stops after "\u0"
    parsed = _parse(raw)
    assert _labels(parsed)[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]
    assert parsed["entities"][1]["description"] == "Café owner."


def test_a_cut_right_after_a_lone_backslash_is_dropped() -> None:
    raw = _cut_after(_full(d3='Says "hi" often.'), "Says \\", 0)
    assert _labels(_parse(raw))[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]


def test_a_fenced_cut_reply_is_salvaged() -> None:
    raw = "```json\n" + _cut_after(_full(), "A firm called 3", -4)
    assert len(_parse(raw)["entities"]) == 3


def test_a_cut_after_the_topics_list_keeps_every_topic() -> None:
    raw = _cut_after(_full(), '"enti')
    topics, entities = _labels(_parse(raw))
    assert len(topics) == 10 and entities == []


def test_a_cut_inside_the_topics_list_keeps_the_topics_before_it() -> None:
    raw = _cut_after(_full(), "about thing 4", -3)
    topics, entities = _labels(_parse(raw))
    assert topics == [f"Topic number {i}" for i in range(4)] and entities == []


def test_a_closable_but_unfinished_last_object_is_dropped() -> None:
    # Everything of Entity Corp 3 is there except its closing brace: it may have had more to say.
    raw = _cut_after(_full(), '"A firm called 3."')
    assert _labels(_parse(raw))[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]


def test_a_cut_before_any_complete_object_yields_none() -> None:
    assert _parse(_cut_after(_full(), "about thing 0", -3)) is None


def test_an_uncut_malformed_reply_is_not_salvaged() -> None:
    # The 10-03 shape: a complete reply with one dropped "},{". Not a cut, so today's path: None.
    full = _full()
    broken = full.replace('}, {"label": "Topic number 5"', '} {"label": "Topic number 5"', 1)
    assert broken != full
    assert _parse(broken, finish="stop") is None


def test_a_reply_that_ends_early_without_the_cut_signal_is_not_salvaged() -> None:
    # Only the budget cut is salvaged. A reply that stops mid-JSON for another reason (a stop
    # sequence, a filter) is not a measured shape, so it keeps today's path: None.
    assert _parse(_cut_after(_full(), "A firm called 3", -4), finish="stop") is None


def test_an_odd_quote_and_unbalanced_brackets_inside_strings_are_text() -> None:
    odd = 'A 5" screen, {big and [wide.'
    raw = _cut_after(_full(d1=odd), "A firm called 3", -4)
    parsed = _parse(raw)
    assert _labels(parsed)[1] == ["Entity Corp 0", "Entity Corp 1", "Entity Corp 2"]
    assert parsed["entities"][1]["description"] == odd


def test_an_intact_reply_is_parsed_as_before() -> None:
    assert len(_parse(_full(), finish="stop")["entities"]) == 5


# --- what a salvage tells ----------------------------------------------------------------------


def test_a_salvage_is_logged_with_its_counts(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING)
    _parse(_cut_after(_full(), "A firm called 3", -4))
    said = [r.getMessage() for r in caplog.records if "salvaged" in r.getMessage()]
    assert said == [
        "kg: vllm reply cut at the reply budget; salvaged 10 topics and 3 entities, "
        "dropped the partial last one (1)"
    ]


@pytest.mark.parametrize(
    "raw_of, finish, outcome",
    [
        (
            lambda: _cut_after(_full(), "A firm called 3", -4),
            "length",
            {"salvaged": True, "kept_topics": 10, "kept_entities": 3, "dropped": 1},
        ),
        (
            lambda: _cut_after(_full(), '"entities": [', 0),
            "length",
            {"salvaged": True, "kept_topics": 10, "kept_entities": 0, "dropped": 0},
        ),
        (lambda: _full(), "stop", {"salvaged": False}),
        (lambda: _cut_after(_full(), "about thing 0", -3), "length", {"salvaged": False}),
    ],
)
def test_the_caller_is_told_how_the_reply_ended(
    raw_of: Any, finish: str, outcome: Dict[str, Any]
) -> None:
    params = _sink()
    _parse(raw_of(), finish=finish, params=params)
    # escapes_repaired is always set since backlog item 41; none of these replies holds a \'.
    assert params[llm_extract.KG_OUTCOME_PARAM] == {
        "provider": "vllm",
        "finish_reason": finish,
        "escapes_repaired": 0,
        **outcome,
    }


def test_a_salvage_is_counted_and_nothing_else_is(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[str] = []
    monkeypatch.setattr(llm_extract, "_count_kg_salvage", seen.append)
    _parse(_full(), finish="stop")
    _parse(_cut_after(_full(), "about thing 0", -3))
    assert seen == []
    _parse(_cut_after(_full(), "A firm called 3", -4))
    assert seen == ["vllm"]


def test_two_threads_racing_the_first_salvage_keep_the_counter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import prometheus_client

    made: List[Any] = []
    incs: List[str] = []
    both_in = threading.Barrier(2, timeout=0.5)

    class OneRegistration:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            try:
                both_in.wait()  # without a lock both threads get here before either registers
            except threading.BrokenBarrierError:
                pass
            if made:
                raise ValueError("Duplicated timeseries in CollectorRegistry")
            made.append(self)

        def labels(self, **labels: str) -> "OneRegistration":
            incs.append(labels["provider"])
            return self

        def inc(self) -> None:
            pass

    monkeypatch.setattr(prometheus_client, "Counter", OneRegistration)
    monkeypatch.setattr(llm_extract, "_SALVAGE_COUNTER", None)
    threads = [
        threading.Thread(target=llm_extract._count_kg_salvage, args=(p,))
        for p in ("vllm", "gemini")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert llm_extract._SALVAGE_COUNTER is made[0]
    assert sorted(incs) == ["gemini", "vllm"]


# --- every provider passes its own cut signal --------------------------------------------------

_CUT = {"anthropic": "max_tokens", "gemini": "MAX_TOKENS"}
_DONE = {"anthropic": "end_turn", "gemini": "STOP"}
_PROVIDERS = ["openai", "vllm", "anthropic", "gemini", "grok", "mistral", "ollama"]


class _Reason:
    def __init__(self, name: str) -> None:
        self.name = name


def _response(name: str, raw: str, cut: bool) -> Any:
    signal = (_CUT if cut else _DONE).get(name, "length" if cut else "stop")
    r = Mock()
    if name == "anthropic":
        r.content = [Mock(text=raw)]
        r.stop_reason = signal
        r.usage = Mock(input_tokens=100, output_tokens=200)
    elif name == "gemini":
        r.text = raw
        r.candidates = [Mock(finish_reason=_Reason(signal))]
        r.usage_metadata = Mock(prompt_token_count=100, candidates_token_count=200)
    else:
        r.choices = [Mock()]
        r.choices[0].message.content = raw
        r.choices[0].finish_reason = signal
        r.usage = Mock(prompt_tokens=100, completion_tokens=200, prompt_tokens_details=None)
    r.model = "m"
    r.id = "r"
    return r


def _provider_class(name: str) -> Any:
    from podcast_scraper.providers.anthropic.anthropic_provider import AnthropicProvider
    from podcast_scraper.providers.gemini.gemini_provider import GeminiProvider
    from podcast_scraper.providers.grok.grok_provider import GrokProvider
    from podcast_scraper.providers.mistral.mistral_provider import MistralProvider
    from podcast_scraper.providers.ollama.ollama_provider import OllamaProvider
    from podcast_scraper.providers.openai.openai_provider import OpenAIProvider
    from podcast_scraper.providers.vllm.vllm_provider import VLLMProvider

    return {
        "openai": OpenAIProvider,
        "vllm": VLLMProvider,
        "anthropic": AnthropicProvider,
        "gemini": GeminiProvider,
        "grok": GrokProvider,
        "mistral": MistralProvider,
        "ollama": OllamaProvider,
    }[name]


def _bare(name: str) -> Any:
    from podcast_scraper.providers.common.token_budget import new_token_count_cache

    provider = object.__new__(_provider_class(name))
    provider._summarization_initialized = True
    provider.max_context_tokens = None
    provider.summary_model = "m"
    provider._context_limits = {}
    provider._token_count_cache = new_token_count_cache()
    provider.cfg = None
    provider._cache_transcript_prefix = True
    provider._gemini_context_cache_enabled = False
    if name == "gemini":  # its retry settings are read from cfg
        from podcast_scraper.config import Config

        provider.cfg = Config(rss="https://example.com/feed.xml")
    return provider


def _run(
    name: str, raw: str, cut: bool, monkeypatch: pytest.MonkeyPatch
) -> Tuple[Any, Dict[str, Any], List[Dict[str, Any]]]:
    sent: List[Dict[str, Any]] = []

    def answer(*args: Any, **kwargs: Any) -> Any:
        sent.append(kwargs)
        return _response(name, raw, cut)

    monkeypatch.setattr(
        "podcast_scraper.utils.provider_metrics.retry_with_metrics",
        lambda fn, **kwargs: fn(),
    )
    monkeypatch.setattr(
        "podcast_scraper.utils.provider_metrics.record_response_cost", lambda *a, **k: None
    )
    provider = _bare(name)
    provider.client = Mock()
    if name in ("openai", "vllm"):
        provider._chat_create = answer
        provider._emit_stage_cost = lambda **kwargs: None
    elif name == "anthropic":
        provider._messages_create = answer
    elif name == "gemini":
        provider.client.models.generate_content = answer
    elif name == "mistral":
        provider.client.chat.complete = answer
    else:
        provider.client.chat.completions.create = answer
    params = _sink()
    parsed = provider.extract_kg_graph(
        "the transcript " * 50, episode_title="T", max_topics=10, max_entities=15, params=params
    )
    return parsed, params[llm_extract.KG_OUTCOME_PARAM], sent


def _sent_budget(name: str, kwargs: Dict[str, Any]) -> int:
    if name == "gemini":
        cfg = kwargs["config"]
        return int(cfg["max_output_tokens"] if isinstance(cfg, dict) else cfg.max_output_tokens)
    return int(kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0)


@pytest.mark.parametrize("name", _PROVIDERS)
def test_each_provider_salvages_a_reply_cut_on_its_own_signal(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed, outcome, sent = _run(
        name, _cut_after(_full(), "A firm called 3", -4), True, monkeypatch
    )
    assert parsed is not None and len(parsed["entities"]) == 3
    assert outcome["salvaged"] is True and outcome["finish_reason"] == "length"
    assert len(sent) == 1  # a salvaged reply is not retried


def _malformed() -> str:
    return _full().replace('}, {"label": "Topic number 5"', '} {"label": "Topic number 5"', 1)


def _ends_early() -> str:
    # Salvageable if it were a cut: only the provider's own signal may say it was.
    return _cut_after(_full(), "A firm called 3", -4)


@pytest.mark.parametrize("raw_of", [_malformed, _ends_early])
@pytest.mark.parametrize("name", _PROVIDERS)
def test_each_provider_leaves_an_uncut_reply_unsalvaged(
    name: str, raw_of: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed, outcome, _ = _run(name, raw_of(), False, monkeypatch)
    assert parsed is None and outcome["salvaged"] is False


@pytest.mark.parametrize("name", _PROVIDERS)
def test_each_provider_sends_none_of_the_outcome_to_the_api(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sink is filled after the call, so a reference to it among the call's arguments shows
    # here as its keys; so would a prompt or request rendered from params.
    _, outcome, sent = _run(name, _cut_after(_full(), "A firm called 3", -4), True, monkeypatch)
    assert outcome["salvaged"] is True
    assert llm_extract.KG_OUTCOME_PARAM not in repr(sent)
    assert "salvaged" not in repr(sent) and "kept_topics" not in repr(sent)


@pytest.mark.parametrize("name", _PROVIDERS)
def test_each_provider_asks_for_the_sized_reply(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, sent = _run(name, _full(), False, monkeypatch)
    assert _sent_budget(name, sent[0]) == llm_extract.kg_response_tokens(10, 15)


# --- what reaches the corpus -------------------------------------------------------------------


class _Provider:
    summary_model = "m"

    def __init__(self, outcome: Dict[str, Any], partial: Optional[Dict[str, Any]]) -> None:
        self.outcome = outcome
        self.partial = partial

    def extract_kg_graph(
        self, *args: Any, params: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> Any:
        sink = (params or {})[llm_extract.KG_OUTCOME_PARAM]
        sink.update(self.outcome)
        return self.partial


def _artifact(
    provider: _Provider, monkeypatch: pytest.MonkeyPatch
) -> Tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]:
    from podcast_scraper.kg.pipeline import build_artifact
    from podcast_scraper.workflow import show_events

    events: List[Tuple[str, Dict[str, Any]]] = []
    monkeypatch.setattr(
        show_events, "record_show_event", lambda kind, **f: events.append((kind, f))
    )
    art = build_artifact(
        "guid-7163",
        "a transcript",
        podcast_id="podcast:p1",
        episode_title="T",
        kg_extraction_provider=provider,
    )
    return art, events


_PARTIAL = {
    "topics": [{"label": "Topic number 0"}],
    "entities": [{"name": "Entity Corp 0", "entity_kind": "organization"}],
}


def test_a_salvaged_kg_writes_one_salvage_event(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = {
        "provider": "vllm",
        "finish_reason": "length",
        "salvaged": True,
        "kept_topics": 10,
        "kept_entities": 3,
        "dropped": 1,
    }
    art, events = _artifact(_Provider(outcome, _PARTIAL), monkeypatch)
    assert events == [
        (
            "kg_reply_salvaged",
            {
                "episode_id": "guid-7163",
                "model": "provider:m",
                "provider": "vllm",
                "finish_reason": "length",
                "kept_topics": 10,
                "kept_entities": 3,
                "dropped": 1,
            },
        )
    ]


def test_a_salvage_names_its_episode_with_no_show_bound(caplog: pytest.LogCaptureFixture) -> None:
    # With no show bound the event is a no-op; the WARNING is then the only per-item trace.
    from podcast_scraper.kg.pipeline import build_artifact
    from podcast_scraper.workflow import show_events

    outcome = {
        "provider": "vllm",
        "finish_reason": "length",
        "salvaged": True,
        "kept_topics": 10,
        "kept_entities": 3,
        "dropped": 1,
    }
    show_events.unbind_show()
    assert show_events.events_path() is None
    with caplog.at_level(logging.WARNING, logger="podcast_scraper.kg.pipeline"):
        build_artifact(
            "guid-7163",
            "a transcript",
            podcast_id="podcast:p1",
            episode_title="T",
            kg_extraction_provider=_Provider(outcome, _PARTIAL),
        )
    lines = [r.getMessage() for r in caplog.records if r.name == "podcast_scraper.kg.pipeline"]
    assert any(
        "guid-7163" in m and "provider=vllm" in m and "10 topics and 3 entities kept" in m
        for m in lines
    ), lines


def test_an_intact_kg_writes_no_event(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = {"provider": "vllm", "finish_reason": "stop", "salvaged": False}
    _, events = _artifact(_Provider(outcome, _PARTIAL), monkeypatch)
    assert events == []


def test_a_failed_kg_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = {"provider": "vllm", "finish_reason": "length", "salvaged": False}
    _, events = _artifact(_Provider(outcome, None), monkeypatch)
    failed = [f for kind, f in events if kind == "kg_extraction_failed"]
    # model stays what the event always carried here (None: not resolved on this path).
    assert failed == [
        {"episode_id": "guid-7163", "model": None, "provider": "vllm", "finish_reason": "length"}
    ]


@pytest.mark.parametrize("partial", [_PARTIAL, None])
def test_the_outcome_never_reaches_the_written_kg(
    partial: Optional[Dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.kg.schema import validate_artifact

    outcome = {
        "provider": "vllm",
        "finish_reason": "length",
        "salvaged": True,
        "kept_topics": 1,
        "kept_entities": 1,
        "dropped": 1,
    }
    art, _ = _artifact(_Provider(outcome, partial), monkeypatch)
    assert llm_extract.KG_OUTCOME_PARAM not in json.dumps(art)
    assert "salvaged" not in json.dumps(art)
    validate_artifact(art, strict=True)
