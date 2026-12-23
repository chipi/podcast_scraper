"""Prod's summary and KG prompts stay byte-identical while the token budget moves (Common #195).

Prod runs vLLM (``prod_dgx_full``: a 65,536-token window counted by the server's ``/tokenize``).
Moving every stage's clip onto one provider base must not change a byte of what prod sends. The
golden next to this file holds, for the two stages that live in this repository, the SHA-256 of
the call's model, messages and reply cap over synthetic transcripts that straddle each clip's
edge, and how many times the tokenizer was asked. It was recorded on the code BEFORE the move and
is asserted after it: a green run here before and after is the proof, so the golden is never
regenerated to make a failure pass.

The cells, for each stage and each way the window is known:

- counted, under the budget, one token under, at it, one over, three times over;
- a window learned from a 400 (32,768), the same edges;
- the tokenizer down (the pessimistic estimate), the same edges.

``budget`` is the longest transcript the stage sends whole, found by bisection when the golden is
made and stored as a length, so the cells do not depend on the code under test.

Regenerate (only for a deliberate change to what prod sends, with the operator's go)::

    PIN_REGEN=1 python -m pytest \\
        tests/unit/podcast_scraper/providers/test_prod_prompts_byte_identical.py

The text is synthetic; no real episode is ever committed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper.config import Config

pytestmark = pytest.mark.unit

GOLDEN = Path(__file__).parent / "_pins" / "public_prod_prompts.json"

_MODEL = "NVFP4/Qwen3-30B-A3B-Instruct-2507-FP4"
_WINDOW = 65_536
_LEARNED = 32_768
#: The rate the fake tokenizer answers at: chars a token, between the 3.15 estimate and prod's 3.48.
_RATE = 3.19
_MAX_LENGTH = 650
_TOPICS = 10
_ENTITIES = 15
_HI = 1_200_000

_BASE = " ".join(f"word{i % 997}" for i in range(_HI // 4))


class _Built(BaseException):
    """Raised by the recording ``_chat_create``: not an ``Exception``, so no stage swallows it."""


def _text(n: int) -> str:
    """Exactly ``n`` characters, starting and ending on a letter (a ``strip()`` leaves it alone)."""
    return _BASE[: n - 1] + "x"


def _sha(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class _Tokenize:
    """A stand-in for vLLM's ``POST /tokenize`` that counts the requests it answers."""

    def __init__(self, up: bool) -> None:
        self.up = up
        self.requests = 0

    def __call__(self, req: Any, timeout: float = 0) -> Any:
        self.requests += 1
        if not self.up:
            raise OSError("tokenizer down")
        prompt = json.loads(req.data.decode("utf-8"))["prompt"]
        body = json.dumps({"count": math.ceil(len(prompt) / _RATE)}).encode("utf-8")
        reply = MagicMock()
        reply.read.return_value = body
        reply.__enter__.return_value = reply
        return reply


def _vllm(cond: str) -> Tuple[Any, Dict[str, int], _Tokenize]:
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
    provider.max_context_tokens = _WINDOW
    provider._summarization_initialized = True
    if cond == "learned":
        provider._context_limits[_MODEL] = _LEARNED
    tokenize = _Tokenize(up=cond != "outage")
    calls = {"count_tokens": 0}
    real = provider.count_tokens

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls["count_tokens"] += 1
        return real(*args, **kwargs)

    provider.count_tokens = counted  # type: ignore[method-assign]
    return provider, calls, tokenize


def _record(provider: Any, seen: Dict[str, Any]) -> None:
    def create(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise _Built

    provider._chat_create = create


def _summary(provider: Any, text: str) -> None:
    provider.summarize(text=text, episode_title="Ep", params={"max_length": _MAX_LENGTH})


def _kg(provider: Any, text: str) -> None:
    provider.extract_kg_graph(
        text, episode_title="Ep", max_topics=_TOPICS, max_entities=_ENTITIES, params={}
    )


STAGES: Dict[str, Callable[[Any, str], None]] = {"summary": _summary, "kg": _kg}

#: KG probed the whole text's count by hand before clipping it; the shared clip counts it once.
_MAY_ASK_LESS = {"kg"}


def run_cell(stage: str, cond: str, n: int, monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """What the stage sends for ``n`` characters of transcript, and what it asked the tokenizer."""
    text = _text(n)
    provider, calls, tokenize = _vllm(cond)
    monkeypatch.setattr("urllib.request.urlopen", tokenize)
    seen: Dict[str, Any] = {}
    _record(provider, seen)
    with pytest.raises(_Built):
        STAGES[stage](provider, text)
    messages = seen["messages"]
    sent = "".join(str(m.get("content") or "") for m in messages)
    reply_cap = seen.get("max_tokens", seen.get("max_completion_tokens"))
    return {
        "sha": _sha({"model": seen.get("model"), "messages": messages, "reply_cap": reply_cap}),
        "whole": text in sent,
        "count_tokens_calls": calls["count_tokens"],
        "tokenize_requests": tokenize.requests,
    }


def _bisect(stage: str, cond: str, monkeypatch: pytest.MonkeyPatch) -> int:
    lo, hi = 2, _HI
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if run_cell(stage, cond, mid, monkeypatch)["whole"]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _edges(budget: int) -> List[Tuple[str, int]]:
    return [
        ("under", budget // 2),
        ("minus1", budget - 1),
        ("budget", budget),
        ("plus1", budget + 1),
        ("triple", 3 * budget),
    ]


def _regenerate(monkeypatch: pytest.MonkeyPatch) -> None:
    table: Dict[str, Any] = {}
    for stage in STAGES:
        for cond in ("counted", "learned", "outage"):
            budget = _bisect(stage, cond, monkeypatch)
            cells = {name: dict(length=n) for name, n in _edges(budget)}
            for cell in cells.values():
                cell.update(run_cell(stage, cond, cell["length"], monkeypatch))
            table[f"{stage}/{cond}"] = {"budget_chars": budget, "cells": cells}
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _golden() -> Dict[str, Any]:
    return json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}


def _params() -> List[Any]:
    out = []
    for key, entry in sorted(_golden().items()):
        for name, cell in entry["cells"].items():
            out.append(pytest.param(key, name, cell, id=f"{key}/{name}"))
    return out


@pytest.mark.skipif(not os.environ.get("PIN_REGEN"), reason="records the golden")
def test_regenerate_the_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    _regenerate(monkeypatch)


@pytest.mark.skipif(bool(os.environ.get("PIN_REGEN")), reason="recording the golden")
def test_the_golden_has_every_stage_and_straddles_every_edge() -> None:
    golden = _golden()
    want = sorted(f"{s}/{c}" for s in STAGES for c in ("counted", "learned", "outage"))
    assert sorted(golden) == want
    for key, entry in golden.items():
        cells = entry["cells"]
        assert sorted(cells) == ["budget", "minus1", "plus1", "triple", "under"], key
        assert (
            cells["under"]["whole"] and cells["minus1"]["whole"] and cells["budget"]["whole"]
        ), key
        assert not cells["plus1"]["whole"] and not cells["triple"]["whole"], key


@pytest.mark.skipif(bool(os.environ.get("PIN_REGEN")), reason="recording the golden")
@pytest.mark.parametrize("key,name,cell", _params())
def test_prod_prompts_are_byte_identical(
    key: str, name: str, cell: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, cond = key.split("/")
    got = run_cell(stage, cond, cell["length"], monkeypatch)
    want = {k: v for k, v in cell.items() if k != "length"}
    if stage in _MAY_ASK_LESS:
        # The same requests reach the server (``tokenize_requests`` is equal); the stage may ask
        # the provider's cached counter fewer times, never more.
        assert got.pop("count_tokens_calls") <= want.pop("count_tokens_calls")
    assert got == want
