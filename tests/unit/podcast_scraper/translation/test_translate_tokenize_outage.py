"""The translate provider skips ``/tokenize`` for a while after it fails (batch 4 item 29b).

``VLLMProvider.count_tokens`` stops asking ``/tokenize`` for ``_TOKENIZE_OUTAGE_SECONDS`` after a
failure, because a hung server costs every count its 30 s timeout. The translate provider's
``count_tokens`` asked again every time. Now it skips the same way, and says so in a WARNING.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Callable, List

import pytest

import podcast_scraper.providers.vllm.translate_provider as m
from podcast_scraper import config
from podcast_scraper.providers.vllm.translate_provider import GemmaTranslateProvider
from podcast_scraper.providers.vllm.vllm_provider import _TOKENIZE_OUTAGE_SECONDS

pytestmark = pytest.mark.unit


class _Resp:
    def __init__(self, count: int) -> None:
        self._count = count

    def read(self) -> bytes:
        return json.dumps({"count": self._count}).encode()

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *a: Any) -> None:
        return None


class _Server:
    """``/tokenize``: up or down as the test says, counting every request it gets."""

    def __init__(self) -> None:
        self.up = False
        self.requests = 0

    def __call__(self, req: Any, timeout: int = 30) -> _Resp:
        self.requests += 1
        if not self.up:
            raise OSError("connection refused")
        return _Resp(7)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> _Server:
    srv = _Server()
    monkeypatch.setattr(m.urllib.request, "urlopen", srv)
    return srv


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    now: List[float] = [1000.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: now[0])

    def at(seconds: float) -> None:
        now[0] = 1000.0 + seconds

    return at


def _provider() -> GemmaTranslateProvider:
    return GemmaTranslateProvider(
        config.Config(
            rss="https://example.com/feed.xml",
            translate_api_base="http://translator.invalid:8005/v1",
            translate_model="google/translategemma-12b-it",
            translate_verify_served_model=False,
        )
    )


def test_the_window_is_vllm_s(server: _Server) -> None:
    assert _TOKENIZE_OUTAGE_SECONDS == 60.0


def test_after_a_failure_counts_skip_the_server_for_the_window(
    server: _Server, clock: Callable[[float], None]
) -> None:
    p = _provider()
    assert p.count_tokens("one") is None
    clock(30)
    assert p.count_tokens("two") is None
    clock(59.9)
    assert p.count_tokens("three") is None
    assert server.requests == 1


def test_after_the_window_it_asks_again(server: _Server, clock: Callable[[float], None]) -> None:
    p = _provider()
    p.count_tokens("one")
    clock(60.1)
    server.up = True
    assert p.count_tokens("two") == 7
    assert server.requests == 2


def test_a_success_after_the_window_then_a_failure_starts_a_fresh_window(
    server: _Server, clock: Callable[[float], None]
) -> None:
    p = _provider()
    p.count_tokens("one")
    clock(61)
    server.up = True
    assert p.count_tokens("two") == 7
    clock(62)
    server.up = False
    assert p.count_tokens("three") is None
    clock(100)
    assert p.count_tokens("four") is None
    assert server.requests == 3
    clock(122.1)
    p.count_tokens("five")
    assert server.requests == 4


def test_a_cached_count_still_answers_during_an_outage(
    server: _Server, clock: Callable[[float], None]
) -> None:
    p = _provider()
    server.up = True
    assert p.count_tokens("known") == 7
    server.up = False
    clock(1)
    assert p.count_tokens("new") is None
    clock(2)
    assert p.count_tokens("known") == 7
    assert server.requests == 2


def test_the_outage_is_a_warning_naming_the_window(
    server: _Server, clock: Callable[[float], None], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=m.__name__):
        _provider().count_tokens("one")
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(lines) == 1
    assert "/tokenize unavailable" in lines[0] and "for 60s" in lines[0]
