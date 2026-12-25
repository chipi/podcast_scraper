"""A declared vLLM window smaller than the served one is kept (batch 4 item 28).

``_verify_served_model`` took the server's advertised ``max_model_len`` unconditionally, so a
profile's smaller ``vllm_max_context_tokens`` was overwritten and every transcript budget grew to
the served window. The config says a declared window is the deployment's ("0 = undeclared; the
provider then discovers it"), and ``served_context_tokens`` lets the smaller window win. Now a
declared window caps the advertised one, the advertised one caps a declared window it cannot
serve, and an undeclared window is discovered as before.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import pytest

import podcast_scraper.providers.vllm.vllm_provider as m
from podcast_scraper import config_constants
from podcast_scraper.config import Config
from podcast_scraper.providers.vllm import VLLMProvider

pytestmark = pytest.mark.unit

_MODEL = "NVFP4/Qwen3-30B-A3B-Instruct-2507-FP4"


def _cfg(declared: int) -> Config:
    base: Dict[str, Any] = dict(
        rss_url="https://example.com/feed.xml",
        summary_provider="vllm",
        speaker_detector_provider="vllm",
        generate_summaries=True,
        generate_metadata=True,
        vllm_api_base="http://dgx:8003/v1",
        vllm_summary_model=_MODEL,
        vllm_speaker_model=_MODEL,
        vllm_max_context_tokens=declared,
    )
    return Config.model_validate(base)


def _served(monkeypatch: pytest.MonkeyPatch, max_model_len: Optional[int]) -> None:
    entry: Dict[str, Any] = {"id": _MODEL, "object": "model"}
    if max_model_len is not None:
        entry["max_model_len"] = max_model_len

    class _Resp:
        def read(self) -> bytes:
            return json.dumps({"data": [entry]}).encode()

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

    def _open(req: Any, timeout: int = 10) -> _Resp:
        if req.full_url.endswith("/model/info"):
            import urllib.error

            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", {}, None  # type: ignore[arg-type]
            )
        return _Resp()

    monkeypatch.setattr(m.urllib.request, "urlopen", _open)


def _window(monkeypatch: pytest.MonkeyPatch, declared: int, advertised: Optional[int]) -> Any:
    _served(monkeypatch, advertised)
    provider = VLLMProvider(_cfg(declared))
    provider._verify_served_model()
    return provider


@pytest.mark.parametrize(
    "declared,advertised,expected",
    [
        (65_536, 131_072, 65_536),
        (131_072, 32_768, 32_768),
        (0, 32_768, 32_768),
        (65_536, None, 65_536),
        (65_536, 65_536, 65_536),
    ],
    ids=[
        "declared_smaller_is_kept",
        "served_smaller_wins",
        "undeclared_is_discovered",
        "nothing_advertised_keeps_declared",
        "equal",
    ],
)
def test_the_window_is_the_smaller_of_declared_and_served(
    monkeypatch: pytest.MonkeyPatch, declared: int, advertised: Optional[int], expected: int
) -> None:
    provider = _window(monkeypatch, declared, advertised)
    assert provider.max_context_tokens == expected
    assert provider.served_context_tokens() == expected


def test_every_budget_derives_from_the_kept_window(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _window(monkeypatch, 65_536, 131_072)
    provider.count_tokens = lambda text, model=None: None  # type: ignore[method-assign]
    clipped = provider.clip_transcript_to_budget(
        "x" * 400_000, response_tokens=2_048, instruction_tokens=1_024
    )
    assert len(clipped) == config_constants.scrape_gate_budget_chars(65_536, response_tokens=2_048)


def test_the_min_is_against_the_configured_window_not_a_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An undeclared window may start from some default; discovery must not be capped by it."""
    _served(monkeypatch, 131_072)
    provider = VLLMProvider(_cfg(0))
    provider.max_context_tokens = 32_768
    provider._verify_served_model()
    assert provider.max_context_tokens == 131_072


def test_the_line_says_the_declared_window_was_kept(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=m.__name__):
        _window(monkeypatch, 65_536, 131_072)
    lines = [r.getMessage() for r in caplog.records if "context window" in r.getMessage()]
    assert lines == [
        "vllm: served context window is 131072 tokens; the declared 65536 is smaller and is "
        "kept, so every transcript budget derives from it"
    ]
