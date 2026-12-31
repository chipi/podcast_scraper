"""The file of methods, and the client that a row of it makes (RFC-150 §1)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from podcast_scraper.facts import methods as m

pytestmark = pytest.mark.unit

ROW = """
methods:
  mine:
    finder: {endpoint: box, model: small, outside: false, usd_in: 0, usd_out: 0}
    checker: {endpoint: box, model: small, outside: %s, usd_in: 0, usd_out: 0}
"""


def test_the_shipped_methods_are_valid_and_say_what_is_known() -> None:
    shipped = m.load_methods(m.SHIPPED)
    assert list(shipped) == ["local-1"] and all(x.measured for x in shipped.values())
    # Nothing shipped costs money or sends a text away.
    assert not any(x.outside or x.finder.usd_in or x.checker.usd_out for x in shipped.values())


def test_a_file_named_in_the_environment_takes_the_place_of_the_shipped_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(ROW % "false")
    monkeypatch.setenv(m.ENV_METHODS, str(path))
    (method,) = m.load_methods().values()
    assert not method.outside and method.measured is None
    path.write_text(ROW % "true")
    assert m.load_methods()["mine"].outside


def test_a_row_that_does_not_say_whether_the_text_leaves_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.yaml"
    path.write_text(ROW.replace(", outside: %s", ""))
    with pytest.raises(ValidationError, match="outside"):
        m.load_methods(path)


def test_the_request_and_the_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        usage = {"prompt_tokens": 7, "completion_tokens": 2}
        choice = {"message": {"content": "hi"}}
        return httpx.Response(200, json={"model": "small-1", "choices": [choice], "usage": usage})

    monkeypatch.setenv("PODCAST_FACTS_BOX_URL", "http://box.test/v1/")
    monkeypatch.setenv("PODCAST_FACTS_BOX_KEY", "k")
    spec = m.ModelSpec(
        endpoint="box", model="small", outside=False, usd_in=0, usd_out=0, options={"top_k": 1}
    )
    client = httpx.Client(transport=httpx.MockTransport(answer))
    reply = m.Chat(spec, client)("hello", 50)
    assert (reply.text, reply.tokens_in, reply.tokens_out, reply.model) == ("hi", 7, 2, "small-1")
    (request,) = seen
    assert str(request.url) == "http://box.test/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer k"
    body = json.loads(request.content)
    assert (body["model"], body["max_tokens"], body["top_k"]) == ("small", 50, 1)


def test_an_endpoint_without_an_address_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PODCAST_FACTS_BOX_URL", raising=False)
    spec = m.ModelSpec(endpoint="box", model="small", outside=False, usd_in=0, usd_out=0)
    with pytest.raises(ValueError, match="PODCAST_FACTS_BOX_URL"):
        m.Chat(spec)


def test_the_free_method_asks_the_pipelines_own_model_and_only_proposes() -> None:
    local = m.load_methods(m.SHIPPED)["local-1"]
    assert local.proposes and local.check == "careful" and local.asks_configured
    assert not local.outside and (local.finder.usd_in, local.checker.usd_out) == (0, 0)
    spec = m.ModelSpec(endpoint="box", model="small", outside=False, usd_in=0, usd_out=0)
    plain = m.Method(finder=spec, checker=spec)
    assert not plain.proposes and plain.check == "verdict" and not plain.asks_configured


def test_the_configured_model_is_the_summary_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        summary_provider="vllm",
        vllm_api_base="http://box.test/v1/",
        vllm_summary_model="org/model-30b",
        vllm_api_key=None,
        vllm_api_key_env="BOX_KEY",
    )
    monkeypatch.setenv("BOX_KEY", " k ")
    own = m.configured(cfg)
    assert own == m.Configured("http://box.test/v1", "k", "org/model-30b", False)
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"model": "org/model-30b", "choices": [{"message": {}}]})

    spec = m.ModelSpec(
        endpoint="configured", model="configured", outside=False, usd_in=0, usd_out=0
    )
    chat = m.Chat(spec, httpx.Client(transport=httpx.MockTransport(answer)), own)
    assert chat.model == "org/model-30b" and chat("hello", 9).model == "org/model-30b"
    assert str(seen[0].url) == "http://box.test/v1/chat/completions"
    assert json.loads(seen[0].content)["model"] == "org/model-30b"
    assert seen[0].headers["authorization"] == "Bearer k"
    with pytest.raises(ValueError, match="name the settings file"):
        m.Chat(spec)
    for other in (
        {"summary_provider": "openai"},
        {"vllm_api_base": ""},
        {"vllm_summary_model": ""},
    ):
        with pytest.raises(ValueError, match="not one that facts can ask"):
            m.configured(SimpleNamespace(**{**vars(cfg), **other}))
