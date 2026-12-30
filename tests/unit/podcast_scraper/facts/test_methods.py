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
    finder: {endpoint: dgx, model: small, outside: false, usd_in: 0, usd_out: 0}
    checker: {endpoint: dgx, model: small, outside: %s, usd_in: 0, usd_out: 0}
"""


def test_the_shipped_methods_are_valid_and_say_what_is_known() -> None:
    shipped = m.load_methods(m.SHIPPED)
    assert "speech-2" in shipped and all(x.measured for x in shipped.values())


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

    monkeypatch.setenv("PODCAST_FACTS_DGX_URL", "http://box.test/v1/")
    monkeypatch.setenv("PODCAST_FACTS_DGX_KEY", "k")
    spec = m.ModelSpec(
        endpoint="dgx", model="small", outside=False, usd_in=0, usd_out=0, options={"top_k": 1}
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
    monkeypatch.delenv("PODCAST_FACTS_DGX_URL", raising=False)
    spec = m.ModelSpec(endpoint="dgx", model="small", outside=False, usd_in=0, usd_out=0)
    with pytest.raises(ValueError, match="PODCAST_FACTS_DGX_URL"):
        m.Chat(spec)
