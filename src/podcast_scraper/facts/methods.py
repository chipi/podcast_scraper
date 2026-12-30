"""The methods that read facts: which models, how they are asked, and what they cost (RFC-150 §1).

A method is a row of ``methods.yaml`` beside this module, or of the file that
``PODCAST_FACTS_METHODS`` names. To try another model, add a row: no code changes. A model is
reached through an ``endpoint``, whose address and key are read from the environment
(``PODCAST_FACTS_<ENDPOINT>_URL`` and ``_KEY``) and never from the file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from podcast_scraper.facts.reading import Reply

ENV_METHODS = "PODCAST_FACTS_METHODS"
SHIPPED = Path(__file__).with_name("methods.yaml")
TIMEOUT_S = 300.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    """One model in one role. ``options`` go into the request as they are."""

    endpoint: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    model: str = Field(min_length=1)
    #: Whether the text leaves the operator's own machines.
    outside: bool
    usd_in: float = Field(ge=0)
    usd_out: float = Field(ge=0)
    max_tokens: int = Field(default=12_000, ge=100)
    workers: int = Field(default=1, ge=1, le=16)
    options: dict[str, Any] = Field(default_factory=dict)


class Method(_Strict):
    """A finder and a checker, and how the finder is asked. ``measured`` says what is known of it;
    one without a word there has passed no gate."""

    text: Literal["talk"] = "talk"
    language: Literal["en"] = "en"
    per_request: int = Field(default=5, ge=1, le=50)
    careful: bool = False
    finder: ModelSpec
    checker: ModelSpec
    measured: Optional[str] = None

    @property
    def outside(self) -> bool:
        """Whether either model runs outside the operator's machines."""
        return self.finder.outside or self.checker.outside


class _File(_Strict):
    methods: dict[str, Method]

    @model_validator(mode="after")
    def _named(self) -> "_File":
        if any(not name.strip() for name in self.methods):
            raise ValueError("a method needs a name")
        return self


def load_methods(path: Optional[Path] = None) -> dict[str, Method]:
    """The methods by name. A file that is not valid is an error, never an empty list."""
    named = os.environ.get(ENV_METHODS, "").strip()
    chosen = path or (Path(named) if named else SHIPPED)
    return _File.model_validate(yaml.safe_load(chosen.read_text(encoding="utf-8"))).methods


class Chat:
    """A chat endpoint in the form that vLLM, LiteLLM and most providers answer to."""

    def __init__(self, spec: ModelSpec, client: Optional[httpx.Client] = None) -> None:
        prefix = f"PODCAST_FACTS_{spec.endpoint.upper()}"
        url = os.environ.get(f"{prefix}_URL", "").strip().rstrip("/")
        if not url:
            raise ValueError(f"{prefix}_URL is not set: where is the endpoint {spec.endpoint!r}?")
        self._url = f"{url}/chat/completions"
        key = os.environ.get(f"{prefix}_KEY", "").strip()
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._spec = spec
        self._client = client or httpx.Client(timeout=TIMEOUT_S)

    def __call__(self, prompt: str, max_tokens: int) -> Reply:
        body = {
            **self._spec.options,
            "model": self._spec.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        answer = self._client.post(self._url, json=body, headers=self._headers)
        answer.raise_for_status()
        got = answer.json()
        usage = got.get("usage") or {}
        return Reply(
            got["choices"][0]["message"].get("content") or "",
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            str(got.get("model") or ""),
        )
