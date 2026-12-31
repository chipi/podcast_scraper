"""The methods that read facts: which models, how they are asked, and what they cost (RFC-150 §1).

A method is a row of ``methods.yaml`` beside this module, or of the file that
``PODCAST_FACTS_METHODS`` names. To try another model, add a row: no code changes. A model is
reached through an ``endpoint``, whose address and key are read from the environment
(``PODCAST_FACTS_<ENDPOINT>_URL`` and ``_KEY``) and never from the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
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

    #: ``configured``: the model the pipeline itself is set up with (:func:`configured`).
    endpoint: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    #: With that endpoint, ``configured`` for the pipeline's own model.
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
    #: How the checker is asked: for one verdict, or ``careful`` as a weak model needs it, step by
    #: step and then several times what the one thing is to the other.
    check: Literal["verdict", "careful"] = "verdict"
    #: Its facts are proposals: none is shown before a person says that it is right. For a method
    #: that does not pass the mark by itself.
    proposes: bool = False
    finder: ModelSpec
    checker: ModelSpec
    measured: Optional[str] = None

    @property
    def outside(self) -> bool:
        """Whether either model runs outside the operator's machines."""
        return self.finder.outside or self.checker.outside

    @property
    def asks_configured(self) -> bool:
        """Whether it asks the pipeline's own model."""
        return CONFIGURED in (self.finder.endpoint, self.checker.endpoint)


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


CONFIGURED = "configured"
#: The summary providers whose model runs on the operator's own machines.
_AT_HOME = frozenset({"vllm"})


@dataclass(frozen=True)
class Configured:
    """The model the pipeline is set up with: its summary provider's."""

    url: str
    key: str
    model: str
    #: Whether a text sent to it leaves the operator's machines.
    outside: bool


def configured(cfg: Any) -> Configured:
    """The pipeline's own model, from its settings: where a method's ``configured`` endpoint
    leads. Only a provider that speaks the chat form and whose address the settings hold."""
    provider = str(getattr(cfg, "summary_provider", "") or "")
    url = str(getattr(cfg, "vllm_api_base", "") or "").strip().rstrip("/")
    model = str(getattr(cfg, "vllm_summary_model", "") or "").strip()
    if provider != "vllm" or not url or not model:
        raise ValueError(
            f"the configured summary provider {provider or 'none'!r} is not one that facts can ask:"
            " it needs summary_provider vllm with vllm_api_base and vllm_summary_model"
        )
    key = str(getattr(cfg, "vllm_api_key", "") or "").strip()
    if not key:
        key = os.environ.get(str(getattr(cfg, "vllm_api_key_env", "") or "VLLM_API_KEY"), "")
    return Configured(url, key.strip(), model, provider not in _AT_HOME)


class Chat:
    """A chat endpoint in the form that vLLM, LiteLLM and most providers answer to."""

    def __init__(
        self,
        spec: ModelSpec,
        client: Optional[httpx.Client] = None,
        own: Optional[Configured] = None,
    ) -> None:
        #: The model's name as it is asked for and as the answer must name it.
        self.model = spec.model
        if spec.endpoint == CONFIGURED:
            if own is None:
                raise ValueError("this method asks the configured model: name the settings file")
            url, key = own.url, own.key
            self.model = own.model if spec.model == CONFIGURED else spec.model
        else:
            prefix = f"PODCAST_FACTS_{spec.endpoint.upper()}"
            url = os.environ.get(f"{prefix}_URL", "").strip().rstrip("/")
            if not url:
                raise ValueError(
                    f"{prefix}_URL is not set: where is the endpoint {spec.endpoint!r}?"
                )
            key = os.environ.get(f"{prefix}_KEY", "").strip()
        self._url = f"{url}/chat/completions"
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._spec = spec
        self._client = client or httpx.Client(timeout=TIMEOUT_S)

    def __call__(self, prompt: str, max_tokens: int) -> Reply:
        body = {
            **self._spec.options,
            "model": self.model,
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
