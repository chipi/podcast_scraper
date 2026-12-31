"""Which published datasets the platform keeps: a list in a file, not in code.

``knowledge_sources.yaml`` beside this module is the default list, the one an empty platform is
filled with. A deployment adds its own in a file of the same form, named by
``PODCAST_KNOWLEDGE_SOURCES``::

    without: [capec]             # defaults this deployment does without; `defaults: false` for all
    sources:
      - name: our-threats
        reader: stix             # or taxii, for a TAXII 2.1 collection
        url: https://intel.example.org/bundle.json
        title: Our own threat reports
        licence: Internal
        credit: Example Security Team
        headers: {Authorization: "Bearer ${OUR_INTEL_TOKEN}"}
        show: true               # you agree that it is shown

A key is named as ``${VARIABLE}`` and read from the environment, never written into the file.
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from podcast_scraper.knowledge_data import DatasetSpec, Reader

ENV_SOURCES = "PODCAST_KNOWLEDGE_SOURCES"
SHIPPED = Path(__file__).with_name("knowledge_sources.yaml")
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SECRET = re.compile(r"(?i)bearer\s+(?!\$\{)\S+|basic\s+(?!\$\{)\S+")


class SourceError(ValueError):
    """The list of sources is not usable, and why."""


class Terms(BaseModel):
    """What the publisher allows, as somebody read it: the counterpart of a feed's rights."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: The page that says it.
    url: str = Field(pattern=r"^https?://\S+$")
    #: Its own words, not ours; empty when no page says it.
    says: str = Field(default="", max_length=600)
    checked_on: date
    #: ``unclear`` is an answer: it says that somebody looked.
    show: Literal["yes", "no", "unclear"]
    commercial: Literal["yes", "no", "unclear"]
    #: Whether text or data may be used to train a model.
    train: Literal["yes", "no", "unclear"] = "unclear"


class Source(BaseModel):
    """One row of the list."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,99}$")
    reader: str = Field(min_length=1)
    url: str = Field(pattern=r"^https?://\S+$")
    title: str = Field(min_length=1, max_length=300)
    credit: str = Field(min_length=1, max_length=500)
    licence: str = Field(min_length=1, max_length=200)
    licence_url: str = ""
    landing_url: str = ""
    #: Whose dataset it is; ``local`` for one a deployment adds.
    provider: str = Field(default="local", pattern=r"^[a-z0-9][a-z0-9-]*$")
    #: The dataset's own name, when it is not the row's.
    dataset_id: str = ""
    terms: Optional[Terms] = None
    #: The ground on which it may assert relationships; without one it asserts none.
    authority: Literal["", "curator", "self_report", "own_records", "attestation"] = ""
    #: The relationship types it may assert; left out: all that its reader can state.
    asserts: Optional[list[str]] = None
    #: What it covers and what it is known to leave out, for the vertical's inventory.
    covers: str = Field(default="", max_length=400)
    lacks: str = Field(default="", max_length=400)
    refresh: bool = True
    #: ``keeps``: the file holds only the latest, and what drops out of it stays, for ``keep_days``
    #: when given. ``matters_days``: how long after its last sign an event is still shown first.
    keeps: bool = False
    keep_days: Optional[int] = Field(default=None, ge=1)
    matters_days: Optional[int] = Field(default=None, ge=1)
    show: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    #: Why it is here and what it is good for, for whoever reads the list.
    about: str = ""

    @field_validator("headers")
    @classmethod
    def _no_secret(cls, value: dict[str, str]) -> dict[str, str]:
        if any(_SECRET.search(v) for v in value.values()):
            raise ValueError("a key stands in the file: name it as ${VARIABLE} instead")
        return value

    @model_validator(mode="after")
    def _kept_for(self) -> "Source":
        if self.keep_days is not None and not self.keeps:
            raise ValueError("keep_days is for a source with keeps: true")
        return self

    @property
    def terms_note(self) -> str:
        """What to know of its terms before using it; empty when they allow showing and commercial
        use. A note, not a gate: the platform loads and shows every source that is agreed to."""
        if self.terms is None:
            return "nobody wrote down its terms"
        notes = []
        if self.terms.show != "yes":
            notes.append(f"whether its terms allow showing it is {self.terms.show}")
        if self.terms.commercial != "yes":
            said = "not allowed" if self.terms.commercial == "no" else "unclear"
            notes.append(f"commercial use is {said}")
        return "; ".join(notes)

    def spec(self) -> DatasetSpec:
        """The dataset this row stands for, with its keys read from the environment."""
        return DatasetSpec(
            provider=self.provider,
            dataset_id=self.dataset_id or self.name,
            title=self.title,
            url=self.url,
            landing_url=self.landing_url or self.url,
            licence=self.licence,
            licence_url=self.licence_url,
            credit_text=self.credit,
            refresh=self.refresh,
            keeps=self.keeps,
            keep_days=self.keep_days,
            matters_days=self.matters_days,
            headers={k: _filled(self.name, v) for k, v in self.headers.items()},
            show=self.show,
            terms_note=self.terms_note,
            authority=self.authority,
            asserts=None if self.asserts is None else frozenset(self.asserts),
        )


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")

    defaults: bool = True
    #: Not ``off``: YAML reads that word as false.
    without: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


def _filled(name: str, text: str) -> str:
    def value(match: re.Match[str]) -> str:
        found = os.environ.get(match.group(1), "")
        if not found:
            raise SourceError(f"source {name!r} needs {match.group(1)}, which is not set")
        return found

    return _VARIABLE.sub(value, text)


def _read(path: Path) -> _File:
    try:
        return _File.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise SourceError(f"{path}: {exc}") from exc


def listed(path: Optional[Path] = None) -> list[Source]:
    """The sources of this deployment, the defaults first and in the order written: one that
    refers to another's things comes after it."""
    named = os.environ.get(ENV_SOURCES, "").strip()
    chosen = path or (Path(named) if named else None)
    defaults = _read(SHIPPED).sources
    if chosen is None:
        return defaults
    own = _read(chosen)
    unknown = sorted(set(own.without) - {s.name for s in defaults})
    if unknown:
        raise SourceError(f"{chosen}: no default source is named {', '.join(unknown)}")
    kept = [s for s in defaults if own.defaults and s.name not in own.without]
    out = [*kept, *own.sources]
    names, places = [s.name for s in out], [(s.provider, s.dataset_id or s.name) for s in out]
    twice = {str(x) for x in (*names, *places) if (*names, *places).count(x) > 1}
    if twice:
        raise SourceError(f"{chosen}: named twice: {', '.join(sorted(twice))}")
    return out


def datasets(readers: dict[str, Reader]) -> dict[str, tuple[Reader, DatasetSpec]]:
    """``name -> (reader, dataset)`` of every listed source."""
    out: dict[str, tuple[Reader, DatasetSpec]] = {}
    for source in listed():
        reader = readers.get(source.reader)
        if reader is None:
            raise SourceError(
                f"source {source.name!r}: no reader {source.reader!r}; there are "
                f"{', '.join(sorted(readers))}"
            )
        unknown = sorted(set(source.asserts or ()) - set(_relationship_types()))
        if unknown:
            raise SourceError(
                f"source {source.name!r} may assert only declared relationship types, not "
                f"{', '.join(unknown)}"
            )
        out[source.name] = (reader, source.spec())
    return out


def _relationship_types() -> set[str]:
    from podcast_scraper.knowledge_types import registry

    return set(registry().relationship_types)


def describe(sources: Optional[list[Source]] = None) -> list[dict[str, Any]]:
    """The list as plain values, without what a private source's request carries."""
    return [s.model_dump(mode="json", exclude={"headers"}) for s in (sources or listed())]
