"""What a dataset's file becomes before it is stored: things, links and how to read them.

A :class:`Reader` turns bytes into a :class:`Release`; ``db.knowledge_store`` stores it. A reader
reports what it leaves out (``skipped``), so nothing is dropped unseen.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Mapping, Optional, Tuple


class UnreadableDataset(ValueError):
    """The bytes are not a release of this dataset."""


@dataclass(frozen=True)
class Thing:
    """One thing, by the dataset's permanent key for it (``scheme`` and ``key`` make its id)."""

    key: str
    scheme: str
    kind: str
    label: str
    props: Mapping[str, Any] = field(default_factory=dict)
    #: The public numbers it goes by, as ``(scheme, value)``. A retired thing gives none.
    identifiers: Tuple[Tuple[str, str], ...] = ()
    retired: bool = False

    @property
    def natural_id(self) -> str:
        """``object:{scheme}:{key}``, never made from the name."""
        return f"object:{self.scheme}:{self.key}"


@dataclass(frozen=True)
class Link:
    """One link between two things of the same release, by their keys."""

    key: str
    type: str
    from_key: str
    to_key: str
    props: Mapping[str, Any] = field(default_factory=dict)
    valid_from: Optional[date] = None
    valid_until: Optional[date] = None


@dataclass(frozen=True)
class Release:
    """One published state of a dataset."""

    version: str
    released_at: Optional[datetime]
    things: Tuple[Thing, ...]
    links: Tuple[Link, ...]
    #: What the reader left out, by reason.
    skipped: Mapping[str, int] = field(default_factory=Counter)


@dataclass(frozen=True)
class DatasetSpec:
    """A dataset a reader knows, with the publisher's licence and credit line as published. None of
    it makes the dataset visible: an operator does (``knowledge show``)."""

    provider: str
    dataset_id: str
    title: str
    url: str
    landing_url: str
    licence: str
    licence_url: str
    credit_text: str
    #: Whether the ``knowledge`` data job keeps it up to date.
    refresh: bool = False


@dataclass(frozen=True)
class Reader:
    """How to read a kind of file, and the datasets known to come in it, by a short name."""

    read: Callable[[bytes], Release]
    datasets: Mapping[str, DatasetSpec] = field(default_factory=dict)
    #: The datasets a publisher has put out by now, for one that gives each report its own file. It
    #: takes a function that fetches an address.
    discover: Optional[Callable[[Callable[[str], bytes]], Mapping[str, DatasetSpec]]] = None
