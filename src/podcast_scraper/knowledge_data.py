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
    """One link between two things, by their keys in the release. An end may also be a thing that
    another dataset states, by its id (``id:object:stix:...``) or by a public number it goes by
    (``number:mitre-attack:T1195``). A link whose other end is not stored yet is left out and
    counted, and is looked for again at the next load."""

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
    #: The file holds only the latest: what is no longer in it is kept, not taken as gone.
    keeps: bool = False
    #: For how many days after its last sign an event is still one to look at; None: always.
    matters_days: Optional[int] = None
    #: For how many days an event that dropped out of such a file is kept; None: for good.
    keep_days: Optional[int] = None
    #: What a request to a private source carries, such as a key. Never stored, never logged.
    headers: Mapping[str, str] = field(default_factory=dict, repr=False, compare=False)
    #: Whoever wrote the source down agreed that it is shown.
    show: bool = False


@dataclass(frozen=True)
class Reader:
    """How to read a kind of file, and the datasets known to come in it, by a short name."""

    read: Callable[[bytes], Release]
    datasets: Mapping[str, DatasetSpec] = field(default_factory=dict)
    #: For a source that is not one file: fetches its parts and returns them as one.
    gather: Optional[Callable[[Callable[..., bytes], DatasetSpec], bytes]] = None
    #: The datasets a publisher has put out by now, for one that gives each report its own file.
    #: The dataset it is asked for is the publisher's list, and is not loaded itself.
    discover: Optional[Callable[[Callable[..., bytes], DatasetSpec], Mapping[str, DatasetSpec]]] = (
        None
    )
