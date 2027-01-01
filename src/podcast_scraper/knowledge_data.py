"""What a dataset's file becomes before it is stored: things, links and how to read them.

A :class:`Reader` turns bytes into a :class:`Release`; ``db.knowledge_store`` stores it. A reader
reports what it leaves out (``skipped``), so nothing is dropped unseen.
"""

from __future__ import annotations

import zlib
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Iterator, Mapping, Optional, Tuple


class UnreadableDataset(ValueError):
    """The bytes are not a release of this dataset."""


#: Why a reader left a row out that is not in the form the rest of its file has.
BAD_ROW = "row that could not be read"


class Rows:
    """Reads a file's rows one by one, so that one that is not in the file's form is left out and
    counted, and the rest is loaded::

        rows = Rows(skipped)
        for row in doc["rows"]:
            with rows.one():
                ...
        rows.check()

    When most of them are not, the file's form has changed and :meth:`check` refuses it."""

    def __init__(self, skipped: Counter[str]) -> None:
        self.skipped, self.read, self.bad = skipped, 0, 0

    @contextmanager
    def one(self) -> Iterator[None]:
        """Around the reading of one row."""
        self.read += 1
        try:
            yield
        except (KeyError, TypeError, ValueError, AttributeError, IndexError):
            self.bad += 1
            self.skipped[BAD_ROW] += 1

    def check(self) -> None:
        """Refuse a file of which more than half the rows could not be read."""
        if self.bad * 2 > self.read:
            raise UnreadableDataset(
                f"{self.bad} of {self.read} rows could not be read: has the file's form changed?"
            )


def gunzip(raw: bytes, limit: int) -> bytes:
    """``raw`` unpacked, and :class:`UnreadableDataset` when that is more than ``limit`` bytes: a
    small file can unpack to more than the memory there is."""
    unpacker = zlib.decompressobj(wbits=31)
    try:
        out = unpacker.decompress(raw, limit + 1)
    except zlib.error as exc:
        raise UnreadableDataset(f"not a gzip file: {exc}") from exc
    if len(out) > limit:
        raise UnreadableDataset(f"the file unpacks to more than {limit} bytes")
    return out


@dataclass(frozen=True)
class Entity:
    """One thing, by the dataset's permanent key for it (``scheme`` and ``key`` make its id)."""

    key: str
    scheme: str
    entity_type: str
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
class Relationship:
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
    entities: Tuple[Entity, ...]
    relationships: Tuple[Relationship, ...]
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
    #: The ground on which it may assert relationships (the ontology design, "Authority"):
    #: ``curator``, ``self_report``, ``own_records`` or ``attestation``. Empty: it has none, and no
    #: relationship of it is stored.
    authority: str = ""
    #: The relationship types it may assert; None: every one its reader's mapping can state.
    asserts: Optional[frozenset[str]] = None
    #: The reader it is read with, by its short name: what names its mapping.
    reader: str = ""
    #: Why it cannot be fetched in this process, such as a key whose variable is not set. The
    #: other sources are not held up by it: it is refused when it is fetched.
    missing: str = ""
    #: What whoever runs the platform should know of its terms, as somebody read them; empty when
    #: there is nothing to note. It holds nothing back: how the data is used is theirs to decide.
    terms_note: str = ""


@dataclass(frozen=True)
class Reader:
    """How to read a kind of file, and the datasets known to come in it, by a short name."""

    read: Callable[[bytes], Release]
    datasets: Mapping[str, DatasetSpec] = field(default_factory=dict)
    #: The version of this mapping. It is stored with every release, so that a change of the
    #: mapping is not taken for a change by the publisher: raise it when the reader states other
    #: entities or relationships of the same file.
    version: str = "1"
    #: The mapping it reads with (``knowledge_mappings``), where that is not of its own name:
    #: a TAXII collection is read with the mapping of STIX.
    mapping: str = ""
    #: For a source that is not one file: fetches its parts and returns them as one.
    gather: Optional[Callable[[Callable[..., bytes], DatasetSpec], bytes]] = None
    #: The datasets a publisher has put out by now, for one that gives each report its own file.
    #: The dataset it is asked for is the publisher's list, and is not loaded itself.
    discover: Optional[Callable[[Callable[..., bytes], DatasetSpec], Mapping[str, DatasetSpec]]] = (
        None
    )
