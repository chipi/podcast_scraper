"""Countries by their ISO 3166 code, and the names that publishers write them with.

A name in a text means a country only as a whole: "Guinea" is not in "Papua New Guinea", and the
longest name wins. The list is data: the reference list ``countries``, which the platform reads
from the database (``knowledge_reference``) and this package ships as ``data/countries.json``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from podcast_scraper import knowledge_reference


def _plain(text: str) -> str:
    return text.replace("\u2019", "'")


@dataclass(frozen=True)
class _Tables:
    """What the list says, worked out once for each content of it."""

    sha256: str
    #: ``code -> name``, the name every source's data gets.
    names: dict[str, str]
    #: Every way a publisher writes a country, to its code.
    codes: dict[str, str]
    #: Those, and the places whose name holds a country's name and that are not that country,
    #: each to the country it is in, or to none: "New Ireland" is an island of Papua New Guinea,
    #: the "Sea of Japan" a sea.
    in_texts: dict[str, str]
    any: re.Pattern[str]
    #: Every way a country is written as a whole, to its code: those that a text may not use for
    #: it ("US", "Jersey") too, since here nothing else is written beside them.
    whole: dict[str, str]


_built: Optional[_Tables] = None


def _tables() -> _Tables:
    global _built
    held = knowledge_reference.current(knowledge_reference.COUNTRIES)
    if _built is not None and _built.sha256 == held.sha256:
        return _built
    doc = held.document
    also, names = doc.get("also", {}), doc["names"]
    codes = {
        _plain(written): code
        for code, name in names.items()
        for written in (name, *also.get(code, ()))
        if written not in doc.get("not_in_texts", ())
    }
    other = {_plain(place): code or "" for place, code in doc.get("other_places", {}).items()}
    in_texts = {**codes, **other}
    _built = _Tables(
        held.sha256,
        {code: also.get(code, [name])[0] for code, name in names.items()},
        codes,
        in_texts,
        re.compile(
            r"(?<![\w-])("
            + "|".join(re.escape(n) for n in sorted(in_texts, key=len, reverse=True))
            + r")(?![\w-])"
        ),
        {
            _plain(written).casefold(): code
            for code, name in names.items()
            for written in (name, *also.get(code, ()))
        },
    )
    return _built


def names() -> dict[str, str]:
    """``code -> name``, the name every source's data gets."""
    return _tables().names


def __getattr__(name: str) -> Any:
    # ``countries.NAMES`` and ``countries.CODES`` read the list as it is now.
    if name == "NAMES":
        return _tables().names
    if name == "CODES":
        return _tables().codes
    raise AttributeError(name)


def named_in(text: str) -> list[str]:
    """The codes of the countries a text names, in its order, each once. The longest name wins,
    and a place that only holds a country's name names the country it is in, or none."""
    tables = _tables()
    found = (tables.in_texts[n] for n in tables.any.findall(_plain(text)))
    return list(dict.fromkeys(code for code in found if code))


def code_of(written: str) -> str | None:
    """The code of the country that ``written`` is, as a whole: its code, or one of its names,
    in any case. A text that only holds a name is not a country."""
    tables = _tables()
    said = " ".join(_plain(written).split())
    if said.upper() in tables.names:
        return said.upper()
    return tables.whole.get(said.casefold())
