"""Countries by their ISO 3166 code, and the names that publishers write them with.

A name in a text means a country only as a whole: "Guinea" is not in "Papua New Guinea", and the
longest name wins. The list is data: ``data/countries.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_LIST = json.loads((Path(__file__).parent / "data" / "countries.json").read_text("utf-8"))


def _plain(text: str) -> str:
    return text.replace("\u2019", "'")


#: ``code -> name``, the name every source's data gets.
NAMES: dict[str, str] = {
    code: _LIST["also"].get(code, [name])[0] for code, name in _LIST["names"].items()
}
#: Every way a publisher writes a country, to its code.
CODES: dict[str, str] = {
    _plain(written): code
    for code, name in _LIST["names"].items()
    for written in (name, *_LIST["also"].get(code, ()))
    if written not in _LIST["not_in_texts"]
}

#: Places whose name holds a country's name and that are not that country, each to the country
#: it is in, or to none: "New Ireland" is an island of Papua New Guinea, the "Sea of Japan" a sea.
_OTHER: dict[str, str] = {_plain(place): code for place, code in _LIST["other_places"].items()}
_IN_TEXTS = {**CODES, **_OTHER}

_ANY = re.compile(
    r"(?<![\w-])("
    + "|".join(re.escape(n) for n in sorted(_IN_TEXTS, key=len, reverse=True))
    + r")(?![\w-])"
)
#: Every way a country is written as a whole, to its code: those that a text may not use for it
#: ("US", "Jersey") too, since here nothing else is written beside them.
_WHOLE: dict[str, str] = {
    _plain(written).casefold(): code
    for code, name in _LIST["names"].items()
    for written in (name, *_LIST["also"].get(code, ()))
}


def named_in(text: str) -> list[str]:
    """The codes of the countries a text names, in its order, each once. The longest name wins,
    and a place that only holds a country's name names the country it is in, or none."""
    found = (_IN_TEXTS[n] for n in _ANY.findall(_plain(text)))
    return list(dict.fromkeys(code for code in found if code))


def code_of(written: str) -> str | None:
    """The code of the country that ``written`` is, as a whole: its code, or one of its names,
    in any case. A text that only holds a name is not a country."""
    said = " ".join(_plain(written).split())
    if said.upper() in NAMES:
        return said.upper()
    return _WHOLE.get(said.casefold())
