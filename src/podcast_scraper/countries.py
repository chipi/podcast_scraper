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

_ANY = re.compile(
    r"(?<![\w-])("
    + "|".join(re.escape(n) for n in sorted(CODES, key=len, reverse=True))
    + r")(?![\w-])"
)


def named_in(text: str) -> list[str]:
    """The codes of the countries a text names, in its order, each once."""
    return list(dict.fromkeys(CODES[n] for n in _ANY.findall(_plain(text))))
