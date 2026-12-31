"""The fields of a CPE 2.3 name, by position.

``cpe:2.3:part:vendor:product:version:update:edition:language:sw_edition:target_sw:target_hw:other``.
A colon that is part of a value is written ``\\:``, so a name is not cut at every colon. ``*``
says "any" and ``-`` says "none": neither is a value.
"""

from __future__ import annotations

import re

_FIELD_END = re.compile(r"(?<!\\):")
#: What a field holds when it says nothing of its own.
NO_VALUE = ("*", "-", "")
PART, VENDOR, PRODUCT, VERSION, UPDATE = 2, 3, 4, 5, 6
#: Edition, language, software edition, target software, target hardware and "other".
QUALIFIERS = (7, 8, 9, 10, 11, 12)


def fields(name: object) -> list[str]:
    """The thirteen fields of ``name``; those it leaves out say "any"."""
    found = _FIELD_END.split(str(name).strip())
    return found + ["*"] * (13 - len(found))


def words(value: str) -> str:
    """A field's value as text: without the escapes, and with spaces for underscores."""
    return value.replace("\\", "").replace("_", " ")
