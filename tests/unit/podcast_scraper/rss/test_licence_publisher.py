"""The publisher beside a copyright line that names no holder (batch 3 item 8, option c).

The operator, 2026-12-11: where the line names no holder, it keeps the feed's text and adds the
feed's ``itunes:author`` labelled as publisher, never as the holder. Shows with a named holder,
a recognised licence or nothing declared are unchanged. The publisher is read at read time and
never enters the licence record.
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest
from defusedxml.ElementTree import fromstring as safe_fromstring

from podcast_scraper.rss import licence as L

pytestmark = pytest.mark.unit

BASE = "https://example.com/feed.xml"
P = "xmlns:podcast='https://podcastindex.org/namespace/1.0'"
A16Z = "Andreessen Horowitz"


def _record(inner: str, ns: str = "") -> L.LicenceRecord:
    xml = f"<rss version='2.0' {ns}><channel><title>T</title>{inner}</channel></rss>"
    channel: ET.Element | None = safe_fromstring(xml).find("channel")
    assert channel is not None
    return L.channel_licence(channel, BASE)


def test_a_line_naming_no_holder_adds_the_publisher() -> None:
    record = _record("<copyright>All rights reserved</copyright>")
    assert L.summary_label(record, publisher=A16Z) == (
        "Copyright: All rights reserved · Published by Andreessen Horowitz"
    )


@pytest.mark.parametrize(
    ("inner", "ns"),
    [
        ("<copyright>Copyright 2024 ZOE</copyright>", ""),
        ("<copyright>(C) BBC 2026</copyright>", ""),
        ("<podcast:license>cc-by-sa-4.0</podcast:license>", P),
        ("<copyright></copyright>", ""),
        ("", ""),
    ],
)
def test_a_named_holder_a_licence_or_nothing_declared_is_unchanged(inner: str, ns: str) -> None:
    record = _record(inner, ns)
    assert L.summary_label(record, publisher=A16Z) == L.summary_label(record)


@pytest.mark.parametrize("publisher", [None, "", "   "])
def test_no_publisher_leaves_the_line_as_it_was(publisher: str | None) -> None:
    record = _record("<copyright>© 2024</copyright>")
    assert L.summary_label(record, publisher=publisher) == "Copyright: © 2024"


def test_no_record_is_still_no_line() -> None:
    assert L.summary_label(None, publisher=A16Z) is None


@pytest.mark.parametrize(
    "text",
    [
        "Copyright 2024 All rights reserved.",
        "2023 All Rights Reserved",
        "All rights reserved",
        "Copyright 2006-2026",
        "2024 All Rights Reserved",
        "© All rights reserved",
        "2023",
        "© 2024",
        "Copyright 2015 . All rights reserved.",
    ],
)
def test_the_shapes_on_rehearsal_name_no_holder(text: str) -> None:
    assert L.names_no_holder(text)
    assert L.names_no_holder("Copyright: " + text)


@pytest.mark.parametrize(
    "text",
    [
        "(C) BBC 2026",
        "Copyright @ China Plus",
        "Gergely Orosz",
        "Copyright: All rights reserved · Published by Andreessen Horowitz",
    ],
)
def test_a_holder_or_a_line_already_carrying_the_publisher_names_one(text: str) -> None:
    assert not L.names_no_holder(text)


def test_a_long_publisher_is_shown_whole_and_not_counted_against_the_limit() -> None:
    """Latin America in Focus: the limit bounds the copyright text, not the publisher's name."""
    name = "AS/COA Online, Carin Zissis, Council of the Americas, Americas Society"
    line = L.summary_label(_record("<copyright>© 2024</copyright>"), publisher=name)
    assert line == "Copyright: © 2024 · Published by " + name
    assert len(line) > 90 and "…" not in line


def test_a_cut_line_gets_no_publisher() -> None:
    record = _record("<copyright>Copyright 2015 . All rights reserved.</copyright>")
    line = L.summary_label(record, limit=20, publisher=A16Z)
    assert line is not None and line.endswith("…") and L.PUBLISHED_BY not in line


def test_split_publisher_takes_the_line_apart() -> None:
    assert L.split_publisher("Copyright: © 2024 · Published by X Media") == (
        "Copyright: © 2024",
        "X Media",
    )
    assert L.split_publisher("Copyright: (C) BBC 2026") == ("Copyright: (C) BBC 2026", None)
    assert L.split_publisher(None) == (None, None)


@pytest.mark.parametrize(
    ("authors", "expected"),
    [
        (["podcasts@x.org", " X Media "], "X Media"),
        (["X Media", "Owner Name"], "X Media"),
        (None, None),
        ([], None),
        (["", "  "], None),
    ],
)
def test_the_publisher_is_the_first_name_in_feed_authors_not_an_email(
    authors: list[str] | None, expected: str | None
) -> None:
    """``feed_authors`` is RSS ``<author>`` (an email by RSS 2.0), then ``itunes:author``, then
    the ``itunes:owner`` name (rss/parser.py)."""
    assert L.publisher_name(authors) == expected


def test_the_publisher_never_enters_the_record() -> None:
    record = _record("<copyright>All rights reserved</copyright>")
    before = record.model_dump()
    L.summary_label(record, publisher=A16Z)
    assert record.model_dump() == before
    assert all(A16Z not in d.raw for d in record.declarations)
