"""A text evidence row says where in its document it falls (#2829, ADR-178, corpus_0043): an
optional section and page, read back on the quote; podcast and news quotes keep the keys they had.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import artifacts_from_rows as afr, intents
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight, _quote


def _quotes(conn: Connection, **located: Any) -> dict[str, dict]:  # noqa: F811
    """Quote "plain" with no location and quote "located" with ``located``, on one insight, read
    by :func:`intents.item_insights` (``quote_fields`` passed through when given)."""
    fields = located.pop("quote_fields", None)
    item = _item(conn, _source(conn), "1", served=1)
    doc = _document(conn, item)
    insight = _insight(conn, item, doc, "a", 1)
    _quote(conn, item, doc, "plain", insight, 0)
    _quote(conn, item, doc, "located", insight, 1, **located)
    (row,) = intents.item_insights(conn, [item], viewer=Viewer.ADMIN, quote_fields=fields)
    return {q["natural_id"].removeprefix("quote:"): q for q in row["quotes"]}


def test_a_report_quote_stores_and_reads_back_its_section_and_page(
    conn: Connection,  # noqa: F811
) -> None:
    got = _quotes(conn, section="Item 1A", page=12)
    assert (got["located"]["section"], got["located"]["page"]) == ("Item 1A", 12)
    assert set(got["located"]) - set(got["plain"]) == {"section", "page"}


def test_a_quote_with_neither_has_neither_key(conn: Connection) -> None:  # noqa: F811
    got = _quotes(conn)
    assert not {"section", "page"} & set(got["plain"])
    assert set(got["located"]) == set(got["plain"])


def test_a_quote_with_a_section_and_no_page_packs_only_the_section(
    conn: Connection,  # noqa: F811
) -> None:
    got = _quotes(conn, section="Item 7")
    assert set(got["located"]) - set(got["plain"]) == {"section"}


#: The fields item_insights reads itself, so any narrowed list keeps them.
_READ_HERE = ("natural_id", "translated_from", "speaker_natural_id", "speaker", "text")


@pytest.mark.parametrize(
    "fields, added",
    [(_READ_HERE, set()), (_READ_HERE + ("page",), {"page"})],
    ids=["not-named", "page-named"],
)
def test_a_narrowed_field_list_packs_the_location_only_when_named(
    conn: Connection, fields: tuple, added: set  # noqa: F811
) -> None:
    got = _quotes(conn, section="Item 1A", page=3, quote_fields=fields)
    assert set(got["located"]) - set(got["plain"]) == added


def test_a_page_below_one_is_refused(conn: Connection) -> None:  # noqa: F811
    with pytest.raises(IntegrityError, match="evidence_page_check"):
        _quotes(conn, page=0)


def test_the_gi_graph_from_rows_carries_a_quotes_section_and_page() -> None:
    row = {
        "item_id": 7,
        "natural_id": "insight:a",
        "text": "a claim",
        "insight_type": "claim",
        "quotes": [
            {"natural_id": "quote:a", "text": "a quote", "section": "Item 1A", "page": 12},
            {"natural_id": "quote:b", "text": "b quote"},
        ],
        "mentions": [],
    }
    item = type(
        "Item",
        (),
        dict(
            item_id=7,
            natural_id="filings:1",
            title="A filing",
            content_type="test_filing",
            published_at=None,
            duration_s=None,
            raw_feed_id=None,
        ),
    )
    doc = afr._gi_artifact(item, [row])
    props = {n["id"]: n["properties"] for n in doc["nodes"] if n["type"] == "Quote"}
    assert props == {
        "quote:a": {"text": "a quote", "section": "Item 1A", "page": 12},
        "quote:b": {"text": "b quote"},
    }
