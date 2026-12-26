"""Batch 4 item A6: an insight whose year its shown quotes contradict is served with
``date_unverified``; every other insight is served with it false. Read-time only."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest
from sqlalchemy import insert
from sqlalchemy.engine import Connection

from podcast_scraper import insight_dates
from podcast_scraper.db import intents
from podcast_scraper.db.artifacts_from_rows import gi_insight_node
from podcast_scraper.db.schema import evidence, insight_support
from podcast_scraper.db.viewer import Viewer
from tests.unit.podcast_scraper.db.test_db_corpus import (  # noqa: F401
    _document,
    _item,
    _source,
    conn,
    url,
)
from tests.unit.podcast_scraper.db.test_db_intents import _insight


def _quote(
    conn: Connection,  # noqa: F811
    item: int,
    doc: int,
    n: str,
    insight: int,
    ord_: int,
    *,
    text: str,
) -> None:
    """``test_db_intents._quote`` with the quote's text given."""
    evidence_id = conn.execute(
        insert(evidence)
        .values(
            natural_id=f"quote:{n}",
            item_id=item,
            document_id=doc,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=len(text),
            text=text,
        )
        .returning(evidence.c.evidence_id)
    ).scalar_one()
    conn.execute(
        insert(insight_support).values(insight_id=insight, evidence_id=evidence_id, ord=ord_)
    )


PUBLISHED = datetime(2023, 6, 1, tzinfo=timezone.utc)


def _one(
    conn: Connection, quote_texts: list[str], *, published_at: Any = PUBLISHED  # noqa: F811
) -> list[Any]:
    source = _source(conn)
    item = _item(conn, source, "1", served=1, published_at=published_at)
    doc = _document(conn, item)
    insight = _insight(conn, item, doc, "a", 1, text="In 2019 the company doubled its revenue.")
    for n, text in enumerate(quote_texts, 1):
        _quote(conn, item, doc, f"q{n}", insight, n, text=text)
    return intents.item_insights(conn, [item], viewer=Viewer.ADMIN)


def test_a_year_contradicted_by_a_relative_phrase_is_flagged(
    conn: Connection,  # noqa: F811
) -> None:
    (row,) = _one(conn, ["Last year we doubled our revenue."])
    assert row["date_unverified"] is True
    conn.rollback()


def test_a_year_present_in_a_quote_is_not_flagged(conn: Connection) -> None:  # noqa: F811
    (row,) = _one(conn, ["Last year we doubled.", "That was back in 2019, really."])
    assert row["date_unverified"] is False
    conn.rollback()


def test_an_insight_with_no_published_at_is_not_flagged(conn: Connection) -> None:  # noqa: F811
    (row,) = _one(conn, ["Last year we doubled our revenue."], published_at=None)
    assert row["date_unverified"] is False
    conn.rollback()


def test_an_unflagged_insight_serves_false_not_nothing(conn: Connection) -> None:  # noqa: F811
    (row,) = _one(conn, ["We doubled our revenue."])
    assert "date_unverified" in row and row["date_unverified"] is False
    conn.rollback()


def test_the_flag_is_the_only_field_that_changes(
    conn: Connection, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    """The rows with the flag, less the flag, equal the rows the flag code never touched."""
    flagged = _one(conn, ["Last year we doubled our revenue."])
    item = flagged[0]["item_id"]
    monkeypatch.setattr(intents, "_flag_dates", lambda rows, _published: rows)
    plain = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    assert [{k: v for k, v in r.items() if k != "date_unverified"} for r in flagged] == plain
    conn.rollback()


def test_the_shown_quotes_are_what_the_flag_reads(conn: Connection) -> None:  # noqa: F811
    """A quote the reader is not shown (here, on a superseded document) that names the year does
    not clear the flag."""
    source = _source(conn)
    item = _item(conn, source, "1", served=1, published_at=PUBLISHED)
    old = _document(conn, item)
    doc = _document(conn, item, version=2, supersedes_id=old)
    insight = _insight(conn, item, doc, "a", 1, text="In 2019 the company doubled its revenue.")
    _quote(conn, item, doc, "q1", insight, 1, text="Last year we doubled our revenue.")
    _quote(conn, item, old, "q2", insight, 2, text="Back in 2019.")
    (row,) = intents.item_insights(conn, [item], viewer=Viewer.ADMIN)
    assert [q["natural_id"] for q in row["quotes"]] == ["quote:q1"]
    assert row["date_unverified"] is True
    conn.rollback()


def test_the_gi_file_from_rows_carries_the_flag_both_ways() -> None:
    base = {"natural_id": "insight:a", "text": "t", "grounded": True}
    assert gi_insight_node({**base, "date_unverified": True})["properties"]["date_unverified"]
    assert (
        gi_insight_node({**base, "date_unverified": False})["properties"]["date_unverified"]
        is False
    )


def test_the_flag_says_unverified_not_wrong() -> None:
    assert insight_dates.LABEL == "Date unverified"
    assert insight_dates.HELP == (
        "The year in this insight could not be matched to what the speaker said."
    )
    for text in (insight_dates.LABEL, insight_dates.HELP, insight_dates.__doc__ or ""):
        assert "wrong" not in text.lower().replace("wrongly dated", "").replace(
            "never that it is wrong", ""
        )


@pytest.mark.parametrize(
    ("text", "quotes", "published", "flagged"),
    [
        ("Sales fell in 2020.", ["Two years ago sales fell."], "2022-01-01", False),
        ("Sales fell in 2020.", ["Two years ago sales fell."], "2024-01-01", True),
        ("Sales fell in 2020.", ["In 3 years sales will fall."], "2017-05-01", False),
        ("Sales fell in 2020.", ["This past year sales fell."], "2023-01-01", True),
        ("Sales fell.", ["Last year sales fell."], "2023-01-01", False),
        ("Sales fell in 2020.", ["Sales fell."], "2023-01-01", False),
        ("In 2020 and 2021 sales fell.", ["Last year sales fell."], "2022-03-01", False),
    ],
)
def test_the_rule_is_evals_year_part(
    text: str, quotes: list[str], published: str, flagged: bool
) -> None:
    assert insight_dates.date_unverified(text, quotes, published) is flagged


def test_a_search_insight_hit_is_judged_on_its_quotes_and_publish_date() -> None:
    from podcast_scraper.search.cli_handlers import with_supporting_quotes

    def hit(quotes: list[str], publish_date: Any) -> dict[str, Any]:
        row: dict[str, Any] = {
            "text": "In 2019 the company doubled its revenue.",
            "metadata": {"doc_type": "insight", "publish_date": publish_date},
        }
        with_supporting_quotes(
            row, [{"quote_id": f"q{n}", "text": t} for n, t in enumerate(quotes)]
        )
        return row

    flagged = hit(["Last year we doubled."], "2023-06-01")
    assert flagged["date_unverified"] is True
    assert [q["quote_id"] for q in flagged["supporting_quotes"]] == ["q0"]
    assert hit(["Last year we doubled.", "In 2019."], "2023-06-01")["date_unverified"] is False
    assert hit(["Last year we doubled."], None)["date_unverified"] is False


def test_a_lifted_insight_is_judged_on_all_its_shown_quotes(conn: Connection) -> None:  # noqa: F811
    from podcast_scraper.db.schema import search_chunks, segments

    source = _source(conn)
    item = _item(conn, source, "1", served=1, published_at=PUBLISHED)
    doc = _document(conn, item)
    conn.execute(insert(segments).values(item_id=item, document_id=doc, seq=0, text="Last year."))
    conn.execute(
        insert(search_chunks).values(
            natural_id="chunk:a",
            item_id=item,
            document_id=doc,
            start_seq=0,
            start_offset=0,
            end_seq=0,
            end_offset=10,
        )
    )
    insight = _insight(conn, item, doc, "a", 1, text="In 2019 the company doubled its revenue.")
    _quote(conn, item, doc, "q1", insight, 1, text="Last year we doubled our revenue.")
    flagged = intents.transcript_lifts(conn, ["chunk:a"], viewer=Viewer.ADMIN)
    assert flagged["chunk:a"]["insight"]["date_unverified"] is True
    _quote(conn, item, doc, "q2", insight, 2, text="That was 2019.")
    cleared = intents.transcript_lifts(conn, ["chunk:a"], viewer=Viewer.ADMIN)
    assert cleared["chunk:a"]["insight"]["date_unverified"] is False
    conn.rollback()


def test_the_api_hit_and_canonical_member_carry_the_flag() -> None:
    from podcast_scraper.server.schemas import CanonicalInsightMember, SearchHitModel

    hit = SearchHitModel(doc_id="i", score=1.0, date_unverified=True)
    assert hit.model_dump()["date_unverified"] is True
    assert SearchHitModel(doc_id="t", score=1.0).date_unverified is None
    member = CanonicalInsightMember(
        natural_id="insight:a", item_natural_id="e", date_unverified=True
    )
    assert member.date_unverified is True
    assert (
        CanonicalInsightMember(natural_id="insight:b", item_natural_id="e").date_unverified is False
    )


def test_the_enrichers_gi_document_has_no_flag(conn: Connection) -> None:  # noqa: F811
    """The enrichers' input fingerprints hash ``rows_inputs.gi_doc``; a read-time flag in it would
    move every item's fingerprint and re-run enrichment over the corpus. ``gi_doc`` is
    ``gi_from_rows(shown_only=False)``, built from these rows by ``gi_insight_node``, which writes
    only the keys a row has."""
    (row,) = _one(conn, ["Last year we doubled our revenue."])
    assert row["date_unverified"] is True
    enrichers = intents.item_insights(conn, [row["item_id"]], viewer=Viewer.ADMIN, shown_only=False)
    assert "date_unverified" not in enrichers[0]
    assert "date_unverified" not in gi_insight_node(enrichers[0])["properties"]
    conn.rollback()
