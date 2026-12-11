"""The verdicts of batch 3 item 8's acceptance table (scripts/tools/licence_acceptance_table.py).

Each case is a show's stored channel record from the rehearsal DB (2026-12-11) and the line
``summary_label`` gives it; the verdict is what the operator's table reports for that show.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

from podcast_scraper.rss.licence import summary_label

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "tools" / "licence_acceptance_table.py"


@pytest.fixture(scope="module")
def table() -> Any:
    spec = importlib.util.spec_from_file_location("licence_acceptance_table_under_test", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _record(*decls: tuple[str, str, str | None]) -> dict[str, Any]:
    return {
        "status": "declared" if decls else "no_explicit_licence_found",
        "conflicts": [],
        "documents_for_review": [],
        "retrieved_at": "2026-11-22T04:09:31+00:00",
        "source_feed_url": "https://example.test/feed",
        "declarations": [
            {
                "asset_scope": "unspecified",
                "known": None,
                "level": "channel",
                "mechanism": mechanism,
                "notes": [],
                "raw": raw,
                "url": url,
            }
            for mechanism, raw, url in decls
        ],
    }


@pytest.mark.parametrize(
    ("decls", "expected"),
    [
        ([("rss_copyright", "(C) BBC 2026", None)], "right (copyright)"),
        ([("rss_copyright", "Gergely Orosz", None)], "right (copyright)"),
        (
            [("rss_copyright", "Copyright © 2023 by The Atlantic Monthly Group. 313699", None)],
            "right (copyright)",
        ),
        ([("rss_copyright", "© 2024", None)], "unclear (no holder)"),
        ([("rss_copyright", "Copyright 2015 . All rights reserved.", None)], "unclear (no holder)"),
        (
            [("rss_copyright", "All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9", None)],
            "unclear (no holder)",
        ),
        ([("rss_copyright", "467016", None)], "nothing declared"),
        ([("rss_copyright", "", None)], "nothing declared"),
        ([], "nothing declared"),
        (
            [
                ("rss_copyright", "ncbethebest1tv2024", None),
                ("podcast_license", "ncbethebest1tv2024", None),
            ],
            "nothing declared",
        ),
    ],
)
def test_each_shape_on_rehearsal_gets_its_verdict(
    table: Any, decls: list[tuple[str, str, str | None]], expected: str
) -> None:
    record = _record(*decls)
    assert table.verdict(summary_label(record), record) == expected


def test_an_identifier_or_a_cut_line_is_wrong(table: Any) -> None:
    record = _record(("rss_copyright", "Example Media", None))
    assert table.verdict("Copyright: Example Media 467016", record) == "wrong (identifier shown)"
    assert table.verdict("Copyright: Example Media and its terms are…", record) == "wrong (cut)"
    assert table.verdict(None, record) == "wrong (no line)"


def test_no_licence_declared_over_a_real_notice_is_wrong(table: Any) -> None:
    record = _record(("rss_copyright", "(C) BBC 2026", None))
    assert table.verdict("No licence declared", record) == "wrong (a declaration dropped)"


def test_a_no_holder_line_with_its_publisher_stays_unclear(table: Any) -> None:
    """The publisher is our reading of ``itunes:author``, not the feed naming its holder."""
    record = _record(("rss_copyright", "All rights reserved", None))
    line = summary_label(record, publisher="Andreessen Horowitz")
    assert line == "Copyright: All rights reserved · Published by Andreessen Horowitz"
    assert table.verdict(line, record) == "unclear (no holder)"


def test_the_table_uses_the_shared_rule(table: Any) -> None:
    assert not hasattr(table, "_NO_HOLDER")


def test_the_worst_verdict_of_a_show_wins(table: Any) -> None:
    assert table._worst(["right (copyright)", "unclear (no holder)"]) == "unclear (no holder)"
    assert table._worst(["nothing declared", "wrong (cut)", "right (licence)"]) == "wrong (cut)"
