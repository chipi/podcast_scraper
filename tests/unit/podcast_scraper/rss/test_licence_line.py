"""The one licence line a listener reads, and the record it is read from (batch 3 item 8).

Every case is a show's feed as it was on 2026-12-10 (docs/wip item 8 table): a copyright holder
read as a licence (F1), a platform identifier read as one (F2), an empty ``<copyright>`` counted as
a declaration (F3), a name in ``<podcast:license>`` leading the line (F4), terms cut before their
point (F5), and a show-note credit taken as the episode's licence (F6).
"""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest
from defusedxml.ElementTree import fromstring as safe_fromstring

from podcast_scraper.rss import licence as L

pytestmark = pytest.mark.unit

BASE = "https://example.com/feed.xml"
P = "xmlns:podcast='https://podcastindex.org/namespace/1.0'"


def _channel(inner: str, ns: str = "") -> ET.Element:
    xml = f"<rss version='2.0' {ns}><channel><title>T</title>{inner}</channel></rss>"
    channel: ET.Element | None = safe_fromstring(xml).find("channel")
    assert channel is not None
    return channel


def _line(inner: str, ns: str = "") -> str | None:
    return L.summary_label(L.channel_licence(_channel(inner, ns), BASE))


def test_f1_a_holder_reads_as_a_copyright_not_a_licence() -> None:
    """Curious Cases (BBC) and The Curiosity Shop: the holder or a bare year."""
    assert _line("<copyright>(C) BBC 2026</copyright>") == "Copyright: (C) BBC 2026"
    assert _line("<copyright>© 2024</copyright>") == "Copyright: © 2024"


def test_f1_a_notice_that_says_copyright_is_not_prefixed_twice() -> None:
    """How to Touch Grass (The Atlantic), with its trailing platform number set aside (F2), and No
    Priors, whose notice says it after the sign."""
    assert (
        _line("<copyright>© Copyright 2023 Conviction. All Rights Reserved.</copyright>")
        == "© Copyright 2023 Conviction. All Rights Reserved."
    )
    assert (
        _line(
            "<copyright>Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699"
            "</copyright>"
        )
        == "Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved."
    )


@pytest.mark.parametrize(
    "value",
    [
        "467016",  # NN/G UX Podcast
        "087667",  # Capitalisn't
        "767045",  # Past Present Future
        "3bb79d20-ed7d-11f1-94ab-6786dd6e08e5",  # ZOE Science & Nutrition
        "ab8b0190-9b0d-11f1-82a1-a16b4966728c",  # How I Write
        "ncbethebest1tv2024",  # Made In Africa Podcasts (Player's rule until now)
    ],
)
def test_f2_an_identifier_alone_declares_nothing(value: str) -> None:
    assert _line(f"<copyright>{value}</copyright>") == L.NO_LICENCE_LABEL


def test_f2_an_identifier_after_a_notice_is_set_aside() -> None:
    """NVIDIA AI Podcast."""
    assert (
        _line("<copyright>All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9</copyright>")
        == "Copyright: All rights reserved"
    )


def test_f2_a_year_is_not_an_identifier() -> None:
    """The Daily's "2020-2021" and a four-digit year stay: they are part of the notice."""
    assert _line("<copyright>© 2020-2021 Example Media</copyright>") == (
        "Copyright: © 2020-2021 Example Media"
    )


def test_f3_an_empty_copyright_is_not_a_declaration() -> None:
    """Empire, Conversations with Tyler, Invest Like the Best, Macro Musings, Ideas of India."""
    rec = L.channel_licence(_channel("<copyright></copyright>"), BASE)
    assert rec.status == "declared"  # as stored on prod: read time decides, no row changes
    eff = L.effective_record(rec)
    assert eff is not None
    assert eff.status == "no_explicit_licence_found" and eff.declarations == []
    assert L.summary_label(rec) == L.NO_LICENCE_LABEL


def test_f3_a_stored_record_is_read_as_a_dict_too() -> None:
    stored = L.channel_licence(_channel("<copyright>  </copyright>"), BASE).model_dump()
    eff = L.effective_record(stored)
    assert eff is not None and eff.status == "no_explicit_licence_found"
    assert L.effective_record(None) is None


def test_f4_a_name_in_podcast_license_is_not_a_licence() -> None:
    """Disrupting Japan: the same name in <copyright> and <podcast:license>, no url."""
    rec = L.channel_licence(
        _channel(
            "<copyright>Tim Romero</copyright><podcast:license>Tim Romero</podcast:license>", P
        ),
        BASE,
    )
    lic = next(d for d in rec.declarations if d.mechanism == "podcast_license")
    assert lic.notes == ["a name, not a licence (no url, not a known licence identifier)"]
    assert L.summary_label(rec) == "Copyright: Tim Romero"


def test_f4_a_name_alone_declares_no_licence() -> None:
    assert _line("<podcast:license>Africa Tech Summit</podcast:license>", P) == L.NO_LICENCE_LABEL


def test_f4_a_custom_licence_with_a_url_still_leads() -> None:
    line = _line(
        "<podcast:license url='https://example.com/licence'>Example Licence 1</podcast:license>", P
    )
    assert line == "Example Licence 1"


def test_f5_terms_are_named_not_cut() -> None:
    """Odd Lots (iHeartMedia) and Hard Fork (The New York Times): the holder, then where the terms
    are, never a sentence cut before its point."""
    odd_lots = (
        "2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining "
        "or computational analysis including as training material for artificial intelligence "
        "systems is strictly prohibited without express written consent from iHeartMedia"
    )
    hard_fork = (
        "© 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for "
        "personal use in a news reader or as part of a non-commercial blog, subject to your "
        "agreement to our Terms of Service."
    )
    assert _line(f"<copyright>{odd_lots}</copyright>") == (
        "Copyright: 2026 iHeartMedia, Inc. — terms in the feed"
    )
    assert _line(f"<copyright>{hard_fork}</copyright>") == (
        "Copyright: © 2022 THE NEW YORK TIMES COMPANY — terms in the feed"
    )


def test_f5_a_known_licence_still_names_itself() -> None:
    assert _line("<podcast:license>cc-by-sa-4.0</podcast:license>", P) == "CC BY-SA 4.0"


CREDIT = (
    "Music: Apache Force by Little Glass Men available under an Attribution Creative Commons "
    "License There are thousands of big ideas to discover at IAI."
)


def _item(notes: str, extra: str = "") -> ET.Element:
    xml = (
        f"<rss {P}><channel><title>T</title><copyright>X</copyright><item><title>E</title>"
        f"<description><![CDATA[{notes}]]></description>{extra}</item></channel></rss>"
    )
    channel: ET.Element | None = safe_fromstring(xml).find("channel")
    assert channel is not None
    item = channel.find("item")
    assert item is not None
    return item


def test_f6_show_notes_never_make_an_episode_licence() -> None:
    """Philosophy For Our Times: a music credit read as the episode's licence."""
    rec = L.episode_licence(_item(CREDIT), BASE)
    assert rec.status == "no_explicit_licence_found" and rec.declarations == []


def test_f6_an_episode_tag_still_declares() -> None:
    rec = L.episode_licence(_item(CREDIT, "<podcast:license>cc-by-4.0</podcast:license>"), BASE)
    assert [d.mechanism for d in rec.declarations] == ["podcast_license"]


def test_f6_a_stored_show_note_notice_is_not_the_episode_licence() -> None:
    """The record prod stores for that episode, written before F6: read as declaring nothing."""
    stored = {
        "status": "declared",
        "declarations": [
            {"level": "episode", "mechanism": "notice", "raw": CREDIT, "asset_scope": "unspecified"}
        ],
    }
    eff = L.effective_record(stored)
    assert eff is not None and eff.status == "no_explicit_licence_found"
    assert L.summary_label(stored) == L.NO_LICENCE_LABEL


def test_a_channel_notice_in_the_description_is_kept() -> None:
    """F6 is about show notes: a show's own description notice still counts."""
    rec = L.channel_licence(
        _channel(
            "<description>This podcast is licensed under a Creative Commons licence.</description>"
        ),
        BASE,
    )
    assert L.effective_record(rec).status == "declared"  # type: ignore[union-attr]
