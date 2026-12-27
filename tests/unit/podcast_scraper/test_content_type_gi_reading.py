"""A content type names the parts GI reads and its own insight ceiling (Common #220); neither
set reads as before, and a declaration GI could not follow is refused when the type is built."""

from __future__ import annotations

from typing import Any

import pytest

from podcast_scraper import content_types as ct
from tests._sample_content_type import APPENDIX, memo_type, PRIMARY


def test_neither_set_is_todays_reading() -> None:
    memo = memo_type()
    assert (memo.gi_reads, memo.gi_max_insights) == (None, None)
    podcast = ct.content_type(ct.PODCAST_EPISODE)
    assert (podcast.gi_reads, podcast.gi_max_insights) == (None, None)


def test_a_type_names_its_parts_in_order_and_its_ceiling() -> None:
    memo = memo_type(gi_reads=(APPENDIX, PRIMARY), gi_max_insights=80)
    assert (memo.gi_reads, memo.gi_max_insights) == ((APPENDIX, PRIMARY), 80)


@pytest.mark.parametrize(
    "fields",
    [
        {"gi_reads": ()},
        {"gi_reads": (PRIMARY, PRIMARY)},
        {"gi_reads": ("exhibit",)},
        {"gi_max_insights": 0},
        {"gi_max_insights": True},
    ],
    ids=["no-kind", "kind-twice", "undeclared-kind", "ceiling-zero", "ceiling-bool"],
)
def test_a_reading_gi_could_not_follow_is_refused(fields: Any) -> None:
    with pytest.raises(ct.RegistryError, match="gi_"):
        memo_type(**fields)
