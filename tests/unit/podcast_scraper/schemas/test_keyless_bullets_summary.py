"""A summary object whose bullets lost their ``"bullets": [`` key is a failed summary.

The production shape (In Moscow's Shadows 274, ``Buzzsprout-20227990``, stored 2026-12-07; batch 3
Workbench walk finding 3): ``{"title": ..., "bullet", "bullet", ... "cut off "]}``. The strict
contract guard looked for a ``"bullets"`` key, so it let this through, and the text heuristics
stored the whole raw object as the episode's only bullet, summary text and short summary.
"""

from __future__ import annotations

import pytest

from podcast_scraper.schemas.summary_schema import parse_summary_output

pytestmark = [pytest.mark.unit]

# The stored payload's head and tail, verbatim (the middle bullets have the same shape).
KEYLESS = (
    '{\n"title": "Stalin Miniseries and the Macron-Burnham ",\n'
    '"This disinformation campaign appears to serve multiple purposes: reinforcing domestic '
    'narratives of Western hostility, preparing for potential Baltic escalation.",\n'
    '"The series reinforces the cult of personality around a single ruler.",\n'
    '"Ultimately, both the fake "\n]\n}'
)


def test_a_title_object_whose_bullets_lost_their_key_fails_instead_of_storing_raw_json():
    result = parse_summary_output(KEYLESS, provider=None, episode_title=None)
    assert not result.success
    assert result.schema is None, "no schema means no raw-JSON bullet can be stored"


def test_a_valid_title_and_bullets_object_still_parses():
    result = parse_summary_output(
        '{"title": "T", "bullets": ["One point.", "Two points."]}',
        provider=None,
        episode_title=None,
    )
    assert result.success and result.schema is not None
    assert result.schema.bullets == ["One point.", "Two points."]


def test_prose_that_does_not_open_an_object_still_takes_the_heuristics():
    prose = "The episode covers three things.\n- First, the series.\n- Second, the reaction."
    result = parse_summary_output(prose, provider=None, episode_title=None)
    assert result.schema is not None
    assert not any(b.lstrip().startswith("{") for b in result.schema.bullets)
