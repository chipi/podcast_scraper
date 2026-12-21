"""Batch 3 item 30: the three shapes of the 15 stored summary replies the parser refused.

Langfuse ``summarization`` replies on prod from 2026-10-15 to 2026-12-11 (database's
``docs/wip/item30-unparsed-replies-20261212.md``); the payloads below are synthetic, in the stored
shapes, with no reply text:

- A (8 items): a bullet's closing quote is missing; a newline and then ``]`` (7 items, the last
  bullet) or the next bullet's ``"`` (1 item, four middle bullets without the quote and the comma)
  follow its last word.
- B (6 items): a complete object, then ``\\n\\n{...}`` (a second summary, 4 items), ``\\n\\n---``
  (1) or a stray ``}`` (1).
- C (1 item): the closing quote is on the next line, so the string holds a raw newline.

None of them is cut short: the bullet's end and the document's closing brackets are in the reply.
So unlike #1878's truncation, no repair here makes up text, and the summary stays ``valid``.
"""

from __future__ import annotations

import pytest

from podcast_scraper.schemas.summary_schema import parse_summary_output

pytestmark = pytest.mark.unit

_FULL = ["First point here.", "Second point here.", "Third point here."]


def _bullets(*items: str) -> str:
    return ",\n    ".join(items)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            '{\n  "title": "T",\n  "bullets": [\n    '
            + _bullets('"First point here."', '"Second point here."', '"Third point here.')
            + "\n  ]\n}",
            id="A-last-bullet",
        ),
        pytest.param(
            '{\n  "title": "T",\n  "bullets": [\n    "First point here.\n    "Second point here.'
            '\n    "Third point here."\n  ]\n}',
            id="A-middle-bullets",
        ),
        pytest.param(
            '{"title": "T", "bullets": ["First point here.", "Second point here.", '
            '"Third point here."]}\n\n{"title": "U", "bullets": ["Another summary."]}',
            id="B-second-object",
        ),
        pytest.param(
            '{"title": "T", "bullets": ["First point here.", "Second point here.", '
            '"Third point here."]}\n\n---',
            id="B-rule-after",
        ),
        pytest.param(
            '{"title": "T", "bullets": ["First point here.", "Second point here.", '
            '"Third point here."]}}',
            id="B-stray-brace",
        ),
        pytest.param(
            '{\n  "title": "T",\n  "bullets": [\n    '
            + _bullets('"First point here."', '"Second point here."', '"Third point here.\n"')
            + "\n  ]\n}",
            id="C-raw-newline",
        ),
    ],
)
def test_a_stored_shape_parses_to_its_bullets_and_stays_valid(payload: str) -> None:
    result = parse_summary_output(payload, provider=None)
    assert result.success and result.schema is not None
    assert result.schema.title == "T"
    assert result.schema.bullets == _FULL
    assert result.schema.status == "valid"
    assert result.repair_attempted


def test_a_reply_cut_inside_its_last_bullet_is_still_degraded() -> None:
    """#1878's policy holds: the text stops inside a string, so its end is made up."""
    result = parse_summary_output('{"title": "T", "bullets": ["One.", "Two is cut', None)
    assert result.success and result.schema is not None
    assert result.schema.status == "degraded"


def test_an_unclosed_string_with_more_words_after_the_newline_is_not_closed() -> None:
    """A newline followed by words, not by ``]`` or a bullet's opening quote, is not this shape."""
    payload = '{"title": "T", "bullets": ["One.", "Two\nand more words here"]}'
    result = parse_summary_output(payload, None)
    assert result.schema is None or result.schema.bullets != ["One.", "Two"]


def test_valid_json_is_untouched() -> None:
    result = parse_summary_output('{"title": "T", "bullets": ["One.", "Two."]}', None)
    assert result.schema is not None and result.schema.bullets == ["One.", "Two."]
    assert not result.repair_attempted
