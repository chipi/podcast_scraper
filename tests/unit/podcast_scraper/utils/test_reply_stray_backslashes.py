"""A backslash a model wrote as text is read as text by every parser of its reply.

Prod nightly 2026-12-23: a summary of an article about TLA+ was lost because its reply wrote the
language's operators (``\\in``, ``\\A``, ``/\\``) with one backslash, which starts no JSON escape,
so the whole reply was invalid JSON. Every parser that loads a reply as JSON reads it through
``utils.json_parsing``; these replies are synthetic, of that shape.
"""

from __future__ import annotations

import json
import logging

import pytest

from podcast_scraper.providers.common.bundle_extract_parser import parse_bundled_extract_response
from podcast_scraper.providers.common.bundle_nli_parser import parse_bundled_nli_response
from podcast_scraper.providers.common.megabundle_parser import parse_megabundle_response
from podcast_scraper.providers.guardrails.chat import check_chat_response
from podcast_scraper.providers.guardrails.exceptions import GuardrailViolation
from podcast_scraper.summarization.summary_prose import prose_fields
from podcast_scraper.utils import json_parsing
from podcast_scraper.utils.json_parsing import loads_reply, parse_llm_json, read_stray_backslashes

pytestmark = pytest.mark.unit

#: As the model writes it: one backslash before a letter or a space.
TLA = r"Membership is x \in S, and P /\ Q holds."
READ = "Membership is x \\in S, and P /\\ Q holds."


def _field(value: str) -> str:
    """A JSON string literal holding *value*'s characters as written, escapes included."""
    return f'"{value}"'


def test_the_tla_text_is_no_json() -> None:
    with pytest.raises(json.JSONDecodeError, match=r"Invalid .*escape"):
        json.loads(_field(TLA))


@pytest.mark.parametrize(
    ("written", "read", "count"),
    [
        (TLA, READ, 2),
        (r"it\'s", "it's", 1),
        (r"a \user and \u00", "a \\user and \\u00", 2),
    ],
)
def test_a_stray_backslash_in_a_string_is_read_as_text(written: str, read: str, count: int) -> None:
    text, n = read_stray_backslashes(_field(written))
    assert (json.loads(text), n) == (read, count)


@pytest.mark.parametrize(
    "value",
    [
        {"a": "x \\in S", "b": ['quote " and \\" ', "slash /", "tab\t", "é中\U0001f600"]},
        {"nested": {"deep": [1, 2.5, None, True, "\\\\'", "\\u00e9 as text"]}},
        ["\\", "\\\\", '\\"', "\b\f\n\r"],
    ],
)
def test_valid_json_comes_back_unchanged(value: object) -> None:
    for written in (json.dumps(value), json.dumps(value, ensure_ascii=False, indent=2)):
        assert read_stray_backslashes(written) == (written, 0)


def test_a_backslash_outside_a_string_is_kept_and_not_counted() -> None:
    written = '{"a": "it\\\'s"} \\x'
    assert read_stray_backslashes(written) == ('{"a": "it\'s"} \\x', 1)


@pytest.mark.parametrize(
    ("written", "read", "count"), [(TLA, READ, 2), (r"a \user", "a \\user", 1)]
)
def test_loads_reply_reads_a_stray_backslash_and_says_so(
    written: str, read: str, count: int, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=json_parsing.__name__):
        assert loads_reply('{"a": ' + _field(written) + "}") == {"a": read}
    assert f"{count} backslash(es) that start no JSON escape" in caplog.text


def test_loads_reply_reads_valid_json_as_json_loads(caplog: pytest.LogCaptureFixture) -> None:
    written = json.dumps({"a": "x \\in S", "b": "é"})
    with caplog.at_level(logging.WARNING, logger=json_parsing.__name__):
        assert loads_reply(written) == json.loads(written)
    assert caplog.text == ""


def test_loads_reply_passes_its_arguments_to_json() -> None:
    assert loads_reply('{"a": "line\nbreak \\in"}', strict=False) == {"a": "line\nbreak \\in"}


def test_a_reply_still_broken_raises_at_its_place_in_the_read_text() -> None:
    written = '{"a": ' + _field(TLA) + ', "b": nope}'
    with pytest.raises(json.JSONDecodeError) as caught:
        loads_reply(written)
    err = caught.value
    assert err.msg == "Expecting value"
    assert err.doc == read_stray_backslashes(written)[0]
    assert err.doc[err.pos :].startswith("nope")


@pytest.mark.parametrize("written", ['{"a": 1, \\x}', '{"a": 1} \\x', '{"a": "cut \\in'])
def test_a_reply_broken_elsewhere_raises_as_json_does(written: str) -> None:
    with pytest.raises(json.JSONDecodeError) as expected:
        json.loads(read_stray_backslashes(written)[0])
    with pytest.raises(json.JSONDecodeError) as caught:
        loads_reply(written)
    assert (caught.value.msg, caught.value.pos) == (expected.value.msg, expected.value.pos)


# Each parser that loads a model's reply as JSON.


def test_the_summary_prose_is_read() -> None:
    reply = '{"title": "T", "summary": ' + _field(TLA) + ', "bullets": ["a", "b", "c"]}'
    assert prose_fields(reply) == {"summary": READ}


def test_bundled_quotes_are_read() -> None:
    reply = '{"0": [' + _field(TLA) + '], "1": ["plain"]}'
    assert parse_bundled_extract_response(reply, expected_count=2) == {0: [READ], 1: ["plain"]}


def test_bundled_quotes_followed_by_more_text_are_read() -> None:
    reply = '{"0": [' + _field(TLA) + ']}\n{"0": ["again"]}'
    assert parse_bundled_extract_response(reply, expected_count=1) == {0: [READ]}


def test_bundled_nli_scores_are_read() -> None:
    reply = '{"0": 0.9, "note": ' + _field(TLA) + "}"
    assert parse_bundled_nli_response(reply, expected_count=1) == {0: 0.9}


def test_a_megabundle_is_read() -> None:
    reply = (
        '{"title": "T", "summary": '
        + _field(TLA)
        + ', "bullets": ["a", "b", "c"], "insights": [{"text": '
        + _field(TLA)
        + ', "insight_type": "claim"}], "topics": ["TLA+"], "entities": []}'
    )
    result = parse_megabundle_response(reply)
    assert result.summary == READ
    assert result.insights[0]["text"] == READ


def test_the_chat_guardrail_passes_a_reply_its_parsers_read() -> None:
    check_chat_response('{"names": [' + _field(TLA) + "]}", service="test", expect_json=True)


def test_the_chat_guardrail_still_refuses_broken_json() -> None:
    with pytest.raises(GuardrailViolation):
        check_chat_response(
            '{"names": [' + _field(TLA) + ", nope]}", service="test", expect_json=True
        )


def test_an_llm_ner_reply_is_read() -> None:
    # Nested and on several lines, so only the whole reply's reading can read it.
    reply = '{\n  "entities": [{"name": ' + _field(TLA) + "}]\n}"
    assert parse_llm_json(reply) == {"entities": [{"name": READ}]}


def test_an_llm_ner_reply_of_two_objects_is_read_from_its_first_line() -> None:
    reply = '{"entities": [{"name": ' + _field(TLA) + '}]}\n{"entities": []}'
    assert parse_llm_json(reply) == {"entities": [{"name": READ}]}


def test_an_llm_ner_reply_inside_prose_is_read_from_its_object() -> None:
    reply = 'The answer is {"entity": ' + _field(TLA) + "} as asked."
    assert parse_llm_json(reply) == {"entity": READ}
