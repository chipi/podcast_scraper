"""A backslash the model wrote as text no longer costs the item its summary.

Prod nightly 2026-12-23 04:16Z (VictoriaLogs trace 272072cdd6fde0382659a30e24bd1fd3): a news
article about TLA+ lost its summary after the ADR-148 re-roll with "Structured summary JSON was
incomplete or invalid". The logged head and tail parse; the 1,100 unlogged middle characters are
where the fault was. A single backslash before a character that is no JSON escape (TLA+ writes
``\\in``, ``\\A``, ``\\E``, ``/\\``, ``\\/``) makes the whole reply invalid JSON, and the parser
refused it. The payloads here are synthetic, of the logged shape.
"""

from __future__ import annotations

import json

import pytest

from podcast_scraper.schemas.summary_schema import parse_summary_output

pytestmark = pytest.mark.unit

#: The JSON escape for e-acute, six characters; built from chr so no tool decodes it on the way in.
U_E9 = chr(92) + "u00e9"
ACCENT = chr(0xE9)


def _reply(bullet: str) -> str:
    # As the model writes it: the backslashes below are the reply's own characters.
    return (
        '{\n  "title": "Specifying systems with TLA+",\n  "bullets": [\n'
        '    "The operator F -+-> G defines a guarantee that holds while the environment does.",\n'
        f'    "{bullet}",\n'
        '    "The last bullet closes on model checking."\n  ]\n}'
    )


@pytest.mark.parametrize(
    ("written", "read"),
    [
        (r"Membership is written x \in S.", r"Membership is written x \in S."),
        (r"Universal quantification is \A x : P(x).", r"Universal quantification is \A x : P(x)."),
        (
            r"Existential quantification is \E x : P(x).",
            r"Existential quantification is \E x : P(x).",
        ),
        (
            r"Conjunction is P /\ Q and disjunction P \/ Q.",
            "Conjunction is P /\\ Q and disjunction P / Q.",
        ),
        (
            r"A \user escape that is no unicode escape.",
            r"A \user escape that is no unicode escape.",
        ),
        (r"The model wrote it\'s and kept going.", "The model wrote it's and kept going."),
    ],
)
def test_a_stray_backslash_is_read_as_text(written: str, read: str) -> None:
    reply = _reply(written)
    with pytest.raises(json.JSONDecodeError, match=r"Invalid .*escape"):
        json.loads(reply)
    result = parse_summary_output(reply, provider=None)
    assert result.success and result.schema is not None
    assert result.schema.bullets[1] == read
    assert result.schema.status == "valid"
    assert result.repair_attempted


@pytest.mark.parametrize(
    ("written", "read"),
    [
        (
            r"An escaped backslash \\in stays one backslash.",
            r"An escaped backslash \in stays one backslash.",
        ),
        (r"A quoted \"term\" stays quoted.", 'A quoted "term" stays quoted.'),
        ("An accent " + U_E9 + " stays an accent.", "An accent " + ACCENT + " stays an accent."),
        (r"A slash \/ stays a slash.", "A slash / stays a slash."),
    ],
)
def test_valid_escapes_read_as_before(written: str, read: str) -> None:
    result = parse_summary_output(_reply(written), provider=None)
    assert result.success and result.schema is not None
    assert result.schema.bullets[1] == read
    assert not result.repair_attempted


def test_the_logged_shape_parses_as_before() -> None:
    # The re-roll's logged first bullet, with the repr doubling undone: four backslashes, valid.
    bullet = r"A+ can be expressed more flexibly using \\\\EE to allow existential quantification"
    result = parse_summary_output(_reply(bullet), provider=None)
    assert result.success and result.schema is not None
    assert (
        result.schema.bullets[1]
        == r"A+ can be expressed more flexibly using \\EE to allow existential quantification"
    )
    assert not result.repair_attempted


def test_a_truncated_reply_with_a_stray_backslash_is_still_refused() -> None:
    # The repair reads escapes; it does not finish a reply the model did not finish.
    reply = _reply(r"Membership is written x \in S.")[:-30]
    result = parse_summary_output(reply, provider=None)
    assert result.schema is None or result.schema.status != "valid"


def test_valid_escapes_beside_a_stray_backslash_read_as_written() -> None:
    written = r"A \"term\" with " + U_E9 + r", a slash \/, \\\\ two, and x \in S."
    result = parse_summary_output(_reply(written), provider=None)
    assert result.success and result.schema is not None
    assert (
        result.schema.bullets[1]
        == 'A "term" with ' + ACCENT + ", a slash /, \\\\ two, and x \\in S."
    )
