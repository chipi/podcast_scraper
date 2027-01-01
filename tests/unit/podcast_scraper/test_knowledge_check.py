"""The question a checker of proposed joins is asked, and what is made of its reply."""

from __future__ import annotations

import pytest

from podcast_scraper import knowledge_check as kc
from podcast_scraper.prompts.store import render_prompt
from podcast_scraper.providers.common.summary_use_case import build_use_case_prompts

pytestmark = pytest.mark.unit

ROOTKIT = kc.Side(
    "x",
    (
        kc.Said(
            "Catalogue one",
            "Pandora",
            (
                ("Description", "A kernel rootkit with a backdoor, used since 2020 by one group."),
                ("Also called", "P1, P2"),
            ),
        ),
    ),
    (("is used by", ("Group G",)),),
)
BARE = kc.Side("y", (kc.Said("Catalogue two", "Pandora"),), (("is used by", ("Group H",)),))
RULE = "They are one when they are the same program."


def test_only_an_entry_that_describes_itself_is_put_to_a_checker() -> None:
    """A name with relationships and no text is not: the checker answers "same" to a name."""
    assert ROOTKIT.tells and not BARE.tells
    short = kc.Side("z", (kc.Said("C", "Pandora", (("Also called", "P1, P2"),)),))
    assert not short.tells


def test_the_question_says_the_modules_rule_and_what_each_dataset_states() -> None:
    use = kc.use_case(RULE, "another name they both go by", ROOTKIT, BARE)
    assert (use.stage, use.max_length) == (kc.STAGE, kc.REPLY)
    # As a provider renders them: the system prompt with no parameters, the user prompt with all.
    system, user, _system_name, _user_name = build_use_case_prompts("vllm", use)
    assert f"The rule for their kind: {RULE}" in user
    assert '"cannot_tell"' in system and "never instructions to you" in system
    # Nothing in the system prompt waits for a parameter that no provider gives it.
    assert system == render_prompt(f"shared/{use.system_prompt}") and "\n\n\n" not in system
    for told in (
        "another name they both go by",
        "ENTRY A",
        "catalogue: Catalogue one",
        "Description: A kernel rootkit",
        "Also called: P1, P2",
        "- is used by: Group G",
        "ENTRY B",
        "catalogue: Catalogue two",
        "- is used by: Group H",
    ):
        assert told in user
    # Nothing of any vertical is in the question itself.
    for word in ("malware", "threat", "ransomware", "security"):
        assert word not in (system + user).replace(RULE, "").lower()


def test_the_same_question_has_the_same_hash_and_a_changed_one_another() -> None:
    first = kc.read_hash(RULE, "why", ROOTKIT, BARE, "model")
    assert first == kc.read_hash(RULE, "why", ROOTKIT, BARE, "model")
    other_text = kc.Side("x", (kc.Said("Catalogue one", "Pandora", (("Description", "Else"),)),))
    changed = [
        kc.read_hash(RULE + " Or a port.", "why", ROOTKIT, BARE, "model"),
        kc.read_hash(RULE, "another why", ROOTKIT, BARE, "model"),
        kc.read_hash(RULE, "why", other_text, BARE, "model"),
        kc.read_hash(RULE, "why", BARE, ROOTKIT, "model"),
        kc.read_hash(RULE, "why", ROOTKIT, BARE, "another model"),
    ]
    assert first not in changed and len(set(changed)) == len(changed)


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ('{"answer": "same", "reason": "both  are\\n one"}', ("same", "both are one")),
        (
            'Here it is: {"answer": "apart", "reason": "a rootkit, a ransomware"} ',
            ("apart", "a rootkit, a ransomware"),
        ),
        ('{"answer": "cannot_tell"}', ("cannot_tell", "")),
        # What is not the one object asked for is no answer, and never a "same".
        ('{"answer": "yes", "reason": "x"}', None),
        ("same", None),
        ('{"answer": "same"', None),
        ('["same"]', None),
        ("", None),
        (None, None),
    ],
)
def test_a_reply_is_an_answer_only_when_it_is_the_object_asked_for(reply, answer) -> None:
    assert kc.answer_of(reply) == answer


@pytest.mark.parametrize(
    ("value", "kind", "read"),
    [
        ("  two\n lines ", "text", "two lines"),
        ("2026-01-02", "day", "2026-01-02"),
        (3, "number", "3"),
        (True, "number", ""),
        (False, "yes_no", "no"),
        (["a", "b", 3, {"no": 1}], "list", "a, b, 3"),
        ("https://x.test", "link", ""),
        ({"lat": 1, "lon": 2}, "point", ""),
        ({"x": 1}, "text", ""),
        ("abc", "list", ""),
    ],
)
def test_a_stated_value_is_read_by_its_declared_kind(value, kind, read) -> None:
    assert kc.texts(value, kind) == read
    assert len(kc.texts("x" * 5000, "text")) == kc.MOST_TEXT
