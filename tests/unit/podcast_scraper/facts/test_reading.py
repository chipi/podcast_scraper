"""The reading of a transcript for facts (RFC-150 §1), with models that are plain functions."""

from __future__ import annotations

import json

import pytest

from podcast_scraper.facts import reading as r

pytestmark = pytest.mark.unit

BODY = (
    "SPEAKER 1: Welcome back.\n\nThe mill can\u2019t run without  river water. "
    "It is an old mill. " + "We talked about bread for a while. " * 30 + "The bakery buys its "
    "flour from the mill."
)


def _finder(facts_by_word):
    def ask(prompt):
        blocks = prompt.split("Passages:\n\n")[1].split("\n\nAnswer with")[0].split("\n\n[")
        rows = []
        for b in blocks:
            pid = b.strip().lstrip("[").split("]")[0]
            rows.append({"p": pid, "facts": [f for w, f in facts_by_word.items() if w in b]})
        return r.Reply("Here:\n" + json.dumps(rows))

    return ask


MILL = {"a": "the mill", "b": "river water", "quote": "The mill can't run without river water."}


def test_passages_hold_every_word_once_and_know_their_place():
    passages = r.cut(BODY)
    assert len(passages) == 2
    assert " ".join(p.text for p in passages) == " ".join(BODY.split())
    for p in passages:
        assert " ".join(BODY[p.start : p.end].split()) == p.text
        assert len(p.text.split()) <= r.PASSAGE_WORDS


def test_a_sentence_longer_than_a_passage_stays_whole():
    long = "word " * 300 + "end."
    assert [len(p.text.split()) for p in r.cut("Short one. " + long + " Last.")] == [2, 301, 1]
    assert r.cut("  \n ") == []


def test_a_quote_is_found_across_curly_quotes_and_spaces():
    got = r.find(BODY, "A show", _finder({"river": MILL}))
    (fact,) = got.facts
    assert BODY[fact.start : fact.end] == "The mill can\u2019t run without  river water"
    assert fact.verdict is None and got.kept == []


@pytest.mark.parametrize(
    "change, why",
    [
        ({"quote": "The mill always runs without river water."}, "quote not in the text"),
        ({"quote": "river water"}, "quote not in the text"),
        ({"a": "it"}, "no name"),
        ({"quote": None, "b": None}, "quote not in the text"),
    ],
)
def test_what_the_code_drops(change, why):
    got = r.find(BODY, "A show", _finder({"river": {**MILL, **change}}))
    assert got.facts == [] and got.counts[f"dropped: {why}"] == 1


def test_a_quote_of_another_passage_is_dropped():
    got = r.find(BODY, "A show", _finder({"flour": MILL}))
    assert got.counts["dropped: quote not in the text"] == 1


def test_a_fact_without_a_field_is_dropped_and_the_others_stay():
    ask = _finder({"river": MILL, "Welcome": {"a": "x"}})
    got = r.find(BODY, "A show", ask)
    assert len(got.facts) == 1 and got.counts["dropped: broken"] == 1


def test_an_unreadable_answer_is_asked_once_more_then_given_up():
    good, calls = _finder({"river": MILL}), []

    def once_bad(prompt):
        calls.append(prompt)
        return r.Reply("sorry") if len(calls) == 1 else good(prompt)

    assert len(r.find(BODY, "A show", once_bad).facts) == 1 and len(calls) == 2
    with pytest.raises(r.UnreadableAnswer):
        r.find(BODY, "A show", lambda _p: r.Reply("sorry"))


def test_a_passage_left_out_of_the_answer_is_not_read_as_empty():
    with pytest.raises(r.UnreadableAnswer, match="1 passages without"):
        r.find(BODY, "A show", lambda _p: r.Reply('[{"p": "p001", "facts": []}]'))


def test_the_checker_decides_what_is_kept():
    flour = {"a": "bakery", "b": "the mill", "quote": "The bakery buys its flour from the mill"}
    found = r.find(BODY, "A show", _finder({"river": MILL, "flour": flour}))

    def checker(prompt):
        assert "A show" in prompt
        right = 'Claim: "the mill" uses' in prompt
        return r.Reply(json.dumps({"verdict": "right" if right else "wrong", "why": "so"}))

    done = r.check(found, BODY, "A show", checker)
    assert [f.a for f in done.kept] == ["the mill"] and len(done.facts) == 2
    assert done.counts["checked: wrong"] == 1 and "checked: wrong" not in found.counts


def test_a_checker_without_a_verdict_ends_the_reading():
    found = r.find(BODY, "A show", _finder({"river": MILL}))
    with pytest.raises(r.UnreadableAnswer):
        r.check(found, BODY, "A show", lambda _p: r.Reply('{"verdict": "perhaps"}'))


def test_the_meter_counts_and_refuses_before_it_sends():
    sent = []

    def ask(prompt, max_tokens):
        sent.append(prompt)
        return r.Reply("ok", 1_000_000, 100_000, "claude-small-1")

    meter = r.Meter(ask, "small", usd_in=0.1, usd_out=0.5, limit_usd=0.2, max_tokens=1000)
    meter("hello")
    assert meter.spent_usd == pytest.approx(0.15)
    meter.limit_usd = 0.1504
    with pytest.raises(r.BudgetReached):
        meter("again")
    assert len(sent) == 1


def test_an_answer_from_another_model_is_refused_and_paid_for():
    meter = r.Meter(lambda _p, _m: r.Reply("ok", 1000, 0, "large-2"), "small", 1.0, 1.0, 1.0)
    with pytest.raises(r.UnreadableAnswer, match="asked small, answered by large-2"):
        meter("hello")
    assert meter.spent_usd > 0


def _careful(steps: str, *roles: str):
    """A checker that answers the steps with ``steps`` and each order's question with the letter
    of ``roles`` in turn (a word that is no role: no letter)."""
    asked: list[str] = []

    def ask(prompt):
        asked.append(prompt)
        if "VERDICT" in prompt:
            return r.Reply(f"1. so\nVERDICT: {steps}" if steps else "who knows")
        want = roles[len([p for p in asked if "ANSWER:" in p]) - 1]
        listed = [line for line in prompt.splitlines() if line[1:3] == ". "]
        text = r.prompts.ROLES.get(want, "none of them")
        letter = next((line[0] for line in listed if "the mill" in line and _same(line, text)), "")
        return r.Reply(f"It says so.\nANSWER: {letter}" if letter else "It says so.")

    return ask, asked


def _same(line: str, role: str) -> bool:
    return line[3:] == role % {"a": "the mill", "b": "river water"}


@pytest.mark.parametrize(
    "steps, roles, verdict, questions",
    [
        ("right", ("uses", "uses", "uses"), "right", 4),
        ("wrong", (), "wrong", 1),
        ("right", ("uses", "affects", "uses"), "wrong", 3),
        ("right", ("uses", "uses", "nothing"), "wrong", 4),
        ("RIGHT", ("has",), "wrong", 2),
    ],
)
def test_a_weak_checker_is_asked_step_by_step_and_then_three_times_what_it_is(
    steps, roles, verdict, questions
):
    found = r.find(BODY, "A show", _finder({"river": MILL}))
    ask, asked = _careful(steps, *roles)
    done = r.check(found, BODY, "A show", ask, careful=True)
    assert [f.verdict for f in done.facts] == [verdict] and len(asked) == questions
    assert done.counts[f"checked: {verdict}"] == 1


def test_the_roles_come_in_three_orders_that_are_the_facts_own():
    found = r.find(BODY, "A show", _finder({"river": MILL}))
    (fact,), passage = found.facts, r.cut(BODY)[0]
    orders = [r.roles_prompt(fact, passage, "A show", n)[1] for n in range(3)]
    assert len({tuple(o) for o in orders}) == 3 and all(
        set(o) == set(r.prompts.ROLES) for o in orders
    )
    assert orders == [r.roles_prompt(fact, passage, "A show", n)[1] for n in range(3)]
    prompt, order = r.roles_prompt(fact, passage, "A show", 0)
    assert f"A. {r.prompts.ROLES[order[0]] % {'a': 'the mill', 'b': 'river water'}}" in prompt
    assert "(A show)" not in prompt and "A show:" in prompt and fact.quote in prompt


def test_a_weak_checker_without_a_verdict_ends_the_reading():
    found = r.find(BODY, "A show", _finder({"river": MILL}))
    ask, asked = _careful("")
    with pytest.raises(r.UnreadableAnswer):
        r.check(found, BODY, "A show", ask, careful=True)
    assert len(asked) == 2


def test_what_a_method_that_only_proposes_kept_is_unsure():
    found = r.find(BODY, "A show", _finder({"river": MILL}))
    flour = r.Fact("p001", "a", "b", "q", 0, 1, "wrong")
    done = r.Reading([r.Fact("p001", "the mill", "river water", "q", 0, 1, "right"), flour])
    done.counts["found"] = 2
    said = done.proposed()
    assert [f.verdict for f in said.facts] == ["unsure", "wrong"] and said.kept == []
    assert said.counts == done.counts and [f.verdict for f in done.facts] == ["right", "wrong"]
    assert found.proposed().facts == found.facts


@pytest.mark.parametrize("form", ["%s", "[%s]", "Here it is:\n[%s]\nDone.", "So: %s"])
def test_one_row_alone_is_an_answer_for_one_passage(form):
    """A model asked of one passage leaves the list out about two times in three."""
    row = json.dumps({"p": "p001", "facts": [MILL]})
    one = "The mill can't run without river water."
    assert len(r.cut(one)) == 1
    got = r.find(one, "A show", lambda _p: r.Reply(form % row))
    assert [f.a for f in got.facts] == ["the mill"]
