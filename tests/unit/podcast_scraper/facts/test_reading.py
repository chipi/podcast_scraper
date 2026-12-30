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
