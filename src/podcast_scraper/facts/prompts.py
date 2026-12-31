"""The words that a method asks with (RFC-149, RFC-150 §1), as they were measured.

A change here is a new method version, which has to pass its gate again. The checker's rules are
the finder's own, so the two never judge by different ones.
"""

# flake8: noqa: E501
from __future__ import annotations

_BEFORE_RULES = """\
You read passages cut from podcast transcripts: people talking, sometimes with errors of transcription. Find every place
where a speaker says, as a fact, that one thing (A) USES, RELIES ON or NEEDS another (B), or that trouble with B hurt or would
hurt A. Judge only the words of the passage, not what you know.

"""

_RULES = """\
- A and B are particular things, or particular kinds of things, that can be named: a company, a country, a group of people,
  an industry, a product, a machine, a material, a law, a place, a program. "It", "they" or "we" is allowed only if the passage
  itself says who that is: then write the name. A person's private wish or habit does not count.
- It counts when it is stated as true today or in the past. What would happen without B may be an "if".
- It does not count: a plan or promise; advice or an instruction; a guess ("maybe", "might"); a question; a joke, an
  advertisement or a sponsor's message; a price alone; the mere mention of two things together.
- Wanting is not needing. That one thing affects, raises, drives or moves another is not enough: A must use it, rely on it,
  need it, or be hurt by trouble with it.
- Watch the direction: A is the one that uses or needs.
"""

_AFTER_RULES = """\
- Name A and B in the passage's own words, as short as is clear (at most 6 words each).
- Copy the sentence, or the part of it, that says so WORD FOR WORD, at most 45 words.

Many passages hold none. Report only what the words state.
"""

GUIDE = _BEFORE_RULES + _RULES + _AFTER_RULES

ANSWER = """\

Answer with JSON only, no other text: a list with one object per passage, in the order given:
[{"p": "<passage id>", "facts": [{"a": "<A>", "b": "<B>", "quote": "<words>"}]}]
"""

CHECK = (
    """\
Below is a claim that a reader took from a passage of a podcast transcript. Is it right, by the words of the passage and these rules?

Rules:
"""
    + _RULES
    + """\
- The words quoted must carry the claim, together with what the passage says about who is meant.

Answer with JSON only: {"verdict": "right" | "wrong", "why": "<at most 12 words>"}
Say right only if the passage states it as a fact, of these two things, this way round.

"""
)

CLAIM = """\
Claim: "%s" uses, relies on or needs "%s" (or trouble with the second hurts the first).
The words it rests on: "%s"
Passage (%s):
%s
"""

#: Goes before the answer's form for a finder that is told to take its time.
CAREFUL = """
Go through every sentence of every passage before you answer. Ask of each: does it say that one thing uses, relies on or needs another, or was hurt by trouble with it? Then hold each find against the rules above and drop the weak ones.
"""

#: A weak checker's first question (``check: careful``): the claim, taken apart step by step.
STEPS = (
    """\
A reader took the claim below from a passage of a podcast transcript. Most such claims are wrong. Find out whether this one is, step by step.

Rules:
"""
    + _RULES
    + """
%s
Work in this order, one short line each:
1. WHO SAYS WHAT: say in your own words what the quoted words state.
2. A: is "%s" a thing that can be named, and does the passage say so itself?
3. B: is "%s" a thing that can be named, and is it really the thing that is used or needed?
4. LINK: do the words state that A uses, relies on or needs B? Affecting, causing, wanting, having, being or being mentioned together is not enough.
5. DIRECTION: could it be B that uses or needs A?
6. FACT: is it stated as true now or in the past, not as a plan, advice, a guess, a question or a joke?
Then the last line: VERDICT: right, only if every step holds, or VERDICT: wrong.
"""
)

#: Its second: what the second thing is to the first, as one of these, asked in several orders.
#: Only ``uses`` keeps the fact.
ROLES = {
    "uses": "%(a)s uses, relies on or needs %(b)s, or was hurt by trouble with %(b)s: the words state it as a fact, of now or of the past",
    "reverse": "the other way round: it is %(b)s that uses or needs %(a)s",
    "affects": "%(b)s only affects, causes, raises, drives or changes %(a)s: no use and no need is stated",
    "wants": "a wish, a plan, a promise, advice, a guess, a question or a joke: not a fact of now or the past",
    "has": "%(a)s has, owns, makes, sells, is, or includes %(b)s",
    "vague": "one of the two is no particular thing that can be named, or it is about one person's private life",
    "together": "the two are only mentioned together: the words do not say what %(b)s is to %(a)s",
    "ad": "an advertisement or a sponsor's message",
}
KEEPS = "uses"
#: In how many orders the roles are asked: all must give ``KEEPS``.
ORDERS = 3

ROLE_ASK = """\
These words are from a podcast, %(show)s:

%(text)s

Somebody claims, from the words "%(q)s", something about "%(a)s" and "%(b)s".
What do the words of the passage state that "%(b)s" is to "%(a)s"? Judge only the words, not what you know.
%(list)s

First write one short line: what the quoted words say, in your own words. Then a last line: ANSWER: and one letter."""
