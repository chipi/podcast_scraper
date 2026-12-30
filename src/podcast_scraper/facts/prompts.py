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
