"""Read one transcript for facts: cut, find, check the quote, check the fact (RFC-150 §1).

The models are callables, so a test or a replay needs no network. Nothing here writes to a
database: this is step 1 of the RFC's rollout, which writes files only.
"""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, Optional, Sequence

from podcast_scraper.facts import prompts

PASSAGE_WORDS = 170
MIN_QUOTE_WORDS = 4

_SENTENCE_GAP = re.compile(r"(?<=[.?!])\s+")
_WORD = re.compile(r"[A-Za-z0-9$%&']+")
_EMPTY_WORDS = frozenset(
    "the a an of to in on at and or for with by from is are was were be been it its their our your "
    "his her this that these those as we they you i he she not no than then so but if have has had "
    "do does did will would can could may just very more most much many some any all own".split()
)


class BudgetReached(Exception):
    """The next request could cost more than what is left."""


class UnreadableAnswer(Exception):
    """A model's answer is not what was asked for, twice."""


@dataclass(frozen=True)
class Reply:
    """A model's answer, with what the provider counted and which model it says it was."""

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""


Ask = Callable[[str], Reply]


@dataclass(frozen=True)
class Passage:
    """A stretch of whole sentences; ``start`` and ``end`` are its place in the body."""

    id: str
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Fact:
    """``a`` uses or needs ``b``, by the words at ``start`` to ``end`` of the body."""

    passage: str
    a: str
    b: str
    quote: str
    start: int
    end: int
    verdict: Optional[str] = None
    why: str = ""


@dataclass
class Reading:
    """What one reading of one body gave."""

    facts: list[Fact] = field(default_factory=list)
    counts: Counter[str] = field(default_factory=Counter)

    @property
    def kept(self) -> list[Fact]:
        """The facts the checker called right."""
        return [f for f in self.facts if f.verdict == "right"]


def _sentences(body: str) -> Iterator[tuple[int, int]]:
    start = len(body) - len(body.lstrip())
    end = len(body.rstrip())
    for gap in _SENTENCE_GAP.finditer(body, start, end):
        yield start, gap.start()
        start = gap.end()
    if start < end:
        yield start, end


def cut(body: str) -> list[Passage]:
    """Passages of whole sentences, at most ``PASSAGE_WORDS`` words but for a longer sentence."""
    spans: list[tuple[int, int]] = []
    words = 0
    for start, end in _sentences(body):
        n = len(body[start:end].split())
        if spans and words + n <= PASSAGE_WORDS:
            spans[-1] = (spans[-1][0], end)
            words += n
        else:
            spans.append((start, end))
            words = n
    return [
        Passage(f"p{i:03d}", " ".join(body[s:e].split()), s, e) for i, (s, e) in enumerate(spans, 1)
    ]


def _words(text: str) -> list[tuple[str, int, int]]:
    same_length = text.replace("\u2018", "'").replace("\u2019", "'")
    return [(m.group().lower(), m.start(), m.end()) for m in _WORD.finditer(same_length)]


def locate(quote: str, body: str, start: int, end: int) -> Optional[tuple[int, int]]:
    """Where the quote's words stand in ``body[start:end]``, in order and without a gap."""
    wanted = [w for w, _, _ in _words(quote)]
    if len(wanted) < MIN_QUOTE_WORDS:
        return None
    here = _words(body[start:end])
    for i in range(len(here) - len(wanted) + 1):
        if all(here[i + k][0] == w for k, w in enumerate(wanted)):
            return start + here[i][1], start + here[i + len(wanted) - 1][2]
    return None


def names_something(name: str) -> bool:
    """Whether a name holds more than articles and pronouns."""
    return any(w not in _EMPTY_WORDS for w, _, _ in _words(name))


def _json(text: str, opening: str, closing: str) -> Any:
    return json.loads(text[text.index(opening) : text.rindex(closing) + 1])


def find_prompt(passages: Sequence[Passage], show: str, *, careful: bool = False) -> str:
    """The finder's request for some passages."""
    body = "\n\n".join(f"[{p.id}] ({show})\n{p.text}" for p in passages)
    note = prompts.CAREFUL if careful else ""
    return f"{prompts.GUIDE}\nPassages:\n\n{body}\n{note}{prompts.ANSWER}"


def check_prompt(fact: Fact, passage: Passage, show: str) -> str:
    """The checker's request for one fact."""
    return prompts.CHECK + prompts.CLAIM % (fact.a, fact.b, fact.quote, show, passage.text)


def _found(
    ask: Ask, passages: Sequence[Passage], show: str, careful: bool = False
) -> dict[str, list[Any]]:
    prompt = find_prompt(passages, show, careful=careful)
    why = ""
    for _ in range(2):
        try:
            rows = _json(ask(prompt).text, "[", "]")
            got = {str(r["p"]).strip("[]"): r.get("facts") or [] for r in rows}
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            why = type(exc).__name__
            continue
        missing = [p.id for p in passages if p.id not in got]
        if not missing:
            return got
        why = f"{len(missing)} passages without an answer"
    raise UnreadableAnswer(why)


def find(
    body: str,
    show: str,
    ask: Ask,
    *,
    per_request: int = 5,
    careful: bool = False,
    workers: int = 1,
) -> Reading:
    """The facts a finder names whose quote stands in its passage, none checked yet."""
    reading = Reading()
    passages = cut(body)
    reading.counts["passages"] = len(passages)
    batches = [passages[i : i + per_request] for i in range(0, len(passages), per_request)]
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        answers = list(pool.map(lambda b: _found(ask, b, show, careful), batches))
    for batch, got in zip(batches, answers):
        for p in batch:
            for raw in got[p.id]:
                reading.counts["found"] += 1
                try:
                    a, b, quote = str(raw["a"]), str(raw["b"]), str(raw["quote"])
                except (KeyError, TypeError):
                    reading.counts["dropped: broken"] += 1
                    continue
                place = locate(quote, body, p.start, p.end)
                if place is None:
                    reading.counts["dropped: quote not in the text"] += 1
                elif not (names_something(a) and names_something(b)):
                    reading.counts["dropped: no name"] += 1
                else:
                    reading.facts.append(Fact(p.id, a, b, quote, *place))
    return reading


def _checked(fact: Fact, passage: Passage, show: str, ask: Ask) -> Fact:
    prompt = check_prompt(fact, passage, show)
    for _ in range(2):
        try:
            answer = _json(ask(prompt).text, "{", "}")
            verdict = answer["verdict"]
        except (ValueError, KeyError, TypeError):
            continue
        if verdict in ("right", "wrong"):
            return replace(fact, verdict=verdict, why=str(answer.get("why", "")))
    raise UnreadableAnswer(f"no verdict on a fact of {fact.passage}")


def check(reading: Reading, body: str, show: str, ask: Ask, *, workers: int = 1) -> Reading:
    """The same reading with the checker's verdict on every fact. One without an answer ends the
    whole reading: an unchecked fact is not a fact."""
    passages = {p.id: p for p in cut(body)}
    done = Reading(counts=Counter(reading.counts))
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        done.facts = list(
            pool.map(lambda f: _checked(f, passages[f.passage], show, ask), reading.facts)
        )
    for fact in done.facts:
        done.counts[f"checked: {fact.verdict}"] += 1
    return done


@dataclass
class Meter:
    """Wraps a model with a price and a limit. A request is refused before it is sent when its
    longest possible answer, with those still under way, could pass the limit; the money counted
    is the provider's tokens. A request that fails without an answer is counted at its worst."""

    ask: Callable[[str, int], Reply]
    model: str
    usd_in: float
    usd_out: float
    limit_usd: float
    max_tokens: int = 16_000
    spent_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    held_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __call__(self, prompt: str) -> Reply:
        worst = (len(prompt) / 2 * self.usd_in + self.max_tokens * self.usd_out) / 1e6
        with self._lock:
            if self.spent_usd + self.held_usd + worst > self.limit_usd:
                raise BudgetReached(f"${self.spent_usd:.4f} of ${self.limit_usd:.2f} spent")
            self.held_usd += worst
        cost = worst
        try:
            reply = self.ask(prompt, self.max_tokens)
            cost = (reply.tokens_in * self.usd_in + reply.tokens_out * self.usd_out) / 1e6
        finally:
            with self._lock:
                self.held_usd -= worst
                self.spent_usd += cost
        with self._lock:
            self.tokens_in += reply.tokens_in
            self.tokens_out += reply.tokens_out
        if self.model not in reply.model:
            raise UnreadableAnswer(f"asked {self.model}, answered by {reply.model or 'no name'}")
        return reply
