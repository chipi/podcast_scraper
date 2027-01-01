"""Whether two entities that the joining rules only propose are one: the question a checker is
asked, and what is made of its answer.

The rules (``knowledge_joins``) join on a shared number and on one main name. Where two entities
share another name, or a name that some dataset uses twice, they propose and do not join. A
checker reads what each dataset says of the two and answers ``same``, ``apart`` or
``cannot_tell``. Its ``same`` is evidence the rules take behind their limits; it never breaks a
join and never stands above a person's decision.

Nothing here knows a vertical. What makes two entities of a kind one is the rule its module
declares (``EntityType.same_by_reading``); what a dataset says of an entity is told in the words
its module declares for each property. The checker is a language model reached through the
platform's own ``summarize`` and a use case, so the provider, its retries and its cost row are
those of every other call.

This module is pure: ``db.knowledge_check`` reads the entities and stores the answers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

from podcast_scraper.utils.reason_text import cap_reason

#: The version of the question: its two templates and the shape of what is put to the checker.
#: An answer is kept with it, and asked again when it changes.
QUESTION = "same-entity/2"
SYSTEM_PROMPT = "summarization/same_entity_system_v1"
USER_PROMPT = "summarization/same_entity_user_v1"
STAGE = "knowledge_same_check"
#: The most a reply may be long, in tokens: an answer and one sentence.
REPLY = 220
SAME, APART, CANNOT_TELL = "same", "apart", "cannot_tell"
ANSWERS = (SAME, APART, CANNOT_TELL)
#: Who answered where nobody was asked: a side states nothing to read.
BY_RULE = "rule: nothing to read"
#: What a text has to be long to count as something an entry states of its own.
TELLING = 40
#: How much of one text, how many neighbours of one kind and how many kinds are put to the checker.
MOST_TEXT, MOST_NAMES, MOST_KINDS = 1200, 8, 6


@dataclass(frozen=True)
class Said:
    """What one dataset says of an entity: its name there, and each property in its declared
    words."""

    dataset: str
    label: str
    properties: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Side:
    """One of the two entities: what each dataset says of it, and what the datasets relate it
    to, each kind of relationship in its declared words."""

    id: str
    says: tuple[Said, ...]
    near: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def tells(self) -> bool:
        """Whether some dataset states a text of its own about it. An entry that is a name, with
        or without relationships, is not put to a checker: the checker was measured only where
        both entries describe themselves, and it answers "same" to a bare name."""
        return any(len(value) >= TELLING for said in self.says for _label, value in said.properties)


def use_case(rule: str, why: str, a: Side, b: Side) -> Any:
    """The question as a use case of the platform's ``summarize``. Everything that differs from
    one pair to the next is in the user prompt: a provider renders the system prompt with no
    parameters, so the module's rule is put to the model there, with the entries."""
    from podcast_scraper.providers.common.summary_use_case import SummaryUseCase

    return SummaryUseCase(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=USER_PROMPT,
        stage=STAGE,
        max_length=REPLY,
        params={"rule": rule, "why": why, "sides": [_shown("A", a), _shown("B", b)]},
    )


def _shown(letter: str, side: Side) -> dict[str, Any]:
    return {
        "letter": letter,
        "says": [asdict(said) for said in side.says],
        "near": [list(kind) for kind in side.near],
    }


def read_hash(rule: str, why: str, a: Side, b: Side, checker: str) -> str:
    """What identifies a question: everything the checker reads, who it is and the version of the
    question. The same hash again is the same question, which is not asked twice."""
    read = [QUESTION, checker, rule, why, _shown("A", a), _shown("B", b)]
    return hashlib.sha256(json.dumps(read, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def answer_of(reply: Optional[str]) -> Optional[tuple[str, str]]:
    """The answer and its reason from a checker's reply, or None when the reply is not the one
    object asked for: it is then counted, and never taken as an answer."""
    text = reply or ""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        got = json.loads(text[start : end + 1])
    except ValueError:
        return None
    if not isinstance(got, dict) or got.get("answer") not in ANSWERS:
        return None
    return str(got["answer"]), cap_reason(" ".join(str(got.get("reason") or "").split()), 600)


def texts(value: Any, kind: str) -> str:
    """A stated value as the checker reads it, or "" for a kind that is not for reading (a link,
    a point, a proof)."""
    if kind in ("text", "day"):
        return " ".join(str(value).split())[:MOST_TEXT] if isinstance(value, str) else ""
    if kind == "number":
        return str(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else ""
    if kind == "yes_no":
        return {True: "yes", False: "no"}.get(value, "") if isinstance(value, bool) else ""
    if kind == "list" and isinstance(value, Sequence) and not isinstance(value, str):
        return ", ".join(str(v) for v in list(value)[:15] if isinstance(v, (str, int, float)))
    return ""
