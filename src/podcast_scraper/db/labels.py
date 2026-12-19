"""How a speaker label is compared with a speaker (one rule, for the GI writer and the checks).

A segment carries a label as its transcript spells it; an entity answers to its stored label and to
its id's slug. The GI writer names segments with this rule, the twin repair after an identity
publish applies it again, and ``corpus_checks`` reads the same rule in Python: the writer's own
function, not a SQL imitation of it (``lower`` is not ``casefold``).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional, Tuple

#: One speaker of an item: ``(entity_id, natural_id, stored label, canonical_id)``.
Speaker = Tuple[int, str, str, int]


def comparable(name: str) -> str:
    """``name`` without case, compatibility forms or punctuation (NFKC, ``casefold``, no
    ``[\\W_]``): "Dr. Carla Mitchell" and "dr carla mitchell" compare equal."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", name).casefold())


def answer_names(label: str, natural_id: str) -> set[str]:
    """The comparable names a speaker answers to: its stored label and its id's slug
    (``person:tatiana-teixeira`` answers to "Tatiana Teixeira")."""
    return {
        comparable(name)
        for name in {label, natural_id.split(":", 1)[-1]}
        if name and comparable(name)
    }


def twin_canonical(label: str, speakers: Iterable[Speaker]) -> Optional[int]:
    """The canonical a segment label belongs to when two or more of the item's speakers answer to
    it and they share one canonical (one person under two ids); ``None`` when one id answers (the
    GI write names that case itself, ``db_write.py``'s ``len(ids) == 1``), none does, or the ids
    belong to different canonicals (two people)."""
    wanted = comparable(label)
    if not wanted:
        return None
    answering = {
        entity_id: canonical
        for entity_id, natural_id, stored, canonical in speakers
        if wanted in answer_names(stored, natural_id)
    }
    people = set(answering.values())
    if len(answering) < 2 or len(people) != 1:
        return None
    return people.pop()
