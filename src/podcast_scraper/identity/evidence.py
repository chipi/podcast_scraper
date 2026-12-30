"""Identity evidence from an extension: its schema, its validation and its canonical form (RFC-146).

An extension states who is who among the organisation ids an identity build writes
(``Extension.identity_evidence``). This module decides what of that statement is usable. It drops
what is invalid, says why, and puts the rest in one order, so that neither the order of a list nor
the order extensions load in changes the document or its hash. It merges nothing: what a valid
group may do in a build is the build's decision.

The document, version :data:`VERSION`::

    {
        "version": 1,
        "groups": [{
            "ids": ["org:acme", "org:acme-corporation"],
            "source": "identifier" | "reviewed" | "alias",
            "why": "text shown to a reviewer",
            "identifier": {"scheme": "...", "value": "..."},    # source identifier, required
            "reviewer": "...", "reviewed_at": "YYYY-MM-DD",     # source reviewed, required
            "canonical": "org:acme-corporation",                # optional, one of ids
            "display": "Acme Corporation",                      # optional
        }],
        "apart": [{
            "ids": ["org:acme", "org:acme-labs"],
            "source": "reviewed" | "declared",
            "why": "text shown to a reviewer",
            "reviewer": "...", "reviewed_at": "YYYY-MM-DD",     # source reviewed, required
        }],
        "alias_rule": {"sample": "...", "precision": 0.0, "recall": 0.0},    # optional
    }

``reviewed`` means a named person, with a date. A keep-apart pair no such person stands behind is
``declared``; a group has no ``declared`` source, and a pair no ``identifier`` or ``alias`` one.
``groups``, ``apart`` and ``alias_rule`` may each be left out. An empty mapping says nothing. An
unknown top-level key is dropped and reported; an unknown key inside an entry drops the entry.

**Bounds.** A ``why`` or a sample over :data:`MAX_WHY` characters, or any other text over
:data:`MAX_TEXT`, drops its entry (``text_too_long``), and so does a group of more than
:data:`MAX_GROUP_IDS` ids (``too_many_ids``). A document keeps the entries that fit in
:data:`MAX_ENTRIES` and :data:`MAX_DOCUMENT_BYTES`, pairs first, in the document's order; the rest
are counted in one ``document_full`` report, which names the first of them (``first``), so that a
join held because an entry was left out can be traced. None of this stops a build.

Text no column takes (a NUL, or a surrogate no UTF-8 holds) drops the entry, pair or ``alias_rule``
that holds it, as ``unstorable_text``: a build stores what it takes, and an extension never stops it
through what it says.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from typing import Any, Mapping

VERSION = 1
#: A group's sources, and a keep-apart pair's.
GROUP_SOURCES = ("identifier", "reviewed", "alias")
APART_SOURCES = ("reviewed", "declared")
#: The one written-id prefix evidence may name.
ORGANISATION = "org"
#: Characters a ``why`` (and an ``alias_rule``'s sample) may hold, and any other text of an entry.
MAX_WHY = 2000
MAX_TEXT = 512
#: Ids one group may hold: a build writes a decision per id and keeps the group in each.
MAX_GROUP_IDS = 100
#: Groups and pairs one extension's document may hold, and their size as the stored JSON.
MAX_ENTRIES = 50_000
MAX_DOCUMENT_BYTES = 16 * 1024 * 1024
#: Unknown top-level keys named in a report, and the characters of each.
_KEYS_NAMED = 20
_KEY_SHOWN = 200
#: Entries a ``document_full`` report names, and of each its ids and each id's characters.
_ENTRIES_NAMED = 5
_IDS_NAMED = 10
_ID_NAMED = 80

_TOP_KEYS = frozenset({"version", "groups", "apart", "alias_rule"})
_COMMON_KEYS = frozenset({"ids", "source", "why"})
_REVIEW_KEYS = frozenset({"reviewer", "reviewed_at"})
_GROUP_KEYS = {
    "identifier": _COMMON_KEYS | {"canonical", "display", "identifier"},
    "reviewed": _COMMON_KEYS | {"canonical", "display"} | _REVIEW_KEYS,
    "alias": _COMMON_KEYS | {"canonical", "display"},
}
_APART_KEYS = {
    "reviewed": _COMMON_KEYS | _REVIEW_KEYS,
    "declared": _COMMON_KEYS,
}


@dataclass(frozen=True)
class IdentityEvidence:
    """One extension's evidence, validated."""

    extension: str
    #: The canonical document: ``version``, ``groups``, ``apart`` and, when given, ``alias_rule``.
    document: Mapping[str, Any]
    #: The sha256 of ``document`` as UTF-8 JSON with sorted keys.
    sha256: str
    #: What was not taken: ``{"entry": "document" | "group" | "apart" | "alias_rule",
    #: "reason": code, "ids": [...]}``; an unknown top-level key also names its ``key``.
    dropped: tuple[Mapping[str, Any], ...] = ()

    @property
    def supplies(self) -> bool:
        """Whether a build has anything to apply from this document."""
        return bool(self.document["groups"] or self.document["apart"])


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _storable(text: str) -> bool:
    """Whether a text or JSONB column takes ``text``."""
    if "\x00" in text:
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _unstorable(value: Any) -> bool:
    """Whether any string in ``value``, a key included, is not :func:`_storable`."""
    if isinstance(value, str):
        return not _storable(value)
    if isinstance(value, Mapping):
        return any(_unstorable(k) or _unstorable(v) for k, v in value.items())
    return isinstance(value, (list, tuple)) and any(_unstorable(v) for v in value)


def shown(text: str) -> str:
    """``text`` as a report can hold it and as one log line: every character that does not print,
    a newline among them, written as its escape."""
    return "".join(
        c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text
    )


def _too_long(entry: Mapping[str, Any]) -> bool:
    ids = entry.get("ids")
    identifier = entry.get("identifier")
    texts = [entry.get(key) for key in ("display", "reviewer", "reviewed_at", "canonical")]
    texts += list(ids) if isinstance(ids, (list, tuple)) else []
    texts += list(identifier.values()) if isinstance(identifier, Mapping) else []
    why = entry.get("why")
    return (isinstance(why, str) and len(why) > MAX_WHY) or any(
        isinstance(text, str) and len(text) > MAX_TEXT for text in texts
    )


def _ids_of(entry: Any) -> list[str]:
    ids = entry.get("ids") if isinstance(entry, Mapping) else None
    if not isinstance(ids, (list, tuple)):
        return []
    return sorted({shown(i[:MAX_TEXT]) for i in ids[:MAX_GROUP_IDS] if isinstance(i, str)})


def _ids_problem(entry: Mapping[str, Any], written: Mapping[str, str]) -> str | None:
    ids = entry.get("ids")
    if not isinstance(ids, (list, tuple)) or not all(_text(i) for i in ids):
        return "bad_ids"
    if len(set(ids)) < 2:
        return "fewer_than_two_ids"
    kinds = {i.partition(":")[0] for i in ids}
    if len(kinds) > 1:
        return "mixed_kinds"
    if kinds != {ORGANISATION}:
        return "not_an_organisation"
    if any(i not in written for i in ids):
        return "id_not_held"
    return None


def _review_problem(entry: Mapping[str, Any]) -> str | None:
    if not _text(entry.get("reviewer")):
        return "no_reviewer"
    when = entry.get("reviewed_at")
    try:
        if not isinstance(when, str) or date.fromisoformat(when).isoformat() != when:
            return "bad_reviewed_at"
    except ValueError:
        return "bad_reviewed_at"
    return None


def _entry_problem(
    entry: Any, keys: Mapping[str, frozenset[str]], written: Mapping[str, str]
) -> str | None:
    """What makes a group or an apart pair unusable on its own, or None."""
    if not isinstance(entry, Mapping):
        return "not_a_mapping"
    if _unstorable(entry):
        return "unstorable_text"
    ids = entry.get("ids")
    if isinstance(ids, (list, tuple)) and len(ids) > MAX_GROUP_IDS:
        return "too_many_ids"
    if _too_long(entry):
        return "text_too_long"
    source = entry.get("source")
    if not isinstance(source, str) or source not in keys:
        return "unknown_source"
    if set(entry) - keys[source]:
        return "unknown_key"
    if not _text(entry.get("why")):
        return "no_why"
    return _ids_problem(entry, written)


def _group_problem(group: Any, written: Mapping[str, str]) -> str | None:
    problem = _entry_problem(group, _GROUP_KEYS, written)
    if problem:
        return problem
    if "canonical" in group and group["canonical"] not in group["ids"]:
        return "canonical_not_in_ids"
    if "display" in group and not _text(group["display"]):
        return "bad_display"
    if group["source"] == "reviewed":
        return _review_problem(group)
    if group["source"] == "identifier":
        identifier = group.get("identifier")
        if not (
            isinstance(identifier, Mapping)
            and set(identifier) == {"scheme", "value"}
            and all(_text(v) for v in identifier.values())
        ):
            return "bad_identifier"
    return None


def _apart_problem(entry: Any, written: Mapping[str, str]) -> str | None:
    problem = _entry_problem(entry, _APART_KEYS, written)
    if problem:
        return problem
    if len(set(entry["ids"])) != 2:
        return "not_a_pair"
    if entry["source"] == "reviewed":
        return _review_problem(entry)
    return None


def _clean(entry: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(entry)
    out["ids"] = sorted(set(entry["ids"]))
    if "identifier" in out:
        out["identifier"] = dict(out["identifier"])
    return out


def _dropped(entry: str, reason: str, ids: list[str] | None = None) -> dict[str, Any]:
    return {"entry": entry, "reason": reason, "ids": ids or []}


def _contradictions(
    groups: list[dict[str, Any]], apart: list[dict[str, Any]]
) -> tuple[dict[int, str], dict[int, str]]:
    """``({group index: reason}, {pair index: reason})`` for the entries of one document that
    contradict another directly. A reviewed pair wins over any group holding both of its ids: a
    split is the safer error. A declared pair loses to a reviewed group holding both, and wins over
    the unreviewed ones. A group goes whole, so its other ids lose their join too. Two groups that
    share an id and state different values of one scheme are both wrong. A contradiction that
    needs several groups applied together shows only in the build, which knows which apply.

    Contradictions between extensions are not checked here (each document is validated alone):
    that is the merge's job, with a symmetric rule (both dropped)."""

    def holding(pair: dict[str, Any], among: list[int]) -> list[int]:
        return [n for n in among if set(pair["ids"]) <= set(groups[n]["ids"])]

    every = list(range(len(groups)))
    bad = {
        n: "contradicts_apart"
        for pair in apart
        if pair["source"] == "reviewed"
        for n in holding(pair, every)
    }
    accepted = [n for n in every if groups[n]["source"] == "reviewed" and n not in bad]
    unreviewed = [n for n in every if groups[n]["source"] != "reviewed"]
    bad_pairs: dict[int, str] = {}
    for m, pair in enumerate(apart):
        if pair["source"] != "declared":
            continue
        if holding(pair, accepted):
            bad_pairs[m] = "contradicts_reviewed"
        else:
            bad.update({n: "contradicts_apart" for n in holding(pair, unreviewed)})
    stated = [(n, g) for n, g in enumerate(groups) if "identifier" in g]
    for (n, a), (m, b) in combinations(stated, 2):
        if (
            a["identifier"]["scheme"] == b["identifier"]["scheme"]
            and a["identifier"]["value"] != b["identifier"]["value"]
            and set(a["ids"]) & set(b["ids"])
        ):
            bad.setdefault(n, "identifier_values_clash")
            bad.setdefault(m, "identifier_values_clash")
    return bad, bad_pairs


def _alias_rule(raw: Any) -> dict[str, Any] | None:
    if not (isinstance(raw, Mapping) and set(raw) == {"sample", "precision", "recall"}):
        return None
    if not _text(raw["sample"]) or len(raw["sample"]) > MAX_WHY:
        return None
    for key in ("precision", "recall"):
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            return None
    return {
        "sample": raw["sample"],
        "precision": float(raw["precision"]),
        "recall": float(raw["recall"]),
    }


def _bounded(
    apart: list[dict[str, Any]], groups: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    """The pairs and groups that fit a document's bounds, pairs first (a split is the safer
    error), and what was left out, each with ``apart`` or ``group``."""
    kept: tuple[list[dict[str, Any]], list[dict[str, Any]]] = ([], [])
    count, size = 0, 0
    left: list[tuple[str, dict[str, Any]]] = []
    for into, kind, entries in zip(kept, ("apart", "group"), (apart, groups)):
        for entry in entries:
            more = len(_json(entry).encode())
            if count < MAX_ENTRIES and size + more <= MAX_DOCUMENT_BYTES:
                into.append(entry)
                count, size = count + 1, size + more
            else:
                left.append((kind, entry))
    return kept[0], kept[1], left


def _left_out(left: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """The ``document_full`` report: how many entries were left out, and the first of them, their
    number, ids and each id's length bounded."""
    first = [
        {"entry": kind, "ids": [shown(i[:_ID_NAMED]) for i in entry["ids"][:_IDS_NAMED]]}
        for kind, entry in left[:_ENTRIES_NAMED]
    ]
    return {**_dropped("document", "document_full"), "count": len(left), "first": first}


def _made(
    extension: str, document: dict[str, Any], dropped: list[dict[str, Any]]
) -> IdentityEvidence:
    return IdentityEvidence(
        extension=extension,
        document=document,
        sha256=hashlib.sha256(_json(document).encode()).hexdigest(),
        dropped=tuple(sorted(dropped, key=_json)),
    )


def validate(extension: str, raw: Any, written: Mapping[str, str]) -> IdentityEvidence:
    """``extension``'s document ``raw`` over the ids the build holds (``written``). Never raises
    for what the document says."""
    empty: dict[str, Any] = {"version": VERSION, "groups": [], "apart": []}

    def refused(reason: str) -> IdentityEvidence:
        return _made(extension, empty, [_dropped("document", reason)])

    if not isinstance(raw, Mapping):
        return refused("not_a_mapping")
    if not raw:
        return _made(extension, empty, [])
    version = raw.get("version")
    if type(version) is not int or version != VERSION:
        return refused("unknown_version")
    raw_groups, raw_apart = raw.get("groups", []), raw.get("apart", [])
    if not isinstance(raw_groups, (list, tuple)) or not isinstance(raw_apart, (list, tuple)):
        return refused("wrong_shape")

    dropped: list[dict[str, Any]] = [
        {**_dropped("document", "unknown_key"), "key": shown(str(key))[:_KEY_SHOWN]}
        for key in sorted(set(raw) - _TOP_KEYS, key=str)[:_KEYS_NAMED]
    ]
    apart: list[dict[str, Any]] = []
    for entry in raw_apart:
        problem = _apart_problem(entry, written)
        if problem:
            dropped.append(_dropped("apart", problem, _ids_of(entry)))
        else:
            apart.append(_clean(entry))
    groups: list[dict[str, Any]] = []
    for entry in raw_groups:
        problem = _group_problem(entry, written)
        if problem:
            dropped.append(_dropped("group", problem, _ids_of(entry)))
        else:
            groups.append(_clean(entry))
    bad, bad_pairs = _contradictions(groups, apart)
    dropped += [_dropped("group", why, groups[n]["ids"]) for n, why in bad.items()]
    dropped += [_dropped("apart", why, apart[m]["ids"]) for m, why in bad_pairs.items()]

    def ordered(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        unique = {_json(e): e for e in entries}
        return [unique[key] for key in sorted(unique, key=lambda k: (unique[k]["ids"], k))]

    taken_apart = ordered([p for m, p in enumerate(apart) if m not in bad_pairs])
    taken_groups = ordered([g for n, g in enumerate(groups) if n not in bad])
    kept_apart, kept_groups, left = _bounded(taken_apart, taken_groups)
    if left:
        dropped.append(_left_out(left))
    document = {"version": VERSION, "groups": kept_groups, "apart": kept_apart}
    if "alias_rule" in raw:
        stated = raw["alias_rule"]
        rule = None if _unstorable(stated) else _alias_rule(stated)
        if rule is None:
            why = "unstorable_text" if _unstorable(stated) else "wrong_shape"
            dropped.append(_dropped("alias_rule", why))
        else:
            document["alias_rule"] = rule
    return _made(extension, document, dropped)
