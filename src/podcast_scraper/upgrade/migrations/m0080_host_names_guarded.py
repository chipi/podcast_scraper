"""0080 — host names the self-address guard reads again, on rows (batch 3; Common revision 3.2.2).

Record: ``docs/wip/changes/0080_host_names_guarded.md``. Common's roster revision 3.2.2
(``guard_self_addressed_hosts``, record ``naming_b3_host_snap_talk_floor`` on batch-3/common) stops
naming a voice after a host its own talk addresses by name. Replayed over prod's rows, it names 99
voices differently from what they hold; the 81 read as right, after the pair re-reads, are the
frozen list ``upgrade/lists/0080_host_names_guarded.json`` (episode, voice, old, new, role, why).
Its ``remaining_duplicates`` are the names verify expects on two voices of one listed episode after.

Each listed voice is written by 0072's per-voice writer (``m0072._ItemWrite``), with every surface
built from a voice's name, and two departures, both 0080's own (database, 2026-12-12; 0072's rule is
unchanged):

- the cleaned variant is rewritten by voice: each turn prefix whose label a raw voice holds takes
  that voice's name after the change, in one pass, so a swap cannot chain; a label whose voices
  would take two names refuses the run (the cleaned text carries no voice ids, times or source
  segments, and nothing else decides it);
- a host or guest the writer would demote to ``mentioned`` is kept when they are a known host of the
  item (the speaker diagnostics' known and detected hosts and host pool, the context sidecar's
  hosts), by Common's same-person rule (roster.py ``_same_person_name``, restated): a voice left
  unnamed is no evidence the host was absent.

Then 0073's rule (applied before 0080) over the listed voices: an unnamed voice's segments take the
voice id as their label, and each written item's diagnostics voice states what its segments state.
Last, the list's ``role_overrides``: a person role the read decides against the stored roles (item
2312's David Gelles, guest; database, 2026-12-13), written to ``person_roles`` and the person's
``contributes_to`` edge as listed.

Refuses, writing nothing, on a listed voice whose raw segments hold neither its listed old state
nor its new one, a new name with no person entity, or a cleaned label with two targets. A voice
already in its new state is left. Verify, in the apply's transaction: the listed voices hold their
new state in raw and adfree and keep no old turn prefix; no other voice of a listed item changed
its label or type; no item outside the list was written; every cleaned turn prefix of a written
item names a voice's label after the change; 0073's rule holds on the listed items; every evidence
row of a written item slices; no known host is demoted and no person role is removed except a
mention a listed name replaces or a role an override replaces; each override holds; and the names on
two voices of one listed episode are exactly ``remaining_duplicates``. Undo restores the receipts.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, text
from sqlalchemy.engine import Connection

from ...identity.slugify import person_id
from ..rows import _ITEM, RowContext, RowMigration, RowResult, Rows, RowsRefused
from .m0072_published_names_completed import (
    _COUNTS as _VOICE_COUNTS,
    _ItemWrite,
    _slicing_problems,
    _Voice,
    TURN,
)
from .m0073_voice_records_agree import _SERVED_SEGMENTS, diagnostics_agreed, State, voice_state

MIGRATION_ID = "0080_host_names_guarded"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: ``(episode natural id, voice)`` -> ``(old name or None, new name or None, role, why)``.
Key = Tuple[str, str]
Entry = Tuple[Optional[str], Optional[str], Optional[str], str]
#: ``(episode natural id, name)`` -> the voices expected to hold it after the apply.
Duplicates = Dict[Tuple[str, str], FrozenSet[str]]
#: A voice's segments, per variant: ``{variant: {(label, type)}}``.
Held = Dict[str, FrozenSet[Tuple[Optional[str], Optional[str]]]]

#: Common roster.py ``_SELF_ADDRESS_TITLES`` and ``RESPELL_MIN_ALIKE``.
_TITLES = frozenset({"dr", "dr.", "prof", "prof.", "professor", "mr", "mr.", "mrs", "ms", "sir"})
_MIN_ALIKE = 0.60

_COUNTS = _VOICE_COUNTS + (
    "listed_voices",
    "cleaned_prefixes_by_voice",
    "demotions_kept_known_host",
    "role_overrides",
    "segments_label_set_to_voice",
    "diagnostics_files_agreed",
    "diagnostics_voices_agreed",
)


def load_list(path: Path = LIST_FILE) -> Tuple[Dict[Key, Entry], Duplicates]:
    """The frozen list and the names it expects on two voices of one episode after the apply."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[Key, Entry] = {}
    for ep, voice, old, new, role, why in data["voices"]:
        key = (str(ep), str(voice))
        if key in out:
            raise RowsRefused(f"{MIGRATION_ID}: {key} is listed twice")
        if not str(why or "").strip():
            raise RowsRefused(f"{MIGRATION_ID}: {key} names no authority")
        if (old or None) == (new or None):
            raise RowsRefused(f"{MIGRATION_ID}: {key} changes nothing")
        if new and not role:
            raise RowsRefused(f"{MIGRATION_ID}: {key} names {new!r} without a role")
        out[key] = (old or None, new or None, role or None, str(why))
    dups: Duplicates = {}
    for ep, name, voices in data.get("remaining_duplicates") or []:
        dups[(str(ep), str(name))] = frozenset(map(str, voices))
    return out, dups


def load_overrides(path: Path = LIST_FILE) -> List[Tuple[str, str, str, str]]:
    """The list's person role exceptions, ``(episode, person, role, why)``: a role the read decides
    against the stored roles, written as listed."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str, str, str]] = []
    for ep, person, role, why in data.get("role_overrides") or []:
        if role not in ("host", "guest"):
            raise RowsRefused(f"{MIGRATION_ID}: role override {ep} {person}: role {role!r}")
        if not str(why or "").strip():
            raise RowsRefused(f"{MIGRATION_ID}: role override {ep} {person} names no authority")
        out.append((str(ep), str(person), str(role), str(why)))
    return out


def _letters(s: str) -> str:
    folded = unicodedata.normalize("NFKD", s or "")
    return re.sub(r"[^a-z]", "", "".join(c for c in folded if not unicodedata.combining(c)).lower())


def same_person(a: str, b: str) -> bool:
    """Common roster.py ``_same_person_name``: a subset of the other's words, the same surname, or
    the same first name with surnames at least 0.60 alike as letters."""
    ta = [t.lower() for t in a.split() if t.lower() not in _TITLES]
    tb = [t.lower() for t in b.split() if t.lower() not in _TITLES]
    if not (ta and tb):
        return False
    if set(ta) <= set(tb) or set(tb) <= set(ta) or ta[-1] == tb[-1]:
        return True
    if len(ta) < 2 or len(tb) < 2 or _letters(ta[0]) != _letters(tb[0]):
        return False
    rest = difflib.SequenceMatcher(a=_letters(" ".join(ta[1:])), b=_letters(" ".join(tb[1:])))
    return rest.ratio() >= _MIN_ALIKE


def known_hosts(diag: Mapping[str, Any], context: Mapping[str, Any]) -> Set[str]:
    """The item's known hosts as stored: the diagnostics' tried and detected hosts, known hosts and
    host pool, and the context sidecar's hosts."""
    inputs = (diag.get("decision_trace") or {}).get("inputs") or {}
    pool = [p[0] if isinstance(p, list) else p for p in inputs.get("host_pool") or []]
    names = [
        *((diag.get("tried") or {}).get("known_hosts") or []),
        *((inputs.get("detection") or {}).get("hosts") or []),
        *(inputs.get("known_hosts") or []),
        *pool,
        *(((context or {}).get("basic") or {}).get("hosts") or []),
    ]
    return {str(n) for n in names if n}


def cleaned_targets(
    rsegs: Sequence[Any], voices: Mapping[str, _Voice]
) -> Tuple[Dict[str, str], List[str]]:
    """Per label a raw voice holds (its label, or its voice id), the label that voice carries after
    the change; and the labels whose voices would carry two (which the cleaned text cannot
    decide). A voice's own id maps too: a cleaned ``SPEAKER_01:`` prefix of a voice that gains a
    name takes that name, as its raw prefix does."""
    holders: Dict[str, Set[str]] = defaultdict(set)
    for r in rsegs:
        if r.voice_id:
            holders[r.speaker_label or r.voice_id].add(r.voice_id)
            holders[r.voice_id].add(r.voice_id)
    out: Dict[str, str] = {}
    split: List[str] = []
    for label, on in sorted(holders.items()):
        targets = {(voices[v].new or v) if v in voices else label for v in on}
        if len(targets) == 1:
            out[label] = next(iter(targets))
        else:
            split.append(label)
    return out, split


def held_by(conn: Connection, items: List[int]) -> Dict[Tuple[int, str], Held]:
    """Per item and voice, the (label, type) pairs its current raw and adfree segments hold."""
    seen: Dict[Tuple[int, str], Dict[str, Set[Tuple[Optional[str], Optional[str]]]]] = {}
    for item, voice, variant, label, vtype in conn.execute(
        text(
            "select s.item_id, s.voice_id, d.variant, s.speaker_label, s.voice_type"
            + _SERVED_SEGMENTS
            + " where s.item_id = any(:items) and s.voice_id is not null group by 1, 2, 3, 4, 5"
        ),
        {"items": items},
    ).all():
        seen.setdefault((int(item), str(voice)), {}).setdefault(str(variant), set()).add(
            (label, vtype)
        )
    return {k: {v: frozenset(p) for v, p in by.items()} for k, by in seen.items()}


def states_of(held: Mapping[Tuple[int, str], Held]) -> Dict[int, Dict[str, State]]:
    """0073's ``voice_states`` over the held segments: raw, else adfree."""
    out: Dict[int, Dict[str, State]] = defaultdict(dict)
    for (item, voice), by in held.items():
        pairs = by.get("raw") or by["adfree"]
        state = voice_state({p[0] for p in pairs}, {p[1] for p in pairs}, voice)
        if state is not None:
            out[item][voice] = state
    return dict(out)


def duplicates_after(
    held: Mapping[Tuple[int, str], Held], episode_of: Mapping[int, str]
) -> Duplicates:
    """Per item, each name more than one voice's raw segments carry."""
    by_name: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for (item, voice), by in held.items():
        for label, _t in by.get("raw") or ():
            if label is not None and label != voice:
                by_name[(episode_of[item], label)].add(voice)
    return {k: frozenset(v) for k, v in by_name.items() if len(v) > 1}


class _HostItemWrite(_ItemWrite):
    """0072's per-voice writer with 0080's two departures: the cleaned variant by voice, and no
    known host demoted."""

    def _cleaned_document(self, doc: int, rsegs: Sequence[Any]) -> None:
        targets, split = cleaned_targets(rsegs, self.voices)
        if split:
            raise RowsRefused(
                f"{MIGRATION_ID}: item {self.item}: cleaned labels {split} name voices that "
                "carry different names after"
            )
        segs = self.q(
            "select seq, text from corpus.segments where item_id=:i and document_id=:d"
            " order by seq",
            i=self.item,
            d=doc,
        )
        texts: List[str] = []
        any_change = False
        for s in segs:
            out, last = [], 0
            for m in TURN.finditer(s.text):
                label = m.group(1)
                if targets.get(label, label) == label:
                    continue
                a, b = m.span(1)
                out.append(s.text[last:a] + targets[label])
                last = b
                self.counts["cleaned_prefixes_by_voice"] += 1
            t = "".join(out) + s.text[last:]
            any_change |= self._cleaned_segment(doc, s, t)
            texts.append(t)
        if any_change:
            self._corrected(doc, texts)

    def _demote_stale(self, roles_now: Mapping[int, Set[str]], edges: Set[Tuple[int, str]]) -> None:
        """0072's ``_demote_stale``, restated, except of a known host of the item: a host or guest
        labelled as a written voice's old name and on no raw voice after keeps its node and
        ``mentions`` edge and becomes ``mentioned``."""
        side = dict(
            self.q(
                "select kind, body from corpus.item_sidecars where item_id=:i"
                " and kind in ('speaker_diagnostics', 'context')",
                i=self.item,
            )
        )
        hosts = known_hosts(side.get("speaker_diagnostics") or {}, side.get("context") or {})
        after = {
            r[0]
            for r in self.q(
                "select distinct s.speaker_label from corpus.documents d join corpus.segments s"
                " on s.document_id=d.document_id and s.item_id=d.item_id where d.item_id=:i"
                " and d.variant='raw' and d.supersedes_id is null and s.speaker_label is not null",
                i=self.item,
            )
        }
        on_voice = set()
        for lab in after:
            try:
                on_voice.add(person_id(lab))
            except ValueError:
                continue
        olds = {v.old for v in self.voices.values() if v.old}
        for pid, nat, lab, role in self.q(
            "select pr.person_id, e.natural_id, e.label, pr.role from corpus.person_roles pr"
            " join corpus.entities e on e.entity_id=pr.person_id where pr.item_id=:i"
            " and pr.role in ('host','guest') order by pr.person_id",
            i=self.item,
        ):
            if lab not in olds or person_id(lab) in on_voice or nat in on_voice:
                continue
            if any(same_person(str(lab), h) for h in hosts):
                self.counts["demotions_kept_known_host"] += 1
                continue
            self.rows.delete("person_roles", {"item_id": self.item, "person_id": pid, "role": role})
            if "mentioned" not in roles_now.get(pid, set()):
                self.rows.insert(
                    "person_roles", {"item_id": self.item, "person_id": pid, "role": "mentioned"}
                )
            if (pid, "contributes_to") in edges:
                self.rows.delete(
                    "item_entities",
                    {"item_id": self.item, "entity_id": pid, "role": "contributes_to"},
                )
            self.counts["kg_persons_demoted"] += 1


class HostNamesGuardedMigration(RowMigration):
    """0080: the voices revision 3.2.2 names differently, as read right, with every surface."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0079.
    to_version = "2.8.30"
    description = "Correct the host names Common's self-address guard reads again, on rows"

    list_file: Path = LIST_FILE

    def __init__(self) -> None:
        self._pending: Dict[int, Dict[str, _Voice]] = {}
        self._items: Dict[int, str] = {}
        self._others: Dict[Tuple[int, str], str] = {}
        self._cleaned: Dict[int, Dict[str, str]] = {}
        self._cleaned_before: Dict[int, List[str]] = {}
        self._roles: Set[Tuple[int, int, str]] = set()
        self._known: Set[Tuple[int, int]] = set()
        self._overridden: Dict[Tuple[int, int], str] = {}
        self._dups: Duplicates = {}
        self._corrected: Set[int] = set()
        self._rows: Optional[Rows] = None

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """The listed voices, then 0073's rule over them."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        listed, self._dups = load_list(self.list_file)
        self._pending = self._pending_voices(ctx.conn, listed, counts)
        self._others = self._unlisted(ctx.conn)
        self._cleaned = {item: self._labels_after(ctx.conn, item) for item in self._pending}
        self._cleaned_before = {
            item: self._cleaned_prefixes(ctx.conn, item) for item in self._pending
        }
        self._roles = self._person_roles(ctx.conn)
        self._known = self._known_hosts_seated(ctx.conn)
        self._corrected = set()
        self._rows = ctx.rows
        for item, voices in sorted(self._pending.items()):
            _HostItemWrite(ctx, item, voices, counts, self._corrected).run()
        counts["voices_written"] = sum(len(v) for v in self._pending.values())
        counts["episodes_written"] = len(self._pending)
        self._unnamed_labels(ctx, counts)
        self._diagnostics(ctx, counts)
        self._role_overrides(ctx, counts)
        list_sha = hashlib.sha256(self.list_file.read_bytes()).hexdigest()
        return RowResult(
            item_ids=set(self._pending) | {i for i, _p in self._overridden},
            message=(
                f"{counts['voices_written']} voice(s) in {counts['episodes_written']} episode(s) "
                f"named as revision 3.2.2 reads them; {counts['voices_as_listed']} already as "
                f"listed; {counts['cleaned_prefixes_by_voice']} cleaned prefix(es) by voice; "
                f"{counts['demotions_kept_known_host']} known host(s) kept; "
                f"{counts['segments_label_set_to_voice']} segment label(s) set to the voice id; "
                f"{counts['diagnostics_voices_agreed']} diagnostics voice(s) agreed; list "
                f"{self.list_file.name} sha256 {list_sha}"
            ),
            counts=counts,
        )

    def _pending_voices(
        self, conn: Connection, listed: Mapping[Key, Entry], counts: Dict[str, int]
    ) -> Dict[int, Dict[str, _Voice]]:
        """The listed voices not yet in their new state, by item; each holds its old one."""
        pending: Dict[int, Dict[str, _Voice]] = defaultdict(dict)
        self._items = {}
        ids: Dict[str, Optional[int]] = {}
        for (ep, voice), (old, new, role, _why) in sorted(listed.items()):
            counts["listed_voices"] += 1
            if ep not in ids:
                ids[ep] = conn.execute(
                    text(
                        "select item_id from corpus.content_items where natural_id=:n and served=1"
                    ),
                    {"n": ep},
                ).scalar()
            item = ids[ep]
            if item is None:
                raise RowsRefused(f"{MIGRATION_ID}: {ep} is not a served item")
            self._items[int(item)] = ep
            labels = {
                r[0]
                for r in conn.execute(
                    text(
                        "select distinct s.speaker_label from corpus.documents d"
                        " join corpus.segments s on s.document_id=d.document_id"
                        " and s.item_id=d.item_id where d.item_id=:i and d.kind='transcript'"
                        " and d.variant='raw' and d.supersedes_id is null and s.voice_id=:v"
                    ),
                    {"i": item, "v": voice},
                )
            }
            if not labels:
                raise RowsRefused(f"{MIGRATION_ID}: {ep} {voice}: the voice has no raw segments")
            unnamed = labels <= {voice, None}
            if (new and labels == {new}) or (not new and unnamed):
                counts["voices_as_listed"] += 1
                continue
            if not ((old and labels == {old}) or (not old and unnamed)):
                raise RowsRefused(
                    f"{MIGRATION_ID}: {ep} {voice} holds {sorted(map(str, labels))}: "
                    f"neither {old!r} nor {new!r}"
                )
            v = _Voice(voice, old, new, role)
            if new:
                v.entity = conn.execute(
                    text("select entity_id from corpus.entities where natural_id=:n"),
                    {"n": person_id(new)},
                ).scalar()
                if v.entity is None:
                    raise RowsRefused(f"{MIGRATION_ID}: no entity {person_id(new)} for {new!r}")
            pending[int(item)][voice] = v
        return dict(pending)

    def _unlisted(self, conn: Connection) -> Dict[Tuple[int, str], str]:
        """Per listed item and unlisted voice, a digest of its raw and adfree segments: key,
        speaker columns, speaker id and text."""
        return {
            (int(item), str(voice)): str(digest)
            for item, voice, digest in conn.execute(
                text(
                    "select s.item_id, s.voice_id, md5(string_agg(concat_ws(':', s.document_id,"
                    " s.seq, s.speaker_label, s.voice_type, s.speaker_role, s.speaker_id,"
                    " md5(s.text)), '|' order by s.document_id, s.seq))"
                    + _SERVED_SEGMENTS
                    + " where s.item_id = any(:items) and s.voice_id is not null group by 1, 2"
                ),
                {"items": sorted(self._items)},
            ).all()
            if voice not in self._pending.get(int(item), {})
        }

    @staticmethod
    def _cleaned_prefixes(conn: Connection, item: int) -> List[str]:
        """The item's cleaned turn prefixes, in order."""
        return [
            m.group(1)
            for (text_,) in conn.execute(
                text(
                    "select s.text from corpus.segments s join corpus.documents d"
                    " on d.document_id=s.document_id and d.item_id=s.item_id where s.item_id=:i"
                    " and d.kind='transcript' and d.variant='cleaned' and d.supersedes_id is null"
                    " order by s.seq"
                ),
                {"i": item},
            ).all()
            for m in TURN.finditer(text_)
        ]

    def _labels_after(self, conn: Connection, item: int) -> Dict[str, str]:
        """The cleaned labels of an item mapped to what they name after the change."""
        rsegs = conn.execute(
            text(
                "select s.voice_id, s.speaker_label" + _SERVED_SEGMENTS + " and d.variant='raw'"
                " where s.item_id=:i and s.voice_id is not null group by 1, 2"
            ),
            {"i": item},
        ).all()
        return cleaned_targets(rsegs, self._pending[item])[0]

    def _role_overrides(self, ctx: RowContext, counts: Dict[str, int]) -> None:
        """Each listed exception: the person holds the listed role, alone of host and guest, and
        their ``contributes_to`` edge says it."""
        self._overridden = {}
        by_ep = {ep: item for item, ep in self._items.items()}
        for ep, person, role, _why in load_overrides(self.list_file):
            item = by_ep.get(ep)
            if item is None:
                raise RowsRefused(f"{MIGRATION_ID}: role override {ep}: not a listed item")
            pid = ctx.conn.execute(
                text("select entity_id from corpus.entities where natural_id=:n"),
                {"n": person_id(person)},
            ).scalar()
            if pid is None:
                raise RowsRefused(f"{MIGRATION_ID}: role override {ep}: no entity for {person!r}")
            self._overridden[(item, int(pid))] = role
            held = {
                r[0]
                for r in ctx.conn.execute(
                    text(
                        "select role from corpus.person_roles where item_id=:i and person_id=:p"
                        " and role in ('host','guest')"
                    ),
                    {"i": item, "p": pid},
                )
            }
            for other in sorted(held - {role}):
                ctx.rows.delete("person_roles", {"item_id": item, "person_id": pid, "role": other})
            if role not in held:
                ctx.rows.insert("person_roles", {"item_id": item, "person_id": pid, "role": role})
            edge = {"item_id": item, "entity_id": pid, "role": "contributes_to"}
            if ctx.rows.get("item_entities", **edge) is not None:
                ctx.rows.update("item_entities", edge, {"edge_props": [{"role": role}]})
            counts["role_overrides"] += 1

    def _person_roles(self, conn: Connection) -> Set[Tuple[int, int, str]]:
        """The listed items' person roles, as ``(item, person, role)``."""
        return {
            (int(i), int(p), str(r))
            for i, p, r in conn.execute(
                text(
                    "select item_id, person_id, role from corpus.person_roles"
                    " where item_id = any(:i)"
                ),
                {"i": sorted(self._items)},
            ).all()
        }

    def _known_hosts_seated(self, conn: Connection) -> Set[Tuple[int, int]]:
        """``(item, person)`` of each known host of a listed item who holds host or guest."""
        out: Set[Tuple[int, int]] = set()
        for item in self._items:
            side: Dict[str, Any] = dict(
                conn.execute(
                    text(
                        "select kind, body from corpus.item_sidecars where item_id=:i"
                        " and kind in ('speaker_diagnostics', 'context')"
                    ),
                    {"i": item},
                ).all()
            )
            hosts = known_hosts(side.get("speaker_diagnostics") or {}, side.get("context") or {})
            for pid, label in conn.execute(
                text(
                    "select pr.person_id, e.label from corpus.person_roles pr join corpus.entities"
                    " e on e.entity_id=pr.person_id where pr.item_id=:i"
                    " and pr.role in ('host','guest')"
                ),
                {"i": item},
            ).all():
                if any(same_person(str(label), h) for h in hosts):
                    out.add((item, int(pid)))
        return out

    def _unnamed_labels(self, ctx: RowContext, counts: Dict[str, int]) -> None:
        """0073's rule on a voice the write unnamed: its segments' null label is the voice id."""
        for item, voices in sorted(self._pending.items()):
            gone = [v.voice for v in voices.values() if not v.new]
            if not gone:
                continue
            for r in ctx.conn.execute(
                text(
                    "select s.document_id, s.seq, s.voice_id"
                    + _SERVED_SEGMENTS
                    + " where s.item_id=:i and s.voice_id = any(:vs) and s.speaker_label is null"
                    " order by s.document_id, s.seq"
                ),
                {"i": item, "vs": gone},
            ).all():
                key = {"item_id": item, "document_id": r.document_id, "seq": r.seq}
                if ctx.rows.update("segments", key, {"speaker_label": r.voice_id}):
                    counts["segments_label_set_to_voice"] += 1

    def _diagnostics(self, ctx: RowContext, counts: Dict[str, int]) -> None:
        """0073's rule on each written item's diagnostics: every voice states its segments."""
        items = sorted(self._pending)
        states = states_of(held_by(ctx.conn, items))
        for item in items:
            body = ctx.conn.execute(
                text(
                    "select body from corpus.item_sidecars where item_id=:i"
                    " and kind='speaker_diagnostics'"
                ),
                {"i": item},
            ).scalar()
            if body is None:
                continue
            after, changed = diagnostics_agreed(body, states.get(item, {}))
            if not changed:
                continue
            ctx.rows.update(
                "item_sidecars",
                {"item_id": item, "kind": "speaker_diagnostics"},
                {"body": after, "updated_at": func.now()},
            )
            counts["diagnostics_files_agreed"] += 1
            counts["diagnostics_voices_agreed"] += changed

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: the listed voices as listed, nothing else changed, the
        cleaned prefixes by voice, 0073's rule on the listed items, every quote slicing, and only
        the expected duplicate names."""
        held = held_by(conn, sorted(self._items))
        bad = (
            self._bad_voices(conn)
            + self._bad_scope(conn)
            + self._bad_cleaned(conn)
            + self._bad_rule(conn, held)
            + self._bad_people(conn)
        )
        dups = duplicates_after(held, self._items)
        if dups != self._dups:
            bad.append(f"duplicate names {sorted(dups.items())}, expected {sorted(self._dups)}")
        if bad:
            return False, f"{len(bad)} problem(s), e.g. {bad[:3]}"
        n = sum(len(v) for v in self._pending.values())
        return True, (
            f"{n} voice(s) in {len(self._pending)} item(s) as listed; the remaining duplicate "
            f"name(s) {sorted(k[1] for k in dups)} as expected"
        )

    def _bad_voices(self, conn: Connection) -> List[str]:
        """Each listed voice holds its new label in raw and adfree, and no old turn prefix."""
        bad: List[str] = []
        for item, voices in self._pending.items():
            for v in voices.values():
                for variant, label, text_ in conn.execute(
                    text(
                        "select d.variant, s.speaker_label, s.text from corpus.documents d"
                        " join corpus.segments s on s.document_id=d.document_id"
                        " and s.item_id=d.item_id where d.item_id=:i"
                        " and d.variant in ('raw','adfree') and d.supersedes_id is null"
                        " and s.voice_id=:v"
                    ),
                    {"i": item, "v": v.voice},
                ).all():
                    if label != (v.new or v.voice):
                        bad.append(f"item {item} {v.voice} {variant} label {label!r}")
                        break
                    if v.old and (text_.startswith(f"{v.old}:") or f"\n{v.old}:" in text_):
                        bad.append(f"item {item} {v.voice} {variant} keeps the prefix {v.old!r}")
                        break
        return bad

    def _bad_scope(self, conn: Connection) -> List[str]:
        """No unlisted voice of a written item changed, and no item outside the list was written."""
        bad: List[str] = []
        now = self._unlisted(conn)
        for key, digest in self._others.items():
            if now.get(key) != digest:
                bad.append(f"item {key[0]} {key[1]}: an unlisted voice changed")
        if self._rows is not None:
            outside = sorted(
                m
                for m in self._rows.writes
                if not (m.startswith(_ITEM) and int(m[len(_ITEM) :]) in self._items)
            )
            bad += [f"written outside the listed items: {m}" for m in outside[:5]]
        return bad

    def _bad_cleaned(self, conn: Connection) -> List[str]:
        """Each cleaned turn prefix of a written item, in order, is what its label named before
        mapped to its voice's label after."""
        bad: List[str] = []
        for item, targets in self._cleaned.items():
            want = [targets.get(label, label) for label in self._cleaned_before[item]]
            got = self._cleaned_prefixes(conn, item)
            if got != want:
                at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), len(got))
                bad.append(f"item {item} cleaned prefixes do not follow their voices at turn {at}")
        return bad

    def _bad_rule(self, conn: Connection, held: Mapping[Tuple[int, str], Held]) -> List[str]:
        """0073's rule on the written items, their diagnostics, and every quote slicing."""
        bad: List[str] = []
        states = states_of(held)
        for (item, voice), by in held.items():
            for variant, pairs in by.items():
                for label, vtype in pairs:
                    if label is None:
                        bad.append(f"item {item} {voice} {variant}: a null label")
                    elif label == voice and vtype is None:
                        bad.append(f"item {item} {voice} {variant}: an untyped voice id")
                    elif label != voice and vtype is not None:
                        bad.append(f"item {item} {voice} {variant}: {label!r} typed {vtype!r}")
        for item in self._pending:
            body = conn.execute(
                text(
                    "select body from corpus.item_sidecars where item_id=:i"
                    " and kind='speaker_diagnostics'"
                ),
                {"i": item},
            ).scalar()
            if body is not None and diagnostics_agreed(body, states.get(item, {}))[1]:
                bad.append(f"item {item} diagnostics disagree with the segments")
            bad.extend(_slicing_problems(conn, item, self._corrected))
        return bad

    def _bad_people(self, conn: Connection) -> List[str]:
        """No known host demoted; each override holds; no role removed but a replaced mention or
        an overridden role."""
        bad: List[str] = []
        roles = self._person_roles(conn)
        seated = {(i, p) for i, p, r in roles if r in ("host", "guest")}
        bad += [f"item {i}: known host {p} demoted" for i, p in sorted(self._known - seated)]
        named = {
            (item, v.entity, v.new_role or "guest")
            for item, voices in self._pending.items()
            for v in voices.values()
            if v.new and v.entity is not None
        }
        for (i, p), want in sorted(self._overridden.items()):
            if {r for j, q, r in roles if (j, q) == (i, p) and r in ("host", "guest")} != {want}:
                bad.append(f"item {i}: person {p} does not hold the listed role {want!r} alone")
            edge = conn.execute(
                text(
                    "select edge_props from corpus.item_entities where item_id=:i"
                    " and entity_id=:p and role='contributes_to'"
                ),
                {"i": i, "p": p},
            ).all()
            if edge and edge[0][0] != [{"role": want}]:
                bad.append(f"item {i}: person {p} edge says {edge[0][0]!r}, not {want!r}")
        for i, p, r in sorted(self._roles - roles):
            if (i, p) in self._overridden and r in ("host", "guest"):
                continue
            if r != "mentioned" or not any((i, p, x) in roles for x in ("host", "guest")):
                bad.append(f"item {i}: person {p} lost {r!r}, not a replaced mention")
            elif not any(n[0] == i and n[1] == p for n in named):
                bad.append(f"item {i}: person {p} replaced a mention without a listed name")
        return bad
