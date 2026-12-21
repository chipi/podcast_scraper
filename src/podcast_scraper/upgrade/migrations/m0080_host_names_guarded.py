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

- the cleaned variant is decided per prefix by the raw turn its text aligns to (Revision 2, record
  §4 "Revision 2 after the second step-5 read"): a prefix aligned to a listed voice and saying its
  old name takes its new one; one on a label two listed voices trade takes it only on a close,
  clear pair (ratio 0.8, margin 0.15 over the runner-up within 3 turns); an unaligned one takes its
  label's one name after only when its label is not traded and no pair without the 20-character
  floor says another voice; every other prefix is left. In one pass, so a swap cannot chain;
- a host or guest the writer would demote to ``mentioned`` is kept when they are a known host of the
  item (the speaker diagnostics' known and detected hosts and host pool, the context sidecar's
  hosts), by Common's same-person rule (roster.py ``_same_person_name``, restated): a voice left
  unnamed is no evidence the host was absent.

Then 0073's rule (applied before 0080) over the listed voices: an unnamed voice's segments take the
voice id as their label, and each written item's diagnostics voice states what its segments state.
Last, the list's ``role_overrides``: a person role the read decides against the stored roles (item
2312's David Gelles, guest; database, 2026-12-13), written to ``person_roles`` and the person's
``contributes_to`` edge as listed. Then each written item's ``turns`` sidecar, rebuilt from its
rows after by the stage that owns the turns builder (``stage_hooks.turns_document_from_rows``;
Common's 0076 builder, private to Public by ADR-170), except an item the builder cannot build
that ``ctx.options["turns_left"]`` (default ``TURNS_LEFT``) accepts leaving.

Refuses, writing nothing, on a listed voice whose raw segments hold neither its listed old state
nor its new one, a new name with no person entity, no stage providing the turns builder, an item
it cannot build that is not left, or a stored person under a listed old name with no person id. A
voice already in its new state is left. Verify, in the apply's transaction: the listed voices hold
their new state in raw and adfree and keep no old turn prefix; no other voice of a listed item
changed its label or type; no item outside the list was written; the cleaned prefixes as
``m0080_cleaned_check`` decides them from the state before (its own implementation, sharing
nothing with the writer), in buckets equal to ``EXPECTED_CLEANED``; every raw, adfree and cleaned
text changed only in its turn-prefix labels; the turns before as the builder makes them from the
rows before, and after changed only in labels, roles, types and character offsets, with the raw
labels after; the left turns untouched; 0073's rule holds on the listed items; every evidence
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from sqlalchemy import func, text
from sqlalchemy.engine import Connection

from ... import stage_hooks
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
from .m0080_cleaned_check import cleaned_check, labels_only_changed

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

#: The cleaned buckets (record §4 "Revision 2 after the second step-5 read").
CLEANED_BUCKETS = (
    "rewritten_aligned",
    "rewritten_by_label",
    "left_already_target",
    "left_names_another",
    "left_unlisted",
    "left_swap_below_guard",
    "left_unaligned_swap",
    "left_unaligned_unchanged",
    "left_unguarded_disagrees",
)
#: The buckets dated on c_mv_b before code (``predict_exact_r3.out``); verify compares the check's
#: buckets with these. Prod may differ: a mismatch there is a plan difference read at step 10.
EXPECTED_CLEANED: Mapping[str, int] = {
    "rewritten_aligned": 2439,
    "rewritten_by_label": 201,
    "left_already_target": 8,
    "left_names_another": 34,
    "left_unlisted": 1611,
    "left_swap_below_guard": 30,
    "left_unaligned_swap": 266,
    "left_unaligned_unchanged": 246,
    "left_unguarded_disagrees": 1,
}
#: Items whose turns the builder cannot build and the run leaves (database, 2026-12-14, option a:
#: item 2312, two adjacent voices sharing one name).
TURNS_LEFT = (2312,)

#: The writer's alignment guard (record §4 Revision 2, condition 2).
_MIN_CHARS, _RATIO, _SWAP_RATIO, _SWAP_MARGIN, _WINDOW = 20, 0.6, 0.8, 0.15, 3

_COUNTS = _VOICE_COUNTS + (
    "listed_voices",
    "cleaned_prefixes_rewritten",
    *(f"cleaned_{b}" for b in CLEANED_BUCKETS),
    "turns_updated",
    "turns_unchanged",
    "turns_inserted",
    "turns_left",
    "demotions_kept_known_host",
    "role_overrides",
    "segments_label_set_to_voice",
    "diagnostics_files_agreed",
    "diagnostics_voices_agreed",
)


def _list_data(raw: bytes) -> Any:
    # Strict UTF-8, as read_text read it: json.loads on bytes would strip a BOM, detect UTF-16/32
    # and decode surrogates.
    return json.loads(raw.decode("utf-8"))


def load_list(path: Path = LIST_FILE) -> Tuple[Dict[Key, Entry], Duplicates]:
    """The frozen list and the names it expects on two voices of one episode after the apply."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Tuple[Dict[Key, Entry], Duplicates]:
    """:func:`load_list` from the file's bytes, so the apply parses and hashes one read."""
    data = _list_data(raw)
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
    return parse_overrides(path.read_bytes())


def parse_overrides(raw: bytes) -> List[Tuple[str, str, str, str]]:
    """:func:`load_overrides` from the file's bytes."""
    data = _list_data(raw)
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


class _Pair(NamedTuple):
    raw: int
    ratio: float
    margin: float


def _turns_of(rows: Sequence[Tuple[int, Optional[str], str]]) -> List[List[Any]]:
    """``[label, voice, seq, k, text]`` per ``Name:`` prefix of ``(seq, voice, text)`` rows, ``k``
    its index among its segment's prefixes, its text running to the next prefix; text before a
    segment's first prefix, or a segment with none, runs on the turn before."""
    out: List[List[Any]] = []
    for seq, voice, t in rows:
        t = t or ""
        ms = list(TURN.finditer(t))
        if not ms:
            if out:
                out[-1][4] += t
            continue
        if ms[0].start() > 0 and out:
            out[-1][4] += t[: ms[0].start()]
        for k, m in enumerate(ms):
            end = ms[k + 1].start() if k + 1 < len(ms) else len(t)
            out.append([m.group(1), voice, seq, k, t[m.end() : end]])
    return out


def _alike(x: str, y: str) -> float:
    return difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()


def _paired(rt: List[List[Any]], ct: List[List[Any]], min_chars: int) -> Dict[int, _Pair]:
    """Cleaned turn index -> its raw turn, ratio and margin: difflib's equal and replace blocks over
    the turns' normalised first 80 characters, position by position, kept from ``_RATIO`` with both
    texts non-empty and ``min_chars`` long."""

    def key(s: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()[:80]

    a, b = [key(x[4]) for x in rt], [key(x[4]) for x in ct]
    out: Dict[int, _Pair] = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag not in ("equal", "replace"):
            continue
        for i, j in zip(range(i1, i2), range(j1, j2)):
            if not a[i] or not b[j] or len(a[i]) < min_chars or len(b[j]) < min_chars:
                continue
            r = _alike(a[i], b[j])
            if r < _RATIO:
                continue
            near = range(max(0, i - _WINDOW), min(len(a), i + _WINDOW + 1))
            out[j] = _Pair(i, r, r - max((_alike(a[x], b[j]) for x in near if x != i), default=0.0))
    return out


def cleaned_decisions(
    rsegs: Sequence[Any], csegs: Sequence[Any], voices: Mapping[str, _Voice]
) -> Tuple[Dict[Tuple[int, int], str], Counter]:
    """The writer's decision per cleaned prefix on a label a raw voice holds: ``{(seq, k): label
    after}`` for the prefixes it rewrites, and the count per bucket (``CLEANED_BUCKETS``). ``rsegs``
    are raw's rows before the write (``seq, voice_id, speaker_label, text``), ``csegs`` cleaned's
    (``seq, text``)."""
    by_label, _split = cleaned_targets(rsegs, voices)
    held = {x for r in rsegs if r.voice_id for x in (r.speaker_label or r.voice_id, r.voice_id)}
    traded = {voices[v].old or v for v in voices} & {voices[v].new or v for v in voices}
    rt = _turns_of([(r.seq, r.voice_id, r.text) for r in rsegs])
    ct = _turns_of([(c.seq, None, c.text) for c in csegs])
    guarded = _paired(rt, ct, _MIN_CHARS)
    unguarded: Optional[Dict[int, _Pair]] = None
    decided: Dict[Tuple[int, int], str] = {}
    counts: Counter = Counter()
    for j, (label, _v, seq, k, _t) in enumerate(ct):
        if label not in held:
            continue
        p = guarded.get(j)
        if (
            p is not None
            and label in traded
            and not (p.ratio >= _SWAP_RATIO and p.margin >= _SWAP_MARGIN)
        ):
            counts["left_swap_below_guard"] += 1
        elif p is not None:
            voice = rt[p.raw][1]
            v = voices.get(voice)
            if v is None:
                counts["left_unlisted"] += 1
            elif label == (v.new or v.voice):
                counts["left_already_target"] += 1
            elif label != (v.old or v.voice):
                counts["left_names_another"] += 1
            else:
                decided[(seq, k)] = v.new or v.voice
                counts["rewritten_aligned"] += 1
        elif label in traded:
            counts["left_unaligned_swap"] += 1
        elif by_label.get(label, label) != label:
            if unguarded is None:
                unguarded = _paired(rt, ct, 0)
            q = unguarded.get(j)
            w = voices.get(rt[q.raw][1]) if q is not None else None
            if q is not None and not (w is not None and label == (w.old or w.voice)):
                counts["left_unguarded_disagrees"] += 1
            else:
                decided[(seq, k)] = by_label[label]
                counts["rewritten_by_label"] += 1
        else:
            counts["left_unaligned_unchanged"] += 1
    return decided, counts


def _span(x: Mapping[str, Any]) -> Any:
    if x.get("char_start") is None or x.get("char_end") is None:
        return None
    return int(x["char_end"]) - int(x["char_start"])


def _turns_moved(
    item: int, old: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]], listed: Set[str]
) -> List[str]:
    """Verify's comparison of an item's turns before and after: the same turns in the same order
    with the same keys, times and segments; only a listed voice's label, role and type may change,
    and character offsets may move but every turn and sentence keeps its span's length."""
    if len(old) != len(new):
        return [f"item {item}: {len(old)} turns before, {len(new)} after"]
    bad: List[str] = []
    for n, (a, b) in enumerate(zip(old, new)):
        free = {"char_start", "char_end", "sentences"}
        if a.get("speaker") in listed:
            free |= {"speaker_label", "speaker_role", "voice_type"}
        changed = sorted(k for k in set(a) | set(b) if k not in free and a.get(k) != b.get(k))
        sa, sb = a.get("sentences") or [], b.get("sentences") or []
        if _span(a) != _span(b):
            changed.append("span")
        if len(sa) != len(sb) or any(
            _span(x) != _span(y)
            or {k: v for k, v in x.items() if k not in ("char_start", "char_end")}
            != {k: v for k, v in y.items() if k not in ("char_start", "char_end")}
            for x, y in zip(sa, sb)
        ):
            changed.append("sentences")
        if changed:
            bad.append(f"item {item}: turn {n} ({a.get('turn_id')}) changed {changed}")
    return bad


def _rows_knowable(body: Mapping[str, Any]) -> Dict[str, Any]:
    """A turns body without ``source.segments_sha256``, the file-era segments.json digest a build
    from rows cannot know (record §4, the deviation found at the dry run: 18 file-era sidecars on
    c_mv_b). Every other field stays compared."""
    out = dict(body)
    if isinstance(out.get("source"), Mapping):
        out["source"] = {k: v for k, v in out["source"].items() if k != "segments_sha256"}
    return out


def _canonical(doc: Any) -> str:
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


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
        segs = self.q(
            "select seq, text from corpus.segments where item_id=:i and document_id=:d"
            " order by seq",
            i=self.item,
            d=doc,
        )
        decided, buckets = cleaned_decisions(rsegs, segs, self.voices)
        for bucket, n in buckets.items():
            self.counts[f"cleaned_{bucket}"] += n
        texts: List[str] = []
        any_change = False
        for s in segs:
            out, last = [], 0
            for k, m in enumerate(TURN.finditer(s.text)):
                label = decided.get((s.seq, k))
                if label is None:
                    continue
                a, b = m.span(1)
                out.append(s.text[last:a] + label)
                last = b
                self.counts["cleaned_prefixes_rewritten"] += 1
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
            if lab not in olds:
                continue
            try:
                pid_of_label = person_id(lab)
            except ValueError as exc:
                raise RowsRefused(
                    f"{MIGRATION_ID}: item {self.item}: stored person {pid} under the listed old "
                    f"name {lab!r} has no person id ({exc})"
                ) from exc
            if pid_of_label in on_voice or nat in on_voice:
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
    expected_cleaned: Mapping[str, int] = EXPECTED_CLEANED

    def __init__(self) -> None:
        self._overrides: List[Tuple[str, str, str, str]] = []
        self._list_sha = ""
        self._pending: Dict[int, Dict[str, _Voice]] = {}
        self._items: Dict[int, str] = {}
        self._others: Dict[Tuple[int, str], str] = {}
        #: Per written item, before any write: ``{variant: [(seq, voice, label, text)]}``, and
        #: ``turns`` (the stored body or None) and ``built`` (the hook's build over the rows).
        self._before: Dict[int, Dict[str, Any]] = {}
        self._turns_left: List[int] = []
        self._left: Set[int] = set()
        self._roles: Set[Tuple[int, int, str]] = set()
        self._known: Set[Tuple[int, int]] = set()
        self._overridden: Dict[Tuple[int, int], str] = {}
        self._dups: Duplicates = {}
        self._corrected: Set[int] = set()
        self._rows: Optional[Rows] = None

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """The listed voices, then 0073's rule over them."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        # One read: the voices, the duplicates, the overrides and the printed hash are its bytes.
        raw = self.list_file.read_bytes()
        listed, self._dups = parse_list(raw)
        self._overrides = parse_overrides(raw)
        self._list_sha = hashlib.sha256(raw).hexdigest()
        self._pending = self._pending_voices(ctx.conn, listed, counts)
        self._others = self._unlisted(ctx.conn)
        if self._pending and not stage_hooks.provides_turns_document_from_rows():
            raise RowsRefused(
                f"{MIGRATION_ID}: no stage provides turns_document_from_rows, so the written "
                "items' turns sidecars cannot be rebuilt (Common's stage_owners registers it)"
            )
        self._turns_left = sorted(int(i) for i in ctx.options.get("turns_left", TURNS_LEFT))
        self._before = {item: self._state_before(ctx.conn, item) for item in self._pending}
        for item, before in sorted(self._before.items()):
            if before["built"] is None and item not in self._turns_left:
                raise RowsRefused(
                    f"{MIGRATION_ID}: item {item}: its turns cannot be built ({before['how']}) "
                    f"and it is not in turns_left {self._turns_left}"
                )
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
        self._turns(ctx, counts)
        list_sha = self._list_sha
        buckets = ", ".join(f"{b} {counts[f'cleaned_{b}']}" for b in CLEANED_BUCKETS)
        return RowResult(
            item_ids=set(self._pending) | {i for i, _p in self._overridden},
            message=(
                f"{counts['voices_written']} voice(s) in {counts['episodes_written']} episode(s) "
                f"named as revision 3.2.2 reads them; {counts['voices_as_listed']} already as "
                f"listed; {counts['cleaned_prefixes_rewritten']} cleaned prefix(es) rewritten "
                f"({buckets}); turns updated {counts['turns_updated']}, unchanged "
                f"{counts['turns_unchanged']}, inserted {counts['turns_inserted']}; turns left "
                f"{sorted(self._left)} of turns_left {self._turns_left}; "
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
    def _texts(conn: Connection, item: int) -> Dict[str, List[Tuple[int, Any, Any, str]]]:
        """The item's current transcript segments, ``{variant: [(seq, voice, label, text)]}``."""
        out: Dict[str, List[Tuple[int, Any, Any, str]]] = defaultdict(list)
        for variant, seq, voice, label, text_ in conn.execute(
            text(
                "select d.variant, s.seq, s.voice_id, s.speaker_label, s.text"
                " from corpus.documents d join corpus.segments s on s.document_id=d.document_id"
                " and s.item_id=d.item_id where d.item_id=:i and d.kind='transcript'"
                " and d.supersedes_id is null order by d.variant, s.seq"
            ),
            {"i": item},
        ).all():
            out[str(variant)].append((int(seq), voice, label, text_ or ""))
        return dict(out)

    @staticmethod
    def _built(conn: Connection, item: int) -> Tuple[Optional[Dict[str, Any]], str]:
        """The turns builder's document over the item's raw rows as they stand, and how."""
        meta = conn.execute(
            text(
                "select ci.language, (select f.transcript_path from corpus.audio_fingerprints f"
                " where f.item_id = ci.item_id and f.transcript_path is not null"
                " order by f.recorded_at desc nulls last, f.digest limit 1) as transcript_path"
                " from corpus.content_items ci where ci.item_id=:i"
            ),
            {"i": item},
        ).one()
        rows = conn.execute(
            text(
                "select s.item_id, s.seq, s.start_ms, s.end_ms, s.speaker_label, s.text,"
                " s.voice_id, s.speaker_role, s.voice_type"
                " from corpus.documents d join corpus.segments s"
                " on s.document_id=d.document_id and s.item_id=d.item_id where d.item_id=:i"
                " and d.kind='transcript' and d.variant='raw' and d.supersedes_id is null"
                " order by s.seq"
            ),
            {"i": item},
        ).all()
        return stage_hooks.turns_document_from_rows(rows, meta.language, meta.transcript_path)

    @staticmethod
    def _stored_turns(conn: Connection, item: int) -> Optional[Dict[str, Any]]:
        body: Optional[Dict[str, Any]] = conn.execute(
            text("select body from corpus.item_sidecars where item_id=:i and kind='turns'"),
            {"i": item},
        ).scalar()
        return body

    def _state_before(self, conn: Connection, item: int) -> Dict[str, Any]:
        """What verify compares the write with, read before any write."""
        built, how = self._built(conn, item)
        return {
            "texts": self._texts(conn, item),
            "turns": self._stored_turns(conn, item),
            "built": built,
            "how": how,
        }

    def _turns(self, ctx: RowContext, counts: Dict[str, int]) -> None:
        """Each written item's turns sidecar rebuilt from its rows after, through the receipts; an
        item the builder cannot build is left when ``turns_left`` names it, else refused."""
        self._left = set()
        for item in sorted(self._pending):
            doc, how = self._built(ctx.conn, item)
            stored = self._before[item]["turns"]
            if doc is None:
                if item not in self._turns_left:
                    raise RowsRefused(
                        f"{MIGRATION_ID}: item {item}: its turns after cannot be built ({how}) "
                        f"and it is not in turns_left {self._turns_left}"
                    )
                self._left.add(item)
                counts["turns_left"] += 1
            elif stored is None:
                ctx.rows.insert("item_sidecars", {"item_id": item, "kind": "turns", "body": doc})
                counts["turns_inserted"] += 1
            elif _canonical(stored) == _canonical(doc):
                counts["turns_unchanged"] += 1
            else:
                ctx.rows.update(
                    "item_sidecars",
                    {"item_id": item, "kind": "turns"},
                    {"body": doc, "updated_at": func.now()},
                )
                counts["turns_updated"] += 1

    def _role_overrides(self, ctx: RowContext, counts: Dict[str, int]) -> None:
        """Each listed exception: the person holds the listed role, alone of host and guest, and
        their ``contributes_to`` edge says it."""
        self._overridden = {}
        by_ep = {ep: item for item, ep in self._items.items()}
        for ep, person, role, _why in self._overrides:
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
            + self._bad_texts(conn)
            + self._bad_rule(conn, held)
            + self._bad_people(conn)
            + self._bad_turns(conn)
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

    def _bad_texts(self, conn: Connection) -> List[str]:
        """The cleaned prefixes as ``m0080_cleaned_check`` decides them from the state before (not
        the writer's code), its buckets equal to ``expected_cleaned``; every raw, adfree and
        cleaned text changed only in turn-prefix labels."""
        bad: List[str] = []
        total: Counter = Counter()
        for item, before in sorted(self._before.items()):
            after = self._texts(conn, item)
            was = before["texts"]
            voices = {v.voice: (v.old, v.new) for v in self._pending[item].values()}
            if "cleaned" in was:
                buckets, problems = cleaned_check(
                    was.get("raw", []),
                    [(s, t) for s, _v, _l, t in was["cleaned"]],
                    [(s, t) for s, _v, _l, t in after.get("cleaned", [])],
                    voices,
                )
                total.update(buckets)
                bad += [f"item {item} {p}" for p in problems]
            for variant in ("raw", "adfree"):
                old = {s: t for s, _v, _l, t in was.get(variant, [])}
                new = {s: t for s, _v, _l, t in after.get(variant, [])}
                if set(old) != set(new):
                    bad.append(f"item {item} {variant}: segments differ in number")
                    continue
                bad += [
                    f"item {item} {variant} seq {s}: text changed outside a prefix label"
                    for s in sorted(old)
                    if not labels_only_changed(old[s], new[s])
                ]
        got = {k: v for k, v in total.items() if v}
        want = {k: v for k, v in self.expected_cleaned.items() if v}
        if got != want:
            bad.append(f"cleaned buckets {sorted(got.items())}, expected {sorted(want.items())}")
        return bad

    def _bad_turns(self, conn: Connection) -> List[str]:
        """The turns before as the builder makes them from the rows before; after, the same turns
        but for the labels, roles and types of listed voices and character offsets (spans keep
        their lengths), carrying the raw labels after; a left item's turns untouched."""
        bad: List[str] = []
        for item, before in sorted(self._before.items()):
            stored, after = before["turns"], self._stored_turns(conn, item)
            if item in self._left:
                if after is None or stored is None or _canonical(after) != _canonical(stored):
                    bad.append(f"item {item}: turns left, but its turns sidecar changed")
                continue
            if stored is not None and _canonical(_rows_knowable(before["built"])) != _canonical(
                _rows_knowable(stored)
            ):
                bad.append(f"item {item}: turns before: the build over the rows before is not the "
                           "stored body")  # fmt: skip
            if after is None:
                bad.append(f"item {item}: no turns sidecar after")
                continue
            new = after.get("turns") or []
            labels = {
                lab
                for _s, voice, lab, _t in self._texts(conn, item).get("raw", [])
                if voice is not None
            }
            if {t.get("speaker_label") for t in new} != labels:
                bad.append(f"item {item}: turns labels are not the raw labels after")
            bad += [
                f"item {item}: turns keep the old label {v.old!r}"
                for v in self._pending[item].values()
                if v.old
                and v.old not in labels
                and any(t.get("speaker_label") == v.old for t in new)
            ]
            if stored is not None:
                bad += _turns_moved(item, stored.get("turns") or [], new, set(self._pending[item]))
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
