"""0073 — every record of a voice says the same thing on rows (batch 3; rebuilds withdrawn 0057).

Record: ``docs/wip/changes/0073_voice_records_agree.md``. Per served podcast episode and voice,
the segments of the raw and adfree variants, the ``speaker_diagnostics`` voice and the record's
``speakers`` entry agree on the name and the type, and the type follows the roster's rule (a named
voice is ``person``, written as no segment type; an unnamed one keeps its non-person type). 0057's
authority (its §3): the segments' label is the name, the type follows the rule over it, and the
diagnostics and the record follow the segments.

Two parts, in this order, in one transaction:

1. The listed voices (``upgrade/lists/0073_voice_records_agree.json``): the operator's three
   organisation unnamings, the two reviewed renames, a named voice typed ``unidentified``, and a
   record placing a name its voice's segments do not carry. Each is written by 0072's per-voice
   writer (``m0072._ItemWrite``), with every surface built from a voice's name; a reviewed name
   with no person entity gets one, as the importer mints it (``corpus_entities.entity_row``).
2. The rule, over every served podcast episode, in the speaker columns only (no text changes):
   a segment with a voice and no label takes the voice id as its label (the roster's
   ``label_for``); a segment whose label is its voice id and has no type is ``unknown`` (the reading
   the GI writer already gives it); then each diagnostics voice with segments takes its name and
   type from them. A voice with no segments keeps its diagnostics entry (the writer lists every
   voice of the roster).

Refuses, writing nothing, on a listed voice whose raw segments do not hold the listed old state.
Verify, in the apply's transaction: no current raw or adfree segment of a served episode keeps a
null label on a voice, an untyped voice-id label or a typed name; every diagnostics voice with
segments agrees with them; the listed voices hold their new state; and every evidence row of a
written item slices. Undo restores the receipts.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

from sqlalchemy import func, text
from sqlalchemy.engine import Connection

from ...db.corpus_entities import entity_row
from ...identity.slugify import person_id
from ..rows import RowContext, RowMigration, RowResult, RowsRefused
from .m0072_published_names_completed import (
    _COUNTS as _VOICE_COUNTS,
    _ItemWrite,
    _slicing_problems,
    _Voice,
)

MIGRATION_ID = "0073_voice_records_agree"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: ``(episode natural id, voice)`` -> ``(old name or None, new name or None, role, why)``.
Key = Tuple[str, str]
Entry = Tuple[Optional[str], Optional[str], Optional[str], str]
#: A voice as its segments state it: ``(name or None, type)``.
State = Tuple[Optional[str], str]

_COUNTS = _VOICE_COUNTS + (
    "listed_voices",
    "entities_minted",
    "segments_label_set_to_voice",
    "segments_typed_unknown",
    "diagnostics_files_changed",
    "diagnostics_voices_agreed",
)

#: The current raw and adfree transcript segments of served podcast episodes.
_SERVED_SEGMENTS = (
    " from corpus.segments s join corpus.documents d on d.document_id = s.document_id"
    " and d.item_id = s.item_id and d.kind = 'transcript' and d.variant in ('raw', 'adfree')"
    " and d.supersedes_id is null join corpus.content_items ci on ci.item_id = d.item_id"
    " and ci.served = 1 and ci.content_type = 'podcast_episode'"
)

_DISAGREEING = (
    "select s.item_id, s.document_id, s.seq, s.speaker_label, s.voice_id, s.voice_type"
    + _SERVED_SEGMENTS
    + " where s.voice_id is not null and (s.speaker_label is null"
    " or (s.speaker_label = s.voice_id and s.voice_type is null))"
    " order by s.item_id, s.document_id, s.seq"
)

_TYPED_NAMES = (
    "select s.item_id, s.voice_id, s.speaker_label, s.voice_type"
    + _SERVED_SEGMENTS
    + " where s.voice_id is not null and s.speaker_label is not null"
    " and s.speaker_label <> s.voice_id and s.voice_type is not null limit 5"
)

_DIAGNOSTICS = (
    "select c.item_id, c.body from corpus.item_sidecars c join corpus.content_items ci"
    " on ci.item_id = c.item_id and ci.served = 1 and ci.content_type = 'podcast_episode'"
    " where c.kind = 'speaker_diagnostics' order by c.item_id"
)


def load_list(path: Path = LIST_FILE) -> Dict[Key, Entry]:
    """The frozen list, ``{(episode id, voice): (old, new, role, why)}``; every entry names the
    authority it applies."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[Key, Entry] = {}
    for ep, voice, old, new, role, why in data["voices"]:
        key = (str(ep), str(voice))
        if key in out:
            raise RowsRefused(f"{MIGRATION_ID}: {key} is listed twice")
        if not str(why or "").strip():
            raise RowsRefused(f"{MIGRATION_ID}: {key} names no authority")
        out[key] = (old or None, new or None, role or None, str(why))
    return out


def voice_state(
    labels: Set[Optional[str]], types: Set[Optional[str]], voice: str
) -> Optional[State]:
    """A voice's name and type as its segments state them, by the roster's rule: one label other
    than the voice id is the name, typed ``person``; only the voice id (or none) is no name, with
    the segments' one type (``unknown`` where untyped). ``None`` when the segments disagree among
    themselves, which the rule leaves to a reader."""
    named = {x for x in labels if x is not None and x != voice}
    if named:
        return (next(iter(named)), "person") if len(named) == 1 == len(labels) else None
    kinds = {t or "unknown" for t in types}
    return (None, next(iter(kinds))) if len(kinds) == 1 else None


def diagnostics_agreed(
    body: Mapping[str, Any], states: Mapping[str, State]
) -> Tuple[Dict[str, Any], int]:
    """The diagnostics with each voice that has segments stating what they state, and how many
    voices changed. A renamed voice's ``source`` is ``roster`` (as Common m0025 marks a rewrite),
    an unnamed one's ``raw``; ``role`` and the decision trace are kept."""
    out: Dict[str, Any] = json.loads(json.dumps(body))
    changed = 0
    for v in out.get("voices") or []:
        if not isinstance(v, dict) or v.get("voice") not in states:
            continue
        before = dict(v)
        name, vtype = states[v["voice"]]
        if name:
            if str(v.get("resolved_name") or "").lower() != name.lower():
                v["source"] = "roster"
            v.update(resolved_name=name, named=True, voice_type="person")
        else:
            if v.get("named") or v.get("resolved_name") != v["voice"]:
                v["source"] = "raw"
            v.update(resolved_name=v["voice"], named=False, voice_type=vtype)
        changed += int(v != before)
    return out, changed


def voice_states(conn: Connection) -> Dict[int, Dict[str, State]]:
    """Per served item and voice, its state from its raw segments (adfree where it has no raw
    segment); a voice whose segments disagree among themselves is left out."""
    seen: Dict[Tuple[int, str], Dict[str, Tuple[Set[Optional[str]], Set[Optional[str]]]]] = {}
    for item, voice, variant, label, vtype in conn.execute(
        text(
            "select s.item_id, s.voice_id, d.variant, s.speaker_label, s.voice_type"
            + _SERVED_SEGMENTS
            + " where s.voice_id is not null group by 1, 2, 3, 4, 5"
        )
    ).all():
        labels, types = seen.setdefault((int(item), str(voice)), {}).setdefault(
            str(variant), (set(), set())
        )
        labels.add(label)
        types.add(vtype)
    out: Dict[int, Dict[str, State]] = defaultdict(dict)
    for (item, voice), by_variant in seen.items():
        labels, types = by_variant.get("raw") or by_variant["adfree"]
        state = voice_state(labels, types, voice)
        if state is not None:
            out[item][voice] = state
    return dict(out)


class VoiceRecordsAgreeMigration(RowMigration):
    """0073: a voice's segments, diagnostics and record agree, and its type follows its name."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0072.
    to_version = "2.8.23"
    description = "Make every record of a voice agree with its segments on rows (rebuilds 0057)"

    list_file: Path = LIST_FILE

    def __init__(self) -> None:
        self._listed: Dict[int, Dict[str, _Voice]] = {}
        self._corrected: Set[int] = set()

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """The listed voices, then the rule over every served episode."""
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        self._listed = self._pending(ctx, load_list(self.list_file), counts)
        self._corrected = set()
        for item, voices in sorted(self._listed.items()):
            _ItemWrite(ctx, item, voices, counts, self._corrected).run()
        touched: Set[int] = set(self._listed)
        touched |= self._segments(ctx, counts)
        touched |= self._diagnostics(ctx, counts)
        list_sha = hashlib.sha256(self.list_file.read_bytes()).hexdigest()
        return RowResult(
            item_ids=touched,
            message=(
                f"{counts['listed_voices']} listed voice(s); "
                f"{counts['segments_label_set_to_voice']} segment label(s) set to the voice id, "
                f"{counts['segments_typed_unknown']} typed unknown; "
                f"{counts['diagnostics_voices_agreed']} diagnostics voice(s) in "
                f"{counts['diagnostics_files_changed']} file(s) agreed; list "
                f"{self.list_file.name} sha256 {list_sha}"
            ),
            counts=counts,
        )

    # -- the listed voices

    def _pending(
        self, ctx: RowContext, listed: Mapping[Key, Entry], counts: Dict[str, int]
    ) -> Dict[int, Dict[str, _Voice]]:
        """The listed voices by item, each checked to hold its listed old state."""
        conn = ctx.conn
        out: Dict[int, Dict[str, _Voice]] = defaultdict(dict)
        for (ep, voice), (old, new, role, _why) in sorted(listed.items()):
            item = conn.execute(
                text("select item_id from corpus.content_items where natural_id=:n and served=1"),
                {"n": ep},
            ).scalar()
            if item is None:
                raise RowsRefused(f"{MIGRATION_ID}: {ep} is not a served item")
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
            held = {old} if old is not None else {voice, None}
            if not labels or not labels <= held:
                raise RowsRefused(
                    f"{MIGRATION_ID}: {ep} {voice} holds {sorted(map(str, labels))}, "
                    f"not the listed {old!r}"
                )
            v = _Voice(voice, old, new, role)
            if new:
                v.entity = self._entity(ctx, new, counts)
            out[int(item)][voice] = v
            counts["listed_voices"] += 1
        return dict(out)

    @staticmethod
    def _entity(ctx: RowContext, name: str, counts: Dict[str, int]) -> int:
        """The person entity of ``name``; minted as the importer mints it when absent, its own
        canonical."""
        natural = person_id(name)
        found = ctx.conn.execute(
            text("select entity_id from corpus.entities where natural_id=:n"), {"n": natural}
        ).scalar()
        if found is not None:
            return int(found)
        key = ctx.rows.insert("entities", {**entity_row(natural, name), "canonical_id": None})
        ctx.rows.update("entities", key, {"canonical_id": key["entity_id"]})
        counts["entities_minted"] += 1
        return int(key["entity_id"])

    # -- the rule over every served episode

    def _segments(self, ctx: RowContext, counts: Dict[str, int]) -> Set[int]:
        touched: Set[int] = set()
        for r in ctx.conn.execute(text(_DISAGREEING)).all():
            values: Dict[str, Any] = {}
            if r.speaker_label is None:
                values["speaker_label"] = r.voice_id
            if r.voice_type is None:
                values["voice_type"] = "unknown"
            key = {"item_id": r.item_id, "document_id": r.document_id, "seq": r.seq}
            if ctx.rows.update("segments", key, values):
                touched.add(int(r.item_id))
                counts["segments_label_set_to_voice"] += int("speaker_label" in values)
                counts["segments_typed_unknown"] += int("voice_type" in values)
        return touched

    def _diagnostics(self, ctx: RowContext, counts: Dict[str, int]) -> Set[int]:
        states = voice_states(ctx.conn)
        touched: Set[int] = set()
        for item, body in ctx.conn.execute(text(_DIAGNOSTICS)).all():
            after, changed = diagnostics_agreed(body or {}, states.get(int(item), {}))
            if not changed:
                continue
            ctx.rows.update(
                "item_sidecars",
                {"item_id": item, "kind": "speaker_diagnostics"},
                {"body": after, "updated_at": func.now()},
            )
            touched.add(int(item))
            counts["diagnostics_files_changed"] += 1
            counts["diagnostics_voices_agreed"] += changed
        return touched

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: the rule holds on every served episode, and the listed
        voices hold their new state and their items' evidence slices."""
        bad: List[str] = [
            f"item {r.item_id} doc {r.document_id} seq {r.seq} {r.voice_id} untyped or unlabelled"
            for r in conn.execute(text(_DISAGREEING + " limit 5")).all()
        ]
        bad += [
            f"item {r.item_id} {r.voice_id} named {r.speaker_label!r} typed {r.voice_type!r}"
            for r in conn.execute(text(_TYPED_NAMES)).all()
        ]
        states = voice_states(conn)
        for item, body in conn.execute(text(_DIAGNOSTICS)).all():
            if diagnostics_agreed(body or {}, states.get(int(item), {}))[1]:
                bad.append(f"item {item} diagnostics disagree with the segments")
        for item, voices in self._listed.items():
            for v in voices.values():
                labels = {
                    r[0]
                    for r in conn.execute(
                        text(
                            "select distinct s.speaker_label from corpus.documents d"
                            " join corpus.segments s on s.document_id=d.document_id"
                            " and s.item_id=d.item_id where d.item_id=:i and d.kind='transcript'"
                            " and d.variant in ('raw','adfree') and d.supersedes_id is null"
                            " and s.voice_id=:v"
                        ),
                        {"i": item, "v": v.voice},
                    )
                }
                if labels != {v.new or v.voice}:
                    bad.append(f"item {item} {v.voice} holds {sorted(map(str, labels))}")
            bad.extend(_slicing_problems(conn, item, self._corrected))
        if bad:
            return False, f"{len(bad)} problem(s), e.g. {bad[:3]}"
        n = sum(len(v) for v in self._listed.values())
        return True, f"the rule holds on every served episode; {n} listed voice(s) as listed"
