"""0072 — 0049's published names, completed on rows (batch 3; rebuilds the withdrawn 0064).

Record: ``docs/wip/changes/0072_published_names_completed.md``. 0049's reviewed list (610 voices,
``upgrade/lists/0072_published_names_completed.json``, byte-identical entries) and its step-8
verdicts (``upgrade/verdicts/0072_published_names_completed.tsv``, the list fingerprint unchanged)
decide what each voice holds. On prod's 2026-12-11 rows 543 voices hold the list's state, 15 the
identity ledger's respelling of it, and 52 in 46 episodes neither; this migration writes those 52
and every row surface built from a voice's name:

- ``segments`` of the raw and adfree variants: the speaker columns, and the turn prefix in the
  text (``Name:`` at the start or after a newline) renamed, or set to the voice id when unnaming;
- ``segments`` of the cleaned variant, which has no voice ids: by turn order where its turn labels
  equal raw's (C), else by a label no other voice keeps (B), else left;
- ``documents`` whose text changes: corrected in place (version + 1, ``corrected``, body sha256);
- ``evidence``: offsets shifted past a rewritten prefix, a quote reaching into one takes its new
  slice, and the quote's speaker is the voice's new person (or none);
- ``search_chunks``: offsets shifted the same way, ``speakers`` recomputed;
- ``insights`` first quoted on the voice: voice type, surfaceability, routing and salience;
- ``insight_attribution``: the attribution rule itself (``db.graph.first_speakers``), its
  difference written row by row so undo restores it;
- the person rows (``item_nodes``, ``person_roles``, ``item_entities``), the speaker diagnostics
  sidecar, the record's roster, and ``content_items.updated_at``.

0049's rule for which entries apply is restated here whole (public cannot import Common): Common
m0035 ``_reviewed`` and ``_verdicts``, m0037 ``swap_groups``, m0047
``moves_a_name_within_one_person``. The run refuses, writing nothing, on an entry without a
verdict, an applying ``undecidable`` verdict, a chained rename, a named target without an entity, a
voice in a state that is neither its old one, the list's, nor the ledger's respelling, a segment
with two turn prefixes, or a quote that does not slice after the write. Undo restores the receipts.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.graph import first_speakers
from ...db.schema import insights
from ...identity.slugify import person_id
from .. import reviewer_verdicts as rv
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0072_published_names_completed"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"
VERDICTS_DIR = Path(__file__).resolve().parents[1] / "verdicts"

#: ``(old name, old role, new name, new role, why)``; an empty name side is ``None``.
Entry = Tuple[Optional[str], Optional[str], Optional[str], Optional[str], str]
Key = Tuple[str, str]

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
APPLYING = {"CORRECT", "CORRECT_MISSPELLED"}
#: Common gi value_gate's tiers (``value_gate.py:34-36``), as ``_apply_route_and_tag`` reads them.
TIER_FILLER, TIER_USEFUL = 0, 2
#: m0025's source for a diagnostics voice or roster entry the rewrite placed.
RENAMED_SOURCE = "roster"

_COUNTS = (
    "voices_listed",
    "voices_as_listed",
    "voices_respelled",
    "voices_written",
    "episodes_written",
    "segments_changed",
    "segments_text_rewritten",
    "cleaned_prefixes_aligned",
    "cleaned_prefixes_by_label",
    "cleaned_prefixes_left",
    "documents_corrected",
    "evidence_offsets_moved",
    "evidence_text_rewritten",
    "evidence_speaker_changed",
    "chunks_offsets_moved",
    "chunks_speakers_changed",
    "insights_changed",
    "attribution_removed",
    "attribution_changed",
    "attribution_added",
    "kg_persons_added",
    "kg_roles_set",
    "kg_persons_demoted",
    "kg_contributes_added",
    "diagnostics_voices_changed",
    "roster_entries_changed",
    "roster_voice_on_new_name",
    "roster_voice_left_off_new_name",
    "roster_voice_removed",
    "roster_entries_dropped",
    "roster_name_entry_without_voices",
)


# --- the list and which of its entries apply ------------------------------------------------


def load_list(path: Path = LIST_FILE) -> Dict[Key, Entry]:
    """The frozen list, ``{(episode id, voice): entry}``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[Key, Entry] = {}
    for ep, voice, old, old_role, new, new_role, why in data["voices"]:
        key = (str(ep), str(voice))
        if key in out:
            raise RowsRefused(f"{MIGRATION_ID}: {key} is listed twice")
        if not old and not new:
            raise RowsRefused(f"{MIGRATION_ID}: {key}: both names are empty")
        out[key] = (old or None, old_role or None, new or None, new_role or None, str(why or ""))
    return out


def review_names(listed: Mapping[Key, Entry]) -> Dict[Key, str]:
    """The name each verdict judges: a rename's or naming's new name, an unnaming's old one."""
    return {k: str(e[2] or e[0]) for k, e in listed.items() if e[2] or e[0]}


def swap_groups(listed: Mapping[Key, Entry]) -> List[Set[Key]]:
    """Voices of one episode linked by a name one holds and another takes (Common m0037)."""
    groups: List[Set[Key]] = []
    by_episode: Dict[str, List[Key]] = defaultdict(list)
    for key in listed:
        by_episode[key[0]].append(key)

    def held_then_taken(x: Key, y: Key) -> bool:
        held, taken = listed[x][0], listed[y][2]
        return bool(held) and bool(taken) and str(held).lower() == str(taken).lower()

    for keys in by_episode.values():
        for a in keys:
            for b in keys:
                if a < b and (held_then_taken(a, b) or held_then_taken(b, a)):
                    merged = {a, b}
                    for g in [g for g in groups if g & merged]:
                        merged |= g
                        groups.remove(g)
                    groups.append(merged)
    return groups


def moves_a_name_within_one_person(
    group: Set[Key], listed: Mapping[Key, Entry], verdicts: rv.Verdicts
) -> bool:
    """A two-voice swap moving one person's name from a fragment to the voice holding their own
    claim, both read as that person (Common m0047)."""
    if len(group) != 2:
        return False
    off = next((k for k in group if listed[k][0] and not listed[k][2]), None)
    on = next((k for k in group if listed[k][2] and not listed[k][0]), None)
    if off is None or on is None:
        return False
    person = str(listed[off][0]).lower()
    if str(listed[on][2]).lower() != person:
        return False
    for key in group:
        v = verdicts.get(*key)
        if v is None or v.verdict not in APPLYING or str(v.name).lower() != person:
            return False
    return True


def applied_entries(listed: Mapping[Key, Entry], verdicts: rv.Verdicts) -> Dict[Key, Entry]:
    """0049's rule: the entries that apply. Refused on a missing or ``undecidable`` verdict."""
    missing = [k for k in listed if verdicts.get(*k) is None]
    if missing:
        raise RowsRefused(
            f"{MIGRATION_ID}: {len(missing)} listed voice(s) without a verdict, e.g. {missing[:3]}"
        )
    apply: Dict[Key, Entry] = {}
    for key, entry in listed.items():
        v = verdicts.get(*key)
        assert v is not None
        applies = (entry[2] and v.verdict in APPLYING) or (
            not entry[2] and v.verdict == "WRONG_PERSON"
        )
        if applies and v.basis == rv.UNDECIDABLE:
            raise RowsRefused(f"{MIGRATION_ID}: {key}: an applying verdict on 'undecidable'")
        if applies:
            apply[key] = entry
    for group in swap_groups(listed):
        if not group <= set(apply):
            for key in group:
                apply.pop(key, None)
    for group in swap_groups(listed):
        if not group <= set(apply) and moves_a_name_within_one_person(group, listed, verdicts):
            apply.update({key: listed[key] for key in group})
    return apply


# --- pure rules ---------------------------------------------------------------------------


def rewrite_prefix(text_: str, old: str, new: str) -> Tuple[str, Optional[Tuple[int, int, int]]]:
    """``text_`` with its one turn prefix ``old:`` renamed ``new:``, and ``(index, prefix
    length, delta)``, or the text unchanged and ``None``. Two prefixes in one segment refuse."""
    starts = int(text_.startswith(f"{old}:")) + text_.count(f"\n{old}:")
    if starts > 1:
        raise RowsRefused(f"{MIGRATION_ID}: a segment holds {starts} turn prefixes {old!r}")
    if not starts or old == new:
        return text_, None
    prefix = f"{old}:" if text_.startswith(f"{old}:") else f"\n{old}:"
    i = text_.find(prefix)
    rep = prefix.replace(old, new, 1)
    return text_[:i] + rep + text_[i + len(prefix) :], (i, len(prefix), len(rep) - len(prefix))


def shifted(changed: Mapping[int, Tuple[int, int, int]], seq: int, offset: int) -> int:
    """A segment-relative offset after its segment's prefix was rewritten."""
    if seq in changed:
        i, plen, delta = changed[seq]
        if offset >= i + plen:
            return offset + delta
    return offset


def route_and_tag(tier: int, grounded: bool, surfaceable: Optional[bool]) -> Tuple[str, float]:
    """Common gi ``_apply_route_and_tag``: a stored NULL ``surfaceable`` reads as True."""
    shown = True if surfaceable is None else bool(surfaceable)
    if tier <= TIER_FILLER:
        tag = "drop"
    elif shown and tier >= TIER_USEFUL:
        tag = "surface"
    else:
        tag = "connect"
    salience = round(
        min(1.0, (tier / 3.0) * 0.7 + (0.2 if grounded else 0.0) + (0.1 if shown else 0.0)), 4
    )
    return tag, salience


def diagnostics_after(
    body: Mapping[str, Any], names: Mapping[str, Optional[str]], roles: Mapping[str, Optional[str]]
) -> Dict[str, Any]:
    """The speaker diagnostics with each written voice as Common m0025 leaves it."""
    out: Dict[str, Any] = json.loads(json.dumps(body))
    for v in out.get("voices") or []:
        if not isinstance(v, dict) or v.get("voice") not in names:
            continue
        name = names[v["voice"]]
        if name:
            was = v.get("resolved_name")
            if isinstance(was, str) and was.lower() != name.lower():
                v["source"] = RENAMED_SOURCE
            v.update(resolved_name=name, named=True, role=roles.get(v["voice"]))
        else:
            v.update(resolved_name=v["voice"], named=False, source="raw")
    return out


def roster_after(
    roster: Sequence[Any], names: Mapping[str, Optional[str]], roles: Mapping[str, Optional[str]]
) -> List[Any]:
    """The record's ``speakers`` with each written voice as Common m0025 ``_record_by_voice``
    leaves it; a name match is case-insensitive equality (m0025's fuzzy match is not restated).

    One departure (the record's §3): a named voice placed on an entry held under another name,
    beside voices the list leaves alone, leaves that entry and is placed as a voice gaining its
    name. m0025 left it there, so the roster named the old person for it (1444846f SPEAKER_00
    under "Julia Ioffe" after its rename to Tyler Cowen)."""

    def voices_of(e: Any) -> List[str]:
        return [str(x) for x in e.get("voices") or []] if isinstance(e, dict) else []

    def other_name(e: Any, v: str) -> bool:
        name = names.get(v)
        return bool(name) and str(e.get("name") or "").lower() != str(name).lower()

    out: List[Any] = []
    for e in json.loads(json.dumps(list(roster))):
        vs = voices_of(e)
        gone = [v for v in vs if v in names and (names[v] is None or other_name(e, v))]
        if gone and len(gone) < len(vs) and "voices" in e:
            e["voices"] = [v for v in e["voices"] if str(v) not in gone]
            vs = voices_of(e)
        if vs and all(v in names for v in vs):
            name = names[vs[0]]
            if name is None:
                continue
            if isinstance(e.get("name"), str) and e["name"].lower() != name.lower():
                e["source"] = RENAMED_SOURCE
            e["name"], e["role"] = name, roles.get(vs[0], e.get("role"))
        out.append(e)
    new_format = any(isinstance(e, dict) and "voices" in e for e in out)
    for v, name in names.items():
        if not name or any(v in voices_of(e) for e in out):
            continue
        role = roles.get(v) or "guest"
        twin = next(
            (
                e
                for e in out
                if isinstance(e, dict)
                and not voices_of(e)
                and isinstance(e.get("name"), str)
                and e["name"].lower() == name.lower()
            ),
            None,
        )
        entry = twin if twin is not None else {"id": "", "name": name, "role": role}
        entry.update(name=name, role=role)
        if new_format:
            entry.update(placed=True, voices=[v], source=entry.get("source") or RENAMED_SOURCE)
            if twin is not None:
                entry["source"] = RENAMED_SOURCE
        elif twin is not None:
            entry.pop("placed", None)
        if twin is None:
            out.append(entry)
    return out


def body_sha256(texts: Sequence[str]) -> str:
    """A document's ``body_sha256``: the sha256 of its joined segment text."""
    return hashlib.sha256("".join(texts).encode("utf-8")).hexdigest()


# --- the migration ------------------------------------------------------------------------


@dataclass
class _Voice:
    voice: str
    old: Optional[str]
    new: Optional[str]
    new_role: Optional[str]
    entity: Optional[int] = None


@dataclass
class _Expected:
    """What verify_rows checks, per item."""

    voices: Dict[int, Dict[str, _Voice]] = field(default_factory=dict)
    corrected: Set[int] = field(default_factory=set)


class PublishedNamesCompletedMigration(RowMigration):
    """0072: 0049's reviewed names, on the voices of rows that do not hold them yet."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0071.
    to_version = "2.8.22"
    description = (
        "Complete 0049's published speaker names on rows, with every surface built from them"
    )

    list_file: Path = LIST_FILE
    verdicts_dir: Path = VERDICTS_DIR

    def __init__(self) -> None:
        self._expected = _Expected()

    # -- inputs

    def _applied(self) -> Dict[Key, Entry]:
        listed = load_list(self.list_file)
        verdicts = rv.load(
            self.id, review_names(listed), self.verdicts_dir, listed=listed, require_basis=True
        )
        return applied_entries(listed, verdicts)

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write the voices not in the list's state, and every surface of them."""
        conn = ctx.conn
        counts: Dict[str, int] = {k: 0 for k in _COUNTS}
        pending = self._pending(conn, self._applied(), counts)
        self._expected = _Expected()
        for item, voices in sorted(pending.items()):
            self._expected.voices[item] = voices
            _ItemWrite(ctx, item, voices, counts, self._expected.corrected).run()
        counts["voices_written"] = sum(len(v) for v in pending.values())
        counts["episodes_written"] = len(pending)
        list_sha = hashlib.sha256(self.list_file.read_bytes()).hexdigest()
        return RowResult(
            item_ids=set(pending),
            message=(
                f"{counts['voices_written']} voice(s) in {counts['episodes_written']} episode(s) "
                f"given 0049's reviewed names; {counts['voices_as_listed']} already as listed, "
                f"{counts['voices_respelled']} the ledger's respelling; list "
                f"{self.list_file.name} sha256 {list_sha}"
            ),
            counts=counts,
        )

    def _pending(
        self, conn: Connection, applied: Mapping[Key, Entry], counts: Dict[str, int]
    ) -> Dict[int, Dict[str, _Voice]]:
        """The applied entries whose voice does not hold the list's state, by item."""
        pending: Dict[int, Dict[str, _Voice]] = defaultdict(dict)
        build = conn.execute(text("select max(build_id) from corpus.identity_builds")).scalar()
        items: Dict[str, Optional[int]] = {}
        for (ep, voice), (old, _old_role, new, new_role, _why) in sorted(applied.items()):
            counts["voices_listed"] += 1
            if ep not in items:
                items[ep] = conn.execute(
                    text(
                        "select item_id from corpus.content_items where natural_id=:n and served=1"
                    ),
                    {"n": ep},
                ).scalar()
            item = items[ep]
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
            if not labels:
                raise RowsRefused(f"{MIGRATION_ID}: {ep} {voice}: the voice has no raw segments")
            if (new is not None and labels == {new}) or (
                new is None and old not in labels and labels <= {voice, None}
            ):
                counts["voices_as_listed"] += 1
                continue
            if (
                new is not None
                and len(labels) == 1
                and self._respelled(conn, build, new, next(iter(labels)))
            ):
                counts["voices_respelled"] += 1
                continue
            if len(labels) == 1 and (old in labels or (old is None and labels <= {voice, None})):
                pending[item][voice] = _Voice(voice, old, new, new_role)
                continue
            raise RowsRefused(
                f"{MIGRATION_ID}: {ep} {voice} holds {sorted(map(str, labels))}: "
                f"neither {old!r} nor {new!r}"
            )
        for item, voices in pending.items():
            olds = {v.old for v in voices.values() if v.old}
            for v in voices.values():
                if v.new and v.new in olds and v.new != v.old:
                    raise RowsRefused(
                        f"{MIGRATION_ID}: item {item}: {v.voice} takes {v.new!r}, "
                        "another listed voice's old name"
                    )
                if v.new:
                    v.entity = conn.execute(
                        text("select entity_id from corpus.entities where natural_id=:n"),
                        {"n": person_id(v.new)},
                    ).scalar()
                    if v.entity is None:
                        raise RowsRefused(
                            f"{MIGRATION_ID}: no entity {person_id(v.new)} for {v.new!r}"
                        )
        return dict(pending)

    @staticmethod
    def _respelled(conn: Connection, build: Optional[int], listed: str, stored: str) -> bool:
        """The stored label is the identity ledger's spelling of the listed name: the published
        identity build's cluster holding the entity ``person_id(listed)`` displays it."""
        if build is None:
            return False
        shown = conn.execute(
            text(
                "select ic.display_name from corpus.entities e join corpus.identity_members m"
                " on m.member_id=e.entity_id and m.build_id=:b join corpus.identity_clusters ic"
                " on ic.build_id=m.build_id and ic.cluster_id=m.cluster_id and ic.scope=m.scope"
                " where e.natural_id=:n"
            ),
            {"n": person_id(listed), "b": build},
        ).scalar()
        return shown is not None and shown == stored and stored != listed

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction: every written voice holds the list's state in raw and
        adfree, no unnamed voice's old name is a turn prefix of its segments, every evidence row of
        the items slices in both coordinate systems, every corrected document's body hash is its
        segments', and no evidence or chunk sits on a cleaned document."""
        bad: List[str] = []
        for item, voices in self._expected.voices.items():
            for v in voices.values():
                rows_ = conn.execute(
                    text(
                        "select d.variant, s.speaker_label, s.text from corpus.documents d"
                        " join corpus.segments s on s.document_id=d.document_id"
                        " and s.item_id=d.item_id where d.item_id=:i"
                        " and d.variant in ('raw','adfree') and d.supersedes_id is null"
                        " and s.voice_id=:v"
                    ),
                    {"i": item, "v": v.voice},
                ).all()
                for variant, label, text_ in rows_:
                    if label != v.new:
                        bad.append(f"item {item} {v.voice} {variant} label {label!r}")
                        break
                    if (
                        v.old
                        and v.old != v.new
                        and (text_.startswith(f"{v.old}:") or f"\n{v.old}:" in text_)
                    ):
                        bad.append(f"item {item} {v.voice} {variant} keeps the prefix {v.old!r}")
                        break
            bad.extend(_slicing_problems(conn, item, self._expected.corrected))
        if bad:
            return False, f"{len(bad)} problem(s), e.g. {bad[:3]}"
        n = sum(len(v) for v in self._expected.voices.values())
        return True, f"{n} voice(s) in {len(self._expected.voices)} item(s) hold the list's state"


def _slicing_problems(conn: Connection, item: int, corrected: Set[int]) -> List[str]:
    out: List[str] = []
    docs = conn.execute(
        text(
            "select document_id, variant, body_sha256 from corpus.documents where item_id=:i"
            " and kind='transcript' and supersedes_id is null"
        ),
        {"i": item},
    ).all()
    for doc, variant, sha in docs:
        segs = conn.execute(
            text(
                "select seq, text from corpus.segments where item_id=:i and document_id=:d"
                " order by seq"
            ),
            {"i": item, "d": doc},
        ).all()
        by_seq = {s.seq: s.text for s in segs}
        body = "".join(by_seq[s.seq] for s in segs)
        if doc in corrected and sha != body_sha256([s.text for s in segs]):
            out.append(f"document {doc}: body_sha256 is not its segments'")
        on_doc = conn.execute(
            text(
                "select evidence_id, start_seq, start_offset, end_seq, end_offset, char_start,"
                " char_end, text from corpus.evidence where item_id=:i and document_id=:d"
            ),
            {"i": item, "d": doc},
        ).all()
        chunks = conn.execute(
            text("select count(*) from corpus.search_chunks where item_id=:i and document_id=:d"),
            {"i": item, "d": doc},
        ).scalar()
        if variant == "cleaned" and (on_doc or chunks):
            out.append(f"document {doc}: evidence or chunks on a cleaned document")
        for e in on_doc:
            if e.char_start is not None and body[e.char_start : e.char_end] != e.text:
                out.append(f"evidence {e.evidence_id}: not its char slice")
            rng = [by_seq.get(q, "") for q in range(e.start_seq, e.end_seq + 1)]
            joined = "".join(rng)
            if joined[e.start_offset : len(joined) - len(rng[-1]) + e.end_offset] != e.text:
                out.append(f"evidence {e.evidence_id}: not its segment slice")
    return out


class _ItemWrite:
    """One item's writes, in dependency order: segments (text deltas computed from the stored text
    before any write), documents, evidence, chunks, insights, attribution, person rows, records."""

    def __init__(
        self,
        ctx: RowContext,
        item: int,
        voices: Dict[str, _Voice],
        counts: Dict[str, int],
        corrected: Set[int],
    ) -> None:
        self.ctx, self.conn, self.rows = ctx, ctx.conn, ctx.rows
        self.item, self.voices, self.counts, self.corrected = item, voices, counts, corrected

    def q(self, sql: str, **kw: Any) -> List[Any]:
        return list(self.conn.execute(text(sql), kw).all())

    def run(self) -> None:
        docs = self.q(
            "select document_id, variant from corpus.documents where item_id=:i"
            " and kind='transcript' and supersedes_id is null order by document_id",
            i=self.item,
        )
        seg_sid = self._segment_speakers()
        # The cleaned variant aligns to raw's turns as stored, read before raw is rewritten.
        raw = next((d for d, variant in docs if variant == "raw"), None)
        rsegs = (
            self.q(
                "select seq, voice_id, speaker_label, text from corpus.segments where item_id=:i"
                " and document_id=:d order by seq",
                i=self.item,
                d=raw,
            )
            if raw is not None
            else []
        )
        for doc, variant in docs:
            if variant in ("raw", "adfree"):
                self._voiced_document(doc, variant, seg_sid)
            elif variant == "cleaned":
                self._cleaned_document(doc, rsegs)
        self._insights()
        self._attribution()
        self._people()
        self._records()

    # -- segments

    def _segment_speakers(self) -> Dict[str, Optional[int]]:
        """Common's GI rule after the quotes move: a named voice's segments hold its person when
        that person speaks one of the item's quotes after the change, else none."""
        quoted = {
            r[0]
            for r in self.q(
                "select distinct s.voice_id from corpus.evidence e join corpus.segments s"
                " on s.item_id=e.item_id and s.document_id=e.document_id and s.seq=e.start_seq"
                " where e.item_id=:i",
                i=self.item,
            )
        }
        speakers = {
            r[0]
            for r in self.q(
                "select distinct speaker_id from corpus.evidence where item_id=:i", i=self.item
            )
        }
        for v in self.voices.values():
            if v.voice in quoted and v.entity:
                speakers.add(v.entity)
        return {
            v.voice: (v.entity if v.new and v.entity in speakers else None)
            for v in self.voices.values()
        }

    def _voiced_document(
        self, doc: int, variant: str, seg_sid: Mapping[str, Optional[int]]
    ) -> None:
        segs = self.q(
            "select seq, voice_id, speaker_label, speaker_role, voice_type, speaker_id, text"
            " from corpus.segments where item_id=:i and document_id=:d order by seq",
            i=self.item,
            d=doc,
        )
        changed: Dict[int, Tuple[int, int, int]] = {}
        deltas: List[Tuple[int, int]] = []
        texts: List[str] = []
        pos = 0
        for s in segs:
            t = s.text
            v = self.voices.get(s.voice_id)
            if v is not None:
                values: Dict[str, Any] = {
                    "speaker_label": v.new,
                    "voice_type": None if v.new else "unknown",
                    "speaker_role": v.new_role if v.new else s.speaker_role,
                    "speaker_id": seg_sid[v.voice],
                }
                was = s.speaker_label or s.voice_id
                t, at = rewrite_prefix(t, was, v.new or v.voice)
                if at is not None:
                    changed[s.seq] = at
                    deltas.append((pos + at[0] + at[1], at[2]))
                    values["text"] = t
                    self.counts["segments_text_rewritten"] += 1
                if self.rows.update(
                    "segments", {"item_id": self.item, "document_id": doc, "seq": s.seq}, values
                ):
                    self.counts["segments_changed"] += 1
            texts.append(t)
            pos += len(s.text)
        if changed:
            self._corrected(doc, texts)
        if variant == "adfree":
            self._evidence(doc, segs, changed, deltas, texts)
            self._chunks(doc, changed)

    def _cleaned_document(self, doc: int, rsegs: Sequence[Any]) -> None:
        segs = self.q(
            "select seq, text from corpus.segments where item_id=:i and document_id=:d"
            " order by seq",
            i=self.item,
            d=doc,
        )
        known = {r.voice_id for r in rsegs if r.voice_id} | {
            r.speaker_label for r in rsegs if r.speaker_label
        }
        raw_turns = [
            (m.group(1), r.voice_id)
            for r in rsegs
            for m in TURN.finditer(r.text)
            if m.group(1) in known
        ]
        cl_turns = [m.group(1) for s in segs for m in TURN.finditer(s.text) if m.group(1) in known]
        texts: List[str] = []
        any_change = False
        if cl_turns and cl_turns == [lab for lab, _ in raw_turns]:
            turn_no = 0
            for s in segs:
                out, last = [], 0
                for m in TURN.finditer(s.text):
                    if m.group(1) not in known:
                        continue
                    voice = raw_turns[turn_no][1]
                    turn_no += 1
                    v = self.voices.get(voice)
                    if v is not None and m.group(1) == (v.old or v.voice):
                        rep = v.new or v.voice
                        if rep != m.group(1):
                            a, b = m.span(1)
                            out.append(s.text[last:a] + rep)
                            last = b
                            self.counts["cleaned_prefixes_aligned"] += 1
                t = "".join(out) + s.text[last:]
                any_change |= self._cleaned_segment(doc, s, t)
                texts.append(t)
        else:
            by_label = self._cleaned_labels()
            for s in segs:
                t = s.text
                for old, target in by_label.items():
                    n = int(t.startswith(f"{old}:")) + t.count(f"\n{old}:")
                    if not n:
                        continue
                    if target is None:
                        self.counts["cleaned_prefixes_left"] += n
                        continue
                    if t.startswith(f"{old}:"):
                        t = f"{target}:" + t[len(old) + 1 :]
                    t = t.replace(f"\n{old}:", f"\n{target}:")
                    self.counts["cleaned_prefixes_by_label"] += n
                any_change |= self._cleaned_segment(doc, s, t)
                texts.append(t)
        if any_change:
            self._corrected(doc, texts)

    def _cleaned_labels(self) -> Dict[str, Optional[str]]:
        """(B): an old label is rewritten where no other voice keeps it after the change."""
        kept = {
            r[0]
            for r in self.q(
                "select distinct s.speaker_label from corpus.documents d join corpus.segments s"
                " on s.document_id=d.document_id and s.item_id=d.item_id where d.item_id=:i"
                " and d.variant='raw' and d.supersedes_id is null and s.speaker_label is not null"
                " and s.voice_id <> all(:vs)",
                i=self.item,
                vs=list(self.voices),
            )
        } | {v.new for v in self.voices.values() if v.new}
        out: Dict[str, Optional[str]] = {}
        for v in self.voices.values():
            if not v.old:
                continue
            shared = sum(1 for o in self.voices.values() if o.old == v.old) > 1
            out[v.old] = None if (v.old in kept or shared) else (v.new or v.voice)
        return out

    def _cleaned_segment(self, doc: int, s: Any, t: str) -> bool:
        if t == s.text:
            return False
        self.rows.update(
            "segments", {"item_id": self.item, "document_id": doc, "seq": s.seq}, {"text": t}
        )
        self.counts["segments_changed"] += 1
        return True

    def _corrected(self, doc: int, texts: Sequence[str]) -> None:
        version = self.conn.execute(
            text("select version from corpus.documents where document_id=:d"), {"d": doc}
        ).scalar_one()
        self.rows.update(
            "documents",
            {"document_id": doc},
            {
                "version": version + 1,
                "change_kind": "corrected",
                "body_sha256": body_sha256(texts),
                "updated_at": func.now(),
            },
            item=self.item,
        )
        self.corrected.add(doc)
        self.counts["documents_corrected"] += 1

    # -- evidence and chunks

    def _evidence(
        self,
        doc: int,
        segs: Sequence[Any],
        changed: Mapping[int, Tuple[int, int, int]],
        deltas: Sequence[Tuple[int, int]],
        texts: Sequence[str],
    ) -> None:
        body_old, body_new = "".join(s.text for s in segs), "".join(texts)
        voice_at = {s.seq: s.voice_id for s in segs}

        def shift(p: int) -> int:
            return p + sum(d for at, d in deltas if at <= p)

        for e in self.q(
            "select evidence_id, start_seq, start_offset, end_seq, end_offset, char_start,"
            " char_end, text, speaker_id from corpus.evidence"
            " where item_id=:i and document_id=:d",
            i=self.item,
            d=doc,
        ):
            values: Dict[str, Any] = {}
            v = self.voices.get(voice_at.get(e.start_seq, ""))
            if v is not None:
                want = v.entity if v.new else None
                if e.speaker_id != want:
                    values["speaker_id"] = want
                    self.counts["evidence_speaker_changed"] += 1
            if changed:
                if e.char_start is None:
                    raise RowsRefused(f"{MIGRATION_ID}: evidence {e.evidence_id} has no char_start")
                if body_old[e.char_start : e.char_end] != e.text:
                    # Only a quote that slices as stored may take its new slice as text.
                    raise RowsRefused(
                        f"{MIGRATION_ID}: evidence {e.evidence_id} is not its stored slice"
                    )
                ns, ne = shift(e.char_start), shift(e.char_end)
                so, eo = shifted(changed, e.start_seq, e.start_offset), shifted(
                    changed, e.end_seq, e.end_offset
                )
                if (ns, ne) != (e.char_start, e.char_end):
                    values.update(char_start=ns, char_end=ne)
                    self.counts["evidence_offsets_moved"] += 1
                if (so, eo) != (e.start_offset, e.end_offset):
                    values.update(start_offset=so, end_offset=eo)
                if body_new[ns:ne] != e.text:
                    values["text"] = body_new[ns:ne]
                    self.counts["evidence_text_rewritten"] += 1
            if values:
                self.rows.update("evidence", {"evidence_id": e.evidence_id}, values)

    def _chunks(self, doc: int, changed: Mapping[int, Tuple[int, int, int]]) -> None:
        sid = {
            r.seq: r.speaker_id
            for r in self.q(
                "select seq, speaker_id from corpus.segments where item_id=:i and document_id=:d",
                i=self.item,
                d=doc,
            )
        }
        for k in self.q(
            "select chunk_id, start_seq, start_offset, end_seq, end_offset, speakers"
            " from corpus.search_chunks where item_id=:i and document_id=:d",
            i=self.item,
            d=doc,
        ):
            values: Dict[str, Any] = {}
            so, eo = shifted(changed, k.start_seq, k.start_offset), shifted(
                changed, k.end_seq, k.end_offset
            )
            if (so, eo) != (k.start_offset, k.end_offset):
                values.update(start_offset=so, end_offset=eo)
                self.counts["chunks_offsets_moved"] += 1
            speakers = sorted(
                {sid[q] for q in range(k.start_seq, k.end_seq + 1) if sid.get(q) is not None}
            )
            if speakers != sorted(k.speakers or []):
                values["speakers"] = speakers
                self.counts["chunks_speakers_changed"] += 1
            if values:
                self.rows.update("search_chunks", {"chunk_id": k.chunk_id}, values, item=self.item)

    # -- insights and attribution

    def _insights(self) -> None:
        for r in self.q(
            "select i.insight_id, i.speaker_voice_type, i.surfaceable, i.routing_tag, i.tier,"
            " i.grounded, i.salience, s.voice_id from corpus.insights i"
            " join lateral (select sp.evidence_id from corpus.insight_support sp"
            "   where sp.insight_id=i.insight_id order by sp.ord limit 1) f on true"
            " join corpus.evidence e on e.evidence_id=f.evidence_id"
            " join corpus.segments s on s.item_id=e.item_id and s.document_id=e.document_id"
            " and s.seq=e.start_seq where i.item_id=:i and s.voice_id = any(:vs)",
            i=self.item,
            vs=list(self.voices),
        ):
            v = self.voices[r.voice_id]
            if v.new:
                vt, surf = None, None
            else:
                vt = "commercial" if r.speaker_voice_type == "commercial" else "unknown"
                surf = False
            values: Dict[str, Any] = {"speaker_voice_type": vt, "surfaceable": surf}
            if isinstance(r.tier, int):
                tag, salience = route_and_tag(r.tier, bool(r.grounded), surf)
                values.update(routing_tag=tag, salience=salience)
            if self.rows.update("insights", {"insight_id": r.insight_id}, values):
                self.counts["insights_changed"] += 1

    def _attribution(self) -> None:
        fs = first_speakers()
        found: Dict[int, int] = {
            int(iid): int(pid)
            for iid, pid in self.conn.execute(
                select(fs.c.insight_id, fs.c.person_id)
                .select_from(fs.join(insights, insights.c.insight_id == fs.c.insight_id))
                .where(insights.c.item_id == self.item)
            ).all()
        }
        stored = dict(
            self.q(
                "select insight_id, person_id from corpus.insight_attribution where item_id=:i",
                i=self.item,
            )
        )
        for iid in sorted(set(found) | set(stored)):
            before, after = stored.get(iid), found.get(iid)
            if before == after:
                continue
            if before is not None:
                self.rows.delete(
                    "insight_attribution", {"insight_id": iid, "person_id": before}, item=self.item
                )
            if after is not None:
                self.rows.insert(
                    "insight_attribution",
                    {"insight_id": iid, "person_id": after, "item_id": self.item},
                )
            kind = "removed" if after is None else "added" if before is None else "changed"
            self.counts[f"attribution_{kind}"] += 1

    # -- person rows

    def _people(self) -> None:
        roles_now: Dict[int, Set[str]] = defaultdict(set)
        for pid, role in self.q(
            "select person_id, role from corpus.person_roles where item_id=:i", i=self.item
        ):
            roles_now[pid].add(role)
        edges = {
            (r[0], r[1])
            for r in self.q(
                "select entity_id, role from corpus.item_entities where item_id=:i", i=self.item
            )
        }
        nodes = {
            r[0]
            for r in self.q("select entity_id from corpus.item_nodes where item_id=:i", i=self.item)
        }
        meta = self.q(
            "select published_at, content_type from corpus.content_items where item_id=:i",
            i=self.item,
        )[0]
        for v in self.voices.values():
            if not v.new or v.entity is None:
                continue
            pe, role = v.entity, v.new_role or "guest"
            if pe not in nodes:
                position = self.q(
                    "select coalesce(max(position), -1) + 1 from corpus.item_nodes"
                    " where item_id=:i",
                    i=self.item,
                )[0][0]
                self.rows.insert(
                    "item_nodes",
                    {
                        "item_id": self.item,
                        "entity_id": pe,
                        "position": position,
                        "props": {"label": v.new},
                    },
                )
                nodes.add(pe)
                self.counts["kg_persons_added"] += 1
            cur = next(
                iter(sorted(roles_now.get(pe, set()) & {"host", "guest", "mentioned"})), None
            )
            if cur != role and not (cur == "host" and role == "guest"):
                if cur is not None:
                    self.rows.delete(
                        "person_roles", {"item_id": self.item, "person_id": pe, "role": cur}
                    )
                self.rows.insert(
                    "person_roles", {"item_id": self.item, "person_id": pe, "role": role}
                )
                roles_now[pe] = (roles_now[pe] - {cur}) | {role}
                # A person the item gains is counted as added; a role set is one it had.
                self.counts["kg_roles_set"] += cur is not None
                final = role
            else:
                final = cur or role
            if (pe, "contributes_to") not in edges:
                self.rows.insert(
                    "item_entities",
                    {
                        "item_id": self.item,
                        "entity_id": pe,
                        "role": "contributes_to",
                        "published_at": meta.published_at,
                        "content_type": meta.content_type,
                        "edge_props": [{"role": final}],
                    },
                )
                edges.add((pe, "contributes_to"))
                self.counts["kg_contributes_added"] += 1
        self._demote_stale(roles_now, edges)

    def _demote_stale(self, roles_now: Mapping[int, Set[str]], edges: Set[Tuple[int, str]]) -> None:
        """A host or guest labelled as a written voice's old name and on no raw voice after
        keeps its node and ``mentions`` edge and becomes ``mentioned`` (the record's departure from
        m0025, which drops the node)."""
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

    # -- the item's records

    def _records(self) -> None:
        names = {v.voice: v.new for v in self.voices.values()}
        roles = {v.voice: v.new_role for v in self.voices.values() if v.new}
        diag = self.q(
            "select body from corpus.item_sidecars where item_id=:i and kind='speaker_diagnostics'",
            i=self.item,
        )
        if diag:
            body = diag[0][0] or {}
            new_body = diagnostics_after(body, names, roles)
            if new_body != body:
                self.rows.update(
                    "item_sidecars",
                    {"item_id": self.item, "kind": "speaker_diagnostics"},
                    {"body": new_body, "updated_at": func.now()},
                )
                self.counts["diagnostics_voices_changed"] += sum(
                    1
                    for a, b in zip(body.get("voices") or [], new_body.get("voices") or [])
                    if a != b
                )
        attrs = (
            self.q("select type_attrs from corpus.content_items where item_id=:i", i=self.item)[0][
                0
            ]
            or {}
        )
        values: Dict[str, Any] = {"updated_at": func.now()}
        roster = attrs.get("speakers")
        if isinstance(roster, list):
            new_roster = roster_after(roster, names, roles)
            if new_roster != roster:
                values["type_attrs"] = {**attrs, "speakers": new_roster}
                self.counts["roster_entries_changed"] += 1
            self._count_roster(roster, new_roster, names)
        self.rows.update("content_items", {"item_id": self.item}, values)

    def _count_roster(
        self, before: Sequence[Any], after: Sequence[Any], names: Mapping[str, Optional[str]]
    ) -> None:
        """Per written voice, as the record's §4 counts the roster."""

        def entry_of(roster: Sequence[Any], voice: str) -> Optional[Dict[str, Any]]:
            return next(
                (e for e in roster if isinstance(e, dict) and voice in (e.get("voices") or [])),
                None,
            )

        for voice, name in names.items():
            was, now = entry_of(before, voice), entry_of(after, voice)
            if (
                name
                and now is not None
                and now.get("name") == name
                and (was is None or was.get("name") != name)
            ):
                self.counts["roster_voice_on_new_name"] += 1
            elif (
                name
                and now is None
                and any(
                    isinstance(e, dict) and "voices" not in e and e.get("name") == name
                    for e in after
                )
            ):
                # An older record's entries carry no voices: the name's entry is the placement.
                self.counts["roster_name_entry_without_voices"] += 1
            elif name and (now is None or now.get("name") != name):
                self.counts["roster_voice_left_off_new_name"] += 1
            if not name and was is not None and now is None:
                self.counts["roster_voice_removed"] += 1
        self.counts["roster_entries_dropped"] += sum(
            1
            for e in before
            if isinstance(e, dict)
            and e.get("voices")
            and all(v in names and names[v] is None for v in e["voices"])
        )
