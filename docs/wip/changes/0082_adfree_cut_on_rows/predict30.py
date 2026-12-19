"""0082's prediction, read-only on a rows clone: what applying 0030's ad cut to the 150 served
ad-free documents writes, table by table.

Usage: predict30.py DROPS_JSON [DATABASE_URL]

DROPS_JSON is drops30b.py's output: per episode (metadata path), 0030's dropped ad-free segment
indices (row seq equals the file index), its new .adfree.txt sha256, its moved GI quotes' new
offsets, the files it writes and the KG node ids it removes.

Kept segments are re-rendered the way rows hold the screenplay: the first segment
"Label: body", a same-label continuation " body", a new turn "\\nLabel: body", and the document's
final newline stays on its new last segment. Two checks against 0030's own file plan: the joined
new text's sha256 equals the plan's new .adfree.txt, and every evidence row whose natural_id is a
plan quote lands on the plan's new offsets.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import psycopg

DEFAULT_DB = "postgresql://podcast:podcast@127.0.0.1:32784/c_rc_walk"
PREFIX = re.compile(r"^\n?([^\n:]{1,80}): ")


def fetch(conn: psycopg.Connection, sql: str, *params: Any) -> List[Tuple[Any, ...]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return list(cur.fetchall())


def labels_and_bodies(texts: Sequence[str]) -> Tuple[List[Optional[str]], List[str]]:
    labels: List[Optional[str]] = []
    bodies: List[str] = []
    for i, t in enumerate(texts):
        m = PREFIX.match(t)
        if m and (i == 0 or t.startswith("\n")):
            labels.append(m.group(1))
            bodies.append(t[m.end() :])
        else:
            labels.append(labels[-1] if labels else None)
            bodies.append(t[1:] if t.startswith(" ") else t)
    return labels, bodies


class Rows:
    """The clone's rows for the 150 items' served ad-free documents."""

    def __init__(self, conn: psycopg.Connection, metas: List[str]) -> None:
        self.items = {
            str(r[1]): int(r[0])
            for r in fetch(
                conn,
                "select item_id, type_attrs->>'metadata_relative_path' from corpus.content_items"
                " where type_attrs->>'metadata_relative_path' = any(%s)",
                metas,
            )
        }
        if len(self.items) != 150:
            sys.exit(f"expected 150 items, found {len(self.items)}")
        ids = list(self.items.values())
        # The served ad-free document: the one no other document supersedes.
        self.docs = {
            int(r[0]): (int(r[1]), int(r[2]))
            for r in fetch(
                conn,
                "select d.item_id, d.document_id, d.version from corpus.documents d"
                " where d.item_id = any(%s) and d.variant = 'adfree' and d.kind = 'transcript'"
                " and not exists (select 1 from corpus.documents s"
                " where s.supersedes_id = d.document_id)",
                ids,
            )
        }
        if len(self.docs) != 150:
            sys.exit(f"expected 150 served ad-free documents, found {len(self.docs)}")
        docids = [d for d, _ in self.docs.values()]
        self.segs: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.seg_meta: Dict[int, List[Tuple[Optional[int], Optional[str]]]] = defaultdict(list)
        for doc, seq, text, speaker_id, voice_id in fetch(
            conn,
            "select document_id, seq, text, speaker_id, voice_id from corpus.segments"
            " where document_id = any(%s) order by document_id, seq",
            docids,
        ):
            self.segs[doc].append((seq, text))
            self.seg_meta[doc].append((speaker_id, voice_id))
        self.ev: Dict[int, List[Tuple[Any, ...]]] = defaultdict(list)
        for row in fetch(
            conn,
            "select document_id, evidence_id, natural_id, start_seq, start_offset, end_seq,"
            " end_offset, char_start, char_end, text from corpus.evidence"
            " where document_id = any(%s)",
            docids,
        ):
            self.ev[row[0]].append(row[1:])
        self.chunks: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        self.chunk_speakers: Dict[int, Set[int]] = {}
        for cid, doc, ss, es, speakers in fetch(
            conn,
            "select chunk_id, document_id, start_seq, end_seq, speakers from corpus.search_chunks"
            " where document_id = any(%s)",
            docids,
        ):
            self.chunks[doc].append((cid, ss, es))
            self.chunk_speakers[cid] = set(speakers or [])
        self.support: Dict[int, Set[int]] = defaultdict(set)
        for insight_id, eid in fetch(
            conn,
            "select s.insight_id, s.evidence_id from corpus.insight_support s"
            " join corpus.evidence e using (evidence_id) where e.document_id = any(%s)",
            docids,
        ):
            self.support[insight_id].add(eid)
        self.admaps = {
            r[0]
            for r in fetch(
                conn, "select item_id from corpus.podcast_ad_maps where item_id = any(%s)", ids
            )
        }
        self.sidecars = {
            (r[0], r[1])
            for r in fetch(
                conn, "select item_id, kind from corpus.item_sidecars where item_id = any(%s)", ids
            )
        }
        # A turns row describes the transcript its source names; on rows that is the raw one, which
        # the cut does not touch.
        self.adfree_turns = {
            r[0]
            for r in fetch(
                conn,
                "select item_id from corpus.item_sidecars where item_id = any(%s)"
                " and kind = 'turns' and body->'source'->>'transcript_ref' like '%%.adfree.%%'",
                ids,
            )
        }


class Cut:
    """One document's kept segments re-rendered: new text per kept segment (with its prefix
    delta), its new seq and its new character start."""

    def __init__(self, texts: List[str], dropped: Set[int], t: Counter[str]) -> None:
        labels, bodies = labels_and_bodies(texts)
        self.texts = texts
        self.dropped = dropped
        self.new_text: List[Tuple[str, int]] = []
        self.new_seq: Dict[int, int] = {}
        self.new_start: Dict[int, int] = {}
        prev: Optional[int] = None
        pos = 0
        for i, old in enumerate(texts):
            if i in dropped:
                continue
            if prev is None:
                nt = f"{labels[i]}: {bodies[i]}"
            elif labels[prev] == labels[i]:
                nt = f" {bodies[i]}"
            else:
                nt = f"\n{labels[i]}: {bodies[i]}"
            self.new_seq[i] = len(self.new_text)
            self.new_start[i] = pos
            pos += len(nt)
            self.new_text.append((nt, len(nt) - len(old)))
            prev = i
        # The document's final newline rides on its last segment: a cut last segment hands it on.
        # Appended at the end, so offsets inside that segment do not move and its delta stays.
        if texts[-1].endswith("\n") and not self.new_text[-1][0].endswith("\n"):
            nt, d = self.new_text[-1]
            self.new_text[-1] = (nt + "\n", d)
            t["last_segment_takes_final_newline"] += 1
        self.joined = "".join(nt for nt, _ in self.new_text)

    def text_of(self, i: int) -> str:
        return self.new_text[self.new_seq[i]][0]

    def delta_of(self, i: int) -> int:
        return self.new_text[self.new_seq[i]][1]

    def offsets(self, ss: int, so: int, es: int, eo: int) -> Tuple[int, int]:
        return (
            self.new_start[ss] + so + self.delta_of(ss),
            self.new_start[es] + eo + self.delta_of(es),
        )


def count_segments(
    cut: Cut, seg_meta: List[Tuple[Optional[int], Optional[str]]], t: Counter[str]
) -> None:
    for i, old in enumerate(cut.texts):
        if i in cut.dropped:
            continue
        renumbered = cut.new_seq[i] != i
        changed = cut.text_of(i) != old
        t["kept_segments_renumbered"] += renumbered
        t["kept_segments_text_changed"] += changed
        t["segments_updated"] += renumbered or changed
        t["segments_kept_in_place"] += not (renumbered or changed)
        # A new seq is a new primary key, which an update may not change: the row is deleted and
        # inserted at its new seq (database's ruling (A)); a text-only change is an update.
        t["segment_writes_reinserted_delete"] += renumbered
        t["segment_writes_reinserted_insert"] += renumbered
        t["segment_writes_updated_in_place"] += changed and not renumbered
    t["segments_before"] += len(cut.texts)
    t["segments_deleted"] += len(cut.dropped)
    voices: Dict[Optional[str], List[int]] = defaultdict(list)
    for i, (_, voice) in enumerate(seg_meta):
        voices[voice].append(i)
    t["voices_wholly_cut"] += sum(1 for xs in voices.values() if all(x in cut.dropped for x in xs))


def count_evidence(
    cut: Cut,
    item: int,
    evidence: List[Tuple[Any, ...]],
    quotes: Dict[str, Any],
    removed: Set[int],
    t: Counter[str],
) -> None:
    for eid, nat, ss, so, es, eo, cs, ce, text in evidence:
        if any(x in cut.dropped for x in range(ss, es + 1)):
            removed.add(eid)
            t["evidence_removed"] += 1
            continue
        start_new, end_new = cut.offsets(ss, so, es, eo)
        moved = (cut.new_seq[ss], cut.new_seq[es], start_new, end_new) != (ss, es, cs, ce)
        t["evidence_moved"] += moved
        # The in-segment offsets move by their segment's prefix change, which can leave seq and
        # character offsets as they were: the row is still written (the step-5 re-read, row 4).
        offsets_move = (so + cut.delta_of(ss), eo + cut.delta_of(es)) != (so, eo)
        t["evidence_written"] += moved or offsets_move
        t["evidence_written_offsets_only"] += offsets_move and not moved
        t["evidence_text_not_its_new_slice"] += cut.joined[start_new:end_new] != text
        q = quotes.get(nat)
        if q is None:
            t["_quotes_no_plan"] += 1
            t["no_plan_quote_but_moved"] += moved
        elif (q[0], q[1]) == (start_new, end_new):
            t["_quotes_equal"] += 1
            t["plan_quote_text_differs_from_row_text"] += q[2] != text
        else:
            t["_quotes_differ"] += 1
            t[f"quote_offset_differs_item_{item}"] += 1
            t[f"differs_pred_slices_to_text_item_{item}"] += cut.joined[start_new:end_new] == text
            t[f"differs_plan_slices_to_text_item_{item}"] += cut.joined[q[0] : q[1]] == text


def count_chunks(
    cut: Cut,
    chunks: List[Tuple[int, int, int]],
    seg_meta: List[Tuple[Optional[int], Optional[str]]],
    speakers: Dict[int, Set[int]],
    t: Counter[str],
) -> None:
    for cid, ss, es in chunks:
        t["chunks_in_the_150"] += 1
        span = range(ss, es + 1)
        if not any(x in cut.dropped for x in span):
            if any(cut.new_seq[x] != x or cut.delta_of(x) for x in (ss, es)):
                t["chunks_moved"] += 1
                t["chunks_moved_with_new_text"] += any(cut.text_of(x) != cut.texts[x] for x in span)
            continue
        t["chunks_spanning_a_cut"] += 1
        kept = [x for x in span if x not in cut.dropped]
        if not kept:
            t["chunks_wholly_cut"] += 1
            continue
        t["chunks_rebounded"] += 1
        t["chunks_rebounded_and_moved"] += cut.new_seq[kept[0]] != ss or cut.new_seq[kept[-1]] != es
        t["chunks_rebounded_noncontiguous"] += kept != list(range(kept[0], kept[-1] + 1))
        new_sp = {sp for sp, _ in (seg_meta[x] for x in kept) if sp is not None}
        t["chunks_rebounded_speakers_change"] += new_sp != speakers[cid]


def count_kg(conn: psycopg.Connection, rows: Rows, plan: Dict[str, Any], t: Counter[str]) -> None:
    kg = [(rows.items[m], n) for m, v in plan.items() for n in v["kg_removed"]]
    ent = {
        str(r[1]): int(r[0])
        for r in fetch(
            conn,
            "select entity_id, natural_id from corpus.entities where natural_id = any(%s)",
            [n for _, n in kg],
        )
    }
    t["kg_nodes_removed_file_plan"] = len(kg)
    t["kg_nodes_with_entity_row"] = sum(1 for _, n in kg if n in ent)
    pair_items = [i for i, n in kg if n in ent]
    pair_ents = [ent[n] for _, n in kg if n in ent]
    t["item_nodes_rows"] = int(
        fetch(
            conn,
            "select count(*) from corpus.item_nodes join unnest(%s::bigint[], %s::bigint[])"
            " as p(item_id, entity_id) using (item_id, entity_id)",
            pair_items,
            pair_ents,
        )[0][0]
    )
    t["item_entities_rows"] = int(
        fetch(
            conn,
            "select count(*) from corpus.item_entities join unnest(%s::bigint[], %s::bigint[])"
            " as p(item_id, entity_id) using (item_id, entity_id)",
            pair_items,
            pair_ents,
        )[0][0]
    )


def main() -> None:
    plan: Dict[str, Any] = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    conn = psycopg.connect(sys.argv[2] if len(sys.argv) > 2 else DEFAULT_DB)
    rows = Rows(conn, list(plan))
    t: Counter[str] = Counter()
    sha_bad: List[Tuple[int, int]] = []
    removed: Set[int] = set()
    for meta, item in rows.items.items():
        p = plan[meta]
        doc, version = rows.docs[item]
        s = rows.segs[doc]
        if [q for q, _ in s] != list(range(len(s))) or len(s) != p["n_rows"]:
            sys.exit(f"{meta}: rows seq 0..{len(s) - 1} against {p['n_rows']} file segments")
        cut = Cut([x for _, x in s], set(p["dropped_seq"]), t)
        if hashlib.sha256(cut.joined.encode("utf-8")).hexdigest() != p["new_sha"]:
            sha_bad.append((item, version))
        count_segments(cut, rows.seg_meta[doc], t)
        count_evidence(cut, item, rows.ev[doc], p["quotes"], removed, t)
        count_chunks(cut, rows.chunks[doc], rows.seg_meta[doc], rows.chunk_speakers, t)
        t["documents_corrected"] += 1
        t["admaps_rewritten"] += item in rows.admaps
        for kind in ("turns", "context", "bridge"):
            t[f"sidecar_{kind}_rows_in_the_150"] += (item, kind) in rows.sidecars
            if any(w.endswith(f"{kind}.json") for w in p["writes"]):
                t[f"sidecar_{kind}_file_plan"] += 1
                t[f"sidecar_{kind}_row_exists"] += (item, kind) in rows.sidecars
                if kind == "turns":
                    t["sidecar_turns_row_describes_adfree"] += item in rows.adfree_turns
    t["insights_losing_all_support"] = sum(
        1 for es in rows.support.values() if es and es <= removed
    )
    count_kg(conn, rows, plan, t)
    equal, differ, missing = (
        t.pop(k, 0) for k in ("_quotes_equal", "_quotes_differ", "_quotes_no_plan")
    )
    print(json.dumps(dict(sorted(t.items())), indent=1))
    print("new text sha differs from the file plan:", len(sha_bad), sha_bad)
    print(
        "evidence vs plan quote offsets: equal", equal, "differ", differ, "no plan quote", missing
    )


if __name__ == "__main__":
    main()
