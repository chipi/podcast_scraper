"""0082's prediction for the rows-built list, read-only on a rows database: what applying the list's
cut to the served ad-free documents writes, table by table. The plan is the list's own dropped seqs
and removed KG pairs, not 0030's file plan (``predict30.py`` is the first list's).

Usage: predict_rows.py LIST_JSON [DATABASE_URL]  (LIST_JSON: the shipped list, reviewed block in it)

Kept segments are re-rendered the way rows hold the screenplay: the first segment "Label: body", a
same-label continuation " body", a new turn "\\nLabel: body", and the document's final newline stays
on its new last segment. The rules are §4's: a renumbered segment is deleted and inserted (2
writes), a text-only change is an update; evidence and chunks follow their segments; a chunk
spanning a cut keeps its id and takes the range of its first and last kept segment; the ad map is
the stage hook's answer on the raw rows; a sidecar is rewritten only if its body changes. Refusals
the apply makes (evidence over a dropped segment, a negative in-segment offset, a kept segment with
no label, a removed KG pair with no row) are counted, so a non-zero one is a predicted NO-GO.

The session is read-only (``conn.read_only``). The stage hook is read from whatever extension the
environment provides; this script names none.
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

from podcast_scraper import stage_hooks

PREFIX = re.compile(r"^\n?([^\n:]{1,80}): ")

#: Counters printed even when 0, so a refusal path that did not fire reads as a 0 and not as absent.
ALWAYS_PRINTED = (
    "refusal_adfree_seqs_not_0_to_n",
    "refusal_adfree_sha_not_the_listed",
    "refusal_adfree_sha_not_its_segments",
    "refusal_hook_gave_no_cut",
    "refusal_hook_drops_not_the_listed",
    "refusal_kept_segment_without_label",
    "refusal_cut_leaves_no_segment",
    "refusal_evidence_over_a_dropped_segment",
    "refusal_evidence_not_its_new_slice",
    "refusal_evidence_negative_offset",
    "refusal_chunk_ends_in_removed_prefix",
    "refusal_pair_entity_has_no_row",
    "refusal_pair_has_no_item_nodes_row",
    "refusal_insight_deleted_not_reviewed",
    "refusal_insight_reviewed_not_deleted",
    "refusal_insight_is_a_canonical_representative",
    "refusal_cluster_count_not_its_members",
    "refusal_cluster_left_empty",
    "refusal_reviewed_evidence_not_found",
    "refusal_kept_insight_on_deleted_evidence",
    "chunks_start_in_removed_prefix",
    "evidence_written_offsets_only",
    "evidence_reviewed_deleted",
    "insights_kept_with_other_support",
    "canonical_insight_members_deleted",
    "canonical_insights_deleted",
    "admaps_inserted",
    "admaps_equal_to_the_hook",
)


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


INLINE_LABEL = re.compile(r"^ ([^\n:]{1,80}): ")


def comparable_bodies(texts: Sequence[str], speaker_labels: Sequence[Optional[str]]) -> List[str]:
    """A body as the list builder compares it: the screenplay prefix off, and a same-voice
    continuation's inline label too when it is the segment's own speaker label."""
    _, bodies = labels_and_bodies(texts)
    out: List[str] = []
    for text, body, own in zip(texts, bodies, speaker_labels):
        inline = INLINE_LABEL.match(text)
        out.append(text[inline.end() :] if inline and own and inline.group(1) == own else body)
    return out


def dropped_by_the_hook(
    raw_rows: Sequence[Any],
    kept_raw: Sequence[int],
    adfree: List[Tuple[int, str, int, int]],
    adfree_labels: Sequence[Optional[str]],
) -> List[int]:
    """The ad-free seqs whose (start_ms, end_ms, body) no kept raw segment has: the apply's rule."""
    raw_bodies = comparable_bodies([r.text for r in raw_rows], [r.speaker_label for r in raw_rows])
    keep = set(kept_raw)
    keys = {
        (r.start_ms, r.end_ms, raw_bodies[n].strip())
        for n, r in enumerate(raw_rows)
        if r.seq in keep
    }
    bodies = comparable_bodies([text for _, text, _, _ in adfree], adfree_labels)
    return [
        seq
        for (seq, _, start_ms, end_ms), body in zip(adfree, bodies)
        if (start_ms, end_ms, body.strip()) not in keys
    ]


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
            if labels[i] is None:
                t["refusal_kept_segment_without_label"] += 1
                labels[i] = ""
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
        if not self.new_text:
            t["refusal_cut_leaves_no_segment"] += 1
            self.new_text.append(("", 0))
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
        t["segments_kept_in_place"] += not (renumbered or changed)
        t["segments_reinserted"] += renumbered
        t["segments_updated_in_place"] += changed and not renumbered
    t["segments_before"] += len(cut.texts)
    t["segments_deleted"] += len(cut.dropped)
    voices: Dict[Optional[str], List[int]] = defaultdict(list)
    for i, (_, voice) in enumerate(seg_meta):
        voices[voice].append(i)
    t["voices_wholly_cut"] += sum(1 for xs in voices.values() if all(x in cut.dropped for x in xs))


def count_evidence(
    cut: Cut,
    evidence: List[Tuple[Any, ...]],
    removed: Set[int],
    reviewed: Set[Tuple[str, str]],
    natural: str,
    t: Counter[str],
) -> None:
    for eid, nat, ss, so, es, eo, cs, ce, text in evidence:
        if any(x in cut.dropped for x in range(ss, es + 1)):
            removed.add(eid)
            if (natural, nat) in reviewed:
                t["evidence_reviewed_deleted"] += 1
            else:
                t["refusal_evidence_over_a_dropped_segment"] += 1
            continue
        start_new, end_new = cut.offsets(ss, so, es, eo)
        moved = (cut.new_seq[ss], cut.new_seq[es], start_new, end_new) != (ss, es, cs, ce)
        offsets_move = (so + cut.delta_of(ss), eo + cut.delta_of(es)) != (so, eo)
        t["evidence_written"] += moved or offsets_move
        t["evidence_written_offsets_only"] += offsets_move and not moved
        t["refusal_evidence_not_its_new_slice"] += cut.joined[start_new:end_new] != text
        t["refusal_evidence_negative_offset"] += (
            min(so + cut.delta_of(ss), eo + cut.delta_of(es)) < 0
        )


def count_chunks(
    cut: Cut,
    chunks: List[Tuple[int, int, int, int, int]],
    seg_meta: List[Tuple[Optional[int], Optional[str]]],
    speakers: Dict[int, Set[int]],
    t: Counter[str],
) -> None:
    for cid, ss, so, es, eo in chunks:
        t["chunks_in_the_items"] += 1
        span = range(ss, es + 1)
        if not any(x in cut.dropped for x in span):
            new_start, new_end = so + cut.delta_of(ss), eo + cut.delta_of(es)
            t["chunks_start_in_removed_prefix"] += new_start < 0
            t["refusal_chunk_ends_in_removed_prefix"] += new_end < 0
            new = (cut.new_seq[ss], cut.new_seq[es], max(new_start, 0), new_end)
            if new != (ss, es, so, eo):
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
        t["chunks_rebounded_kept_on_both_sides_of_a_cut"] += kept != list(
            range(kept[0], kept[-1] + 1)
        )
        start = 0 if ss in cut.dropped else so + cut.delta_of(kept[0])
        end = len(cut.text_of(kept[-1])) if es in cut.dropped else eo + cut.delta_of(kept[-1])
        t["chunks_start_in_removed_prefix"] += start < 0
        t["refusal_chunk_ends_in_removed_prefix"] += end < 0
        new_sp = {sp for sp, _ in (seg_meta[x] for x in kept) if sp is not None}
        t["chunks_rebounded_speakers_change"] += new_sp != speakers[cid]


def strings_without(values: Any, labels: Set[str]) -> Any:
    if not isinstance(values, list):
        return values
    return [v for v in values if not (isinstance(v, str) and v.casefold() in labels)]


def context_changes(body: Dict[str, Any], labels: Set[str]) -> bool:
    basic = body.get("basic")
    if isinstance(basic, dict):
        for key in ("hosts", "guests"):
            if key in basic and strings_without(basic[key], labels) != basic[key]:
                return True
    for key in ("people", "companies"):
        if key in body and strings_without(body[key], labels) != body[key]:
            return True
    return False


def bridge_changes(body: Dict[str, Any], ids: Set[str]) -> bool:
    ident = body.get("identities")
    if not isinstance(ident, list):
        return False
    return any(isinstance(i, dict) and i.get("id") in ids for i in ident)


def count_reviewed(
    conn: psycopg.Connection, removed: Set[int], reviewed_insights: Set[str], t: Counter[str]
) -> None:
    """What deleting the reviewed evidence takes with it: an insight whose every support is
    deleted goes, with its dependents; one with other support stays."""
    if not removed:
        return
    by_insight: Dict[int, Set[int]] = defaultdict(set)
    for insight_id, eid in fetch(
        conn,
        "select insight_id, evidence_id from corpus.insight_support where insight_id in"
        " (select insight_id from corpus.insight_support where evidence_id = any(%s))",
        list(removed),
    ):
        by_insight[insight_id].add(eid)
    gone = sorted(i for i, es in by_insight.items() if es <= removed)
    t["insight_support_deleted"] = sum(len(es & removed) for es in by_insight.values())
    t["insights_deleted"] = len(gone)
    t["insights_kept_with_other_support"] = len(by_insight) - len(gone)
    t["refusal_kept_insight_on_deleted_evidence"] = len(by_insight) - len(gone)
    names = {
        str(n)
        for (n,) in fetch(
            conn, "select natural_id from corpus.insights where insight_id = any(%s)", gone
        )
    }
    t["refusal_insight_deleted_not_reviewed"] = len(names - reviewed_insights)
    t["refusal_insight_reviewed_not_deleted"] = len(reviewed_insights - names)
    for key, sql in (
        ("insight_attribution_deleted", "select count(*) from corpus.insight_attribution"),
        ("insight_mentions_deleted", "select count(*) from corpus.insight_mentions"),
        ("cluster_members_deleted", "select count(*) from corpus.cluster_members"),
        (
            "canonical_insight_members_deleted",
            "select count(*) from corpus.canonical_insight_members",
        ),
    ):
        t[key] = int(fetch(conn, sql + " where insight_id = any(%s)", gone)[0][0])
    t["canonical_insights_deleted"] = int(
        fetch(
            conn,
            "select count(*) from corpus.canonical_insights"
            " where representative_insight_id = any(%s)",
            gone,
        )[0][0]
    )
    t["refusal_insight_is_a_canonical_representative"] = t["canonical_insights_deleted"]
    for build, cluster, member_count, members, losing in fetch(
        conn,
        "select c.build_id, c.cluster_id, c.member_count,"
        " (select count(*) from corpus.cluster_members m where m.build_id = c.build_id"
        "  and m.cluster_id = c.cluster_id),"
        " (select count(*) from corpus.cluster_members m where m.build_id = c.build_id"
        "  and m.cluster_id = c.cluster_id and m.insight_id = any(%s))"
        " from corpus.clusters c where (c.build_id, c.cluster_id) in"
        " (select build_id, cluster_id from corpus.cluster_members where insight_id = any(%s))",
        gone,
        gone,
    ):
        t["clusters_member_count_lowered"] += 1
        t["refusal_cluster_count_not_its_members"] += member_count != members
        t["refusal_cluster_left_empty"] += members - losing < 1


def main() -> None:
    listed = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    review = listed.get("reviewed", {"evidence": [], "insights": []})
    reviewed = {(e["item"], e["natural_id"]) for e in review["evidence"]}
    reviewed_insights = {i["natural_id"] for i in review["insights"]}
    conn = psycopg.connect(sys.argv[2])
    conn.read_only = True
    t: Counter[str] = Counter()
    for name in ALWAYS_PRINTED:
        t[name] += 0
    plan = {e["item"]: e for e in listed["items"]}
    pairs: Dict[str, List[str]] = defaultdict(list)
    for p in listed["kg_removed"]:
        pairs[p["item"]].append(p["entity"])
    items = {
        str(r[1]): int(r[0])
        for r in fetch(
            conn,
            "select item_id, natural_id from corpus.content_items where natural_id = any(%s)",
            list(plan),
        )
    }
    if len(items) != len(plan):
        sys.exit(f"{len(plan)} listed, {len(items)} on rows")
    ids = list(items.values())
    served: Dict[Tuple[int, str], Tuple[int, Optional[str]]] = {}
    for item, variant, doc, sha in fetch(
        conn,
        "select d.item_id, d.variant, d.document_id, d.body_sha256 from corpus.documents d"
        " where d.item_id = any(%s) and d.kind = 'transcript' and d.variant in ('raw', 'adfree')"
        " and not exists (select 1 from corpus.documents s where s.supersedes_id = d.document_id)",
        ids,
    ):
        served[(item, variant)] = (doc, sha)
    adfree_docs = [served[(i, "adfree")][0] for i in ids]
    seg_by_doc: Dict[int, List[Tuple[int, str, int, int]]] = defaultdict(list)
    seg_meta: Dict[int, List[Tuple[Optional[int], Optional[str]]]] = defaultdict(list)
    seg_label: Dict[int, List[Optional[str]]] = defaultdict(list)
    for doc, seq, text, start_ms, end_ms, speaker_id, voice_id, label in fetch(
        conn,
        "select document_id, seq, text, start_ms, end_ms, speaker_id, voice_id, speaker_label"
        " from corpus.segments where document_id = any(%s) order by document_id, seq",
        adfree_docs,
    ):
        seg_by_doc[doc].append((seq, text, start_ms, end_ms))
        seg_meta[doc].append((speaker_id, voice_id))
        seg_label[doc].append(label)
    evidence: Dict[int, List[Tuple[Any, ...]]] = defaultdict(list)
    for row in fetch(
        conn,
        "select document_id, evidence_id, natural_id, start_seq, start_offset, end_seq,"
        " end_offset, char_start, char_end, text from corpus.evidence where document_id = any(%s)",
        adfree_docs,
    ):
        evidence[row[0]].append(row[1:])
    chunks: Dict[int, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
    chunk_speakers: Dict[int, Set[int]] = {}
    for cid, doc, ss, so, es, eo, sp in fetch(
        conn,
        "select chunk_id, document_id, start_seq, start_offset, end_seq, end_offset, speakers"
        " from corpus.search_chunks where document_id = any(%s)",
        adfree_docs,
    ):
        chunks[doc].append((cid, ss, so, es, eo))
        chunk_speakers[cid] = set(sp or [])
    support: Dict[int, Set[int]] = defaultdict(set)
    for insight_id, eid in fetch(
        conn,
        "select s.insight_id, s.evidence_id from corpus.insight_support s"
        " join corpus.evidence e using (evidence_id) where e.document_id = any(%s)",
        adfree_docs,
    ):
        support[insight_id].add(eid)
    admaps = {
        (r[0], r[1]): r[2]
        for r in fetch(
            conn,
            "select item_id, document_id, body from corpus.podcast_ad_maps where item_id = any(%s)",
            ids,
        )
    }
    sidecars = {
        (r[0], r[1]): r[2]
        for r in fetch(
            conn,
            "select item_id, kind, body from corpus.item_sidecars where item_id = any(%s)"
            " and kind in ('context', 'bridge')",
            ids,
        )
    }
    entity = {
        str(r[0]): (int(r[1]), str(r[2]))
        for r in fetch(
            conn,
            "select natural_id, entity_id, label from corpus.entities where natural_id = any(%s)",
            [e for v in pairs.values() for e in v],
        )
    }
    nodes = {
        (r[0], r[1])
        for r in fetch(
            conn, "select item_id, entity_id from corpus.item_nodes where item_id = any(%s)", ids
        )
    }
    roles: Dict[Tuple[int, int], int] = Counter(
        (r[0], r[1])
        for r in fetch(
            conn, "select item_id, entity_id from corpus.item_entities where item_id = any(%s)", ids
        )
    )
    if not stage_hooks.provides_adfree_cut_from_rows():
        sys.exit("no loaded extension provides adfree_cut_from_rows")

    removed: Set[int] = set()
    refusing: Dict[str, int] = {}
    refused_so_far = 0
    for natural, item in sorted(items.items()):
        doc, sha = served[(item, "adfree")]
        raw_doc, _ = served[(item, "raw")]
        s = seg_by_doc[doc]
        e = plan[natural]
        if [q for q, *_ in s] != list(range(len(s))):
            t["refusal_adfree_seqs_not_0_to_n"] += 1
            continue
        t["refusal_adfree_sha_not_the_listed"] += sha != e["adfree_sha256"]
        raw_rows = fetch(
            conn,
            "select seq, text, start_ms, end_ms, voice_id, speaker_label from corpus.segments"
            " where item_id = %s and document_id = %s order by seq",
            item,
            raw_doc,
        )
        raw_named = [_Row(*r) for r in raw_rows]
        answer = stage_hooks.adfree_cut_from_rows(raw_named)
        if answer is None:
            t["refusal_hook_gave_no_cut"] += 1
            continue
        kept_raw, ad_map = answer
        hook_dropped = dropped_by_the_hook(raw_named, kept_raw, s, seg_label[doc])
        t["refusal_hook_drops_not_the_listed"] += hook_dropped != e["dropped_seqs"]
        cut = Cut([x for _, x, _, _ in s], set(e["dropped_seqs"]), t)
        t["documents_corrected"] += 1
        t["refusal_adfree_sha_not_its_segments"] += (
            hashlib.sha256("".join(x for _, x, _, _ in s).encode("utf-8")).hexdigest() != sha
        )
        count_segments(cut, seg_meta[doc], t)
        count_evidence(cut, evidence[doc], removed, reviewed, natural, t)
        count_chunks(cut, chunks[doc], seg_meta[doc], chunk_speakers, t)
        key = (item, doc)
        t["admaps_inserted"] += key not in admaps
        t["admaps_rewritten"] += key in admaps and admaps[key] != ad_map
        t["admaps_equal_to_the_hook"] += key in admaps and admaps[key] == ad_map
        labels: Set[str] = set()
        removed_ids: Set[str] = set()
        for nat in pairs.get(natural, []):
            if nat not in entity:
                t["refusal_pair_entity_has_no_row"] += 1
                continue
            eid, label = entity[nat]
            labels.add(label.casefold())
            removed_ids.add(nat)
            if (item, eid) not in nodes:
                t["refusal_pair_has_no_item_nodes_row"] += 1
                continue
            t["item_nodes_rows"] += 1
            t["item_entities_rows"] += roles[(item, eid)]
        for kind, check, arg in (
            ("context", context_changes, labels),
            ("bridge", bridge_changes, removed_ids),
        ):
            body = sidecars.get((item, kind))
            t[f"sidecar_{kind}_rows_in_the_items"] += body is not None
            t[f"sidecar_{kind}_rewritten"] += bool(body is not None and arg and check(body, arg))
        t["content_items_stamped"] += 1
        total = sum(v for k, v in t.items() if k.startswith("refusal_"))
        if total > refused_so_far:
            refusing[natural] = total - refused_so_far
            refused_so_far = total
    count_reviewed(conn, removed, reviewed_insights, t)
    t["refusal_reviewed_evidence_not_found"] = len(reviewed) - t["evidence_reviewed_deleted"]
    t["items"] = len(items)
    out: Dict[str, Any] = dict(sorted(t.items()))
    out["refusing_items"] = refusing
    seg_writes = (
        t["segments_deleted"] + 2 * t["segments_reinserted"] + t["segments_updated_in_place"]
    )
    out["rows_changed_segments"] = seg_writes
    out["rows_changed_evidence"] = t["evidence_written"] + t["evidence_reviewed_deleted"]
    out["rows_changed_insights"] = t["insights_deleted"]
    out["rows_changed_insight_support"] = t["insight_support_deleted"]
    out["rows_changed_insight_attribution"] = t["insight_attribution_deleted"]
    out["rows_changed_insight_mentions"] = t["insight_mentions_deleted"]
    out["rows_changed_cluster_members"] = t["cluster_members_deleted"]
    out["rows_changed_clusters"] = t["clusters_member_count_lowered"]
    out["rows_changed_canonical_insight_members"] = t["canonical_insight_members_deleted"]
    out["rows_changed_canonical_insights"] = t["canonical_insights_deleted"]
    out["rows_changed_search_chunks"] = (
        t["chunks_rebounded"] + t["chunks_moved"] + t["chunks_wholly_cut"]
    )
    out["rows_changed_documents"] = t["documents_corrected"]
    out["rows_changed_podcast_ad_maps"] = t["admaps_inserted"] + t["admaps_rewritten"]
    out["rows_changed_item_sidecars"] = (
        t["sidecar_context_rewritten"] + t["sidecar_bridge_rewritten"]
    )
    out["rows_changed_item_nodes"] = t["item_nodes_rows"]
    out["rows_changed_item_entities"] = t["item_entities_rows"]
    out["rows_changed_content_items"] = t["content_items_stamped"]
    out["rows_changed_total"] = sum(v for k, v in out.items() if k.startswith("rows_changed_"))
    print(json.dumps(out, indent=1))


class _Row:
    """A raw segment row as the hook reads it."""

    def __init__(
        self,
        seq: int,
        text: str,
        start_ms: int,
        end_ms: int,
        voice_id: Optional[str],
        speaker_label: Optional[str],
    ) -> None:
        self.seq, self.text, self.start_ms, self.end_ms = seq, text, start_ms, end_ms
        self.voice_id, self.speaker_label = voice_id, speaker_label


if __name__ == "__main__":
    main()
