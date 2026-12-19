"""0082's after-state against its before-state: c_rc_walk (before) and c_m0082 (0082 applied).

Usage: after82.py LIST_JSON EXCERPTS_OUT. Prints integers only. Writes the step-8 excerpts, which
hold transcript text, to EXCERPTS_OUT (a private file, never committed).

The integers §4 predicted and §7 did not measure: voices left with no ad-free segment, segments
whose text changed (a joined or split prefix, the handed-on final newline), documents whose last
segment takes the final newline, chunks whose ``speakers`` change, re-bounded chunks with kept
segments on both sides of a cut, chunks after and chunks with new text.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import psycopg

PG = "postgresql://podcast:podcast@127.0.0.1:32784/"
listed = json.loads(Path(sys.argv[1]).read_text())
out_path = Path(sys.argv[2])
before, after = psycopg.connect(PG + "c_rc_walk"), psycopg.connect(PG + "c_m0082")
t: Counter = Counter()
ex: list = []
PICK = {"282", "2113"}


def q(conn, sql, *a):
    with conn.cursor() as cur:
        cur.execute(sql, a)
        return cur.fetchall()


SERVED = (
    "SELECT d.document_id FROM corpus.documents d JOIN corpus.content_items i USING (item_id)"
    " WHERE i.natural_id = %s AND d.kind = 'transcript' AND d.variant = 'adfree'"
    " AND NOT EXISTS (SELECT 1 FROM corpus.documents s WHERE s.supersedes_id = d.document_id)"
)
CHUNKS = (
    "SELECT chunk_id, start_seq, end_seq, speakers FROM corpus.search_chunks"
    " WHERE document_id = %s"
)
shown_newline = shown_prefix = shown_rebound = shown_cut = False
for entry in listed["items"]:
    nat, dropped = entry["item"], set(entry["dropped_seqs"])
    ((doc_b,),) = q(before, SERVED, nat)
    ((doc_a,),) = q(after, SERVED, nat)
    ((item,),) = q(after, "SELECT item_id FROM corpus.content_items WHERE natural_id = %s", nat)
    sb = q(
        before,
        "SELECT seq, text, voice_id FROM corpus.segments WHERE document_id = %s ORDER BY seq",
        doc_b,
    )
    sa = q(
        after,
        "SELECT seq, text, voice_id FROM corpus.segments WHERE document_id = %s ORDER BY seq",
        doc_a,
    )
    kept = [s for s in sb if s[0] not in dropped]
    rank = {s[0]: n for n, s in enumerate(kept)}
    t["voices_wholly_cut"] += len({s[2] for s in sb} - {s[2] for s in sa})
    changed = {s[0] for s in kept if sa[rank[s[0]]][1] != s[1]}
    t["segments_text_changed"] += len(changed)
    newline = bool(sb) and sb[-1][0] in dropped and sb[-1][1].endswith("\n")
    t["final_newline_handed_on"] += newline
    t["prefix_changed"] += len(changed) - (
        1 if newline and kept[-1][0] in changed and sa[-1][1] == kept[-1][1] + "\n" else 0
    )
    cb = {
        r[0]: r
        for r in q(
            before,
            CHUNKS,
            doc_b,
        )
    }
    ca = {
        r[0]: r
        for r in q(
            after,
            CHUNKS,
            doc_a,
        )
    }
    t["chunks_after"] += len(ca)
    for cid, (_, ss, es, sp) in cb.items():
        span = range(ss, es + 1)
        hit = [x for x in span if x in dropped]
        if cid in ca and sorted(ca[cid][3] or []) != sorted(sp or []):
            t["chunks_speakers_changed"] += 1
        if hit and cid in ca:
            keep = [x for x in span if x not in dropped]
            t["chunks_rebounded_both_sides"] += keep != list(range(keep[0], keep[-1] + 1))
        if cid in ca and (hit or any(x in changed for x in span)):
            t["chunks_new_text"] += 1
    # Excerpts for the step-8 read (private): items 282 and 2113, the first final-newline
    # document, the first prefix change, the first re-bounded chunk, the wholly cut chunk.
    want = str(item) in PICK
    if newline and not shown_newline:
        want, shown_newline = True, True
    if changed and not shown_prefix:
        want, shown_prefix = True, True
    if want:
        first = min(changed) if changed else (min(dropped) if dropped else 0)
        ex.append(
            {
                "item": item,
                "natural_id": nat,
                "dropped_seqs": sorted(dropped)[:12],
                "before": [(s[0], s[1]) for s in sb[max(0, first - 2) : first + 3]],
                "after": [
                    (s[0], s[1])
                    for s in sa[max(0, rank.get(first, first) - 2) : rank.get(first, first) + 3]
                ],
                "before_last": (sb[-1][0], sb[-1][1][-60:]),
                "after_last": (sa[-1][0], sa[-1][1][-60:]),
            }
        )
    for cid, (_, ss, es, sp) in cb.items():
        if cid not in ca and not shown_cut:
            ex.append(
                {
                    "item": item,
                    "wholly_cut_chunk": cid,
                    "before_range": [ss, es],
                    "dropped_in_range": [x for x in range(ss, es + 1) if x in dropped],
                }
            )
            shown_cut = True
        elif cid in ca and any(x in dropped for x in range(ss, es + 1)) and not shown_rebound:
            ex.append(
                {
                    "item": item,
                    "rebounded_chunk": cid,
                    "before": [ss, es, sorted(sp or [])],
                    "after": [ca[cid][1], ca[cid][2], sorted(ca[cid][3] or [])],
                    "dropped_in_range": [x for x in range(ss, es + 1) if x in dropped],
                }
            )
            shown_rebound = True
pair = listed["kg_removed"][0]
ent = q(
    after, "SELECT entity_id, natural_id FROM corpus.entities WHERE natural_id = %s", pair["entity"]
)
other = q(
    after,
    "SELECT count(*) FROM corpus.item_entities ie JOIN corpus.entities e USING (entity_id)"
    " WHERE e.natural_id = %s",
    pair["entity"],
)
ex.append({"kg_pair": pair, "entities_row_after": ent, "item_entities_rows_after_anywhere": other})
print(json.dumps(dict(sorted(t.items())), indent=1))
out_path.write_text(json.dumps(ex, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("excerpts:", len(ex), "written to", out_path)
