"""0085's prediction counts: the planned cut (``asr_loops.cut_until_clear`` on the raw rows, the
same edits on the ad-free rows matched by times and text) and every row it reaches. Read-only.

Per document (raw, ad-free): segments dropped, trimmed, and renumbered (a seq that changes because
an earlier segment was dropped); evidence rows and search chunks that overlap a cut segment and
those after one (their seqs or offsets move); documents rewritten. Per distinct audio window of
the rounds in the middle of an episode (the rule's ``at_frac`` below ``END_FRACTION``): one
``untranscribed_speech`` entry. A window is the stretch's first segment's start to its last
segment's end, as the migration builds it; two rounds in one segment name one window (Eval,
2026-12-24: 3407 and 3484).
Evidence overlapping a cut is checked against the 7 quotes ruled for deletion.

    python predict_0085.py LOOPS_DIR OUT.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

RULED_EVIDENCE = {130326, 288188, 240689, 152009, 221456, 221458, 221483}
DOCS = text("""SELECT d.document_id, d.variant FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant IN ('raw', 'adfree')""")
SEGS = text("""SELECT seq, text, start_ms, end_ms, speaker_label FROM corpus.segments
    WHERE item_id = :i AND document_id = :d ORDER BY seq""")
SPANS = {
    "evidence": text("""SELECT evidence_id AS id, start_seq, end_seq FROM corpus.evidence
        WHERE document_id = :d"""),
    "search_chunks": text("""SELECT chunk_id AS id, start_seq, end_seq FROM corpus.search_chunks
        WHERE document_id = :d"""),
}


def main(loops_dir: Path, out_path: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    tot: Counter = Counter()
    overlap_evidence: set = set()
    mid_entries, left = [], []
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            docs = {v: d for d, v in c.execute(DOCS, {"i": i})}
            rows = {v: c.execute(SEGS, {"i": i, "d": d}).fetchall() for v, d in docs.items()}
            raw = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows["raw"]
            ]
            res = asr_loops.cut_until_clear(raw, scan[i]["duration_s"] or 0)
            if res.left:
                left.append((i, res.left, res.left_stretch))
            # The raw seqs each round edits, as the original seqs (a seq is kept until renumbering).
            edits = {}
            orig = {r.seq: r for r in rows["raw"]}
            current = list(raw)
            for k, rnd in enumerate(res.rounds, 1):
                if not rnd.loop.at_end:
                    words = asr_loops.segment_words(current)
                    a, b = orig[words[rnd.first].seq], orig[words[rnd.last].seq]
                    start = round((a.start_ms or 0) / 1000, 3)
                    mid_entries.append((i, k, start, max(start, round((b.end_ms or 0) / 1000, 3))))
                edits.update(rnd.plan)
                current = asr_loops.apply_plan(current, rnd.plan)
            adf_by = {(r.start_ms, r.end_ms, r.text): r.seq for r in rows.get("adfree", [])}
            per_doc = {"raw": edits}
            per_doc["adfree"] = {
                adf_by[(orig[q].start_ms, orig[q].end_ms, orig[q].text)]: t
                for q, t in edits.items()
                if (orig[q].start_ms, orig[q].end_ms, orig[q].text) in adf_by
            }
            for variant, plan in per_doc.items():
                if variant not in docs or not plan:
                    continue
                d = docs[variant]
                tot[f"{variant}.documents"] += 1
                dropped = {q for q, t in plan.items() if t is None}
                trimmed = {q for q, t in plan.items() if t is not None}
                tot[f"{variant}.segments_dropped"] += len(dropped)
                tot[f"{variant}.segments_trimmed"] += len(trimmed)
                first_drop = min(dropped) if dropped else None
                seqs = [r.seq for r in rows[variant]]
                tot[f"{variant}.segments_renumbered"] += (
                    sum(1 for q in seqs if q > first_drop and q not in dropped)
                    if first_drop is not None
                    else 0
                )
                touched = dropped | trimmed
                first_touch = min(touched)
                for table, q in SPANS.items():
                    for s in c.execute(q, {"d": d}):
                        hit = any(s.start_seq <= x <= s.end_seq for x in touched)
                        if hit:
                            tot[f"{variant}.{table}_over_cut"] += 1
                            if table == "evidence":
                                overlap_evidence.add(s.id)
                        elif s.start_seq > first_touch:
                            tot[f"{variant}.{table}_after_cut"] += 1
        c.rollback()
    engine.dispose()
    result = {
        "counts": dict(sorted(tot.items())),
        "untranscribed_entries": len({(i, s, e) for i, _k, s, e in mid_entries}),
        "untranscribed_mid_rounds": len(mid_entries),
        "untranscribed_by_round": dict(Counter(k for _i, k, _s, _e in mid_entries)),
        "evidence_over_cut": sorted(overlap_evidence),
        "evidence_over_cut_not_ruled": sorted(overlap_evidence - RULED_EVIDENCE),
        "ruled_not_over_cut": sorted(RULED_EVIDENCE - overlap_evidence),
        "left": left,
    }
    out_path.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
