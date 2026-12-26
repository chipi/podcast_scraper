"""0085 step-5 checks that can fail. Read-only; prints counts and seqs, no text. Exit 1 on a FAIL.

1. Reconciliation: each round's drops and trims, less the segments touched in more than one
   round, equal the final per-document counts (raw, and ad-free by times and text).
2. No segment the cut trims is left empty or holding only its speaker label.
3. Every segment a later round edits is in the 10 later-round stretches the operator judged junk
   (2026-12-23: 9 on the sheet from before the label fix, and 3576's round 2 after C11), per
   item, by raw seq.

    python reconcile_0085.py LOOPS_DIR
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

DOCS = text("""SELECT d.document_id, d.variant FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant IN ('raw', 'adfree')""")
SEGS = text("""SELECT seq, text, start_ms, end_ms, speaker_label FROM corpus.segments
    WHERE item_id = :i AND document_id = :d ORDER BY seq""")

#: The raw seqs the 9 judged later-round stretches dropped or trimmed (rounds.jsonl before the
#: label fix): 273 r2; 687 r2, r3; 2565 r2, r3; 3185 r2; 3407 r2; 3484 r2; and 687 r4, seqs
#: 111-130, which the cap of four adds (database D2), judged junk by the operator 2026-12-23.
JUDGED = {
    273: set(range(920, 924)),
    687: set(range(4, 27)) | set(range(71, 87)) | set(range(111, 131)),
    2565: set(range(12, 25)),
    3185: set(range(27, 32)),
    3407: {105},
    3484: {76},
    # C11 rule 2 keeps round 1's tail, and the rule then flags the promo line once more: the
    # operator judged it junk (2026-12-23, in Public's chat).
    3576: {306, 307},
}
_SPOKEN = re.compile(r"\w")


def spoken_left(seg: asr_loops.Segment, new_text: str) -> bool:
    """Whether a trimmed text still holds a spoken word past its label prefix."""
    probe = asr_loops.Segment(seg.seq, new_text, seg.start_ms, seg.end_ms, seg.label)
    return bool(_SPOKEN.search(new_text[probe.label_end :]))


def main(loops_dir: Path) -> int:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    n: Counter = Counter()
    fails = []
    not_in_adfree: dict = {}
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            docs = {v: d for d, v in c.execute(DOCS, {"i": i})}
            rows = {v: c.execute(SEGS, {"i": i, "d": d}).fetchall() for v, d in docs.items()}
            raw = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows["raw"]
            ]
            orig = {s.seq: s for s in raw}
            res = asr_loops.cut_until_clear(raw, scan[i]["duration_s"] or 0)
            final: dict = {}
            trims_by_seq: Counter = Counter()
            later: set = set()
            for k, rnd in enumerate(res.rounds, 1):
                tag = "round1" if k == 1 else "later"
                for q, t in rnd.plan.items():
                    n[f"{tag}.{'dropped' if t is None else 'trimmed'}"] += 1
                    if t is not None:
                        trims_by_seq[q] += 1
                    if k > 1:
                        later.add(q)
                    final[q] = t
            n["trimmed_twice"] += sum(v - 1 for v in trims_by_seq.values())
            n["trimmed_then_dropped"] += sum(1 for q in trims_by_seq if final[q] is None)
            for q, t in final.items():
                n[f"raw.{'dropped' if t is None else 'trimmed'}"] += 1
                if t is not None and not spoken_left(orig[q], t):
                    fails.append(f"item {i} seq {q}: trimmed to a label or nothing")
            adf = {(r.start_ms, r.end_ms, r.text) for r in rows.get("adfree", [])}
            for q, t in final.items():
                key = (orig[q].start_ms, orig[q].end_ms, orig[q].text)
                kind = "dropped" if t is None else "trimmed"
                if key in adf:
                    n[f"adfree.{kind}"] += 1
                else:
                    not_in_adfree.setdefault(i, []).append((q, kind))
            if later or i in JUDGED:
                outside = sorted(later - JUDGED.get(i, set()))
                print(
                    f"item {i}: later rounds edit raw seqs {sorted(later)}; "
                    f"outside the judged stretches: {outside or 'none'}"
                )
                if outside:
                    fails.append(f"item {i}: later rounds edit unjudged seqs {outside}")
        c.rollback()
    engine.dispose()
    drops = n["round1.dropped"] + n["later.dropped"]
    trims = n["round1.trimmed"] + n["later.trimmed"]
    print(
        f"raw drops: round 1 {n['round1.dropped']} + later {n['later.dropped']} = {drops}; "
        f"final {n['raw.dropped']}"
    )
    print(
        f"raw trims: round 1 {n['round1.trimmed']} + later {n['later.trimmed']} = {trims}, "
        f"less {n['trimmed_twice']} repeat trims, less {n['trimmed_then_dropped']} trimmed "
        f"then dropped = {trims - n['trimmed_twice'] - n['trimmed_then_dropped']}; "
        f"final {n['raw.trimmed']}"
    )
    gone = Counter(kind for v in not_in_adfree.values() for _, kind in v)
    print(
        f"ad-free: raw {n['raw.dropped']} dropped / {n['raw.trimmed']} trimmed, less the raw "
        f"edits with no ad-free segment ({gone['dropped']} / {gone['trimmed']}: {not_in_adfree})"
        f" = {n['adfree.dropped']} / {n['adfree.trimmed']}"
    )
    # A dropped segment is gone, so none is dropped twice: the rounds' drops are the final ones.
    if drops != n["raw.dropped"]:
        fails.append("raw drops do not reconcile")
    if trims - n["trimmed_twice"] - n["trimmed_then_dropped"] != n["raw.trimmed"]:
        fails.append("raw trims do not reconcile")
    if n["raw.dropped"] - gone["dropped"] != n["adfree.dropped"]:
        fails.append("ad-free drops do not reconcile")
    if n["raw.trimmed"] - gone["trimmed"] != n["adfree.trimmed"]:
        fails.append("ad-free trims do not reconcile")
    for f in fails:
        print("FAIL", f)
    print("RECONCILE: " + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
