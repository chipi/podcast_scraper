"""0085: the cut simulated in memory on the 134 items' raw rows, and checked. Read-only.

For each item: ``plan_cut`` of the exact stretch, applied to the segments in memory, then:

- the words after the cut are the words before it minus exactly the stretch (so the words
  either side of every trim are unchanged, and no word outside the stretch is lost);
- the detector on the result: ``find_loop`` (the rule) and ``exact_stretch`` (the longest
  remaining stretch, at any length).

Prints counts; writes per-item rows (ids, seqs, counts, no text).

    python simulate.py LOOPS_DIR OUT.jsonl
"""

import json
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw' ORDER BY s.seq""")


def main(loops_dir: Path, out_path: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    scan = {
        r["item_id"]: r
        for r in map(json.loads, (loops_dir / "scan2.jsonl").read_text().splitlines())
    }
    engine = create_engine(ro38.url())
    results = []
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            rows = c.execute(SEGS, {"i": i}).fetchall()
            segs = [asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms) for r in rows]
            words, a, b = asr_loops.exact_stretch(segs)
            plan = asr_loops.plan_cut(segs, a, b)
            after = [
                asr_loops.Segment(s.seq, plan.get(s.seq, s.text), s.start_ms, s.end_ms)
                for s in segs
                if not (s.seq in plan and plan[s.seq] is None)
            ]
            before_words = [w.word for w in words]
            after_words = [w.word for w in asr_loops.segment_words(after)]
            expected = before_words[:a] + before_words[b + 1 :]
            dur = scan[i]["duration_s"] or 0
            left = asr_loops.find_loop(after, dur)
            first_round_flags = left is not None
            # Later rounds: while the rule still flags the item, cut its next stretch the same way.
            rounds, extra_words, extra_dropped, extra_trimmed, same_len = 1, 0, 0, 0, True
            extra_seqs: list = []
            while left is not None and rounds < 10:
                w2, a2, b2 = asr_loops.exact_stretch(after)
                same_len &= (b2 - a2 + 1) == left.loop_words
                p2 = asr_loops.plan_cut(after, a2, b2)
                exp2 = [w.word for w in w2]
                exp2 = exp2[:a2] + exp2[b2 + 1 :]
                after = [
                    asr_loops.Segment(s.seq, p2.get(s.seq, s.text), s.start_ms, s.end_ms)
                    for s in after
                    if not (s.seq in p2 and p2[s.seq] is None)
                ]
                same_len &= [w.word for w in asr_loops.segment_words(after)] == exp2
                extra_words += b2 - a2 + 1
                extra_dropped += sum(1 for t in p2.values() if t is None)
                extra_trimmed += sum(1 for t in p2.values() if t is not None)
                extra_seqs += sorted(p2)
                rounds += 1
                left = asr_loops.find_loop(after, dur)
            _, la, lb = asr_loops.exact_stretch(after)
            results.append(
                {
                    "item_id": i,
                    "cut_words": b - a + 1,
                    "dropped": sorted(q for q, t in plan.items() if t is None),
                    "trimmed": sorted(q for q, t in plan.items() if t is not None),
                    "words_kept_exactly": after_words == expected,
                    "loop_after": first_round_flags,
                    "rounds": rounds,
                    "extra_words": extra_words,
                    "extra_dropped": extra_dropped,
                    "extra_trimmed": extra_trimmed,
                    "extra_raw_seqs": extra_seqs,
                    "later_rounds_exact": same_len,
                    "flagged_at_end": left is not None,
                    "longest_stretch_after": (lb - la + 1) if la >= 0 else 0,
                }
            )
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"items {len(results)}; words cut {sum(r['cut_words'] for r in results)}")
    print(
        f"segments dropped {sum(len(r['dropped']) for r in results)}, "
        f"trimmed {sum(len(r['trimmed']) for r in results)}"
    )
    bad = [r["item_id"] for r in results if not r["words_kept_exactly"]]
    print(f"items whose other words are not exactly kept: {len(bad)} {bad}")
    flagged = [r["item_id"] for r in results if r["loop_after"]]
    print(f"items the rule still flags after the cut: {len(flagged)} {flagged}")
    more = [r for r in results if r["rounds"] > 1]
    by_rounds = sorted(Counter(r["rounds"] for r in more).items())
    exact = all(r["later_rounds_exact"] for r in more)
    print(
        f"later rounds: items {len(more)}, rounds {by_rounds}, "
        f"words {sum(r['extra_words'] for r in more)}, "
        f"dropped {sum(r['extra_dropped'] for r in more)}, "
        f"trimmed {sum(r['extra_trimmed'] for r in more)}; "
        f"each exact and same length as the rule's: {exact}"
    )
    still = [r["item_id"] for r in results if r["flagged_at_end"]]
    print(f"items flagged after the last round: {still}")
    for r in more:
        print(f"  item {r['item_id']}: rounds {r['rounds']}, extra words {r['extra_words']}")
    print(
        "longest remaining stretch:",
        sorted(Counter(r["longest_stretch_after"] for r in results).items()),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
