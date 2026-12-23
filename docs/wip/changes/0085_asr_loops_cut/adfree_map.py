"""0085: where each loop's raw segments sit in the served ad-free document. Read-only, no text.

The loop is the exact stretch on the raw document's segments (``asr_loops.exact_stretch``). Each
raw segment it touches is looked for in the current ad-free document: first by the same
``(start_ms, end_ms, text)``, then by the same times with another text, else missing (the ad cut
dropped it). Per item: the raw seqs, the ad-free seqs found, and how each was matched.

    python adfree_map.py LOOPS_DIR OUT.jsonl
"""

import json
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v ORDER BY s.seq""")


def main(loops_dir: Path, out_path: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    results = []
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            raw = c.execute(SEGS, {"i": i, "v": "raw"}).fetchall()
            adf = c.execute(SEGS, {"i": i, "v": "adfree"}).fetchall()
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label) for r in raw
            ]
            words, a, b = asr_loops.exact_stretch(segs)
            seqs = sorted({w.seq for w in words[a : b + 1]})
            by_full = {(s.start_ms, s.end_ms, s.text): s.seq for s in adf}
            by_time = {(s.start_ms, s.end_ms): s.seq for s in adf}
            byseq = {s.seq: s for s in raw}
            how = []
            mapped = []
            for q in seqs:
                s = byseq[q]
                if (s.start_ms, s.end_ms, s.text) in by_full:
                    how.append("same")
                    mapped.append(by_full[(s.start_ms, s.end_ms, s.text)])
                elif (s.start_ms, s.end_ms) in by_time:
                    how.append("same_times_other_text")
                    mapped.append(by_time[(s.start_ms, s.end_ms)])
                else:
                    how.append("missing")
                    mapped.append(None)
            results.append(
                {
                    "item_id": i,
                    "raw_seqs": seqs,
                    "adfree_seqs": mapped,
                    "how": how,
                    "same_seq": all(m == q for m, q in zip(mapped, seqs)),
                }
            )
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    per_seg = Counter(h for r in results for h in r["how"])
    per_item = Counter(
        "all same" if set(r["how"]) == {"same"} else "+".join(sorted(set(r["how"])))
        for r in results
    )
    print(f"items {len(results)}; segments {sum(len(r['raw_seqs']) for r in results)}")
    print("per segment:", dict(per_seg))
    print("per item:", dict(per_item))
    print("items whose ad-free seqs equal the raw seqs:", sum(r["same_seq"] for r in results))
    print("items not all same:", [r["item_id"] for r in results if set(r["how"]) != {"same"}][:40])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
