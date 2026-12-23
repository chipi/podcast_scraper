"""0085: the exact loop placement against the reference's, on the 134 flagged items. Read-only.

The reference places the stretch it found over the joined text onto the per-segment words by a
fraction rounded to 3 places (``asr_loops.locate``). The cut uses ``asr_loops.exact_stretch``,
the same search run on the per-segment words. Per item: both word ranges and seq ranges, their
overlap, and whether the exact stretch's words still pass the rule's length. No text.

    python placement.py LOOPS_DIR OUT.jsonl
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
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
                for r in rows
            ]
            ref, _ = asr_loops.locate(segs, scan[i], scan[i]["duration_s"] or 0)
            words, a, b = asr_loops.exact_stretch(segs)
            overlap = max(0, min(b, ref.last_word) - max(a, ref.first_word) + 1)
            results.append(
                {
                    "item_id": i,
                    "ref_words": [ref.first_word, ref.last_word],
                    "exact_words": [a, b],
                    "ref_seq": [ref.first_seq, ref.last_seq],
                    "exact_seq": [words[a].seq, words[b].seq],
                    "exact_count": b - a + 1,
                    "overlap": overlap,
                    "start_shift": a - ref.first_word,
                    "end_shift": b - ref.last_word,
                }
            )
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    same = sum(r["ref_words"] == r["exact_words"] for r in results)
    disjoint = [r["item_id"] for r in results if r["overlap"] == 0]
    short = [r["item_id"] for r in results if r["exact_count"] < asr_loops.MIN_LOOP_WORDS]
    print(f"items {len(results)}; same word range {same}; disjoint {len(disjoint)} {disjoint}")
    print(f"exact stretch under {asr_loops.MIN_LOOP_WORDS} words: {len(short)} {short}")
    print("start shift:", sorted(Counter(r["start_shift"] for r in results).items()))
    print("end shift:", sorted(Counter(r["end_shift"] for r in results).items()))
    print(f"exact words in all: {sum(r['exact_count'] for r in results)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
