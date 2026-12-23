"""0085 decision input: loop words left if only whole segments drop, and what a trim touches.

Per segment `plan_cut` trims (raw and ad-free alike, same text): the loop words it removes, its
other words (its label included), and the evidence rows and search chunks of the served ad-free
document that start or end in it (their offsets would move with a trim). Read-only, counts only.
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v ORDER BY s.seq""")
TOUCH = text("""SELECT
  (SELECT count(*) FROM corpus.evidence e WHERE e.document_id = d.document_id
     AND (e.start_seq = :q OR e.end_seq = :q)) AS ev,
  (SELECT count(*) FROM corpus.search_chunks k WHERE k.document_id = d.document_id
     AND (k.start_seq = :q OR k.end_seq = :q)) AS ch
FROM corpus.documents d WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'adfree'""")


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    left = outside = ev = ch = segs_n = 0
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            raw = c.execute(SEGS, {"i": i, "v": "raw"}).fetchall()
            adf = {
                (s.start_ms, s.end_ms, s.text): s.seq
                for s in c.execute(SEGS, {"i": i, "v": "adfree"})
            }
            segs = [
                asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label) for r in raw
            ]
            words, a, b = asr_loops.exact_stretch(segs)
            plan = asr_loops.plan_cut(segs, a, b)
            gone = set(asr_loops.removed_words(segs, a, b))
            byseq = {r.seq: r for r in raw}
            for q in sorted(q for q, t in plan.items() if t is not None):
                mine = [k for k, w in enumerate(words) if w.seq == q]
                inside = [k for k in mine if k in gone]
                segs_n += 1
                left += len(inside)
                outside += len(mine) - len(inside)
                r = byseq[q]
                aq = adf.get((r.start_ms, r.end_ms, r.text))
                if aq is not None:
                    t = c.execute(TOUCH, {"i": i, "q": aq}).one()
                    ev += t.ev
                    ch += t.ch
        c.rollback()
    engine.dispose()
    print(f"trimmed segments {segs_n}: loop words in them {left}, their other words {outside}")
    print(f"ad-free evidence rows starting or ending in them {ev}; search chunks {ch}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
