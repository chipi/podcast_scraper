"""0085: per round, the stretch's words against the words the cut removes: the stretch words it
keeps (labels), and the words it removes outside the stretch (labels of dropped segments).
Read-only; prints counts and item ids, no text.

    python removed_check.py LOOPS_DIR
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

from podcast_scraper.transcription import asr_loops

SEGS = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw' ORDER BY s.seq""")

loops = Path(sys.argv[1])
ids = json.loads((loops / "final_ids.json").read_text())
scan = {r["item_id"]: r for r in map(json.loads, (loops / "scan2.jsonl").read_text().splitlines())}
engine = create_engine(ro38.url())
tot = {"stretch": 0, "removed": 0, "kept": 0, "outside": 0}
with engine.connect() as c:
    c.execute(text("SET TRANSACTION READ ONLY"))
    for i in ids:
        raw = [
            asr_loops.Segment(r.seq, r.text, r.start_ms, r.end_ms, r.speaker_label)
            for r in c.execute(SEGS, {"i": i})
        ]
        res = asr_loops.cut_until_clear(raw, scan[i]["duration_s"] or 0)
        for k, rnd in enumerate(res.rounds, 1):
            gone = set(rnd.removed)
            kept = sum(1 for j in range(rnd.first, rnd.last + 1) if j not in gone)
            outside = sum(1 for j in gone if not rnd.first <= j <= rnd.last)
            tot["stretch"] += rnd.words
            tot["removed"] += len(gone)
            tot["kept"] += kept
            tot["outside"] += outside
            if kept or outside:
                print(f"item {i} round {k}: kept {kept}, outside {outside}")
    c.rollback()
engine.dispose()
print(tot)
