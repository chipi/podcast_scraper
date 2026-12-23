"""0085: the cut's shape per item on the raw rows: whole segments dropped, segments trimmed at
the stretch's first and last word, and the rows after it whose seqs a drop renumbers. Read-only.

A segment is dropped when every word in it is inside the exact stretch; otherwise the stretch's
words are trimmed out of its text (the first segment keeps what precedes the stretch, the last
keeps what follows). Prints counts only.

    python cut_shape.py LOOPS_DIR OUT.jsonl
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
            words, a, b = asr_loops.exact_stretch(segs)
            per_seq = Counter(w.seq for w in words)
            inside = Counter(w.seq for w in words[a : b + 1])
            dropped = sorted(q for q, n in inside.items() if n == per_seq[q])
            trimmed = sorted(q for q, n in inside.items() if n < per_seq[q])
            last_seq = rows[-1].seq
            results.append(
                {
                    "item_id": i,
                    "segments_touched": len(inside),
                    "dropped": len(dropped),
                    "trimmed": trimmed,
                    "renumbered": (sum(1 for r in rows if r.seq > dropped[-1]) if dropped else 0),
                    "ends_document": max(inside) == last_seq,
                }
            )
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"items {len(results)}; segments touched {sum(r['segments_touched'] for r in results)}")
    print(f"dropped whole {sum(r['dropped'] for r in results)}")
    print(
        f"trimmed {sum(len(r['trimmed']) for r in results)} on "
        f"{sum(1 for r in results if r['trimmed'])} items"
    )
    print(
        "items by trimmed segments:",
        sorted(Counter(len(r["trimmed"]) for r in results).items()),
    )
    print(
        f"items with no segment dropped {sum(1 for r in results if not r['dropped'])}; "
        f"rows renumbered after a drop {sum(r['renumbered'] for r in results)}; "
        f"loops reaching the document's last segment {sum(r['ends_document'] for r in results)}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
