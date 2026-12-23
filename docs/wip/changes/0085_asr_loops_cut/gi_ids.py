"""0085: the GI quotes over each flagged loop, by id, and what deleting them leaves each insight.

For each flagged item whose ad-free rows match the raw ones over the loop (Eval's alignment
test), the evidence rows of the ad-free document that overlap the loop's seqs, the insights they
support, and how many supports each insight keeps outside the loop. Read-only. No quote text.

    python gi_ids.py LOOPS_DIR   (the directory holding gi_overlap.jsonl)
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

Q = text("""
SELECT e.evidence_id, e.start_seq, e.end_seq, u.insight_id, n.grounded, n.visible, n.routing_tag,
       (SELECT count(*) FROM corpus.insight_support u2
          JOIN corpus.evidence e2 ON e2.evidence_id = u2.evidence_id
         WHERE u2.insight_id = u.insight_id
           AND NOT (e2.document_id = :d AND e2.start_seq <= :s1 AND e2.end_seq >= :s0)) AS kept
FROM corpus.evidence e
JOIN corpus.insight_support u ON u.evidence_id = e.evidence_id
JOIN corpus.insights n ON n.insight_id = u.insight_id
WHERE e.document_id = :d AND e.start_seq <= :s1 AND e.end_seq >= :s0
ORDER BY e.evidence_id, u.insight_id""")
DOC = text("""SELECT document_id FROM corpus.documents
WHERE item_id = :i AND kind = 'transcript' AND variant = 'adfree' AND supersedes_id IS NULL""")


def main(out: Path) -> None:
    rows = [json.loads(x) for x in (out / "gi_overlap.jsonl").read_text().splitlines()]
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for r in (r for r in rows if r["quotes"]):
            d = c.execute(DOC, {"i": r["item_id"]}).scalar_one()
            s0, s1 = r["raw_seq"]
            for e in c.execute(Q, {"d": d, "s0": s0, "s1": s1}):
                print(
                    f"item {r['item_id']} loop seqs {s0}-{s1}: evidence {e.evidence_id} "
                    f"(seqs {e.start_seq}-{e.end_seq}) supports insight {e.insight_id} "
                    f"(grounded {e.grounded}, visible {e.visible}, {e.routing_tag}); "
                    f"supports kept outside the loop {e.kept}"
                )
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
