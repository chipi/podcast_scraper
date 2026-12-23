"""0085: the GI evidence on the segments the later rounds cut (``simulate.py``'s
``extra_raw_seqs``), mapped to the ad-free document by times and text. Read-only, ids only.

    python later_gi.py SIMULATE.jsonl
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

SEG = text("""SELECT s.seq, s.text, s.start_ms, s.end_ms, s.speaker_label, d.document_id
    FROM corpus.segments s
    JOIN corpus.documents d ON d.document_id = s.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v ORDER BY s.seq""")
EV = text("""SELECT e.evidence_id, e.start_seq, e.end_seq, u.insight_id,
       (SELECT count(*) FROM corpus.insight_support u2
         WHERE u2.insight_id = u.insight_id) AS supports
FROM corpus.evidence e LEFT JOIN corpus.insight_support u ON u.evidence_id = e.evidence_id
WHERE e.document_id = :d AND e.start_seq <= :q AND e.end_seq >= :q""")


def main(sim: Path) -> None:
    rows = [json.loads(x) for x in sim.read_text().splitlines()]
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for r in (r for r in rows if r["extra_raw_seqs"]):
            raw = {s.seq: s for s in c.execute(SEG, {"i": r["item_id"], "v": "raw"})}
            adf = {
                (s.start_ms, s.end_ms, s.text): s
                for s in c.execute(SEG, {"i": r["item_id"], "v": "adfree"})
            }
            seen, missing = {}, 0
            for q in r["extra_raw_seqs"]:
                s = raw[q]
                a = adf.get((s.start_ms, s.end_ms, s.text))
                if a is None:
                    missing += 1
                    continue
                for e in c.execute(EV, {"d": a.document_id, "q": a.seq}):
                    seen[(e.evidence_id, e.insight_id)] = e.supports
            print(
                f"item {r['item_id']}: later-round segments {len(r['extra_raw_seqs'])}, "
                f"not in ad-free {missing}; evidence/insight (supports): "
                + ", ".join(f"{ev}/{ins} ({n})" for (ev, ins), n in sorted(seen.items()))
            )
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
