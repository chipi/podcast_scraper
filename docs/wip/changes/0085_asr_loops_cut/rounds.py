"""0085: ``asr_loops.cut_until_clear`` (the migration's cut: the round cap and the join rule) on
the 134 items' raw rows, in memory. Read-only, no text.

Per item and round: the stretch's first and last index in the per-segment words as they stood
that round, its words, the rule's wps, period, period match and repeats, the test that fired,
and the segments dropped and trimmed; and, for an item left still flagged, why and where.

    python rounds.py LOOPS_DIR OUT.jsonl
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
            res = asr_loops.cut_until_clear(segs, scan[i]["duration_s"] or 0)
            results.append(
                {
                    "item_id": i,
                    "rounds": [
                        {
                            "first": r.first,
                            "last": r.last,
                            "words": r.words,
                            "loop_words": r.loop.loop_words,
                            "wps": r.loop.wps,
                            "period": r.loop.period,
                            "period_match": r.loop.period_match,
                            "repeats": r.loop.repeats,
                            "fired": r.fired,
                            "dropped": sorted(q for q, t in r.plan.items() if t is None),
                            "trimmed": sorted(q for q, t in r.plan.items() if t is not None),
                        }
                        for r in res.rounds
                    ],
                    "left": res.left,
                    "left_stretch": res.left_stretch,
                }
            )
        c.rollback()
    engine.dispose()
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    first = [r["rounds"][0] for r in results if r["rounds"]]
    later = [(r["item_id"], k + 1, x) for r in results for k, x in enumerate(r["rounds"][1:], 1)]
    print(f"items {len(results)}; cut at least once {len(first)}")
    print(
        f"round 1: words {sum(x['words'] for x in first)}, "
        f"dropped {sum(len(x['dropped']) for x in first)}, "
        f"trimmed {sum(len(x['trimmed']) for x in first)}"
    )
    print(
        f"later rounds: {len(later)} on {len({i for i, _, _ in later})} items, "
        f"words {sum(x['words'] for _, _, x in later)}, "
        f"dropped {sum(len(x['dropped']) for _, _, x in later)}, "
        f"trimmed {sum(len(x['trimmed']) for _, _, x in later)}"
    )
    for i, k, x in later:
        print(
            f"  item {i} round {k}: words {x['first']}-{x['last']} ({x['words']}), "
            f"loop_words {x['loop_words']}, wps {x['wps']}, period {x['period']}, "
            f"match {x['period_match']}, repeats {x['repeats']}, fired {x['fired']}, "
            f"dropped {len(x['dropped'])}, trimmed {len(x['trimmed'])}"
        )
    for r in (r for r in results if r["left"]):
        print(f"  item {r['item_id']} left: {r['left']}, stretch {r['left_stretch']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
