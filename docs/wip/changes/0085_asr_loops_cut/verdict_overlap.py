"""0085: which shipped reviewer verdict rows (``upgrade/verdicts/*.tsv``) name a cut item and a
``segment_idx``. Read-only; ids and indexes only.

    python verdict_overlap.py LOOPS_DIR VERDICTS_DIR [VERDICTS_DIR ...]
"""

import csv
import json
import sys
from pathlib import Path
from typing import List

import ro38
from sqlalchemy import create_engine, text


def main(loops_dir: Path, verdicts_dirs: List[Path]) -> None:
    ids = set(json.loads((loops_dir / "final_ids.json").read_text()))
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for tsv in sorted(p for d in verdicts_dirs for p in d.glob("*.tsv")):
            lines = [ln for ln in tsv.read_text().splitlines() if not ln.startswith("#")]
            rows = list(csv.DictReader(lines, delimiter="\t"))
            hits = []
            for r in rows:
                item = c.execute(
                    text(
                        "SELECT item_id FROM corpus.content_items"
                        " WHERE natural_id = :n AND served = 1"
                    ),
                    {"n": r["episode_id"]},
                ).scalar()
                if item in ids and (r.get("segment_idx") or "").strip():
                    hits.append((item, int(r["segment_idx"])))
            print(f"{tsv.name}: {len(rows)} rows, {len(hits)} on cut items with a segment_idx")
            for h in sorted(hits):
                print("  item", h[0], "segment_idx", h[1])
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
