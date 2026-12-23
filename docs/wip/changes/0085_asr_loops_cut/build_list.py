"""0085: build the shipped list ``upgrade/lists/0085_asr_loops_cut.json`` from Eval's
``final_ids.json``, each item with its ``natural_id`` so the run checks the row it cuts is
the one listed. Read-only on the database; ids only.

    python build_list.py LOOPS_DIR OUT.json
"""

import json
import sys
from pathlib import Path
from typing import Dict

import ro38
from sqlalchemy import create_engine, text


def main(loops_dir: Path, out: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        rows: Dict[int, str] = dict(
            c.execute(
                text(
                    "SELECT item_id, natural_id FROM corpus.content_items"
                    " WHERE item_id = ANY(:i)"
                ),
                {"i": ids},
            ).all()
        )
        c.rollback()
    engine.dispose()
    missing = sorted(set(ids) - set(rows))
    if missing:
        raise SystemExit(f"not on this database: {missing}")
    items = [{"item_id": i, "natural_id": rows[i]} for i in sorted(ids)]
    out.write_text(json.dumps({"items": items}, indent=1) + "\n")
    print(f"{len(items)} items written to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
