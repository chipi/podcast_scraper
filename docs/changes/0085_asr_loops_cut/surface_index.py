"""0085: which document the ``turns`` sidecar's ``segment_idx`` and ``char_*`` index into, measured
against the raw and ad-free documents' segment counts and lengths on the 134 items. Read-only;
counts and key names only, no text. (``insight_density``'s ``segment`` is a third of the episode
by time, early, mid or late, not a seq: Common's ``insight_density.py``.)

    python surface_index.py LOOPS_DIR
"""

import json
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

DOCS = text("""SELECT d.variant, count(s.seq) AS n, coalesce(sum(length(s.text)), 0) AS chars
    FROM corpus.documents d JOIN corpus.segments s ON s.document_id = d.document_id
    WHERE d.item_id = :i AND d.kind = 'transcript'
      AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id)
    GROUP BY d.variant""")


def fits(n_max: int, c_max: int, docs: dict) -> list:
    return [v for v, d in sorted(docs.items()) if n_max < d.n and c_max <= d.chars]


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    out: Counter = Counter()
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in ids:
            docs = {r.variant: r for r in c.execute(DOCS, {"i": i})}
            turns = c.execute(
                text("SELECT body FROM corpus.item_sidecars WHERE item_id = :i AND kind = 'turns'"),
                {"i": i},
            ).scalar_one_or_none()
            if turns:
                t = turns.get("turns") or []
                idx = [
                    j
                    for x in t
                    for j in (
                        x["segment_idx"]
                        if isinstance(x.get("segment_idx"), list)
                        else [x.get("segment_idx")]
                    )
                    if isinstance(j, int)
                ]
                ce = [x.get("char_end") for x in t if x.get("char_end") is not None]
                out[f"turns source keys {sorted(turns.get('source') or {})}"] += 1
                out[f"turns fit {fits(max(idx, default=-1), max(ce, default=0), docs)}"] += 1
                if not idx:
                    out["turns with no segment_idx"] += 1
        c.rollback()
    engine.dispose()
    for k, v in sorted(out.items()):
        print(k, v)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
