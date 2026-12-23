"""0085: the 134 items' languages, and any translation surface keyed to turn or unit ids (the
``translation`` sidecar, documents of another kind or variant). Read-only; counts and ids only.

    python translation_check.py LOOPS_DIR
"""

import json
import sys
from collections import Counter
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        langs = Counter(
            r[0]
            for r in c.execute(
                text("SELECT language FROM corpus.content_items WHERE item_id = ANY(:i)"),
                {"i": ids},
            )
        )
        print("languages on the 134:", dict(langs))
        non_en = [
            r[0]
            for r in c.execute(
                text(
                    "SELECT item_id FROM corpus.content_items WHERE item_id = ANY(:i)"
                    " AND coalesce(language, '') NOT LIKE 'en%' ORDER BY 1"
                ),
                {"i": ids},
            )
        ]
        print("non-English items:", non_en)
        kinds = Counter(
            r[0]
            for r in c.execute(
                text("SELECT kind FROM corpus.item_sidecars WHERE item_id = ANY(:i)"), {"i": ids}
            )
        )
        print("sidecar kinds on the 134:", dict(kinds))
        docs = Counter(
            (r[0], r[1])
            for r in c.execute(
                text("SELECT kind, variant FROM corpus.documents WHERE item_id = ANY(:i)"),
                {"i": ids},
            )
        )
        print("documents (kind, variant) on the 134:", dict(docs))
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
