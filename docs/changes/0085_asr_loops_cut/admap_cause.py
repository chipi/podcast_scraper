"""0085: why two ad maps' ``source_length`` is not the raw body's length, and which excised range
is not the raw text. Read-only; ids and counts only.

For items 273 and 2974: every migration receipt on their raw transcript document (the migration,
the before/after version and body sha), and for every item, each excised range that does not
equal the raw characters it names.

    python admap_cause.py LOOPS_DIR
"""

import json
import sys
from pathlib import Path

import ro38
from sqlalchemy import create_engine, text

RAW = text("""SELECT d.document_id FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = 'raw'
      AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id)""")
RECEIPTS = text("""SELECT m.natural_id, r.target_table, r.before->>'version' AS v0,
    r.after->>'version' AS v1, r.before->>'body_sha256' <> r.after->>'body_sha256' AS body_moved
    FROM corpus.migration_receipts r JOIN corpus.corpus_migrations m
      ON m.migration_id = r.migration_id
    WHERE r.target_table = 'documents' AND (r.before->>'document_id')::bigint = :d
    ORDER BY r.run_id, r.seq""")
SEG_RECEIPTS = text("""SELECT m.natural_id, count(*) FROM corpus.migration_receipts r
    JOIN corpus.corpus_migrations m ON m.migration_id = r.migration_id
    WHERE r.target_table = 'segments' AND (coalesce(r.before, r.after)->>'document_id')::bigint = :d
    GROUP BY m.natural_id ORDER BY 1""")


def main(loops_dir: Path) -> None:
    ids = json.loads((loops_dir / "final_ids.json").read_text())
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in (273, 2974):
            d = c.execute(RAW, {"i": i}).scalar_one()
            print(f"item {i} raw document {d}:")
            for r in c.execute(RECEIPTS, {"d": d}):
                print(
                    f"  documents receipt: {r.natural_id} version {r.v0}->{r.v1}"
                    f" body moved {r.body_moved}"
                )
            for name, count in c.execute(SEG_RECEIPTS, {"d": d}):
                print(f"  segments receipts: {name} {count}")
        for i in ids:
            d = c.execute(RAW, {"i": i}).scalar_one()
            body = "".join(
                t or ""
                for (t,) in c.execute(
                    text("SELECT text FROM corpus.segments WHERE document_id = :d ORDER BY seq"),
                    {"d": d},
                )
            )
            am = c.execute(
                text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": i}
            ).scalar_one_or_none()
            if am is None:
                continue
            for k, rng in enumerate(am.get("excised_ranges") or []):
                want = am["excised_texts"][k]
                if body[rng[0] : rng[1]] != want:
                    print(
                        f"item {i} excised range {k} [{rng[0]}, {rng[1]}): not the raw text"
                        f" (len {len(want)}); found at {body.find(want)}"
                    )
        c.rollback()
    engine.dispose()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
