"""0084 drill (a): the 36 listed items' transcript files, written from their rows into a scratch
copy of a corpus, where ``sync_drill_0084.py`` can import them.

Usage: drill_files_0084.py DB_URL META_TSV SIX_TSV CORPUS_ROOT OUT_JSON

META_TSV and SIX_TSV have ``<natural id>\\t<metadata path>`` (relative to CORPUS_ROOT) per line:
META_TSV every metadata file of the 36 items, SIX_TSV the files of drill (i). For each metadata
file the script writes, beside it under ``../transcripts/`` and named as the pipeline names them,
``<stem>.txt`` (the item's raw body), ``<stem>.adfree.txt`` (its ad-free body) and
``<stem>.cleaned.txt`` (the cleaned body 0084 deleted, joined from the apply's segment receipts
and checked against the listed sha). A file of SIX_TSV holds the rows' bodies byte for byte, so a
sync has nothing to refuse it. Every other file has its raw body ended by one more newline, the
smallest stale body: it differs from the row, so the sync would replace a document in place.

Reads the clone (one connection, read-only statements) and writes only under CORPUS_ROOT, never
to a corpus the deployment serves. Prints counts and shas, never text.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection
from sqlalchemy.pool import NullPool

from podcast_scraper.upgrade.migrations import m0084_cleaned_documents_deleted as m

URL, META, SIX = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ROOT, OUT = Path(sys.argv[4]), Path(sys.argv[5])

LISTED = m.load_list()

_BODY = text(
    "SELECT d.document_id, d.body_sha256, "
    "string_agg(s.text, '' ORDER BY s.seq) AS body "
    "FROM corpus.content_items i "
    "JOIN corpus.documents d ON d.item_id = i.item_id "
    "AND d.kind = 'transcript' AND d.variant = :variant "
    "LEFT JOIN corpus.segments s ON s.item_id = d.item_id AND s.document_id = d.document_id "
    "WHERE i.natural_id = :n "
    "AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id) "
    "GROUP BY d.document_id, d.body_sha256"
)

_CLEANED_FROM_RECEIPTS = text(
    "SELECT string_agg(r.before->>'text', '' ORDER BY (r.before->>'seq')::int) "
    "FROM corpus.migration_receipts r "
    "JOIN corpus.corpus_migrations c ON c.migration_id = r.migration_id "
    "AND c.natural_id = :mid AND r.run_id = c.last_run_id "
    "JOIN corpus.content_items i ON i.item_id = (r.before->>'item_id')::bigint "
    "WHERE i.natural_id = :n AND r.target_table = 'segments'"
)


def body_of(conn: Connection, natural_id: str, variant: str) -> Dict[str, Any]:
    row = conn.execute(_BODY, {"n": natural_id, "variant": variant}).one()
    return {"sha": row.body_sha256, "body": row.body or ""}


def lines(path: Path) -> List[List[str]]:
    return [ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines() if ln]


def main() -> None:
    engine = create_engine(URL, poolclass=NullPool)
    six = {tuple(x) for x in lines(SIX)}
    report: List[Dict[str, Any]] = []
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        for natural_id, meta in lines(META):
            meta_path = ROOT / meta
            stem = meta_path.name[: -len(".metadata.json")]
            target = meta_path.parent.parent / "transcripts"
            target.mkdir(parents=True, exist_ok=True)
            bodies = {
                "": body_of(conn, natural_id, "raw"),
                ".adfree": body_of(conn, natural_id, "adfree"),
            }
            cleaned = conn.execute(
                _CLEANED_FROM_RECEIPTS, {"mid": m.MIGRATION_ID, "n": natural_id}
            ).scalar_one()
            bodies[".cleaned"] = {"sha": LISTED[natural_id], "body": cleaned or ""}
            in_six = (natural_id, meta) in six
            entry: Dict[str, Any] = {"item": natural_id, "metadata": meta, "in_six": in_six}
            for infix, found in bodies.items():
                body = found["body"]
                if infix == "" and not in_six:
                    body += "\n"
                data = body.encode("utf-8")
                (target / f"{stem}{infix}.txt").write_bytes(data)
                entry[f"sha_equals_row{infix or '.raw'}"] = (
                    hashlib.sha256(data).hexdigest() == found["sha"]
                )
            report.append(entry)
    OUT.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    kinds = (".raw", ".adfree", ".cleaned")
    print("files written for", len(report), "metadata files;", len(six), "of them in the six")
    for kind in kinds:
        equal = sum(1 for r in report if r[f"sha_equals_row{kind}"])
        print(f"  {kind}: {equal} of {len(report)} equal the row's sha")


if __name__ == "__main__":
    main()
