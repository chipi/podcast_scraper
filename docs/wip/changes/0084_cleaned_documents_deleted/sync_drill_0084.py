"""0084 spot checks (i), (k) and (l): ``sync_rows`` of the listed items' old files, on a clone where
0084 is applied and the process is served from rows.

Usage: sync_drill_0084.py DB_URL META_TSV OUT_JSON CORPUS_ROOT. META_TSV has
``<natural id>\\t<metadata path>`` (relative to CORPUS_ROOT) per line. Prints per metadata file
the outcome string and whether a cleaned transcript document of the item exists afterwards,
with its sha against the listed one; never text.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from podcast_scraper.db import corpus_checks, corpus_writer
from podcast_scraper.db.engines import reset_engines
from podcast_scraper.upgrade.migrations import m0084_cleaned_documents_deleted as m

URL, TSV, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
os.environ["PODCAST_DATABASE_PIPELINE_RW_URL"] = URL
os.environ["PODCAST_DATABASE_CORPUS_RO_URL"] = URL
os.environ["PODCAST_CORPUS_SERVED_FROM_ROWS"] = "1"

ROOT = Path(sys.argv[4])
engine = create_engine(
    URL, poolclass=NullPool, connect_args={"options": "-c max_parallel_workers_per_gather=0"}
)
LISTED = m.load_list()


def cleaned(natural_id: str) -> Any:
    with engine.connect() as conn:
        return conn.execute(
            text(
                "SELECT d.document_id, d.version, d.change_kind, d.body_sha256 "
                "FROM corpus.documents d JOIN corpus.content_items i ON i.item_id = d.item_id "
                "WHERE i.natural_id = :n AND d.kind = 'transcript' AND d.variant = 'cleaned'"
            ),
            {"n": natural_id},
        ).first()


results: List[Dict[str, Any]] = []
for line in TSV.read_text(encoding="utf-8").splitlines():
    natural_id, meta = line.split("\t")
    meta_path = ROOT / meta
    stem = meta_path.name[: -len(".metadata.json")]
    transcript = meta_path.parent.parent / "transcripts" / f"{stem}.txt"
    before = cleaned(natural_id)
    outcome = corpus_writer.sync_rows(meta_path, transcript if transcript.is_file() else None)
    reset_engines()
    after = cleaned(natural_id)
    row = {
        "item": natural_id,
        "metadata": meta,
        "transcript_file": transcript.is_file(),
        "outcome": outcome,
        "cleaned_before": before is not None,
        "cleaned_after": after is not None,
        "version": None if after is None else after[1],
        "change_kind": None if after is None else after[2],
        "sha_is_listed": None if after is None else after[3] == LISTED[natural_id],
    }
    results.append(row)
    print(json.dumps(row), flush=True)

written_back = sorted(
    {r["item"] for r in results if r["cleaned_after"] and not r["cleaned_before"]}
)
print(
    "items given a cleaned document by the sync:", len(written_back), [i[:8] for i in written_back]
)
print(
    "outcomes:",
    json.dumps(
        {
            o: sum(1 for r in results if r["outcome"] == o)
            for o in sorted({r["outcome"] for r in results})
        }
    ),
)
with engine.connect() as conn:
    found = corpus_checks.run_checks(
        conn, [c for c in corpus_checks.CHECKS if c.name == "cleaned_documents_stay_deleted"]
    )[0]
print("check-corpus cleaned_documents_stay_deleted:", found.count, [e[:8] for e in found.examples])
OUT.write_text(
    json.dumps(
        {"results": results, "written_back": written_back, "check_count": found.count}, indent=1
    )
    + "\n",
    encoding="utf-8",
)
