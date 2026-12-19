"""0084 spot check (a): the six transcript names of the 36 listed items and of the two unlisted
items with cleaned prefixes, asked of ``rows_text_file`` (the rows branch of
``GET /api/corpus/text-file``) on one clone.

Usage: spot_a_0084.py DB_URL OUT_JSON. One process per database state (the corpus engine is
process-wide). Writes, per item and name, the sha256 and length of the answer or null for a 404;
never the text. Prints the counts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, text

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from podcast_scraper.server.rows_transcript_files import (
    derived_transcript_relpath,
    rows_text_file,
)
from podcast_scraper.upgrade.migrations import m0084_cleaned_documents_deleted as m

URL, OUT = sys.argv[1], Path(sys.argv[2])
os.environ["PODCAST_DATABASE_CORPUS_RO_URL"] = URL

UNLISTED = ["38c1d164-cc01-11f1-b260-1f602f3533d5", "substack:post:174609513"]
NAMES = [".cleaned.txt", ".cleaned.segments.json", ".txt", ".adfree.txt", ".segments.json",
         ".adfree.segments.json"]  # fmt: skip
ROOT = Path("/work/closelistening/snapshots/rehearsal-final/corpus")

engine = create_engine(URL)
with engine.connect() as conn:
    ids: Dict[str, int] = dict(
        conn.execute(
            text("SELECT natural_id, item_id FROM corpus.content_items WHERE natural_id = ANY(:n)"),
            {"n": sorted(m.EXPECTED) + UNLISTED},
        ).all()
    )
by_item = {r.item_id: r for r in catalog_cache.cached_catalog(ROOT, viewer=Viewer.ADMIN)}
out: Dict[str, Dict[str, Optional[Any]]] = {}
for natural_id in sorted(m.EXPECTED) + UNLISTED:
    row = by_item.get(ids[natural_id])
    if row is None:
        out[natural_id] = {"catalog": None}
        continue
    base = derived_transcript_relpath(row.metadata_relative_path)
    assert base is not None
    stem = base[: -len(".txt")]
    answers: Dict[str, Optional[Any]] = {}
    for name in NAMES:
        got = rows_text_file(ROOT, stem + name, viewer=Viewer.ADMIN)
        answers[name] = (
            None if got is None else [hashlib.sha256(got[0].encode()).hexdigest(), len(got[0])]
        )
    out[natural_id] = answers
OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
listed = [v for k, v in out.items() if k in m.EXPECTED]
unlisted = [v for k, v in out.items() if k in UNLISTED]
print("items without a catalog row:", [k for k, v in out.items() if "catalog" in v])
print(
    "listed: cleaned names answering",
    sum(1 for v in listed for n in NAMES[:2] if v.get(n)),
    "of",
    2 * len(listed),
    "; other four names answering",
    sum(1 for v in listed for n in NAMES[2:] if v.get(n)),
    "of",
    4 * len(listed),
)
print(
    "unlisted: cleaned names answering",
    sum(1 for v in unlisted for n in NAMES[:2] if v.get(n)),
    "of",
    2 * len(unlisted),
)
