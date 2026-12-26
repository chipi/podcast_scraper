"""Read-only after-state checks of §4 on the 263 listed items, one document at a time (the
read-only role has a statement timeout a whole-set query passes): each served ad-free document's
segments are seq 0..n-1 whose joined text is its ``body_sha256``, every evidence row slices to its
text, and every evidence and chunk range lies inside the document. Prints counts only.

Usage (through ``rhxnoid_ro.py``): ``rhxnoid_ro.py after_checks_0082.py OUT.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m

OUT, URL = Path(sys.argv[1]), sys.argv[2]
LISTED = json.loads(m.LIST_FILE.read_text(encoding="utf-8"))
NATURALS = sorted(r["item"] for r in LISTED["items"])

counts: Dict[str, int] = dict.fromkeys(
    (
        "documents",
        "segments",
        "seq_not_contiguous",
        "sha_not_joined",
        "evidence",
        "evidence_not_slice",
        "evidence_out_of_range",
        "chunks",
        "chunks_out_of_range",
    ),
    0,
)
with create_engine(URL).connect() as conn:
    docs = conn.execute(
        text(
            "SELECT d.document_id, d.item_id, d.body_sha256 FROM corpus.documents d"
            " JOIN corpus.content_items c USING (item_id) WHERE c.natural_id = ANY(:n)"
            " AND d.kind = 'transcript' AND d.variant = 'adfree'"
            " AND NOT EXISTS (SELECT 1 FROM corpus.documents s"
            " WHERE s.supersedes_id = d.document_id)"
        ),
        {"n": NATURALS},
    ).all()
    for doc, item, sha in docs:
        params = {"d": doc, "i": item}
        segs = conn.execute(
            text(
                "SELECT seq, text FROM corpus.segments WHERE item_id = :i AND document_id = :d"
                " ORDER BY seq"
            ),
            params,
        ).all()
        n = len(segs)
        joined = "".join(s[1] for s in segs)
        counts["documents"] += 1
        counts["segments"] += n
        counts["seq_not_contiguous"] += [s[0] for s in segs] != list(range(n))
        counts["sha_not_joined"] += hashlib.sha256(joined.encode("utf-8")).hexdigest() != sha
        for cs, ce, txt, ss, es in conn.execute(
            text(
                "SELECT char_start, char_end, text, start_seq, end_seq FROM corpus.evidence"
                " WHERE item_id = :i AND document_id = :d"
            ),
            params,
        ):
            counts["evidence"] += 1
            counts["evidence_not_slice"] += cs is None or joined[cs:ce] != txt
            counts["evidence_out_of_range"] += not (0 <= ss <= es < n)
        for ss, es in conn.execute(
            text(
                "SELECT start_seq, end_seq FROM corpus.search_chunks"
                " WHERE item_id = :i AND document_id = :d"
            ),
            params,
        ):
            counts["chunks"] += 1
            counts["chunks_out_of_range"] += not (0 <= ss <= es < n)
OUT.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(counts, sort_keys=True), flush=True)
