"""Item 11 (a): over every served item, the enrichers' narrow GI
(``gi_enricher_artifacts_from_rows``) equals the full enrichers' GI (``gi_artifacts_from_rows``,
admin, every current insight) with exactly the Quote nodes' ``text``, ``char_start`` and
``char_end`` removed; and the time of each, in batches, through ``corpus_ro_engine()``. Read only.

Usage: PODCAST_DATABASE_CORPUS_RO_URL=... narrow_equivalence.py [BATCH]
"""

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

from podcast_scraper.db.artifacts_from_rows import (
    gi_artifacts_from_rows,
    gi_enricher_artifacts_from_rows,
)
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows

DROPPED = ("text", "char_start", "char_end")


def stripped(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    for node in out.get("nodes", []):
        if node.get("type") == "Quote":
            for key in DROPPED:
                node["properties"].pop(key, None)
    return out


def main() -> None:
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    with read_connection(corpus_ro_engine()) as conn:
        bundles = bundles_from_rows(Path("/nonexistent"), conn, viewer=Viewer.ADMIN)
    ids = [int(b.item_id) for b in bundles if b.item_id is not None]
    full_s = narrow_s = 0.0
    full_bytes = narrow_bytes = 0
    differ: list[int] = []
    quotes = items_with_gi = 0
    for i in range(0, len(ids), k):
        keys = ids[i : i + k]
        with read_connection(corpus_ro_engine()) as conn:
            a = time.perf_counter()
            full = gi_artifacts_from_rows(conn, keys, viewer=Viewer.ADMIN, shown_only=False)
            m = time.perf_counter()
            narrow = gi_enricher_artifacts_from_rows(conn, keys)
            narrow_s += time.perf_counter() - m
            full_s += m - a
        if set(full) != set(narrow):
            differ.extend(sorted(set(full) ^ set(narrow)))
        for item_id, doc in full.items():
            items_with_gi += 1
            quotes += sum(1 for n in doc["nodes"] if n["type"] == "Quote")
            full_bytes += len(json.dumps(doc))
            narrow_bytes += len(json.dumps(narrow.get(item_id)))
            if stripped(doc) != narrow.get(item_id):
                differ.append(item_id)
    print(f"items {len(ids)}, with GI {items_with_gi}, quote nodes {quotes}")
    print(f"items whose narrow GI is not the full GI minus {DROPPED}: {len(differ)} {differ[:10]}")
    print(f"full GI, {k} a batch: {full_s:.1f} s, {full_bytes / 2**20:.1f} MB of JSON")
    print(f"narrow GI, {k} a batch: {narrow_s:.1f} s, {narrow_bytes / 2**20:.1f} MB of JSON")


if __name__ == "__main__":
    main()
