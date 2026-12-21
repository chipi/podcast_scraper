"""Item 11 (a), the baseline: what one pass of the enrichers' GI and KG reads costs on rows.

Times, over every served item ``bundles_from_rows`` returns, the per-item builds the loaders make
now (``gi_from_rows`` + ``kg_from_rows`` once per item) and the same documents built in batches
(``gi_artifacts_from_rows`` / ``kg_artifacts_from_rows``), checks the two give equal documents,
and reports the documents' canonical JSON sizes. Read only.

Usage: measure_reads.py DB_URL [BATCH]
"""

import statistics
import sys
import time
from pathlib import Path

from sqlalchemy import create_engine, text

from podcast_scraper.db.artifacts_from_rows import (
    gi_artifacts_from_rows,
    gi_from_rows,
    kg_artifacts_from_rows,
    kg_from_rows,
)
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows, canonical


def main() -> None:
    db_url = sys.argv[1]
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    with create_engine(db_url).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        ids = [
            b.item_id for b in bundles_from_rows(Path("/nonexistent"), conn, viewer=Viewer.ADMIN)
        ]
        item_ids = [int(i) for i in ids if i is not None]
        print("served items with a metadata path", len(item_ids))

        per_item: dict[int, tuple[bytes, bytes]] = {}
        gi_s: list[float] = []
        kg_s: list[float] = []
        t0 = time.perf_counter()
        for i in item_ids:
            a = time.perf_counter()
            gi = gi_from_rows(conn, i, viewer=Viewer.ADMIN, shown_only=False) or {}
            b = time.perf_counter()
            kg = kg_from_rows(conn, i) or {}
            c = time.perf_counter()
            gi_s.append(b - a)
            kg_s.append(c - b)
            per_item[i] = (canonical(gi), canonical(kg))
        per_item_total = time.perf_counter() - t0
        print(f"per item: total {per_item_total:.1f} s")
        for name, xs in (("gi", gi_s), ("kg", kg_s)):
            xs_ms = sorted(x * 1000 for x in xs)
            print(
                f"  {name}: sum {sum(xs):.1f} s, median {statistics.median(xs_ms):.1f} ms,"
                f" p95 {xs_ms[int(len(xs_ms) * 0.95)]:.1f} ms, max {xs_ms[-1]:.1f} ms"
            )

        t0 = time.perf_counter()
        batched: dict[int, tuple[bytes, bytes]] = {}
        for k in range(0, len(item_ids), batch):
            keys = item_ids[k : k + batch]
            gis = gi_artifacts_from_rows(conn, keys, viewer=Viewer.ADMIN, shown_only=False)
            kgs = kg_artifacts_from_rows(conn, keys)
            for i in keys:
                batched[i] = (canonical(gis.get(i) or {}), canonical(kgs.get(i) or {}))
        batched_total = time.perf_counter() - t0
        print(f"batched ({batch} items a batch): total {batched_total:.1f} s")
        differ = [i for i in item_ids if per_item[i] != batched[i]]
        print("documents that differ between the two:", len(differ), differ[:10])

        gi_kb = sorted(len(v[0]) / 1024 for v in per_item.values())
        kg_kb = sorted(len(v[1]) / 1024 for v in per_item.values())
        for name, xs in (("gi", gi_kb), ("kg", kg_kb)):
            print(
                f"  {name} canonical JSON: sum {sum(xs) / 1024:.1f} MB,"
                f" median {statistics.median(xs):.1f} KB, max {xs[-1]:.1f} KB"
            )
        conn.rollback()


if __name__ == "__main__":
    main()
