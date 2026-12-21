"""Item 11 (a), the baseline as the nightly reads: ``_loaders.load_gi`` / ``load_kg`` per bundle,
through ``corpus_ro_engine()`` (its pool and its statement timeout, from the environment), over
every served bundle; then the batched builds on that engine, per batch size, with each batch's
time, so a batch near the statement timeout shows. Read only.

Usage: PODCAST_DATABASE_CORPUS_RO_URL=... measure_loaders.py [BATCH ...]
"""

import statistics
import sys
import time
from pathlib import Path

from podcast_scraper.db.artifacts_from_rows import gi_artifacts_from_rows, kg_artifacts_from_rows
from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.settings import CorpusSettings
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.enrichers._loaders import load_gi, load_kg
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows


def _summary(name: str, xs: list[float]) -> str:
    ms = sorted(x * 1000 for x in xs)
    return (
        f"  {name}: sum {sum(xs):.1f} s, median {statistics.median(ms):.1f} ms,"
        f" p95 {ms[int(len(ms) * 0.95)]:.1f} ms, max {ms[-1]:.1f} ms"
    )


def main() -> None:
    sizes = [int(a) for a in sys.argv[1:]] or [50, 100, 200]
    cfg = CorpusSettings.from_env()
    print(
        "engine: statement timeout",
        cfg.statement_timeout_ms,
        "ms, pool",
        cfg.pool_size,
        "+",
        cfg.max_overflow,
    )
    with read_connection(corpus_ro_engine()) as conn:
        bundles = bundles_from_rows(Path("/nonexistent"), conn, viewer=Viewer.ADMIN)
    print("bundles", len(bundles))

    gi_s: list[float] = []
    kg_s: list[float] = []
    for b in bundles:
        a = time.perf_counter()
        load_gi(b)
        m = time.perf_counter()
        load_kg(b)
        gi_s.append(m - a)
        kg_s.append(time.perf_counter() - m)
    print(f"load_gi + load_kg per bundle: total {sum(gi_s) + sum(kg_s):.1f} s")
    print(_summary("load_gi", gi_s))
    print(_summary("load_kg", kg_s))

    ids = [int(b.item_id) for b in bundles if b.item_id is not None]
    for k in sizes:
        gi_b: list[float] = []
        kg_b: list[float] = []
        for i in range(0, len(ids), k):
            keys = ids[i : i + k]
            with read_connection(corpus_ro_engine()) as conn:
                a = time.perf_counter()
                gi_artifacts_from_rows(conn, keys, viewer=Viewer.ADMIN, shown_only=False)
                m = time.perf_counter()
                kg_artifacts_from_rows(conn, keys)
                gi_b.append(m - a)
                kg_b.append(time.perf_counter() - m)
        print(f"batched, {k} a batch ({len(gi_b)} batches): total {sum(gi_b) + sum(kg_b):.1f} s")
        print(_summary("gi batch", gi_b))
        print(_summary("kg batch", kg_b))


if __name__ == "__main__":
    main()
