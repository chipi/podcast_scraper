"""Item 11 (a), on the rehearsal copy, over every served bundle:

1. what each enricher reads (``READS``, tests/integration/enrichment/test_loaders_over_rows.py)
   of the loaders' documents after the change (``load_gi``/``load_kg``: windowed, narrow GI)
   equals what it read before (``gi_read_view(gi_doc)``/``kg_read_view(kg_doc)``, an item at a
   time);
2. the fingerprints the scan takes in batches (``_StalenessScan.prefetch``) equal those taken an
   item at a time;
3. the time of one pass of the new loaders.

Read only. Usage: PODCAST_DATABASE_CORPUS_RO_URL=... reads_equivalence.py
"""

import time
from pathlib import Path
from typing import Any

from podcast_scraper.db.engines import corpus_ro_engine, read_connection
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment import rows_inputs
from podcast_scraper.enrichment.enrichers._loaders import load_gi, load_kg
from podcast_scraper.enrichment.executor import _StalenessScan
from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.kg.read_view import kg_read_view
from tests.integration.enrichment.test_loaders_over_rows import READS


def main() -> None:
    with read_connection(corpus_ro_engine()) as conn:
        bundles = rows_inputs.bundles_from_rows(Path("/nonexistent"), conn, viewer=Viewer.ADMIN)
    print("bundles", len(bundles))

    t0 = time.perf_counter()
    new: dict[int, dict[str, Any]] = {}
    for b in bundles:
        new[int(b.item_id or 0)] = {"gi": load_gi(b), "kg": load_kg(b)}
    print(f"new loaders, one pass of load_gi + load_kg: {time.perf_counter() - t0:.1f} s")

    differ: dict[str, int] = {}
    compared = 0
    nonempty: dict[str, int] = {}
    for b in bundles:
        i = int(b.item_id or 0)
        old = {
            "gi": gi_read_view(rows_inputs.gi_doc(i)),
            "kg": kg_read_view(rows_inputs.kg_doc(i)),
        }
        for enricher, reads in READS.items():
            for loader, project in reads.items():
                name = "gi" if loader == "gi_people" else loader
                if name not in ("gi", "kg"):
                    continue
                key = f"{enricher}.{loader}"
                want, got = project(old[name]), project(new[i][name])
                compared += 1
                if want:
                    nonempty[key] = nonempty.get(key, 0) + 1
                if want != got:
                    differ[key] = differ.get(key, 0) + 1
    print(f"projections compared: {compared}; differing: {sum(differ.values())} {differ}")
    print("bundles with a non-empty projection, per read:")
    for key in sorted(nonempty):
        print(f"  {key}: {nonempty[key]}")

    batched = _StalenessScan()
    t0 = time.perf_counter()
    batched.prefetch(bundles)
    print(f"fingerprint prefetch, batched: {time.perf_counter() - t0:.1f} s")
    single = _StalenessScan()
    t0 = time.perf_counter()
    unequal = [
        b.item_id
        for b in bundles
        if (batched.fingerprint(b), batched.derivation(b))
        != (single.fingerprint(b), single.derivation(b))
    ]
    print(f"fingerprints an item at a time: {time.perf_counter() - t0:.1f} s")
    print(f"items whose batched fingerprints differ: {len(unequal)} {unequal[:10]}")


if __name__ == "__main__":
    main()
