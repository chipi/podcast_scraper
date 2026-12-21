"""Item 11 (a): where one item's GI build spends its time (SQL against Python), over the first N
served items, by cProfile. Read only. Usage: profile_gi.py DB_URL [N]"""

import cProfile
import pstats
import sys
from pathlib import Path

from sqlalchemy import create_engine, text

from podcast_scraper.db.artifacts_from_rows import gi_from_rows
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows


def main() -> None:
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    with create_engine(sys.argv[1]).connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        bundles = bundles_from_rows(Path("/nonexistent"), conn, viewer=Viewer.ADMIN)
        ids = [int(b.item_id) for b in bundles if b.item_id is not None][:n]
        prof = cProfile.Profile()
        prof.enable()
        for i in ids:
            gi_from_rows(conn, i, viewer=Viewer.ADMIN, shown_only=False)
        prof.disable()
        conn.rollback()
    stats = pstats.Stats(prof)
    stats.sort_stats("cumulative").print_stats(25)


if __name__ == "__main__":
    main()
