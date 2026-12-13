"""The identity build alone after a rollback: the previous release has no identity-only command.

``enrich`` runs it last, but only when its config enables the enricher asked for (the drill,
2026-12-13: with none, it ran nothing). This calls the release's own ``refresh_ledger_after``
(served from rows, ``refresh_identity_rows``) with no enrichment and no config.

Usage (batch-3 run-sheet §3.13): ``python identity_rebuild.py /app/output``. Exit 0 when the
build ran (published or unchanged), 1 when it was refused or failed (the published build stays),
2 on bad usage or when the corpus is not served from rows: there ``refresh_ledger_after`` would
rebuild the files ledger, exit 0 and undo nothing.
"""

import logging
import sys
from pathlib import Path

from closelistening_common import served_rows
from closelistening_common.stages.identity.refresh_guard import refresh_ledger_after


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not Path(argv[1]).is_dir():
        print("usage: identity_rebuild.py <corpus root>", file=sys.stderr)
        return 2
    if not served_rows.on_rows():
        print(
            "refused: not served from rows (set PODCAST_CORPUS_SERVED_FROM_ROWS=1)", file=sys.stderr
        )
        return 2
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ok = refresh_ledger_after(Path(argv[1]), after="rollback", log=logging.getLogger("rollback"))
    print(f"identity rebuild: {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
