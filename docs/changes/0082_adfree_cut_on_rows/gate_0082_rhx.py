"""0082's gate on rhx's closelistening for the 263 list: ``rows.gate_report`` only.

Usage (through the wrapper, which appends ``--database-url``; the URL is never in argv here):
``rhxgate.py gate_0082_rhx.py --common COMMON_CHECKOUT --out GATE.json --snapshot ID``.
The migration is not registered until batch 3's one registration PR, so the generic
``corpus_change_gate.py`` cannot name it; this script calls the same ``rows.gate_report`` that
script calls. The apply runs in a transaction that is rolled back. Prints counts only, never
transcript text, and writes nothing to the database.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 0081 wrote the loader for Common's entry points; 0082 reuses it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "0081_bridge_ids_on_their_rows"))
import shim  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--common", required=True)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--snapshot", required=True)
ap.add_argument("--database-url", required=True)
args = ap.parse_args()

print("extensions:", shim.load(args.common), flush=True)

from sqlalchemy import create_engine  # noqa: E402

from podcast_scraper import stage_hooks  # noqa: E402
from podcast_scraper.upgrade import rows  # noqa: E402
from podcast_scraper.upgrade.migrations import m0082_adfree_cut_on_rows as m  # noqa: E402

print("provides_hook:", stage_hooks.provides_adfree_cut_from_rows(), flush=True)
gate = rows.gate_report(
    create_engine(args.database_url),
    m.AdfreeCutOnRowsMigration(),
    snapshot=args.snapshot,
    options={},
)
gate.pop("plan_inputs", None)
args.out.write_text(
    json.dumps(gate, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print(
    json.dumps(
        {k: gate.get(k) for k in ("computed_class", "why", "rows_changed_by_table", "verify")},
        default=str,
        sort_keys=True,
    ),
    flush=True,
)
