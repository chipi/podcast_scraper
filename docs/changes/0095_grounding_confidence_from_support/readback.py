"""0095 §10 step 4: read the index's ``insights`` table by each row's ``source_id`` (the insight's
natural id) and compare ``confidence`` with the frozen list's ``after`` (or ``before``, after an
undo), as ``real``. Read-only. Exit 0 when every listed row holds its value, the listed rows are
all there and the insights the list marks with no index row have none; 1 otherwise.

    env PYTHONPATH=<public wt>/src python readback.py LANCE_DIR LIST_JSON after|before
"""

import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _f32(x: Any) -> Optional[float]:
    return None if x is None else struct.unpack("f", struct.pack("f", float(x)))[0]


def check(lance: Path, list_json: Path, side: str) -> Dict[str, Any]:
    if side not in ("after", "before"):
        raise ValueError(f"side must be after or before, got {side!r}")
    from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend

    listed = json.loads(Path(list_json).read_text(encoding="utf-8"))["insights"]
    table = LanceDBBackend(str(lance)).db.open_table("insights")
    held: Dict[str, List[Any]] = {}
    for row in table.to_arrow().select(["source_id", "confidence"]).to_pylist():
        held.setdefault(str(row["source_id"]), []).append(row["confidence"])
    mismatches, missing, unexpected = [], [], []
    population = 0
    for entry in listed:
        nid = entry["insight"]
        if not entry["index_row"]:
            if nid in held:
                unexpected.append(nid)
            continue
        population += 1
        if nid not in held:
            missing.append(nid)
            continue
        want = entry[side]
        for got in held[nid]:
            if _f32(got) != _f32(want):
                mismatches.append([nid, got, want])
    return {
        "population": population,
        "mismatches": mismatches,
        "missing": missing,
        "unexpected": unexpected,
    }


def main(argv: Sequence[str]) -> int:
    lance, list_json, side = argv
    result = check(Path(lance), Path(list_json), side)
    print(json.dumps(result, indent=1))
    bad = result["mismatches"] or result["missing"] or result["unexpected"]
    print(
        f"READBACK {'FAIL' if bad else 'PASS'}: population {result['population']}, "
        f"mismatches {len(result['mismatches'])}, missing {len(result['missing'])}, "
        f"unexpected {len(result['unexpected'])}"
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
