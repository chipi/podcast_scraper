"""0086's listed rows are wrong, and each was replaced by a heal row: a read-only check of one
provenance file against the list.

    python heal_check.py --provenance <corpus>/.podcast_scraper/audio-archive-provenance.jsonl

For every listed key, exit 0 only if the file holds exactly one ``backfill_harvest_local`` row
with the listed ``row_bytes``, and exactly one later ``heal-local-original`` row for the same guid
whose ``replaced_cold_bytes`` equals those bytes, and the listed cold size differs from them. The
output names line numbers and sizes only, never a guid or a path.
"""

import argparse
import json
import sys
from pathlib import Path

LIST = (
    Path(__file__).resolve().parents[4]
    / "src/podcast_scraper/upgrade/lists/0086_audio_provenance_cold_mismatch.json"
)


def check(provenance: Path, entries: list) -> list:
    rows = [json.loads(line) for line in provenance.read_text().splitlines() if line.strip()]
    failures = []
    for n, e in enumerate(entries, 1):
        key = e["key"]
        harvest = [
            (i, r)
            for i, r in enumerate(rows, 1)
            if r.get("rel_key") == key and r.get("origin") == "backfill_harvest_local"
        ]
        heal = [
            (i, r)
            for i, r in enumerate(rows, 1)
            if r.get("rel_key") == key and r.get("event") == "heal-local-original"
        ]
        if len(harvest) != 1 or len(heal) != 1:
            failures.append(f"entry {n}: {len(harvest)} harvest rows, {len(heal)} heal rows")
            continue
        (hi, h), (li, heal_row) = harvest[0], heal[0]
        reasons = []
        if h.get("bytes") != e["row_bytes"]:
            reasons.append("the harvest row's bytes are not the listed ones")
        if heal_row.get("replaced_cold_bytes") != h.get("bytes"):
            reasons.append("the heal row did not replace the harvest's bytes")
        if heal_row.get("guid") != h.get("guid"):
            reasons.append("the heal row names another guid")
        if li <= hi:
            reasons.append("the heal row comes before the harvest row")
        if e["cold_bytes_expected"] == h.get("bytes"):
            reasons.append("cold's listed size equals the harvest's bytes")
        if reasons:
            where = f"entry {n} (harvest line {hi}, heal line {li})"
            failures.append(f"{where}: " + "; ".join(reasons))
        else:
            print(
                f"entry {n:2}: harvest line {hi} records {h['bytes']} bytes; heal line {li} "
                f"({heal_row.get('ts')}) replaced those bytes; "
                f"cold holds {e['cold_bytes_expected']}"
            )
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provenance", type=Path, required=True)
    args = ap.parse_args()
    entries = json.loads(LIST.read_text())["entries"]
    failures = check(args.provenance, entries)
    for f in failures:
        print("FAIL", f)
    print(f"{len(entries) - len(failures)} of {len(entries)} listed rows wrong and healed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
