"""For each verdict hit in a verdict_overlap.py output, is that raw seq dropped, trimmed, renumbered
or untouched by 0085's simulated cut (simulate.jsonl)? Read-only; ids and indexes only.

    python verdict_shift.py simulate.jsonl OVERLAP.out
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path


def main(sim: Path, overlap: Path) -> None:
    rec = {}
    for line in sim.read_text().splitlines():
        r = json.loads(line)
        rec[r["item_id"]] = r
    tally: Counter = Counter()
    for line in overlap.read_text().splitlines():
        m = re.match(r"\s+item (\d+) segment_idx (\d+)", line)
        if not m:
            continue
        item, idx = int(m.group(1)), int(m.group(2))
        r = rec[item]
        dropped = set(r["dropped"])
        trimmed = set(r["trimmed"])
        later = set(r.get("extra_raw_seqs", []))
        before = sum(1 for s in dropped if s < idx)
        if idx in dropped:
            state = "dropped"
        elif idx in trimmed:
            state = "trimmed"
        elif idx in later:
            state = "later-round"
        elif before:
            state = "renumbered"
        else:
            state = "untouched"
        tally[state] += 1
        if state != "untouched":
            print(item, idx, state, f"-{before}" if before else "", "later", sorted(later))
    print(dict(tally))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
