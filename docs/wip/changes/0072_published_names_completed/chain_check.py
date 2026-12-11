"""The (B) count assumes no chained rename: in one of 0072's episodes, a pending voice's new name
equal to another listed voice's old name. Whole names compared. Usage: chain_check.py LIST_JSON
PENDING_VERDICTS_TSV"""

import json
import sys
from typing import Any

rows = json.load(open(sys.argv[1]))["voices"]
pending = {tuple(line.split("\t")[:2]) for line in list(open(sys.argv[2]))[1:]}
by_ep: dict[Any, list[Any]] = {}
for r in rows:
    by_ep.setdefault(r[0], []).append(r)
found = 0
for ep, voice in sorted(pending):
    me = next(r for r in by_ep[ep] if r[1] == voice)
    for other in by_ep[ep]:
        if other[1] != voice and me[4] and other[2] and me[4] == other[2]:
            found += 1
            print("chained", ep, voice, me[4], "is the old name of", other[1])
print("pending voices checked", len(pending), "chained renames", found)
