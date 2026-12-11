"""moves.py <rehearsal.json>: one line per moved member, before -> after."""

import json
import sys

data = json.loads(open(sys.argv[1], encoding="utf-8").read())
for member, (before, after) in data["moved_ids"].items():
    print(f"{member}\t{before}\t->\t{after}")
