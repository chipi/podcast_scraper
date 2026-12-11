"""Are 0072's 46 episodes 0064's 47 less cf679038? 0064's 47 are record 0059's 42 unblocked
(metadata paths) plus the 5 it refuses (by natural id prefix, 0064 record §1 at Common 9237d07).
Usage: compare_0064.py PENDING_META_TSV M49_UNBLOCKED_42_TXT"""

import sys

pending = dict(line.rstrip("\n").split("\t") for line in open(sys.argv[1]))
unblocked = {line.strip() for line in open(sys.argv[2]) if line.strip()}
refused = ["e8c277d7", "1_2721875", "7e247ae4", "70520b9f", "cf679038"]

by_meta = {meta: ep for ep, meta in pending.items()}
in_42 = {by_meta[m] for m in unblocked if m in by_meta}
in_5 = {ep for ep in pending if any(ep.startswith(r) for r in refused)}
print("0072 episodes", len(pending))
print(
    "of 0059's 42 unblocked, among 0072's",
    len(in_42),
    "not among 0072's",
    len(unblocked) - len(in_42),
)
print("of 0064's 5 refused, among 0072's", len(in_5), sorted(e[:8] for e in in_5))
print("0072 episodes in neither", sorted(set(pending) - in_42 - in_5))

if len(sys.argv) > 3:
    import json

    rows = json.load(open(sys.argv[3]))["voices"]
    cf = [r for r in rows if r[0].startswith("cf679038")]
    print("listed voices in 0072's 46 episodes", sum(1 for r in rows if r[0] in pending))
    print("listed voices in cf679038", len(cf), [r[1] for r in cf])
