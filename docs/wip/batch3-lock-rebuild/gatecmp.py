"""Compare a rebuild's gate report with the committed one: the integers and hashes the §7 check
reads.

    python3 gatecmp.py NEW.json COMMITTED.json

Prints each differing key with both values, MOVES for the keys a rebuild must move (code,
code_digest, measured_at, clone, snapshot, applied_before, inputs) and DIFF for any other; exits 1
on any DIFF.
"""

import json
import sys

MOVES = {"code", "code_digest", "measured_at", "clone", "snapshot", "applied_before", "inputs"}


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def main(new_path: str, old_path: str) -> int:
    with open(new_path, encoding="utf-8") as fh:
        new = flat(json.load(fh))
    with open(old_path, encoding="utf-8") as fh:
        old = flat(json.load(fh))
    bad = 0
    for k in sorted(set(new) | set(old)):
        a, b = new.get(k), old.get(k)
        if a == b:
            continue
        tag = "MOVES" if k.split(".")[0] in MOVES else "DIFF"
        if tag == "DIFF":
            bad += 1
        print(f"{tag} {k}: new={str(a)[:120]} committed={str(b)[:120]}")
    print(f"keys={len(set(new) | set(old))} diff={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
