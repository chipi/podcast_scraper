"""0082 §3: the 264-item list split by the loss that put each item on it. Reads list files and the
rehearsal copy's metadata files only (ids and integers; no database, no transcript text).

Usage: loss_counts.py FIRST_LIST PRE186_LIST NEW_LIST WALK_CORPUS_ROOT [FALSE_DROPS_JSON]

FIRST_LIST   the shipped 150-item list (measured on c_rc_walk, 0030's file plan, 62c6a071)
PRE186_LIST  the list builder on rhx with Common before the ad read body cut (PR 186)
NEW_LIST     the list builder on rhx with PR 186 (the 263)
WALK_CORPUS_ROOT  the rehearsal copy's files: feeds/*/run_*/metadata/*.metadata.json
FALSE_DROPS_JSON  optional: {item: {"false": [seqs], "real": [seqs]}} from the false-drop check
"""

import glob
import json
import os
import sys
from typing import Dict, List, Set, Tuple


def load(path: str) -> Dict[str, List[int]]:
    with open(path, encoding="utf-8") as fh:
        return {e["item"]: list(e["dropped_seqs"]) for e in json.load(fh)["items"]}


def walk_ids(root: str) -> Set[str]:
    found: Set[str] = set()
    for p in glob.glob(os.path.join(root, "feeds", "*", "run_*", "metadata", "*.metadata.json")):
        with open(p, encoding="utf-8") as fh:
            found.add(str((json.load(fh).get("episode") or {}).get("episode_id")))
    return found


def main() -> None:
    first, pre, new = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
    walk = walk_ids(sys.argv[4])
    false = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else {}
    print("walk metadata episode ids", len(walk))
    print("lists: first", len(first), "pre186", len(pre), "new", len(new))

    a = set(first)
    b = set(pre) - a
    c = set(new) - set(pre)
    assert a <= set(pre) <= set(new)
    print(
        "(i) the first 150, in the pre-186 list with the same seqs:",
        sum(pre[i] == first[i] for i in a),
        "of",
        len(a),
    )
    print(
        "(ii) added by rhx's rows, before PR 186:",
        len(b),
        "items,",
        sum(len(pre[i]) for i in b),
        "seqs",
    )
    in_walk = sorted(i for i in b if i in walk)
    print("     in the rehearsal copy's metadata files:", len(in_walk), in_walk)
    print("     not in them (newer prod episodes):", len(b) - len(in_walk))
    fd = {i: v for i, v in false.items() if v["false"]}
    print(
        "     with a drop the cut does not make (inline label):",
        {i: v for i, v in fd.items() if i in b},
        "of the added",
    )
    print(
        "     the others' seqs:",
        sum(len(pre[i]) for i in b if i not in fd),
        "real drops in",
        sum(1 for i in b if i not in fd),
        "items",
    )
    print("(iii) added by PR 186:", len(c), "items,", sum(len(new[i]) for i in c), "seqs")
    widened = sorted(i for i in pre if new[i] != pre[i])
    print(
        "      pre-186 items whose seqs PR 186 widens:",
        len(widened),
        "(of the 150:",
        sum(1 for i in widened if i in a),
        "; of the added:",
        sum(1 for i in widened if i in b),
        ")",
    )
    print("      superset kept on every shared item:", all(set(pre[i]) <= set(new[i]) for i in pre))
    print("      seqs PR 186 adds to them:", sum(len(set(new[i]) - set(pre[i])) for i in widened))
    print(
        "seqs in the new list: the 150",
        sum(len(new[i]) for i in a),
        "; the added by rows",
        sum(len(new[i]) for i in b),
        "; the 96",
        sum(len(new[i]) for i in c),
        "; total",
        sum(len(v) for v in new.values()),
    )
    print(
        "      of the first 150's seqs, today's list holds them all:",
        all(set(first[i]) <= set(new[i]) for i in a),
        "; they gain",
        sum(len(set(new[i]) - set(first[i])) for i in a),
        "seqs on",
        sum(1 for i in a if new[i] != first[i]),
        "items",
    )
    pairs = [kg_pairs(p) for p in sys.argv[1:4]]
    print(
        "kg_removed pairs: first",
        len(pairs[0]),
        "; pre-186",
        len(pairs[1]),
        "; new",
        len(pairs[2]),
        "; the first list's are all in the new one:",
        pairs[0] <= pairs[2],
    )
    print(
        "      in the new list, by item group: the 150",
        sum(1 for p in pairs[2] if p[0] in a),
        "; the added by rows",
        sum(1 for p in pairs[2] if p[0] in b),
        "; the 96",
        sum(1 for p in pairs[2] if p[0] in c),
        "; on items PR 186 widens",
        sum(1 for p in pairs[2] - pairs[1] if p[0] in pre),
        "; on its added items",
        sum(1 for p in pairs[2] if p[0] in c),
    )


def kg_pairs(path: str) -> Set[Tuple[str, str]]:
    with open(path, encoding="utf-8") as fh:
        return {(e["item"], e["entity"]) for e in json.load(fh)["kg_removed"]}


if __name__ == "__main__":
    main()
