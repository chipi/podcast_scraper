"""0072 against the gold labels: for each listed pending voice in a gold-labelled episode, the
labelled name against the stored name (before) and 0072's name (after).

Usage: gold_check.py PENDING_META_TSV LIST_JSON GOLD_ROOT DETAIL_OUT
"""

import json
import sys
from collections import Counter
from pathlib import Path

from podcast_scraper.identity.slugify import canonical_person_name

meta_tsv, list_json, gold_root, detail = sys.argv[1:5]
meta = dict(line.rstrip("\n").split("\t") for line in open(meta_tsv))
by_meta = {v: k for k, v in meta.items()}
pending: dict[tuple[str, str], tuple[str | None, str | None]] = {}
for line in open(detail):
    if line.startswith("pending"):
        parts = line.rstrip("\n").split(" | ")
        ep_line, voice_line, old_line, new_line = parts[1], parts[2], parts[3], parts[4]
        pending[(ep_line, voice_line)] = (old_line or None, new_line or None)


def same(a, b):
    if not a or not b:
        return False
    fa, fb = canonical_person_name(a).lower(), canonical_person_name(b).lower()
    return fa == fb or set(fa.split()) <= set(fb.split()) or set(fb.split()) <= set(fa.split())


C: Counter[str] = Counter()
for set_dir in sorted(Path(gold_root).iterdir()):
    labels = sorted(set_dir.glob("labels_v*"))
    if not labels or not (set_dir / "cases").is_dir():
        continue
    lab_dir = labels[-1]
    for case in (set_dir / "cases").glob("*.json"):
        cj = json.loads(case.read_text())
        ep_maybe: str | None = by_meta.get(cj.get("meta_relpath"))
        if not ep_maybe:
            continue
        ep: str = ep_maybe
        lf = lab_dir / case.name
        if not lf.is_file():
            C["gold episode without a label file"] += 1
            continue
        for v in json.loads(lf.read_text()).get("voices") or []:
            key = (ep, v.get("voice"))
            if key not in pending:
                continue
            old_val, new_val = pending[key]
            gold, conf, role = v.get("name"), v.get("confidence"), v.get("role")
            nameable = bool(gold) and conf != "low" and role != "unknown"

            def verdict(name):
                if not name:
                    return "unnamed"
                if not nameable:
                    return "named, gold not nameable"
                return "correct" if same(name, gold) else "WRONG PERSON"

            b, a = verdict(old_val), verdict(new_val)
            C[f"{b} -> {a}"] += 1
            print(
                f"{set_dir.name}/{case.stem}\t{ep}\t{v['voice']}\tgold={gold!r} ({role}, {conf})"
                f"\tbefore={old_val!r} [{b}]\tafter={new_val!r} [{a}]"
            )
for k, n in sorted(C.items()):
    print(f"{n:>4}  {k}")
