"""S6 for 0072 with the naming gate's own scoring (Common scripts/measure/naming_gate.py outcome()
and SEVERITY): per gold-labelled voice 0072 writes, the outcome before (stored name and role)
and after (0072's name and role); "worse" is a higher SEVERITY after than before.
Read only. Usage: s6_gate.py DB_URL PENDING_META_TSV GOLD_ROOT DETAIL_OUT NAMING_GATE_PY"""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

from sqlalchemy import create_engine, text

db_url, meta_tsv, gold_root, detail, gate_py = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("naming_gate", gate_py)
assert spec is not None and spec.loader is not None
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)

meta = dict(line.rstrip("\n").split("\t") for line in open(meta_tsv))
by_meta = {v: k for k, v in meta.items()}
pending: dict[tuple[str, str], tuple[str | None, str | None]] = {}
for line in open(detail):
    if line.startswith("pending"):
        parts = line.rstrip("\n").split(" | ")
        ep_line, voice_line, old_line, new_line = parts[1], parts[2], parts[3], parts[4]
        pending[(ep_line, voice_line)] = (old_line or None, new_line or None)
lst = {
    (r[0], r[1]): r
    for r in json.load(open(Path(detail).parent / "0049_list_165a4342.json"))["voices"]
}

C: Counter[str] = Counter()
eng = create_engine(db_url)
with eng.connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    for set_dir in sorted(Path(gold_root).iterdir()):
        labels = sorted(set_dir.glob("labels_v*"))
        if not labels or not (set_dir / "cases").is_dir():
            continue
        for case in (set_dir / "cases").glob("*.json"):
            ep_maybe: str | None = by_meta.get(json.loads(case.read_text()).get("meta_relpath"))
            lf = labels[-1] / case.name
            if not ep_maybe or not lf.is_file():
                continue
            ep: str = ep_maybe
            for lab in json.loads(lf.read_text()).get("voices") or []:
                key = (ep, lab.get("voice"))
                if key not in pending:
                    continue
                old_val, new_val = pending[key]
                role_before = conn.execute(
                    text(
                        "select min(s.speaker_role) from corpus.content_items c"
                        " join corpus.documents d on d.item_id=c.item_id and"
                        " d.kind='transcript' and d.variant='raw' and"
                        " d.supersedes_id is null join corpus.segments s on"
                        " s.document_id=d.document_id where c.natural_id=:e and"
                        " s.voice_id=:v"
                    ),
                    {"e": ep, "v": key[1]},
                ).scalar()
                role_after = lst[key][5] if new_val else role_before
                if not gate.is_scored(lab):
                    C["not scored (role unknown or confidence low)"] += 1
                    print(
                        f"{set_dir.name}/{case.stem}\t{key[1]}\tnot scored\t"
                        f"{old_val!r} -> {new_val!r}"
                    )
                    continue
                b = gate.outcome(lab, old_val, role_before)
                a = gate.outcome(lab, new_val, role_after)
                kind = (
                    "WORSE"
                    if gate.SEVERITY[a] > gate.SEVERITY[b]
                    else "better" if gate.SEVERITY[a] < gate.SEVERITY[b] else "same"
                )
                C[f"{b} -> {a} ({kind})"] += 1
                C[kind] += 1
                print(
                    f"{set_dir.name}/{case.stem}\t{ep}\t{key[1]}\t"
                    f"label={lab.get('name')!r}/{lab.get('role')}\t"
                    f"{old_val!r}/{role_before} [{b}] -> {new_val!r}/{role_after}"
                    f" [{a}]\t{kind}"
                )
    conn.rollback()
for k, n in sorted(C.items()):
    print(f"{n:>4}  {k}")
print("S6 (labelled voices worse, the gate's SEVERITY):", C["WORSE"])
