"""freeze.py: right.json minus pair re-reads that are two people.

Capitalisn't 954 SPEAKER_02, Hard Fork 1661 SPEAKER_00. Written as
list0080/frozen.json with pair verdict on kept one (The Daily 2312
SPEAKER_05)."""

import json
from pathlib import Path

D = Path(__file__).parent / "list0080"
right = json.loads((D / "right.json").read_text(encoding="utf-8"))
OUT = {(954, "SPEAKER_02"), (1661, "SPEAKER_00")}
PAIR_KEPT = {
    (2312, "SPEAKER_05"): (
        "pair re-read with SPEAKER_04 (both Michael Barbaro): SPEAKER_04 "
        "introduces itself 'I'm Michael Barbaro'; SPEAKER_05 is addressed "
        "'Michael' twice by guest between its turns and answers ('if I may, "
        "Michael?' / 'Unintuitively, but yes.'); one hand-over is intro "
        "running into 'David, welcome back to The Daily', neither answering "
        "the other"
    ),
}
frozen = []
for e in right:
    k = (e["item_id"], e["voice"])
    if k in OUT:
        continue
    if k in PAIR_KEPT:
        e = {**e, "verdict_source": e["verdict_source"] + "; " + PAIR_KEPT[k]}
    frozen.append(e)
(D / "frozen.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=1), encoding="utf-8")
print(
    "frozen:",
    len(frozen),
    "| episodes:",
    len({e["episode_id"] for e in frozen}),
    "| removed:",
    sorted(OUT),
)
