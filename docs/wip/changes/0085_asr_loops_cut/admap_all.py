"""Every ad map on the clone against its current documents, by kind. Read-only; ids, offsets,
lengths and counts only, no text.

Per map, as ``admap_consistent.py`` checks the 134: stale (``source_length`` is not the served raw
length), texts (an ``excised_texts`` entry is not the raw text at its range), and, when the raw
body less the map's ranges is not the served ad-free body, each difference by kind:

1. join: whitespace against whitespace;
2. overstates: the ad-free body holds non-whitespace text the map's ranges remove;
3. understates: the ad-free body lacks non-whitespace text no range removes;
4. replaced: non-whitespace on both sides.

Prints progress per batch and the totals; writes one JSON line per map that is not consistent.

    python admap_all.py OUT.jsonl
"""

import json
import re
import sys
from difflib import SequenceMatcher
from os.path import commonprefix
from pathlib import Path
from typing import Any, Dict, List, Tuple

import ro38
from admap_consistent import less
from admap_rebuild import segs
from sqlalchemy import create_engine, text

BATCH = 50
ITEMS = text("SELECT item_id FROM corpus.podcast_ad_maps ORDER BY item_id")
MAPS = text("SELECT item_id, body FROM corpus.podcast_ad_maps WHERE item_id = ANY(:ids)")


def kinds(got: str, ad: str) -> List[Tuple[int, int, int]]:
    """``(kind, raw-less chars, ad-free chars)`` per difference."""
    p = len(commonprefix([got, ad]))
    s = len(commonprefix([got[p:][::-1], ad[p:][::-1]]))
    # Words and whitespace runs as tokens: a character diff is quadratic on a long middle.
    a = [t for t in re.split(r"(\s+)", got[p : len(got) - s]) if t]
    b = [t for t in re.split(r"(\s+)", ad[p : len(ad) - s]) if t]
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        x, y = "".join(a[i1:i2]), "".join(b[j1:j2])
        k = (
            1
            if not x.strip() and not y.strip()
            else 2 if not x.strip() else 3 if not y.strip() else 4
        )
        out.append((k, len(x), len(y)))
    return out


def main(out_path: Path) -> None:
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        ids = [int(r[0]) for r in c.execute(ITEMS)]
        c.rollback()
    totals: Dict[str, int] = {"maps": len(ids), "consistent": 0, "stale": 0, "texts": 0}
    totals.update({f"kind{k}_items": 0 for k in (1, 2, 3, 4)})
    totals.update({f"kind{k}_chars": 0 for k in (1, 2, 3, 4)})
    totals["no_document"] = 0
    with out_path.open("w", encoding="utf-8") as out:
        for n in range(0, len(ids), BATCH):
            chunk = ids[n : n + BATCH]
            with engine.connect() as c:
                c.execute(text("SET TRANSACTION READ ONLY"))
                # Per item: one aggregate over 50 items ran past the role's statement timeout.
                bodies: Dict[Tuple[int, str], str] = {}
                for i in chunk:
                    for v in ("raw", "adfree"):
                        parts = segs(c, i, v)
                        if parts is not None:
                            bodies[(i, v)] = "".join(parts)
                maps: Dict[int, Any] = {
                    int(r.item_id): r.body for r in c.execute(MAPS, {"ids": chunk})
                }
                c.rollback()
            for i in chunk:
                raw, ad, m = bodies.get((i, "raw")), bodies.get((i, "adfree")), maps[i]
                if raw is None or ad is None:
                    totals["no_document"] += 1
                    continue
                ranges = m.get("excised_ranges") or []
                textz = m.get("excised_texts") or []
                stale = m.get("source_length") != len(raw)
                bad_texts = len(textz) != len(ranges) or any(
                    raw[x:y] != t for (x, y, *_r), t in zip(ranges, textz)
                )
                got = less(raw, ranges)
                diff = [] if got == ad else kinds(got, ad)
                if not (stale or bad_texts or diff):
                    totals["consistent"] += 1
                    continue
                totals["stale"] += stale
                totals["texts"] += bad_texts
                for k in {d[0] for d in diff}:
                    totals[f"kind{k}_items"] += 1
                for k, x, y in diff:
                    totals[f"kind{k}_chars"] += max(x, y)
                out.write(
                    json.dumps({"item_id": i, "stale": stale, "texts": bad_texts, "diffs": diff})
                    + "\n"
                )
            print(
                f"batch {n // BATCH + 1}: {min(n + BATCH, len(ids))}/{len(ids)} {totals}",
                flush=True,
            )
    engine.dispose()
    print("TOTALS", json.dumps(totals))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
