"""admap_all.py's token diff against the character diff (admap_18.py's) on the 134 listed maps:
the consistent count, and per inconsistent item the set of kinds each finds. Read-only; ids and
kinds only.

    python admap_check134.py
"""

import json
from difflib import SequenceMatcher
from pathlib import Path

import ro38
from admap_all import kinds
from admap_consistent import less
from admap_rebuild import LIST, segs
from sqlalchemy import create_engine, text


def char_kinds(got: str, ad: str) -> set:
    out = set()
    for op, i1, i2, j1, j2 in SequenceMatcher(None, got, ad, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        x, y = got[i1:i2].strip(), ad[j1:j2].strip()
        out.add(1 if not x and not y else 2 if not x else 3 if not y else 4)
    return out


def main() -> None:
    items = [e["item_id"] for e in json.loads(Path(LIST).read_text())["items"]]
    data = {}
    engine = create_engine(ro38.url())
    with engine.connect() as c:
        c.execute(text("SET TRANSACTION READ ONLY"))
        for i in items:
            m = c.execute(
                text("SELECT body FROM corpus.podcast_ad_maps WHERE item_id = :i"), {"i": i}
            ).scalar_one_or_none()
            if m is not None:
                data[i] = (m, segs(c, i, "raw"), segs(c, i, "adfree"))
        c.rollback()
    engine.dispose()
    consistent, same, differ = 0, 0, []
    for i, (m, raw_s, ad_s) in sorted(data.items()):
        raw, ad = "".join(raw_s or []), "".join(ad_s or [])
        got = less(raw, m.get("excised_ranges") or [])
        if got == ad:
            consistent += 1
            continue
        tok, ch = {k for k, _x, _y in kinds(got, ad)}, char_kinds(got, ad)
        print(f"item {i}: token kinds {sorted(tok)} char kinds {sorted(ch)}")
        if tok == ch:
            same += 1
        else:
            differ.append(i)
    print(
        f"maps {len(data)}; raw less ranges == ad-free {consistent};"
        f" kinds agree {same}; differ {differ}"
    )


if __name__ == "__main__":
    main()
