"""0085: can an ad map be rebuilt from the current raw and ad-free documents alone? Read-only;
ids, offsets and counts only, no text.

For each listed item with an ad map: align the served ad-free segments into the served raw
segments (whole segments first, characters only inside a run of segments that differ). The
ad-free body must be the raw body with spans removed and nothing added or changed; the removed
spans are the rebuilt ``excised_ranges``. On a map whose ``source_length`` is the raw length (132
of the 134), the rebuilt ranges are compared with the stored ones, which tests the method; on 273
and 2974 (stale since 0080 and 0072) they are what the map would become.

    python admap_rebuild.py
"""

import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import ro38
from sqlalchemy import create_engine, text

LIST = (
    Path(__file__).resolve().parents[4]
    / "src/podcast_scraper/upgrade/lists/0085_asr_loops_cut.json"
)
DOC = text("""SELECT d.document_id FROM corpus.documents d
    WHERE d.item_id = :i AND d.kind = 'transcript' AND d.variant = :v
      AND NOT EXISTS (SELECT 1 FROM corpus.documents x WHERE x.supersedes_id = d.document_id)""")
SEGS = text("SELECT text FROM corpus.segments WHERE document_id = :d ORDER BY seq")
Span = Tuple[int, int]


def segs(c: Any, item: int, variant: str) -> Optional[List[str]]:
    d = c.execute(DOC, {"i": item, "v": variant}).scalar_one_or_none()
    if d is None:
        return None
    return [t or "" for (t,) in c.execute(SEGS, {"d": d})]


def _merge(spans: Sequence[Span]) -> List[Span]:
    out: List[Span] = []
    for a, b in spans:
        if out and out[-1][1] == a:
            out[-1] = (out[-1][0], b)
        elif b > a:
            out.append((a, b))
    return out


def removed(raw: Sequence[str], adfree: Sequence[str]) -> Optional[List[Span]]:
    """The raw character spans the ad-free body lacks, or None when it is not raw with spans
    removed."""
    starts = [0]
    for t in raw:
        starts.append(starts[-1] + len(t))
    out: List[Span] = []
    for op, a, b, x, y in SequenceMatcher(None, raw, adfree, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "delete":
            out.append((starts[a], starts[b]))
            continue
        if op == "insert":
            return None
        old, new = "".join(raw[a:b]), "".join(adfree[x:y])
        for cop, ca, cb, _cx, _cy in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if cop == "delete":
                out.append((starts[a] + ca, starts[a] + cb))
            elif cop != "equal":
                return None
    return _merge(out)


def main() -> None:
    items = [e["item_id"] for e in json.loads(LIST.read_text())["items"]]
    data: Dict[int, Tuple[Dict[str, Any], Optional[List[str]], Optional[List[str]]]] = {}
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
    same = differ = 0
    for i, (m, raw, adfree) in data.items():
        if raw is None or adfree is None:
            print(f"item {i}: no served raw or ad-free document")
            continue
        got = removed(raw, adfree)
        stored = [tuple(r[:2]) for r in m.get("excised_ranges") or []]
        n = sum(map(len, raw))
        stale = m.get("source_length") != n
        keys = sorted(k for k in m if k not in ("excised_ranges", "excised_texts"))
        if got is None:
            print(f"item {i}: ad-free is not raw with spans removed (stale={stale})")
        elif stale:
            print(
                f"item {i} STALE: map source_length {m.get('source_length')} raw {n};"
                f" stored {stored}; rebuilt {got}; rebuilt chars {sum(b - a for a, b in got)},"
                f" stored chars_removed {m.get('chars_removed')}; preroll_cut_end"
                f" {m.get('preroll_cut_end')} postroll_cut_start {m.get('postroll_cut_start')};"
                f" keys {keys}"
            )
        elif got == stored:
            same += 1
        else:
            differ += 1
            print(f"item {i}: rebuilt {got} != stored {stored}")
    print(f"maps {len(data)}; good maps rebuilt == stored {same}, differ {differ}")


if __name__ == "__main__":
    main()
