"""compare.py: before/after storylines and themes -> cmp.json + cmp.md (tables)."""

import json
from pathlib import Path


def load(p, key):
    d = json.loads(Path(p).read_text())
    return d, (d["clusters"] if key == "sl" else d["payload"]["clusters"])


def norm(c):
    ms = c.get("members") or []
    return {
        "id": c.get("graph_compound_parent_id") or c.get("id"),
        "label": c.get("canonical_label") or c.get("label"),
        "state": c.get("state"),
        "topics": {m["topic_id"]: (m.get("label") or m["topic_id"]) for m in ms},
        "only_art": (
            {
                m["topic_id"]
                for m in ms
                if not (m.get("episode_ids") or []) and (m.get("news_item_ids") or [])
            }
            if c.get("cluster_type") != "storyline" and "news_item_ids" in (ms[0] if ms else {})
            else None
        ),
        "noeps": {m["topic_id"] for m in ms if not (m.get("episode_ids") or [])},
    }


def match(before, after):
    bset = {frozenset(b["topics"]): i for i, b in enumerate(before)}
    pairs, ub, ua = [], set(range(len(before))), set(range(len(after)))
    unchanged = 0
    for j, a in enumerate(after):
        i = bset.get(frozenset(a["topics"]))
        if i is not None and i in ub:
            unchanged += 1
            ub.discard(i)
            ua.discard(j)
    byid = {before[i]["id"]: i for i in ub}
    for j in sorted(ua):
        i = byid.get(after[j]["id"])
        if i is not None and i in ub:
            pairs.append((i, j))
            ub.discard(i)
            ua.discard(j)
    # remaining: greedy by overlap
    cand = sorted(
        (
            (len(set(before[i]["topics"]) & set(after[j]["topics"])), i, j)
            for i in ub
            for j in ua
            if set(before[i]["topics"]) & set(after[j]["topics"])
        ),
        reverse=True,
    )
    for n, i, j in cand:
        if i in ub and j in ua:
            pairs.append((i, j))
            ub.discard(i)
            ua.discard(j)
    return unchanged, pairs, sorted(ub), sorted(ua)


def summarize(kind, bp, ap, art_key):
    bd, bc = load(bp, art_key)
    ad, ac = load(ap, art_key)
    before = [norm(c) for c in bc]
    after = [norm(c) for c in ac]
    unchanged, pairs, gone, new = match(before, after)
    changes = []
    for i, j in pairs:
        b, a = before[i], after[j]
        d = set(b["topics"]) ^ set(a["topics"])
        changes.append(("changed", len(d), b, a))
    for j in new:
        changes.append(("new", len(after[j]["topics"]), None, after[j]))
    for i in gone:
        changes.append(("gone", len(before[i]["topics"]), before[i], None))
    changes.sort(key=lambda x: -x[1])

    def art(cs):
        if kind == "storylines":
            return sum(1 for c in cs if c["noeps"])
        return sum(1 for c in cs if c["only_art"])

    def art_topics(cs):
        s = set()
        for c in cs:
            s |= c["noeps"] if kind == "storylines" else (c["only_art"] or set())
        return len(s)

    def names(c, k=14):
        if c is None:
            return "-"
        ts = sorted(c["topics"].values())
        return "; ".join(ts[:k]) + (f" (+{len(ts)-k} more)" if len(ts) > k else "")

    res = {
        "kind": kind,
        "before": len(before),
        "after": len(after),
        "unchanged": unchanged,
        "changed": len(pairs),
        "new": len(new),
        "gone": len(gone),
        "changed_gained_members_only": sum(
            1 for i, j in pairs if set(before[i]["topics"]) < set(after[j]["topics"])
        ),
        "changed_lost_members": sum(
            1 for i, j in pairs if set(before[i]["topics"]) - set(after[j]["topics"])
        ),
        "members_before": sum(len(c["topics"]) for c in before),
        "members_after": sum(len(c["topics"]) for c in after),
        "with_article_only_topic_before": art(before),
        "with_article_only_topic_after": art(after),
        "article_only_topics_before": art_topics(before),
        "article_only_topics_after": art_topics(after),
        "seconds_before": bd["seconds"],
        "seconds_after": ad["seconds"],
        "top15": [
            {
                "kind": k,
                "delta": n,
                "before": (
                    None
                    if b is None
                    else {
                        "id": b["id"],
                        "label": b["label"],
                        "n": len(b["topics"]),
                        "topics": sorted(b["topics"].values()),
                    }
                ),
                "after": (
                    None
                    if a is None
                    else {
                        "id": a["id"],
                        "label": a["label"],
                        "n": len(a["topics"]),
                        "topics": sorted(a["topics"].values()),
                        "article_only": sorted(
                            a["topics"][t]
                            for t in (
                                (a["noeps"] if kind == "storylines" else (a["only_art"] or set()))
                            )
                        ),
                    }
                ),
            }
            for k, n, b, a in changes[:15]
        ],
    }
    md = []

    def side(c):
        if not c:
            return "`-` [0] -"
        return f"`{c['label']}` [{len(c['topics'])}] {names(c)}"

    for k, n, b, a in changes[:15]:
        md.append(f"- **{k}** (delta {n}) before: {side(b)} || after: {side(a)}")
    res["top15_md"] = md
    return res


out = {
    "storylines": summarize("storylines", "sl_old.json", "sl_37.json", "sl"),
    "themes": summarize("themes", "th_old.json", "th_37.json", "th"),
}
sl = {}
for s in ("old", "37"):
    d = json.loads(Path(f"sl_{s}.json").read_text())
    cap = d["captured"]
    sl[s] = {
        "proposals": len(cap["proposals"]),
        "candidates": len(cap["candidates"]),
        "quiet": d["health"]["quiet"],
        "topic_items_topics": cap.get("topic_items_topics"),
        "news_attached": d["news"]["articles_attached"],
    }
out["sl_extra"] = sl
# proposals compare
pb = [norm(c) for c in json.loads(Path("sl_old.json").read_text())["captured"]["proposals"]]
pa = [norm(c) for c in json.loads(Path("sl_37.json").read_text())["captured"]["proposals"]]
u, pr, g, n = match(pb, pa)
out["proposals"] = {
    "before": len(pb),
    "after": len(pa),
    "unchanged": u,
    "changed": len(pr),
    "new": len(n),
    "gone": len(g),
    "after_with_noeps_topic": sum(1 for c in pa if c["noeps"]),
    "before_with_noeps_topic": sum(1 for c in pb if c["noeps"]),
}
Path("cmp.json").write_text(json.dumps(out, indent=1))
for k in ("storylines", "themes"):
    print(k, {x: y for x, y in out[k].items() if x not in ("top15", "top15_md")})
print(out["sl_extra"])
print(out["proposals"])
