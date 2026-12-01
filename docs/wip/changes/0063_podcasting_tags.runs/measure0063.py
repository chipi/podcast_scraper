"""0063 on the gate copy, committed then undone: the prediction rows the gate report has no key
for, and section 5's five spot checks, read from the rows before and after the apply."""

import collections
import hashlib
import json
import sys
from pathlib import Path

from sqlalchemy import text

from podcast_scraper.rss.parser import extract_item_guid
from podcast_scraper.upgrade.migrations import m0063_podcasting_tags as m
from podcast_scraper.upgrade.rows import migrator_engine, run_migration, undo_migration

SNAP = Path(sys.argv[1])
MID = m.PodcastingTagsMigration().id
NS = "{https://podcastindex.org/namespace/1.0}"
engine = migrator_engine()


def read_rows():
    with engine.connect() as c:
        srcs = {
            r[0]: {"natural_id": r[1], "type_attrs": r[2], "podcast": r[1].startswith("podcast:")}
            for r in c.execute(text("select source_id, natural_id, type_attrs from corpus.sources"))
        }
        items = {
            r[0]: {
                "source_id": r[1],
                "natural_id": r[2],
                "slug": r[3],
                "external_item_id": r[4],
                "served": r[5],
                "type_attrs": r[6],
                "source_attrs": r[7],
            }
            for r in c.execute(
                text(
                    "select item_id, source_id, natural_id, slug, external_item_id, served, "
                    "type_attrs, source_attrs from corpus.content_items"
                )
            )
        }
    return srcs, items


def dig(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def without(d, key):
    d = dict(d or {})
    d.pop(key, None)
    return d


def source_attrs_without_feed(sa):
    sa = json.loads(json.dumps(sa or {}))
    ta = sa.get("type_attrs")
    if isinstance(ta, dict):
        ta.pop(m.FEED_KEY, None)
    return sa


# The feed copy: per podcast source, each item's match key and the item element.
manifest = json.loads((SNAP / "manifest.json").read_text())["sources"]
copy_items = {}
guid_repeats = 0
by_guid = by_fallback = 0
for nid, entry in manifest.items():
    channel = m._channel((SNAP / entry["file"]).read_bytes())
    assert channel is not None
    keys: collections.Counter[str] = collections.Counter()
    found = {}
    for it in channel.findall("item"):
        k = m._item_key(it, entry["url"])
        assert k is not None
        keys[k] += 1
        found[k] = it
    guid_repeats += sum(n - 1 for n in keys.values() if n > 1)
    copy_items[nid] = found

before_s, before_i = read_rows()
before_digest = dig([before_s, before_i])
pod_sources = {sid for sid, s in before_s.items() if s["podcast"]}

matched, multi = set(), 0
for iid, it in before_i.items():
    if it["source_id"] not in pod_sources:
        continue
    found = copy_items.get(before_s[it["source_id"]]["natural_id"], {})
    if it["external_item_id"] in found:
        matched.add(iid)
        if extract_item_guid(found[it["external_item_id"]]):
            by_guid += 1
        else:
            by_fallback += 1

res = run_migration(engine, m.PodcastingTagsMigration(), options={"feed_snapshot": str(SNAP)})
print(f"APPLY: run {res.run_id} {res.status} receipts {res.receipts}")
after_s, after_i = read_rows()

written = {i for i in before_i if before_i[i] != after_i.get(i)}
written_src = {s for s in before_s if before_s[s] != after_s.get(s)}
with_item = {i for i in written if (after_i[i]["type_attrs"] or {}).get(m.ITEM_KEY) is not None}
with_feed = {
    i
    for i in after_i
    if ((after_i[i]["source_attrs"] or {}).get("type_attrs") or {}).get(m.FEED_KEY) is not None
}
unlisted = {i for i, it in before_i.items() if it["source_id"] in pod_sources and i not in matched}
non_podcast_changed = sum(1 for i in written if before_i[i]["source_id"] not in pod_sources) + sum(
    1 for s in written_src if s not in pod_sources
)
ids_changed = sum(
    1
    for i in written
    if any(
        before_i[i][k] != after_i[i][k]
        for k in ("source_id", "natural_id", "slug", "external_item_id", "served")
    )
)
other_keys_changed = sum(
    1
    for i in written
    if without(before_i[i]["type_attrs"], m.ITEM_KEY)
    != without(after_i[i]["type_attrs"], m.ITEM_KEY)
    or source_attrs_without_feed(before_i[i]["source_attrs"])
    != source_attrs_without_feed(after_i[i]["source_attrs"])
) + sum(
    1
    for s in written_src
    if without(before_s[s]["type_attrs"], m.FEED_KEY)
    != without(after_s[s]["type_attrs"], m.FEED_KEY)
)
print("MEASURED:")
print(f"  sources written {len(written_src)}; items written {len(written)}")
print(f"  items with type_attrs.podcast_ns {len(with_item)}")
print(f"  items with source_attrs.type_attrs.feed_podcast_ns {len(with_feed)}")
print(
    f"  matched {len(matched)} (guid {by_guid}, fallback {by_fallback}); unlisted {len(unlisted)}"
)
print(f"  matched left unwritten {len(matched - written)}")
print(
    f"  written without an item block {len(written - with_item)} "
    f"(of them unlisted {len((written - with_item) & unlisted)})"
)
print(f"  feed items whose key repeats within its feed {guid_repeats}")
print(f"  corpus items matching more than one feed item {multi} (keys are unique per feed)")
print(f"  non-podcast rows written {non_podcast_changed}")
print(f"  written rows with a changed id/slug/served {ids_changed}")
print(f"  written rows with any other key changed {other_keys_changed}")

print("SPOT CHECKS:")
# 1. an item with podcast:transcript
t = next(
    i
    for i in sorted(with_item)
    if (after_i[i]["type_attrs"][m.ITEM_KEY].get("fields") or {}).get("transcripts")
)
tr_after = after_i[t]["type_attrs"][m.ITEM_KEY]["fields"]["transcripts"][0]["url"]
el = copy_items[before_s[before_i[t]["source_id"]]["natural_id"]][before_i[t]["external_item_id"]]
tr_el = el.find(NS + "transcript")
assert tr_el is not None
tr_copy = tr_el.get("url")
had_block = m.ITEM_KEY in (before_i[t]["type_attrs"] or {})
print(
    f"  1 transcript item {t}: before podcast_ns {had_block}; "
    f"after url equals the copy's {tr_after == tr_copy} ({tr_after[:70]})"
)
# 2. a channel-only item, matched
c = next(i for i in sorted(written - with_item) if i in matched)
print(
    f"  2 channel-only item {c}: item podcast_ns {m.ITEM_KEY in (after_i[c]['type_attrs'] or {})}; "
    f"source_attrs feed block {c in with_feed}"
)
# 3. an unlisted BizNews item (restated: item type_attrs byte-equal, source_attrs gains exactly
#    the show's block)
bn = [
    i
    for i in sorted(unlisted)
    if "biznews" in str(before_s[before_i[i]["source_id"]]["type_attrs"]).lower()
]
b = bn[0]
rest_equal = source_attrs_without_feed(before_i[b]["source_attrs"]) == source_attrs_without_feed(
    after_i[b]["source_attrs"]
)
gained = set(((after_i[b]["source_attrs"] or {}).get("type_attrs") or {})) - set(
    ((before_i[b]["source_attrs"] or {}).get("type_attrs") or {})
)
print(
    f"  3 unlisted BizNews item {b} (of {len(bn)} BizNews unlisted): type_attrs byte-equal "
    f"{before_i[b]['type_attrs'] == after_i[b]['type_attrs']}; row byte-equal "
    f"{before_i[b] == after_i[b]}; source_attrs.type_attrs keys gained {sorted(gained)}; "
    f"source_attrs otherwise equal "
    f"{rest_equal}"
)
# 4. a written row's key sets
w = sorted(with_item)[0]
print(
    f"  4 written item {w}: type_attrs key difference "
    f"{sorted(set(after_i[w]['type_attrs']) ^ set(before_i[w]['type_attrs'] or {}))}"
)
# 5. a no-tag show
n = next(s for s in sorted(pod_sources) if s not in written_src)
print(
    f"  5 no-tag show {n}: feed_podcast_ns {m.FEED_KEY in (after_s[n]['type_attrs'] or {})}; "
    f"row byte-equal {before_s[n] == after_s[n]}; no-tag shows {len(pod_sources - written_src)}"
)

u = undo_migration(engine, MID)
print(f"UNDO: run {u.run_id} {u.status} restored {u.result['restored']} kept {u.result['kept']}")
after_undo = dig(list(read_rows()))
print(f"ALL ROWS AFTER UNDO EQUAL BEFORE: {after_undo == before_digest} ({before_digest[:12]})")
