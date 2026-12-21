"""check_buckets_c_mv_b.py READ_URL LIST_JSON: read-only. The verify's own cleaned check
(``m0080_cleaned_check.cleaned_check``, written apart from the writer and from ``align0080``) over
c_mv_b's listed items as they stand before 0080. Its bucket counts are compared with §4's dated
integers, which ``align0080`` produced. Two implementations of one written rule must agree before
the verify can be trusted to compare the writer against them. ``cleaned_after`` is passed as the
text before, so the check's problems are the rewrites still to be made; only the buckets are
read here."""

import json
import sys
from collections import Counter

from sqlalchemy import create_engine, text

from podcast_scraper.upgrade.migrations.m0080_cleaned_check import cleaned_check

DATED = {
    "rewritten_aligned": 2439,
    "rewritten_by_label": 201,
    "left_already_target": 8,
    "left_names_another": 34,
    "left_unlisted": 1611,
    "left_swap_below_guard": 30,
    "left_unaligned_swap": 266,
    "left_unaligned_unchanged": 246,
    "left_unguarded_disagrees": 1,
}

eng = create_engine(sys.argv[1])
data = json.load(open(sys.argv[2], encoding="utf-8"))
by_episode: dict = {}
for row in data["voices"]:
    ep, voice, old, new = row[0], row[1], row[2], row[3]
    by_episode.setdefault(ep, {})[voice] = (old or None, new or None)
total: Counter = Counter()
with eng.connect() as c:
    c.execute(text("set transaction read only"))
    items: dict = dict(
        c.execute(
            text(
                "select natural_id, item_id from corpus.content_items"
                " where natural_id = any(:e) and served = 1"
            ),
            {"e": list(by_episode)},
        ).all()
    )
    for ep, voices in sorted(by_episode.items()):
        item = items[ep]
        docs: dict = dict(
            c.execute(
                text(
                    "select variant, document_id from corpus.documents where item_id=:i"
                    " and kind='transcript' and supersedes_id is null"
                ),
                {"i": item},
            ).all()
        )
        raw = [
            tuple(r)
            for r in c.execute(
                text(
                    "select seq, voice_id, speaker_label, text from corpus.segments"
                    " where document_id=:d order by seq"
                ),
                {"d": docs["raw"]},
            ).all()
        ]
        cleaned = [
            tuple(r)
            for r in c.execute(
                text("select seq, text from corpus.segments where document_id=:d order by seq"),
                {"d": docs["cleaned"]},
            ).all()
        ]
        buckets, _problems = cleaned_check(raw, cleaned, cleaned, voices)
        total.update(buckets)
print(f"items {len(by_episode)}")
ok = True
for k in sorted(set(DATED) | set(total)):
    same = total.get(k, 0) == DATED.get(k, 0)
    ok &= same
    print(f"{'EQUAL' if same else 'DIFFERS'} {k}: check {total.get(k, 0)}, dated {DATED.get(k, 0)}")
print(f"sum {sum(total.values())}; BUCKETS: {'EQUAL' if ok else 'DIFFER'}")
sys.exit(0 if ok else 1)
