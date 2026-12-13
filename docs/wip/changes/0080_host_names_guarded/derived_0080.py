"""0080's derived surfaces (read-only measure).

Usage: derived_0080.py BASE_URL APPLIED_URL LIST_JSON. BASE is c_mv_b;
APPLIED is TEMPLATE copy with 0080 applied. Per listed item, on both:
- search index: rows index's item documents (item_docs_from_rows, 300/50
  chunk, Config defaults) and fingerprint (_episode_fingerprint) vs stored
  index_fingerprints; texts without vector (item_lookups: next incremental
  build embeds)
- enrichment: item input fingerprint (enrichment.staleness
  .item_input_fingerprint) picks items enrich run recomputes
Nothing embedded, nothing written."""

import json
import sys
from collections import Counter

from sqlalchemy import create_engine, text

from podcast_scraper.enrichment.staleness import item_input_fingerprint
from podcast_scraper.search.rows_source import item_docs_from_rows
from podcast_scraper.search.two_tier_indexer import _episode_fingerprint
from podcast_scraper.search.two_tier_rows import item_lookups

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
base, applied = create_engine(sys.argv[1]), create_engine(sys.argv[2])
eps = sorted({v[0] for v in json.load(open(sys.argv[3], encoding="utf-8"))["voices"]})


def measure(engine):
    out = {}
    with engine.connect() as c:
        c.execute(text("set transaction read only"))
        for item, natural in c.execute(
            text(
                "select item_id, natural_id from corpus.content_items where served=1"
                " and natural_id = any(:e)"
            ),
            {"e": eps},
        ).all():
            rows = item_docs_from_rows(c, item, target_tokens=300, overlap_tokens=50)
            stored = c.execute(
                text(
                    "select fingerprint from corpus.index_fingerprints where scope='item'"
                    " and object_id=:o and model=:m"
                ),
                {"o": natural, "m": MODEL},
            ).scalar()
            missing = sum(len(lk.missing) for _ids, lk in item_lookups(c, rows, natural, MODEL))
            out[item] = {
                "rows": len(rows),
                "fp_current": _episode_fingerprint(rows, MODEL) == stored,
                "missing": missing,
                "enrich_fp": item_input_fingerprint(item, c),
            }
    return out


a, b = measure(base), measure(applied)
n: Counter = Counter()
for item in sorted(a):
    n["items"] += 1
    n["base_index_current"] += a[item]["fp_current"]
    n["base_texts_without_vector"] += a[item]["missing"]
    n["applied_index_stale"] += not b[item]["fp_current"]
    n["applied_texts_without_vector"] += b[item]["missing"]
    n["applied_rows"] += b[item]["rows"]
    n["enrich_inputs_changed"] += a[item]["enrich_fp"] != b[item]["enrich_fp"]
for k in sorted(n):
    print(k, n[k])
