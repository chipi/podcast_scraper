"""th_run.py <url> <lance_dir> <out.json> <old|new>: build_topic_clusters_for_corpus's computation
(no write, no hold/record), rows mode, prior = the published theme build (same both sides),
skip-gate off. Read-only."""

import json
import os
import sys
import time
from pathlib import Path

os.environ["PODCAST_CORPUS_SERVED_FROM_ROWS"] = "1"
os.environ["PODCAST_DATABASE_CORPUS_RO_URL"] = sys.argv[1]
lance_dir = Path(sys.argv[2])
side = sys.argv[4]
from closelistening_common.intelligence.search import topic_clusters as tc

root = Path("/nonexistent-corpus")
t0 = time.perf_counter()
labels_map = tc.load_kg_topic_labels_from_corpus(root)
rows = tc.collect_topic_rows_from_lance(lance_dir, labels_map)
news_rows = []
if tc._open_table(lance_dir, tc.NEWS_TOPIC_TABLE) is not None:
    if side == "old":
        from closelistening_common.intelligence.search.news_topics import (
            news_topic_labels,
            shown_news_items,
        )

        news_rows = tc.collect_news_topic_rows_from_lance(
            lance_dir, news_topic_labels(shown_news_items(root))
        )
    else:
        rows = tc.formed_with(rows, *tc._weighed_rows(root, lance_dir))
prior = tc.prior_theme_build(lance_dir / "x.json")
model = str(
    (tc.LanceDBBackend(str(lance_dir)).read_index_meta() or {}).get("embedding_model") or ""
)
payload = tc.build_topic_clusters_payload(
    rows,
    threshold=tc.DEFAULT_TOPIC_CLUSTER_THRESHOLD,
    embedding_model=model,
    prior_fingerprint=None,
    prior_payload=prior,
    news_rows=news_rows,
)
dt = time.perf_counter() - t0
out = {
    "seconds": dt,
    "rows": len(rows),
    "news_rows": len(news_rows),
    "labels": len(labels_map),
    "prior_clusters": len((prior or {}).get("clusters") or []),
    "payload": payload,
}
Path(sys.argv[3]).write_text(json.dumps(out, default=str), encoding="utf-8")
print(
    {k: v for k, v in out.items() if k != "payload"},
    "clusters",
    payload.get("cluster_count"),
    "topics",
    payload.get("topic_count"),
    "singletons",
    payload.get("singletons"),
    "keys",
    list(payload)[:30],
)
