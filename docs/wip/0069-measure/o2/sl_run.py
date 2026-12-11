"""sl_run.py <url> <out.json>: topic_theme_clusters (storylines) over the clone's rows, clock fixed
2026-12-11, prior registry read from the clone's published rows (same on both sides). Read-only."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

os.environ["PODCAST_CORPUS_SERVED_FROM_ROWS"] = "1"
os.environ["PODCAST_DATABASE_CORPUS_RO_URL"] = sys.argv[1]

from closelistening_common.intelligence.enrichers.topic_theme_clusters import (
    TopicThemeClustersEnricher,
)
from closelistening_common.intelligence.search import storyline_registry as _sr

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.protocol import aggregate_inputs, RunContext
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows

_cap: dict = {}
_orig = _sr.reconcile


def _wrap(proposals, *a, **k):
    _cap["proposals"] = json.loads(json.dumps(proposals, default=str))
    r = _orig(proposals, *a, **k)
    _cap["candidates"] = json.loads(json.dumps(r[1].get("candidates") or [], default=str))
    _cap["topic_items_topics"] = len(k.get("topic_items") or {})
    return r


_sr.reconcile = _wrap

root = Path("/nonexistent-corpus")
bundles = aggregate_inputs(bundles_from_rows(root, viewer=Viewer.ADMIN)) or []
ctx = RunContext(
    run_id="o2",
    parent_run_id=None,
    enricher_id="topic_theme_clusters",
    enricher_version="measure",
    tier="deterministic",
    attempt=1,
    job_id="o2",
    cancel_event=asyncio.Event(),
)
t0 = time.perf_counter()
result = asyncio.run(
    TopicThemeClustersEnricher().enrich(
        bundle=None,
        corpus_root=root,
        all_bundles=bundles,
        config={"now": "2026-12-11T00:00:00Z"},
        ctx=ctx,
    )
)
dt = time.perf_counter() - t0
data = result.data or {}
out = {
    "bundles": len(bundles),
    "status": result.status,
    "seconds": dt,
    "partial_reason": data.get("partial_reason"),
    "health": data.get("registry_health"),
    "proposal_count": data.get("proposal_count"),
    "news": data.get("news"),
    "clusters": data.get("clusters"),
    "captured": _cap,
}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print(
    json.dumps(
        {k: v for k, v in out.items() if k not in ("clusters", "captured")}, indent=1, default=str
    )
)
print("storylines", len(out["clusters"] or []))
