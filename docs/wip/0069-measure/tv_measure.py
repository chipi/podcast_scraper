"""tv_measure.py <url> <out.json>: temporal_velocity over the clone's rows with the code on
PYTHONPATH, the clock fixed at 2026-12-11, the public bundles as the executor gives them.
Read-only (corpus_ro reads); writes only <out.json>."""

import asyncio
import json
import os
import sys
from pathlib import Path

os.environ["PODCAST_CORPUS_SERVED_FROM_ROWS"] = "1"
os.environ["PODCAST_DATABASE_CORPUS_RO_URL"] = sys.argv[1]

from closelistening_common.intelligence.enrichers.temporal_velocity import (  # noqa: E402
    TemporalVelocityEnricher,
)

from podcast_scraper.db.viewer import Viewer  # noqa: E402
from podcast_scraper.enrichment.protocol import aggregate_inputs, RunContext  # noqa: E402
from podcast_scraper.enrichment.rows_inputs import bundles_from_rows  # noqa: E402

root = Path("/nonexistent-corpus")
bundles = aggregate_inputs(bundles_from_rows(root, viewer=Viewer.ADMIN)) or []
ctx = RunContext(
    run_id="tv-measure",
    parent_run_id=None,
    enricher_id="temporal_velocity",
    enricher_version="measure",
    tier="deterministic",
    attempt=1,
    job_id="tv-measure",
    cancel_event=asyncio.Event(),
)
result = asyncio.run(
    TemporalVelocityEnricher().enrich(
        bundle=None,
        corpus_root=root,
        all_bundles=bundles,
        config={"now": "2026-12-11T00:00:00Z"},
        ctx=ctx,
    )
)
data = result.data or {}
rows = sorted(data.get("topics") or [], key=lambda r: -float(r.get("trend_score") or 0))
top = [
    {
        "topic_id": r.get("topic_id"),
        "label": r.get("topic_label") or r.get("label"),
        "trend_score": r.get("trend_score"),
        "total": r.get("total") or r.get("total_mentions"),
    }
    for r in rows[:40]
]
out = {
    "bundles": len(bundles),
    "status": result.status,
    "topics": len(data.get("topics") or []),
    "partial_reason": data.get("partial_reason"),
    "top": top,
}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "top"}, indent=1))
