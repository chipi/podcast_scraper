"""Every corpus-scope envelope the import keeps, reassembled from rows, against its file, over the
app-validation corpus (database, 2026-11-30: one parity test per corpus-scope enricher).

Not reassembled (``db.enrichment_envelopes``): the run's own fields, which no output row holds,
and ``computed_at``'s spelling (the instant is compared). Anything else that differs is named.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

#: The corpus-scope envelopes of the fixture the import keeps as envelope rows
#: (``topic_theme_clusters`` is the groupings import's; ``topic_similarity`` is not imported).
ENRICHERS = [
    "grounding_rate",
    "guest_coappearance",
    "person_web",
    "temporal_velocity",
    "topic_consensus",
    "topic_cooccurrence_corpus",
]
_ENVELOPE_KEYS = ("enricher_id", "enricher_version", "status", "data")
#: Elements the import refuses, as no entity row has their id: the fixture's three unresolved
#: diarization voices, which no KG or GI file names as a node. Served from rows they are not in
#: the envelope; the file holds them.
REFUSED = {
    "person_web": (
        "persons",
        "person_id",
        {"person:speaker-01", "person:speaker-02", "person:speaker-03"},
    )
}


def _instant(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _differences(path: str, a: Any, b: Any, out: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            where = f"{path}.{k}"
            if k not in a:
                out.append(f"only in the file: {where}")
            elif k not in b:
                out.append(f"only in the rows: {where}")
            else:
                _differences(where, a[k], b[k], out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(f"{path}[{i}]", x, y, out)
    elif isinstance(a, list) and isinstance(b, list):
        ka, kb = [json.dumps(x, sort_keys=True) for x in a], [
            json.dumps(y, sort_keys=True) for y in b
        ]
        out.append(f"length {path}: rows {len(a)} file {len(b)}")
        out.extend(f"only in the file: {path} {x[:120]}" for x in kb if x not in ka)
        out.extend(f"only in the rows: {path} {x[:120]}" for x in ka if x not in kb)
    elif a != b:
        out.append(f"differs {path}: rows {json.dumps(a)[:80]} file {json.dumps(b)[:80]}")


@pytest.fixture(scope="module")
def rebuilt() -> Dict[str, Any]:
    from sqlalchemy import select

    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.enrichment_envelopes import corpus_envelope
    from podcast_scraper.db.schema import entities
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(ENV_SERVED_FROM_ROWS, "1")
        with corpus_rows_settled(), read_connection(corpus_ro_engine()) as conn:
            built: Dict[str, Any] = {e: corpus_envelope(conn, e) for e in ENRICHERS}
            refused = sorted(i for _, _, ids in REFUSED.values() for i in ids)
            built["_entity_rows_of_refused"] = (
                conn.execute(
                    select(entities.c.natural_id).where(entities.c.natural_id.in_(refused))
                )
                .scalars()
                .all()
            )
    return built


@pytest.mark.parametrize("enricher_id", ENRICHERS)
def test_a_corpus_envelope_from_rows_is_its_file(rebuilt: Dict[str, Any], enricher_id: str) -> None:
    path = Path(APP_VALIDATION_CORPUS) / "enrichments" / f"{enricher_id}.json"
    file_env = json.loads(path.read_text(encoding="utf-8"))
    rows_env = rebuilt[enricher_id]
    assert rows_env is not None, f"{enricher_id} has no published build"
    assert _instant(rows_env["computed_at"]) == _instant(file_env["computed_at"])
    if enricher_id in REFUSED:
        listed, key, ids = REFUSED[enricher_id]
        assert rebuilt["_entity_rows_of_refused"] == []
        kept = [r for r in file_env["data"][listed] if r[key] not in ids]
        assert len(kept) == len(file_env["data"][listed]) - len(ids)
        file_env["data"][listed] = kept
    out: List[str] = []
    _differences(
        "",
        {k: rows_env[k] for k in _ENVELOPE_KEYS},
        {k: file_env[k] for k in _ENVELOPE_KEYS},
        out,
    )
    assert out == []
