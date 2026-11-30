"""An item's KG artifact rebuilt from rows, against its file, over the whole app-validation corpus,
and the corpus graph built from it.

Not rebuilt, as nothing served reads them (database, 2026-11-30): the ``extraction`` block and the
edges' order. The fixture's KG files predate the writer's shape (``kg/v3.py``): they hold no
Source node, no HAS_ITEM edge and no edge ``properties``, and ``published_at`` with no offset
(stored as UTC). Those are taken off the rebuild before comparing; nothing else may differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]


def _differences(path: str, a: Any, b: Any, out: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            where = f"{path}.{k}" if path else k
            if k not in b:
                out.append(f"missing {where}")
            elif k not in a:
                out.append(f"extra {where}")
            else:
                _differences(where, a[k], b[k], out)
    elif a != b:
        out.append(f"differs {path}")


def _as_fixture_shape(rows_kg: Dict[str, Any]) -> Dict[str, Any]:
    """The rebuild with what the fixture's older shape lacks taken off (see the module doc)."""
    out = json.loads(json.dumps(rows_kg))
    out["nodes"] = [n for n in out["nodes"] if n["type"] != "Source"]
    out["edges"] = [e for e in out["edges"] if e["type"] != "HAS_ITEM"]
    for e in out["edges"]:
        if not e.get("properties"):
            e.pop("properties", None)
    for n in out["nodes"]:
        props = n["properties"]
        if n["type"] == "ContentItem" and props.get("published_at", "").endswith("+00:00"):
            props["published_at"] = props["published_at"][: -len("+00:00")]
    return out


def test_every_items_kg_from_rows_is_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [r for r in catalog_cache.cached_catalog(tmp_path / "none") if r.kg_relative_path]
    with read_connection(corpus_ro_engine()) as conn:
        built = kg_artifacts_from_rows(conn, [r.item_id for r in rows if r.item_id is not None])
    assert len(rows) == len(built) == 55
    differ = []
    for r in rows:
        file_kg = json.loads((APP_VALIDATION_CORPUS / r.kg_relative_path).read_text("utf-8"))
        file_kg.pop("extraction")
        rebuilt = _as_fixture_shape(built[r.item_id])
        key = lambda e: json.dumps(e, sort_keys=True)  # noqa: E731 - edge order is not kept
        file_kg["edges"] = sorted(file_kg["edges"], key=key)
        rebuilt["edges"] = sorted(rebuilt["edges"], key=key)
        if rebuilt != file_kg:
            differ.append(r.kg_relative_path)
    assert differ == []


def _graph_state(graph: Any) -> Dict[str, Any]:
    return {
        "nodes": {nid: (n.type, n.payload, sorted(n.layers)) for nid, n in graph._nodes.items()},
        "typed": {nid: sorted(set(adj)) for nid, adj in graph._typed_adj.items()},
    }


def test_the_corpus_graph_from_rows_is_the_graph_from_the_files_with_the_corpus_dir_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconciled as the relational routes build it. The fixture's KG files predate the writer's
    shape (kg/v3.py): they have no Source node, so the rows' graph has, beyond the files', each
    show's source node and its HAS_ITEM (read as HAS_EPISODE) edges, and an episode's ``published_at`` carries its UTC
    offset (and its read-view copy ``publish_date``). Everything else is equal."""
    from podcast_scraper.search.corpus_graph import CorpusGraph
    from tests._corpus_rows import corpus_rows_settled

    missing = tmp_path / "no-corpus-here"
    monkeypatch.delenv(ENV_SERVED_FROM_ROWS, raising=False)
    files = _graph_state(CorpusGraph.build(APP_VALIDATION_CORPUS, reconcile_hosts=True))
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = _graph_state(CorpusGraph.build(missing, reconcile_hosts=True))
    assert not missing.exists()

    sources = {nid for nid, n in rows["nodes"].items() if n[0] == "podcast"}
    assert sources and not sources & set(files["nodes"])
    for nid in sources:
        rows["nodes"].pop(nid)
        rows["typed"].pop(nid, None)
    for nid, adj in rows["typed"].items():
        # The read view names HAS_ITEM as KG 2's HAS_EPISODE (kg/read_view.py).
        rows["typed"][nid] = [(n, t) for n, t in adj if not (t == "HAS_EPISODE" and n in sources)]
    rows["typed"] = {k: v for k, v in rows["typed"].items() if v}
    for state in (files, rows):
        for nid, (ntype, payload, _layers) in state["nodes"].items():
            if ntype == "episode":
                payload.pop("published_at", None)
                payload.pop("publish_date", None)
    differ = [
        (part, key, files[part].get(key), rows[part].get(key))
        for part in ("nodes", "typed")
        for key in sorted(set(files[part]) | set(rows[part]))
        if files[part].get(key) != rows[part].get(key)
    ]
    assert differ[:3] == [] and not differ
