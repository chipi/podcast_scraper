"""An item's KG artifact rebuilt from rows, against its file, over the whole app-validation corpus.

First a measurement (database, 2026-11-30): every difference between the file and the rebuild,
by kind, so what the rows do not keep is listed before the viewer graph and the corpus graph read
the rebuild.
"""

from __future__ import annotations

import collections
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


def _kg_differences(file_kg: Dict[str, Any], rows_kg: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    top = {k: v for k, v in file_kg.items() if k not in ("nodes", "edges")}
    _differences("", top, {k: v for k, v in rows_kg.items() if k not in ("nodes", "edges")}, out)
    f_nodes, r_nodes = file_kg.get("nodes") or [], rows_kg.get("nodes") or []
    if [n.get("id") for n in f_nodes] != [n.get("id") for n in r_nodes]:
        out.append("differs nodes order or ids")
    by_id = {n.get("id"): n for n in r_nodes}
    for n in f_nodes:
        r = by_id.get(n.get("id"))
        if r is None:
            out.append(f"missing node of type {n.get('type')}")
            continue
        _differences(f"node[{n.get('type')}]", n, r, out)
    f_edges = {json.dumps(e, sort_keys=True) for e in file_kg.get("edges") or []}
    r_edges = {json.dumps(e, sort_keys=True) for e in rows_kg.get("edges") or []}
    for e in sorted(f_edges - r_edges):
        out.append(f"missing edge {json.loads(e).get('type')}")
    for e in sorted(r_edges - f_edges):
        out.append(f"extra edge {json.loads(e).get('type')}")
    if [json.dumps(e, sort_keys=True) for e in file_kg.get("edges") or []] != [
        json.dumps(e, sort_keys=True) for e in rows_kg.get("edges") or []
    ] and f_edges == r_edges:
        out.append("differs edge order")
    return out


def test_measure_every_items_kg_from_rows_against_its_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db.artifacts_from_rows import kg_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from tests._corpus_rows import corpus_rows_settled

    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    with corpus_rows_settled():
        rows = [r for r in catalog_cache.cached_catalog(tmp_path / "none") if r.kg_relative_path]
    counts: collections.Counter = collections.Counter()
    examples: Dict[str, str] = {}
    compared = 0
    with read_connection(corpus_ro_engine()) as conn:
        for r in rows:
            file_path = APP_VALIDATION_CORPUS / r.kg_relative_path
            if not file_path.is_file() or r.item_id is None:
                continue
            file_kg = json.loads(file_path.read_text(encoding="utf-8"))
            rebuilt = kg_from_rows(conn, r.item_id)
            compared += 1
            if rebuilt is None:
                counts["no rebuild"] += 1
                continue
            for d in set(_kg_differences(file_kg, rebuilt)):
                counts[d] += 1
                examples.setdefault(d, r.kg_relative_path)
    report = [f"compared {compared} KG files"] + [
        f"{n:4d}  {d}   e.g. {examples.get(d, '')}" for d, n in counts.most_common()
    ]
    print("\n".join(report))
    assert compared > 0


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
