"""Test support: a :class:`CorpusGraph` built over artifact files, as the removed
``CorpusGraph.build`` built it (KG first, then the GI hook's layers), for the tests of the graph's
own logic (ingest, identity map, host reconciliation). Nothing served is built this way."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Tuple

from podcast_scraper import read_hooks
from podcast_scraper.grounded_insights_view import gi_read_view
from podcast_scraper.kg.corpus import (
    iter_kg_artifacts,
    newest_run_artifact_paths,
    scan_kg_artifact_paths,
)
from podcast_scraper.search.corpus_graph import CorpusGraph


def graph_of(
    kg: Iterable[Dict[str, Any]],
    corpus_dir: Path | str,
    *,
    derive_speaker_links: bool = False,
    reconcile_hosts: bool = False,
    identity_map: Optional[Dict[str, str]] = None,
    people: Optional[Any] = None,
    topic_spellings: Optional[Mapping[str, Tuple[str, str]]] = None,
    gi: Optional[Iterable[Tuple[str, Dict[str, Any]]]] = None,
) -> CorpusGraph:
    """The graph of these KG artifacts, then the GI layers (``gi``, else the hook's over
    ``corpus_dir``, which served from rows reads rows)."""
    graph = CorpusGraph(identity_map=identity_map, people=people)
    for data in kg:
        graph._ingest(data, "kg")
    layers = gi if gi is not None else read_hooks.graph_artifacts(Path(corpus_dir), validate=False)
    for source, data in layers:
        graph._ingest(gi_read_view(data) if gi is not None and source == "gi" else data, source)
    if derive_speaker_links:
        graph._derive_speaker_links()
    if reconcile_hosts:
        graph._reconcile_feed_hosts()
    graph._spell_topics(topic_spellings or {})
    graph._spell_people()
    return graph


def build_corpus_graph(corpus_dir: Path | str, **kwargs: Any) -> CorpusGraph:
    """:func:`graph_of` the KG files under ``corpus_dir`` (the newest run's per episode), then its
    ``*.gi.json`` files unless ``gi`` is given."""
    root = Path(corpus_dir)
    paths = newest_run_artifact_paths(root, scan_kg_artifact_paths(root), ".kg.json")
    if "gi" not in kwargs:
        kwargs["gi"] = [("gi", json.loads(p.read_text())) for p in sorted(root.rglob("*.gi.json"))]
    return graph_of((data for _p, data in iter_kg_artifacts(paths, validate=False)), root, **kwargs)


def served_episodes_kg(root: Path | str) -> Iterator[Dict[str, Any]]:
    """The public catalog's items' KG, rebuilt from rows, as the removed whole-corpus builder
    read them."""
    from podcast_scraper.db.artifacts_from_rows import kg_artifacts_from_rows
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.viewer import Viewer
    from podcast_scraper.server.catalog_cache import cached_catalog

    ids = [
        r.item_id for r in cached_catalog(Path(root), viewer=Viewer.PUBLIC) if r.item_id is not None
    ]
    with read_connection(corpus_ro_engine()) as conn:
        built = kg_artifacts_from_rows(conn, ids)
    yield from (built[i] for i in ids if i in built)


def build_rows_corpus_graph(root: Path | str, **kwargs: Any) -> CorpusGraph:
    """:func:`graph_of` the served episodes' KG and the rows' topic spellings."""
    from podcast_scraper.search.corpus_graph import _topic_spellings_from_rows

    kwargs.setdefault("topic_spellings", _topic_spellings_from_rows())
    return graph_of(served_episodes_kg(root), root, **kwargs)
