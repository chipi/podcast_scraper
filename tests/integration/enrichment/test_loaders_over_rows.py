"""The nightly's inputs over rows (plan row 24, item 7): the bundles come from the served items and
carry their ids, and each loader gives, from rows, what each enricher reads from the files.

What an enricher reads is listed per enricher below (public's ``topic_cooccurrence_corpus``,
Common's eleven), from its source on 2026-12-02. Each list is a projection of a loaded document;
the files' projection and the rows' must be equal on every item of the app fixture. A key no
enricher reads is not compared: the rows documents do not rebuild what nothing reads.

Not compared here: the GI reads. Public's import writes no insight rows (the GI import is Common's
``artifact_rows`` hook, ``importers/corpus_items.py``), so the fixture's GI from rows is empty in
this repo's tests; the GI half runs where that import does.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest

from podcast_scraper.db.settings import ENV_SERVED_FROM_ROWS
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.enrichment.enrichers import _loaders as L
from podcast_scraper.enrichment.paths import discover_episode_bundles
from podcast_scraper.enrichment.protocol import EpisodeArtifactBundle
from podcast_scraper.server import catalog_cache
from tests.integration.conftest import APP_VALIDATION_CORPUS

pytestmark = [pytest.mark.integration, pytest.mark.app]

Doc = Dict[str, Any]


def _pairs(nodes: List[Doc], *keys: str) -> List[Tuple[Any, ...]]:
    return sorted((n.get("id"), *((n.get("properties") or {}).get(k) for k in keys)) for n in nodes)


def _ends(doc: Doc, edge_type: str) -> List[Tuple[Any, Any]]:
    return sorted((e.get("from"), e.get("to")) for e in L.edges_of_type(doc, edge_type))


def _person_ids(doc: Doc) -> List[Any]:
    """person_web's ``_corpus_entity_ids``, as it uses them: whether a known person's id is still
    carried by any node or identity (a rows KG's Source node is no person)."""
    ids = {n.get("id") for n in doc.get("nodes") or [] if isinstance(n, dict)}
    ids |= {i.get("id") for i in doc.get("identities") or [] if isinstance(i, dict)}
    return sorted(i for i in ids if isinstance(i, str) and i.startswith("person:"))


def _span(props: Doc) -> Tuple[Any, Any]:
    """Common's ``stages.gi.fields._span``: 4.0's ``start_ms``/``end_ms``, else 3.1's pair."""
    if props.get("start_ms") is not None and props.get("end_ms") is not None:
        return props["start_ms"], props["end_ms"]
    start, end = props.get("timestamp_start_ms"), props.get("timestamp_end_ms")
    if start is not None and end is not None and end > start:
        return start, end
    return None, None


def _instant(raw: Any) -> Any:
    """A date as its readers use it: an instant, no offset being UTC (temporal_velocity's and
    storyline_history's parse). The rows keep the instant, not the string the file wrote."""
    if not raw:
        return None
    moment = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).timestamp()


def _topics(kg: Doc) -> Doc:
    kept, dropped = L.partition_topic_nodes(kg)
    return {
        "kept": sorted((n.get("id"), L.node_label(n)) for n in kept),
        "dropped": sorted(n.get("id") for n in dropped),
    }


#: Enricher -> loader -> what it reads of the loaded document.
READS: Dict[str, Dict[str, Callable[[Doc], Any]]] = {
    "topic_cooccurrence_corpus": {"kg": _topics},
    "topic_theme_clusters": {"kg": _topics},
    "topic_similarity": {"kg": _topics},
    "news_connection": {"kg": lambda kg: [i for i, _label in _topics(kg)["kept"]]},
    "temporal_velocity": {"kg": lambda kg: (_instant(L.publish_date(kg)), _topics(kg))},
    "org_web": {"kg": lambda kg: _pairs(L.nodes_of_type(kg, "Organization"), "name")},
    "grounding_rate": {"gi": lambda gi: _pairs(L.nodes_of_type(gi, "Insight"), "grounded")},
    "guest_coappearance": {
        "gi": lambda gi: (_pairs(L.nodes_of_type(gi, "Person"), "name"), _ends(gi, "SPOKEN_BY"))
    },
    "insight_density": {
        "gi": lambda gi: (
            sorted(
                (n.get("id"), L.is_surfaceable_insight(n)) for n in L.nodes_of_type(gi, "Insight")
            ),
            sorted(
                (n.get("id"), _span(n.get("properties") or {}))
                for n in L.nodes_of_type(gi, "Quote")
            ),
            _ends(gi, "SUPPORTED_BY"),
        ),
        "metadata": L.episode_duration_seconds,
    },
    "insight_sentiment": {
        "gi": lambda gi: sorted(
            (n.get("id"), (n.get("properties") or {}).get("text"), L.is_surfaceable_insight(n))
            for n in L.nodes_of_type(gi, "Insight")
        )
    },
    "topic_consensus": {
        "gi": lambda gi: (
            _pairs(L.nodes_of_type(gi, "Insight"), "text"),
            _pairs(L.nodes_of_type(gi, "Person"), "name"),
            _ends(gi, "SPOKEN_BY"),
            _ends(gi, "SUPPORTED_BY"),
            _ends(gi, "ABOUT"),
        )
    },
    "person_web": {
        "gi": _person_ids,
        "kg": _person_ids,
        "bridge": _person_ids,
        "gi_people": lambda gi: _pairs(L.nodes_of_type(gi, "Person"), "name"),
    },
    # The fixture's bridges name topics only, so person_web's projection of them is empty: the
    # bridge is also compared whole, as its sidecar row holds the file whole.
    "(the bridge whole)": {"bridge": lambda bridge: bridge},
    # Common's storyline_history reads the published date off the metadata file itself today.
    "storyline_history": {
        "metadata": lambda meta: _instant((meta.get("episode") or {}).get("published_date"))
    },
}

_LOADERS: Dict[str, Callable[[EpisodeArtifactBundle], Doc]] = {
    "kg": L.load_kg,
    "gi": L.load_gi,
    "gi_people": L.load_gi,
    "bridge": L.load_bridge,
    "metadata": L.load_metadata,
}


def _read(bundles: List[EpisodeArtifactBundle]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for b in bundles:
        docs = {name: load(b) for name, load in _LOADERS.items()}
        out[b.episode_id] = {
            f"{enricher}.{loader}": project(docs[loader])
            for enricher, reads in READS.items()
            for loader, project in reads.items()
        }
    return out


def _bundles_from_the_fixtures_files(root: Path) -> List[EpisodeArtifactBundle]:
    """The fixture's bundles as its files give them: each served metadata document
    (``corpus_scope.discover_metadata_files``), its sibling KG, GI and bridge files where they
    exist, and the episode id its metadata names (``episode.guid``, ``episode.episode_id``, then
    the file's stem)."""
    from podcast_scraper.search.corpus_scope import discover_metadata_files

    bundles: List[EpisodeArtifactBundle] = []
    for meta_path in discover_metadata_files(root):
        stem = meta_path.name[: -len(".metadata.json")]
        siblings = {
            kind: meta_path.parent / f"{stem}.{kind}.json" for kind in ("gi", "kg", "bridge")
        }
        episode = json.loads(meta_path.read_text(encoding="utf-8")).get("episode") or {}
        bundles.append(
            EpisodeArtifactBundle(
                metadata_path=meta_path,
                gi_path=siblings["gi"] if siblings["gi"].is_file() else None,
                kg_path=siblings["kg"] if siblings["kg"].is_file() else None,
                bridge_path=siblings["bridge"] if siblings["bridge"].is_file() else None,
                episode_id=str(episode.get("guid") or episode.get("episode_id") or stem),
                stem=stem,
            )
        )
    return bundles


@pytest.fixture
def both(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """The fixture's bundles from its files, then from its rows with a corpus dir holding none of
    its files."""
    from tests._corpus_rows import corpus_rows_settled

    files = _bundles_from_the_fixtures_files(APP_VALIDATION_CORPUS)
    catalog_cache.cached_catalog(APP_VALIDATION_CORPUS, viewer=Viewer.ADMIN)
    monkeypatch.setenv(ENV_SERVED_FROM_ROWS, "1")
    empty = tmp_path / "corpus"
    empty.mkdir()
    with corpus_rows_settled():
        rows = discover_episode_bundles(empty, viewer=Viewer.ADMIN)
    return files, rows, empty


def test_the_bundles_from_rows_are_the_served_items_and_carry_ids_not_inputs(both) -> None:  # type: ignore[no-untyped-def]
    files, rows, empty = both
    assert sorted(b.episode_id for b in rows) == sorted(b.episode_id for b in files)
    by_id = {b.episode_id: b for b in files}
    for b in rows:
        assert isinstance(b.item_id, int)
        assert b.gi_path is b.kg_path is b.bridge_path is None
        # Where its outputs go: the same place under the corpus dir as the files run's.
        f = by_id[b.episode_id]
        assert b.stem == f.stem
        assert b.metadata_path == empty / f.metadata_path.relative_to(APP_VALIDATION_CORPUS)


#: The loaders the fixture comparison covers (the module doc says why GI is not one).
COMPARED = ("kg", "bridge", "metadata")


def test_each_loader_gives_from_rows_what_each_enricher_reads_from_the_fixtures_files(both) -> None:  # type: ignore[no-untyped-def]
    files, rows, _empty = both
    want, got = _read(files), _read(rows)
    assert set(want) == set(got)
    compared = [
        f"{enricher}.{loader}"
        for enricher, reads in READS.items()
        for loader in reads
        if loader in COMPARED
    ]
    differ = sorted(
        f"{eid} {key}" for eid in want for key in compared if want[eid][key] != got[eid][key]
    )
    assert differ == []
    # Not vacuous: each compared loader read something from the files.
    for loader in COMPARED:
        keys = [k for k in compared if k.endswith(f".{loader}")]
        assert any(want[eid][k] for eid in want for k in keys), loader
