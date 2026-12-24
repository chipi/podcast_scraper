"""File-based KG corpus: scan artifacts, roll-ups, co-occurrence, export bundles."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from podcast_scraper.kg.as_v3 import kg_as_v3
from podcast_scraper.kg.read_view import kg_read_view
from podcast_scraper.utils.corpus_walk import corpus_rglob
from podcast_scraper.utils.log_redaction import format_exception_for_log

from .io import read_artifact

logger = logging.getLogger(__name__)


def _kg_entity_kind_display(props: Dict[str, Any]) -> str:
    """Map ``kind`` or legacy ``entity_kind`` to person|organization."""
    k = props.get("kind")
    if k == "org":
        return "organization"
    if k == "person":
        return "person"
    ek = props.get("entity_kind")
    if isinstance(ek, str) and ek.strip():
        return ek.strip()
    return "person"


EXIT_SUCCESS = 0
EXIT_INVALID_ARGS = 2
EXIT_NO_ARTIFACTS = 3
EXIT_VALIDATION_FAILED = 1


def scan_kg_artifact_paths(output_dir: Path, *, include_sources: bool = False) -> List[Path]:
    """List all .kg.json paths under output_dir (metadata/*.kg.json and rglob); other content
    types' (under ``sources/``) only with *include_sources*."""
    out = Path(output_dir)
    if not out.is_dir():
        return []
    paths: List[Path] = []
    metadata_dir = out / "metadata"
    if metadata_dir.is_dir():
        paths.extend(metadata_dir.glob("*.kg.json"))
    for p in corpus_rglob(out, "*.kg.json", include_sources=include_sources):
        if p not in paths:
            paths.append(p)
    return sorted(set(paths))


def newest_run_artifact_paths(output_dir: Path, paths: List[Path], suffix: str) -> List[Path]:
    """Filter *paths* to the newest run per episode, using the CATALOG's membership rule.

    THE CATALOG AND THE GRAPH DISAGREED ABOUT WHAT THE CORPUS IS. ``dedupe_metadata_paths_newest_
    run_per_episode`` picks one winner per ``(feed_id, episode_id)`` across runs, and every
    catalog-facing surface uses it — but the graph builders walked ``rglob`` and read every run.
    Measured on the production snapshot: of 2,257 ``*.kg.json``, **310 (13.7%) belong to a
    superseded run**, so a reprocessed episode's OLD roster and OLD roles still shaped the
    corpus-wide entity id map and the relational graph the API serves.

    That matters most right after a repair: ``relabel_only`` writes a NEW run, and the stale run it
    supersedes kept voting on who a person is.

    MIGRATIONS DELIBERATELY DO NOT USE THIS. A migration repairs artifacts on disk; repairing a
    superseded one is wasted work, not a wrong answer, and skipping it would leave an artifact
    unrepaired if a later change ever promoted it back into the served set. Read-time projections
    are the opposite: reading a superseded artifact is itself the defect.

    Falls back to the unfiltered list if the rule cannot be applied, because serving a duplicate is
    better than serving nothing.
    """
    try:
        from ..search.corpus_scope import dedupe_metadata_paths_newest_run_per_episode
    except ImportError:  # pragma: no cover - defensive
        return paths
    by_metadata = {Path(str(p)[: -len(suffix)] + ".metadata.json"): p for p in paths}
    present = [m for m in by_metadata if m.is_file()]
    if not present:
        return paths
    try:
        kept = set(dedupe_metadata_paths_newest_run_per_episode(Path(output_dir), present))
    except Exception:  # noqa: BLE001 - a membership rule that fails must not empty the graph
        return paths
    # An artifact with no metadata sibling has no cross-run identity to reconcile: keep it.
    return [
        p for m, p in by_metadata.items() if m not in by_metadata or m not in present or m in kept
    ]


def collect_kg_paths_from_inputs(paths: List[Path]) -> List[Path]:
    """Expand files and directories to a list of .kg.json paths."""
    result: List[Path] = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"Path does not exist: {p}")
        if p.is_file():
            if not p.name.endswith(".kg.json"):
                raise ValueError(f"Not a .kg.json file: {p}")
            result.append(p)
            continue
        for child in corpus_rglob(p, "*.kg.json"):
            result.append(child)
    return sorted(set(result))


def iter_kg_artifacts(
    paths: List[Path],
    *,
    validate: bool = False,
    strict: bool = False,
) -> Iterator[Tuple[Path, Dict[str, Any]]]:
    """Each artifact read as KG 3.0 (:func:`kg_as_v3`), one at a time; invalid ones skipped with a
    warning when not strict.

    A corpus-wide build (the entity registry, the corpus graph) holds only the artifact it is
    reading: the list form kept every artifact of the corpus in memory at once (1.4 GB of Python
    heap on a prod snapshot, 2026-11-08), and the allocator kept most of it after the build.
    """
    for path in paths:
        yield from _load([path], kg_as_v3, validate=validate, strict=strict)


def kg_item_key(kg: Any) -> str:
    """The key a KG's evidence is filed under: its ``episode_id`` (KG 2.x, a podcast episode), else
    its ``item_id`` (KG 3.0, any type), else ``""``. Entity candidates and the identity guards'
    evidence both use it, so the episodes two people share are found for every type."""
    if not isinstance(kg, dict):
        return ""
    return str(kg.get("episode_id") or kg.get("item_id") or "")


def load_kg_artifacts(
    paths: List[Path],
    *,
    validate: bool = False,
    strict: bool = False,
) -> List[Tuple[Path, Dict[str, Any]]]:
    """Load artifacts from paths in KG 2.x names (:func:`kg_read_view`); skip invalid with warning
    when not strict. The extension's entity reader reads this form until it moves to KG 3.0 (batch
    4 item 70, step 2); this repo's readers use :func:`iter_kg_artifacts`."""
    return _load(paths, kg_read_view, validate=validate, strict=strict)


def _load(
    paths: List[Path],
    view: Callable[[Dict[str, Any]], Dict[str, Any]],
    *,
    validate: bool,
    strict: bool,
) -> List[Tuple[Path, Dict[str, Any]]]:
    out: List[Tuple[Path, Dict[str, Any]]] = []
    for path in paths:
        try:
            data = view(read_artifact(path, validate=validate, strict=strict))
            out.append((path, data))
        except Exception as e:
            if strict:
                raise
            logger.warning(
                "Skip invalid KG artifact %s: %s",
                path,
                format_exception_for_log(e),
            )
    return out


def inspect_summary(
    artifact: Dict[str, Any], *, artifact_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Build a JSON-serializable summary for kg inspect."""
    nodes = artifact.get("nodes") or []
    edges = artifact.get("edges") or []
    by_type: Dict[str, int] = defaultdict(int)
    for n in nodes:
        t = str(n.get("type", "?"))
        by_type[t] += 1
    topics: List[Dict[str, Any]] = []
    entities: List[Dict[str, Any]] = []
    ep_title = None
    for n in nodes:
        nt = n.get("type")
        props = n.get("properties") or {}
        if nt == "Topic":
            td = props.get("description")
            trow: Dict[str, Any] = {
                "id": str(n.get("id", "")),
                "label": str(props.get("label", "")),
                "slug": str(props.get("slug", "")),
            }
            if isinstance(td, str) and td.strip():
                trow["description"] = td.strip()
            topics.append(trow)
        elif nt in ("Entity", "Person", "Organization", "Object"):
            # RFC-097: v1.x Entity + v2.0 Person/Organization roll up together.
            ed = props.get("description")
            if nt == "Person":
                ek_disp: Optional[str] = "person"
            elif nt == "Organization":
                ek_disp = "organization"
            elif nt == "Object":
                # v2.1 (#2057). Without this branch an Object fell to the person default below
                # and the rollup keyed it as `person:{name}` — re-creating, one layer down, the
                # "everything is a person" bug the Object type exists to end.
                ek_disp = "object"
            else:
                ek_disp = _kg_entity_kind_display(props)
            erow: Dict[str, Any] = {
                "id": str(n.get("id", "")),
                "name": str(props.get("name", "")),
                "entity_kind": ek_disp,
                "role": props.get("role"),
            }
            if isinstance(ed, str) and ed.strip():
                erow["description"] = ed.strip()
            entities.append(erow)
        elif nt == "ContentItem":
            ep_title = props.get("title")
    ext = artifact.get("extraction") or {}
    summary = {
        "episode_id": artifact.get("item_id"),
        "schema_version": artifact.get("schema_version"),
        "extraction": ext,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes_by_type": dict(by_type),
        "topics": topics,
        "entities": entities,
        "episode_title": ep_title,
    }
    if artifact_path is not None:
        summary["artifact_path"] = str(artifact_path)
    return summary


def build_embedding_document_for_kg_node(
    node: Dict[str, Any],
    *,
    episode_titles: Optional[List[str]] = None,
) -> str:
    """Build one text block for embedding a KG Topic or Entity (GitHub #487).

    For future corpus-scale KG embedding / semantic search. Only ``Topic`` and
    ``Entity`` nodes return non-empty text; other types return "".

    Args:
        node: One KG node dict (``type``, ``properties``).
        episode_titles: Optional episode titles to append as weak context.

    Returns:
        Text suitable for ``encode()`` or a vector index.
    """
    nt = node.get("type")
    _pr = node.get("properties")
    props: Dict[str, Any] = _pr if isinstance(_pr, dict) else {}
    parts: List[str] = []
    if nt == "Topic":
        lab = props.get("label")
        if lab:
            parts.append(str(lab).strip())
        desc = props.get("description")
        if isinstance(desc, str) and desc.strip():
            parts.append(desc.strip())
    elif nt in ("Entity", "Person", "Organization", "Object"):
        # RFC-097: v1.x Entity + v2.0 Person/Organization embed the same fields.
        name = props.get("name")
        if name:
            parts.append(str(name).strip())
        label = props.get("label")
        if label and str(label).strip() != str(name or "").strip():
            parts.append(str(label).strip())
        if nt == "Person":
            ek_disp2: Optional[str] = "person"
        elif nt == "Organization":
            ek_disp2 = "organization"
        else:
            ek_disp2 = _kg_entity_kind_display(props)
        if ek_disp2:
            parts.append(f"kind:{ek_disp2}")
        role = props.get("role")
        if role:
            parts.append(f"role:{role}")
        ed = props.get("description")
        if isinstance(ed, str) and ed.strip():
            parts.append(ed.strip())
    else:
        return ""
    if episode_titles:
        for t in episode_titles:
            ts = str(t).strip()
            if ts:
                parts.append(f"episode:{ts}")
    return "\n".join(p for p in parts if p).strip()


def entity_rollup(
    loaded: List[Tuple[Path, Dict[str, Any]]],
    *,
    min_episodes: int = 1,
    output_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Aggregate Entity nodes across episodes."""
    # key -> {display, entity_kind, episode_ids set, paths, mention_count}
    agg: Dict[str, Dict[str, Any]] = {}
    for path, art in loaded:
        epi = art.get("item_id") or ""
        ep_node = next((n for n in art.get("nodes", []) if n.get("type") == "ContentItem"), None)
        ep_title = None
        if ep_node:
            ep_title = (ep_node.get("properties") or {}).get("title")
        rel_path = str(path)
        if output_dir:
            try:
                rel_path = str(path.relative_to(output_dir))
            except ValueError:
                pass
        edges = art.get("edges") or []
        for n in art.get("nodes", []):
            nt = n.get("type")
            # RFC-097: rollup covers v1.x Entity + v2.0 Person/Organization.
            if nt not in ("Entity", "Person", "Organization", "Object"):
                continue
            props = n.get("properties") or {}
            name = str(props.get("name", "")).strip()
            if not name:
                continue
            if nt == "Person":
                kind: Optional[str] = "person"
            elif nt == "Organization":
                kind = "organization"
            else:
                kind = _kg_entity_kind_display(props)
            key = f"{kind}:{name.lower()}"
            if key not in agg:
                agg[key] = {
                    "key": key,
                    "name": name,
                    "entity_kind": kind,
                    "episode_ids": set(),
                    "episodes": [],
                    "mention_count": 0,
                }
            bucket = agg[key]
            bucket["mention_count"] += sum(
                1 for e in edges if e.get("from") == n.get("id") and e.get("type") == "MENTIONS"
            )
            if epi and epi not in bucket["episode_ids"]:
                bucket["episode_ids"].add(epi)
                bucket["episodes"].append(
                    {
                        "episode_id": epi,
                        "title": ep_title or "",
                        "artifact_path": rel_path,
                    }
                )
    rows: List[Dict[str, Any]] = []
    for _k, b in sorted(agg.items(), key=lambda x: (-len(x[1]["episode_ids"]), x[1]["name"])):
        if len(b["episode_ids"]) < min_episodes:
            continue
        rows.append(
            {
                "entity_kind": b["entity_kind"],
                "name": b["name"],
                "episode_count": len(b["episode_ids"]),
                "mention_count": b["mention_count"],
                "episodes": b["episodes"],
            }
        )
    return rows


def topic_cooccurrence(
    loaded: List[Tuple[Path, Dict[str, Any]]],
    *,
    min_support: int = 1,
) -> List[Dict[str, Any]]:
    """Count Topic–Topic pairs that appear in the same episode (unordered pairs)."""
    pair_count: Dict[Tuple[str, str], int] = defaultdict(int)
    pair_meta: Dict[Tuple[str, str], Tuple[str, str]] = {}

    for _path, art in loaded:
        topics = [n for n in art.get("nodes", []) if n.get("type") == "Topic"]
        ids = [str(t.get("id", "")) for t in topics if t.get("id")]
        labels: Dict[str, str] = {}
        for t in topics:
            tid = str(t.get("id", ""))
            props = t.get("properties") or {}
            labels[tid] = str(props.get("label", tid))
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = sorted((ids[i], ids[j]))
                key = (a, b)
                pair_count[key] += 1
                pair_meta[key] = (labels.get(a, a), labels.get(b, b))

    out: List[Dict[str, Any]] = []
    for (a, b), cnt in sorted(pair_count.items(), key=lambda x: -x[1]):
        if cnt < min_support:
            continue
        la, lb = pair_meta[(a, b)]
        out.append(
            {
                "topic_a_id": a,
                "topic_b_id": b,
                "topic_a_label": la,
                "topic_b_label": lb,
                "episode_count": cnt,
            }
        )
    return out


def export_ndjson(
    loaded: List[Tuple[Path, Dict[str, Any]]],
    *,
    output_dir: Optional[Path],
    stream_write: Callable[[str], None],
) -> None:
    """Write one JSON object per line; each includes _artifact_path."""
    for path, art in loaded:
        row = dict(art)
        rel = str(path)
        if output_dir:
            try:
                rel = str(path.relative_to(output_dir))
            except ValueError:
                pass
        row["_artifact_path"] = rel
        stream_write(json.dumps(row, ensure_ascii=False) + "\n")


def export_merged_json(
    loaded: List[Tuple[Path, Dict[str, Any]]],
    *,
    output_dir: Optional[Path],
) -> Dict[str, Any]:
    """Single JSON document with all artifacts (corpus bundle)."""
    artifacts: List[Dict[str, Any]] = []
    for path, art in loaded:
        copy = dict(art)
        rel = str(path)
        if output_dir:
            try:
                rel = str(path.relative_to(output_dir))
            except ValueError:
                pass
        copy["_artifact_path"] = rel
        artifacts.append(copy)
    total_nodes = sum(len(a.get("nodes") or []) for _, a in loaded)
    total_edges = sum(len(a.get("edges") or []) for _, a in loaded)
    return {
        "export_kind": "kg_corpus_bundle",
        "schema_version": "1.0",
        "artifact_count": len(artifacts),
        "node_count_total": total_nodes,
        "edge_count_total": total_edges,
        "artifacts": artifacts,
    }
