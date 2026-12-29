"""Multi-feed corpus artifacts and status (GitHub #506)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TYPE_CHECKING

from podcast_scraper import __version__, stage_hooks
from podcast_scraper.corpus_version import build_produced_by
from podcast_scraper.utils import filesystem, memory
from podcast_scraper.utils.audio_payload_limits import is_provider_audio_payload_limit_error
from podcast_scraper.utils.reason_text import cap_reason

if TYPE_CHECKING:
    from podcast_scraper import config

logger = logging.getLogger(__name__)

CORPUS_MANIFEST_FILE = "corpus_manifest.json"
CORPUS_MANIFEST_SCHEMA_VERSION = "1.1.0"  # bumped from 1.0.0 in #650 — add cost_rollup
CORPUS_RUN_SUMMARY_FILE = "corpus_run_summary.json"
CORPUS_RUN_SUMMARY_SCHEMA_VERSION = "1.2.0"  # bumped from 1.1.0 in #650 — add cost_rollup
DEFAULT_CORPUS_INCIDENTS_BASENAME = "corpus_incidents.jsonl"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def utc_iso_now() -> str:
    """Public UTC timestamp for per-feed batch rows (ISO 8601 with Z)."""
    return _utc_iso()


MultiFeedFailureKind = Literal["soft", "hard"]


def _default_corpus_incident_log_path(corpus_parent: str) -> str:
    return str(
        Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
        / DEFAULT_CORPUS_INCIDENTS_BASENAME
    )


def _incident_episode_unique_key(obj: Dict[str, Any]) -> tuple[str, str, int]:
    """Stable key for episode-scoped incident rows (dedupe duplicate lines)."""
    fu = str(obj.get("feed_url") or "")
    eid = obj.get("episode_id")
    if eid is not None and str(eid).strip():
        return (fu, str(eid), -1)
    idx = obj.get("episode_idx")
    try:
        idx_i = int(idx) if idx is not None else -1
    except (TypeError, ValueError):
        idx_i = -1
    return (fu, "", idx_i)


def parse_corpus_incident_jsonl_window(
    log_path: str, start_offset_bytes: int
) -> tuple[list[Dict[str, Any]], int]:
    """Load incident records appended after ``start_offset_bytes`` (multi-feed batch window).

    When ``start_offset_bytes`` is not zero and does not immediately follow a line break, bytes
    through the next newline in the tail are skipped so we never decode a partial UTF-8 line from
    a mid-file offset. Offsets aligned on a line boundary parse from that byte onward.

    Returns:
        ``(records, file_size_bytes)`` — ``file_size_bytes`` is ``os.path.getsize`` when the file
        exists, else ``start_offset_bytes``.
    """
    p = Path(log_path)
    if not p.is_file():
        return [], int(start_offset_bytes)
    end_size = int(p.stat().st_size)
    raw = p.read_bytes()
    if start_offset_bytes <= 0:
        chunk = raw
    else:
        if start_offset_bytes >= len(raw):
            return [], end_size
        chunk = raw[start_offset_bytes:]
        # Only skip through the next newline when the offset is mid-line (not right after \n).
        # Otherwise an offset saved at a line boundary would drop the following complete line.
        if not (
            start_offset_bytes > 0 and raw[start_offset_bytes - 1 : start_offset_bytes] == b"\n"
        ):
            pos = chunk.find(b"\n")
            if pos == -1:
                return [], end_size
            chunk = chunk[pos + 1 :]
    out: list[Dict[str, Any]] = []
    for line in chunk.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out, end_size


def rollup_corpus_incidents_for_multi_feed_summary(
    records: list[Dict[str, Any]],
) -> tuple[Dict[str, Any], Dict[str, Dict[str, int]]]:
    """Aggregate incident rows into batch totals and per-feed episode counts.

    Returns:
        ``(batch_incidents_payload, per_feed_episode_incidents_unique)`` where the second map is
        ``feed_url -> {policy, soft, hard}`` counts of **distinct** episode keys.
    """
    ep_sets: Dict[str, set[tuple[str, str, int]]] = {
        "policy": set(),
        "soft": set(),
        "hard": set(),
    }
    feed_sets: Dict[str, set[str]] = {
        "policy": set(),
        "soft": set(),
        "hard": set(),
    }
    per_feed_ep: Dict[str, Dict[str, set[tuple[str, str, int]]]] = {}

    for r in records:
        scope = r.get("scope")
        cat = r.get("category")
        if cat not in ("policy", "soft", "hard"):
            continue
        cstr = str(cat)
        fu = str(r.get("feed_url") or "")
        if scope == "episode":
            key = _incident_episode_unique_key(r)
            ep_sets[cstr].add(key)
            if fu not in per_feed_ep:
                per_feed_ep[fu] = {"policy": set(), "soft": set(), "hard": set()}
            per_feed_ep[fu][cstr].add(key)
        elif scope == "feed":
            feed_sets[cstr].add(fu or "__unknown_feed__")

    def _count_map(d: Dict[str, set[Any]]) -> Dict[str, int]:
        return {k: len(v) for k, v in d.items()}

    batch = {
        "episode_incidents_unique": _count_map(ep_sets),
        "feed_incidents_unique": _count_map(feed_sets),
    }
    per_feed_counts: Dict[str, Dict[str, int]] = {}
    for url, buckets in per_feed_ep.items():
        per_feed_counts[url] = _count_map(buckets)
    return batch, per_feed_counts


def classify_multi_feed_feed_exception(exc: BaseException) -> MultiFeedFailureKind:
    """Classify a per-feed pipeline exception for multi-feed exit policy (GitHub #559).

    **Soft** failures are expected operational noise (bad RSS URL, oversize Whisper
    payload, subprocess decode quirks) where other feeds may still succeed.

    **Hard** failures are everything else (bugs, unexpected errors, invalid state).

    Args:
        exc: Exception raised from ``workflow.run_pipeline`` for one feed.

    Returns:
        ``\"soft\"`` or ``\"hard\"``.
    """
    if isinstance(exc, UnicodeDecodeError):
        return "soft"
    if isinstance(exc, ValueError):
        msg = str(exc)
        if "Failed to fetch RSS feed" in msg or "Failed to parse RSS XML" in msg:
            return "soft"
        return "hard"
    type_name = type(exc).__name__
    if type_name == "ProviderRuntimeError" and is_provider_audio_payload_limit_error(exc):
        return "soft"
    return "hard"


@dataclass
class MultiFeedFeedResult:
    """One feed's outcome from a multi-feed batch."""

    feed_url: str
    ok: bool
    error: Optional[str]
    episodes_processed: int
    finished_at: Optional[str] = None
    failure_kind: Optional[MultiFeedFailureKind] = None


def _feed_result_to_manifest_row(fr: MultiFeedFeedResult) -> Dict[str, Any]:
    sub = filesystem.feed_workspace_dirname(fr.feed_url)
    row: Dict[str, Any] = {
        "feed_url": fr.feed_url,
        "stable_feed_dir": sub,
        "last_run_finished_at": fr.finished_at or _utc_iso(),
        "ok": fr.ok,
        "error": fr.error,
        "episodes_processed": fr.episodes_processed,
    }
    if fr.failure_kind is not None:
        row["failure_kind"] = fr.failure_kind
    return row


def _manifest_feed_rows_to_results(rows: List[Any]) -> List[MultiFeedFeedResult]:
    """Rebuild :class:`MultiFeedFeedResult` list from an existing manifest ``feeds`` array."""
    out: List[MultiFeedFeedResult] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        url = str(item.get("feed_url") or "").strip()
        if not url:
            continue
        kind = item.get("failure_kind")
        failure_kind: Optional[MultiFeedFailureKind] = None
        if kind in ("soft", "hard"):
            failure_kind = kind
        out.append(
            MultiFeedFeedResult(
                url,
                bool(item.get("ok", True)),
                item.get("error"),
                int(item.get("episodes_processed") or 0),
                finished_at=item.get("last_run_finished_at"),
                failure_kind=failure_kind,
            )
        )
    return out


def corpus_parent_for_manifest_stamp_from_cfg(cfg: "config.Config") -> Optional[str]:
    """Resolve corpus parent for single-feed ``produced_by`` stamp (#807)."""
    from podcast_scraper.utils import filesystem

    if not getattr(cfg, "output_dir", None):
        return None
    out = Path(filesystem.validate_and_normalize_output_dir(str(cfg.output_dir)))
    # 2026-08-27: shape check runs regardless of the corpus-layout flag — batch mode (both
    # multi-feed loops: cli.py's own, the prod nightly path, and service.run_multi_feed)
    # rebases child output_dir to <corpus>/feeds/<slug> with the flag off, and flag-only
    # gating left every batch child resolving None.
    root = filesystem.corpus_root_of_workspace(out)
    if root is not None:
        return str(root)
    if getattr(cfg, "single_feed_uses_corpus_layout", False):
        return str(out)
    if (out / "feeds").is_dir():
        return str(out)
    return None


def is_multi_feed_batch_child(cfg: "config.Config") -> bool:
    """True for one feed's step of a multi-feed batch.

    Both batch loops (``cli.py``'s and ``service.run_multi_feed``) rebase the step's
    ``output_dir`` to ``<corpus>/feeds/<slug>`` with the corpus-layout flag off. A scoped
    ``--single-feed-uses-corpus-layout`` add gets the same shape from the validator, but it owns
    its own corpus-root follow-ups, so the flag tells them apart. For a batch child,
    :func:`finalize_multi_feed_batch` owns the corpus-root work: the enrichment enqueue, the
    identity ledger, the index and the clusters.
    """
    from podcast_scraper.utils import filesystem

    if getattr(cfg, "single_feed_uses_corpus_layout", False) or not getattr(
        cfg, "output_dir", None
    ):
        return False
    out = Path(filesystem.validate_and_normalize_output_dir(str(cfg.output_dir)))
    return filesystem.corpus_root_of_workspace(out) is not None


class CorpusManifestMissing(RuntimeError):
    """``corpus_manifest.json`` is missing or unreadable in a corpus that had one: patching it would
    rewrite it with one feed's row and lose every other feed's."""


def _evidence_of_a_lost_manifest(parent: Path) -> Optional[str]:
    """Why a corpus with no ``corpus_manifest.json`` must have had one, or ``None``: served from
    rows, the ``corpus_manifest`` row the cut-over imported from the file (a rows-mode restore
    leaves the file out). Other feeds' workspaces are not evidence: a corpus can have them and never
    have had a manifest (``corpus_metrics``: a corpus without one is a normal state)."""
    from podcast_scraper.db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        from podcast_scraper.enrichment import rows_inputs

        if rows_inputs.meta_value("corpus_manifest") is not None:
            return "the corpus_meta row 'corpus_manifest', imported from it at the cut-over"
    return None


def _other_feed_workspaces(parent: Path, feed_url: str) -> List[str]:
    own = filesystem.feed_workspace_dirname(feed_url)
    feeds_dir = parent / "feeds"
    if not feeds_dir.is_dir():
        return []
    return sorted(p.name for p in feeds_dir.iterdir() if p.is_dir() and p.name != own)


def upsert_corpus_manifest_feed(
    corpus_parent: str,
    feed_result: MultiFeedFeedResult,
) -> None:
    """Patch or create ``corpus_manifest.json`` for one feed (#807).

    Preserves other feed rows and re-aggregates ``cost_rollup`` from disk. Unreadable, parsed but
    without a ``feeds`` list, or missing where the corpus had one
    (:func:`_evidence_of_a_lost_manifest`), it raises
    :class:`CorpusManifestMissing` and writes nothing (database, 2026-12-13: it rewrote the file
    with this feed's row alone, losing every other feed's). Missing beside other feeds' workspaces
    alone, it warns with their count and creates the file.
    """
    parent = Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
    path = parent / CORPUS_MANIFEST_FILE
    feed_results = _stored_manifest_results(parent, feed_result.feed_url)
    if not path.is_file():
        others = _other_feed_workspaces(parent, feed_result.feed_url)
        if others:
            logger.warning(
                "upsert_corpus_manifest_feed: no %s beside %d other feeds' workspaces (%s, ...); "
                "creating it with %s alone. If this corpus had a manifest, restore it.",
                path,
                len(others),
                others[0],
                feed_result.feed_url,
            )
    write_corpus_manifest(str(parent), _merged_feed_results(feed_results, [feed_result]))


def _stored_manifest_results(parent: Path, writing: str) -> List[MultiFeedFeedResult]:
    """The feed rows of the stored ``corpus_manifest.json``, before a write of ``writing`` (the
    feeds about to be stamped) merges into them; none when there is no file and no evidence the
    corpus had one. Unreadable, parsed but without a ``feeds`` list, or missing where the corpus
    had one (:func:`_evidence_of_a_lost_manifest`): :class:`CorpusManifestMissing`, nothing
    written (database, 2026-12-13; fable review P-M1, P-M3)."""
    path = parent / CORPUS_MANIFEST_FILE
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CorpusManifestMissing(
                f"{path} is unreadable ({exc}); not rewriting it with {writing} alone"
            ) from exc
        if not (isinstance(doc, dict) and isinstance(doc.get("feeds"), list)):
            raise CorpusManifestMissing(
                f"{path} parses but holds no feeds list; not rewriting it with {writing} alone"
            )
        return _manifest_feed_rows_to_results(doc["feeds"])
    evidence = _evidence_of_a_lost_manifest(parent)
    if evidence is not None:
        raise CorpusManifestMissing(
            f"{path} is missing but the corpus had one ({evidence}); restore it before a run "
            f"stamps {writing}, or every other feed's row is lost"
        )
    return []


def _merged_feed_results(
    stored: List[MultiFeedFeedResult], new: List[MultiFeedFeedResult]
) -> List[MultiFeedFeedResult]:
    """``stored`` with each of ``new`` in its feed's place (same URL or same workspace), else
    appended: a write keeps every feed it does not stamp."""
    out = list(stored)
    for feed_result in new:
        sub = filesystem.feed_workspace_dirname(feed_result.feed_url)
        for i, fr in enumerate(out):
            if (
                fr.feed_url == feed_result.feed_url
                or filesystem.feed_workspace_dirname(fr.feed_url) == sub
            ):
                out[i] = feed_result
                break
        else:
            out.append(feed_result)
    return out


def write_corpus_manifest(
    corpus_parent: str,
    feed_results: List[MultiFeedFeedResult],
) -> None:
    """Write ``corpus_manifest.json`` at the corpus parent (GitHub #506); served from rows, its
    ``corpus_meta`` row too, which is what the dashboard reads (database, 2026-12-13)."""
    parent = Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
    feeds_out: List[Dict[str, Any]] = []
    for fr in feed_results:
        feeds_out.append(_feed_result_to_manifest_row(fr))
    from podcast_scraper.workflow.corpus_cost_aggregation import aggregate_corpus_costs

    cost_rollup = aggregate_corpus_costs(parent)
    updated_at = _utc_iso()
    doc = {
        "schema_version": CORPUS_MANIFEST_SCHEMA_VERSION,
        "tool_version": __version__,
        "produced_by": build_produced_by(produced_at=updated_at),
        "corpus_parent": str(parent),
        "updated_at": updated_at,
        "feeds": feeds_out,
        "cost_rollup": cost_rollup,
    }
    path = parent / CORPUS_MANIFEST_FILE
    from podcast_scraper.db.settings import corpus_served_from_rows

    # The row first: it is what the dashboard reads, and a failed row write then leaves the file
    # as it was instead of ahead of the row (fable review P-L2).
    if corpus_served_from_rows():
        from podcast_scraper.enrichment import rows_inputs

        rows_inputs.put_meta("corpus_manifest", doc)
    parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(
        "Wrote corpus manifest: %s (cost_rollup.total_cost_usd=%s over %d runs)",
        path,
        cost_rollup["total_cost_usd"],
        cost_rollup["run_count"],
    )


def build_corpus_run_summary_document(
    corpus_parent_resolved: str,
    feed_results: List[MultiFeedFeedResult],
    *,
    overall_ok: bool,
    batch_finished_at: Optional[str] = None,
    batch_incidents: Optional[Dict[str, Any]] = None,
    per_feed_incidents: Optional[Dict[str, Dict[str, int]]] = None,
) -> Dict[str, Any]:
    """Build ``corpus_run_summary.json`` (normative shape; GitHub #506 / #557 rollup)."""
    fin = batch_finished_at or _utc_iso()
    feeds_json: List[Dict[str, Any]] = []
    pfi = per_feed_incidents or {}
    for fr in feed_results:
        row: Dict[str, Any] = {
            "feed_url": fr.feed_url,
            "ok": fr.ok,
            "error": fr.error,
            "episodes_processed": fr.episodes_processed,
        }
        if fr.finished_at:
            row["finished_at"] = fr.finished_at
        if fr.failure_kind is not None:
            row["failure_kind"] = fr.failure_kind
        ep_row = pfi.get(fr.feed_url) or {}
        row["episode_incidents_unique"] = {
            "policy": int(ep_row.get("policy", 0)),
            "soft": int(ep_row.get("soft", 0)),
            "hard": int(ep_row.get("hard", 0)),
        }
        feeds_json.append(row)
    from podcast_scraper.workflow.corpus_cost_aggregation import aggregate_corpus_costs

    cost_rollup = aggregate_corpus_costs(corpus_parent_resolved)
    doc: Dict[str, Any] = {
        "schema_version": CORPUS_RUN_SUMMARY_SCHEMA_VERSION,
        "corpus_parent": corpus_parent_resolved,
        "finished_at": fin,
        "overall_ok": overall_ok,
        "feeds": feeds_json,
        "cost_rollup": cost_rollup,
    }
    if batch_incidents is not None:
        doc["batch_incidents"] = batch_incidents
    return doc


def write_corpus_run_summary(
    corpus_parent: str,
    feed_results: List[MultiFeedFeedResult],
    *,
    overall_ok: bool,
    batch_incidents: Optional[Dict[str, Any]] = None,
    per_feed_incidents: Optional[Dict[str, Dict[str, int]]] = None,
) -> Dict[str, Any]:
    """Write machine-readable batch summary JSON (GitHub #506); served from rows, its
    ``corpus_meta`` row too, which is what the dashboard reads (database, 2026-12-13). Returns the
    written document."""
    parent = Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
    doc = build_corpus_run_summary_document(
        str(parent),
        feed_results,
        overall_ok=overall_ok,
        batch_incidents=batch_incidents,
        per_feed_incidents=per_feed_incidents,
    )
    path = parent / CORPUS_RUN_SUMMARY_FILE
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    from podcast_scraper.db.settings import corpus_served_from_rows

    if corpus_served_from_rows():
        from podcast_scraper.enrichment import rows_inputs

        rows_inputs.put_meta("corpus_run_summary", doc)
    logger.info("Wrote corpus run summary: %s", path)
    logger.info(
        "corpus_multi_feed_summary: %s", json.dumps(doc, ensure_ascii=False, sort_keys=True)
    )
    return doc


def log_multi_feed_summary_structured(
    feed_results: List[MultiFeedFeedResult],
    *,
    batch_incidents: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit a single structured log line for automation (GitHub #506)."""
    rows: List[Dict[str, Any]] = []
    for fr in feed_results:
        r: Dict[str, Any] = {
            "feed_url": fr.feed_url,
            "ok": fr.ok,
            "error": fr.error,
            "episodes_processed": fr.episodes_processed,
        }
        if fr.finished_at:
            r["finished_at"] = fr.finished_at
        if fr.failure_kind is not None:
            r["failure_kind"] = fr.failure_kind
        rows.append(r)
    payload: Dict[str, Any] = {"feeds": rows}
    if batch_incidents is not None:
        payload["batch_incidents"] = batch_incidents
    logger.info("multi_feed_batch: %s", json.dumps(payload, ensure_ascii=False, sort_keys=True))


def collect_corpus_status(corpus_parent: str) -> Dict[str, Any]:
    """Inspect a corpus tree without network (GitHub #506).

    With a pipeline database, ``sources`` lists each source's newest run and its failed episodes
    from the rows (batch 3 item 46), and ``feeds_subdirs`` is left out: its ``index.json`` and
    ``metadata/`` are read at ``feeds/<feed>/``, where today's runs write neither (they write
    inside each run's directory), so it counted nothing. Without one, ``feeds_subdirs`` as before.
    """
    from podcast_scraper.db.settings import pipeline_is_configured

    on_rows = pipeline_is_configured()
    parent = Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
    manifest_path = parent / CORPUS_MANIFEST_FILE
    manifest: Optional[Dict[str, Any]] = None
    if manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = raw if isinstance(raw, dict) else None
        except json.JSONDecodeError:
            manifest = None

    feeds_dir = parent / "feeds"
    per_feed: List[Dict[str, Any]] = []
    if not on_rows and feeds_dir.is_dir():
        for child in sorted(feeds_dir.iterdir()):
            if not child.is_dir():
                continue
            meta_dir = child / filesystem.METADATA_SUBDIR
            n_meta = 0
            if meta_dir.is_dir():
                n_meta = len(
                    list(meta_dir.glob("*.metadata.json"))
                    + list(meta_dir.glob("*.metadata.yaml"))
                    + list(meta_dir.glob("*.metadata.yml"))
                )
            idx_path = child / "index.json"
            idx_err: Optional[str] = None
            n_idx_failed = 0
            if idx_path.is_file():
                try:
                    idx = json.loads(idx_path.read_text(encoding="utf-8"))
                    if isinstance(idx, dict):
                        for ep in idx.get("episodes") or []:
                            if isinstance(ep, dict) and ep.get("status") == "failed":
                                n_idx_failed += 1
                        if n_idx_failed and isinstance(idx.get("episodes"), list):
                            for ep in idx["episodes"]:
                                if (
                                    isinstance(ep, dict)
                                    and ep.get("status") == "failed"
                                    and ep.get("error_message")
                                ):
                                    idx_err = cap_reason(str(ep.get("error_message")), 200)
                                    break
                except json.JSONDecodeError:
                    idx_err = "index.json: invalid JSON"

            per_feed.append(
                {
                    "dir": child.name,
                    "metadata_files": n_meta,
                    "index_json_present": idx_path.is_file(),
                    "index_failed_episodes": n_idx_failed,
                    "sample_index_error": idx_err,
                }
            )

    from podcast_scraper.search.hybrid_search import lance_index_dir

    lance_index = lance_index_dir(parent)
    index_meta: Optional[Dict[str, Any]] = None
    meta_file = lance_index / "index_meta.json"
    if meta_file.is_file():
        try:
            blob = json.loads(meta_file.read_text(encoding="utf-8"))
            index_meta = blob if isinstance(blob, dict) else None
        except json.JSONDecodeError:
            index_meta = None

    by_feed: Dict[str, Any] = {"feeds_subdirs": per_feed}
    if on_rows:
        from podcast_scraper.db.operations_rows import source_run_status

        by_feed = {"sources": [_with_feed_dir(src) for src in source_run_status()]}
    return {
        "corpus_parent": str(parent),
        "manifest_present": manifest is not None,
        "manifest_schema": (manifest or {}).get("schema_version"),
        **by_feed,
        "search_index_present": lance_index.is_dir(),
        "search_embedding_model": (index_meta or {}).get("embedding_model"),
        "search_index_kind": (index_meta or {}).get("index_kind"),
    }


def _with_feed_dir(src: Dict[str, Any]) -> Dict[str, Any]:
    """A source's row with its workspace directory's name (``feeds/<dir>``), from its feed URL."""
    url = src.get("rss_url")
    return {**src, "dir": filesystem.feed_workspace_dirname(url) if url else None}


def format_corpus_status_text(status: Dict[str, Any]) -> str:
    """Human-readable corpus status for CLI."""
    lines = [
        f"Corpus parent: {status['corpus_parent']}",
        f"Manifest: {'yes' if status['manifest_present'] else 'no'}",
    ]
    if status.get("manifest_schema"):
        lines.append(f"Manifest schema: {status['manifest_schema']}")
    lines.append(f"Unified search index: {'yes' if status['search_index_present'] else 'no'}")
    if status.get("search_embedding_model"):
        lines.append(f"Search embedding model: {status['search_embedding_model']}")
    if status.get("search_index_kind"):
        lines.append(f"Search index kind: {status['search_index_kind']}")
    if "sources" in status:
        lines.append("Sources (newest run):")
        for src in status["sources"]:
            lines.append(
                f"  - {src['title']} ({src['natural_id']}): run={src['run'] or '-'} "
                f"status={src['run_status'] or '-'} failed_episodes={src['failed_episodes']}"
            )
            if src.get("rss_url"):
                lines.append(f"      feed: {src['rss_url']} (feeds/{src['dir']})")
            if src.get("sample_error"):
                lines.append(f"      sample_error: {src['sample_error']}")
        return "\n".join(lines) + "\n"
    lines.append("Per-feed directories:")
    for row in status.get("feeds_subdirs") or []:
        lines.append(
            f"  - {row['dir']}: metadata_files={row['metadata_files']} "
            f"index_json={row['index_json_present']} "
            f"failed_episodes={row['index_failed_episodes']}"
        )
        if row.get("sample_index_error"):
            lines.append(f"      sample_error: {row['sample_index_error']}")
    return "\n".join(lines) + "\n"


def corpus_index_failed(summary_doc: Any) -> bool:
    """Whether :func:`finalize_multi_feed_batch` reports that the batch's index build failed."""
    return isinstance(summary_doc, dict) and summary_doc.get("corpus_index") == "failed"


def finalize_multi_feed_batch(
    corpus_parent: str,
    template_cfg: "config.Config",
    feed_results: List[MultiFeedFeedResult],
    *,
    incident_log_path: Optional[str] = None,
    incident_log_start_offset: int = 0,
    incident_high_water: Optional[int] = None,
) -> Dict[str, Any]:
    """Write manifest/summary logs and optionally build parent vector index (#505/#506).

    **Partial batches:** Manifest and summary are written even when some feeds failed. The
    manifest merges the batch's feeds into the stored one, keeping every feed the batch did not
    run; an unreadable, malformed or lost manifest raises :class:`CorpusManifestMissing` before
    anything is written, as the single-feed upsert does.
    When ``vector_search`` is enabled, ``index_corpus`` still runs on the
    corpus parent so completed feeds contribute to the unified index; failed feeds
    simply omit metadata until a later successful run.

    **Incident rollup (GitHub #557 / opportunity #6):** When ``incident_log_path`` is set (default:
    ``<corpus_parent>/corpus_incidents.jsonl``), rows appended after ``incident_log_start_offset``
    are summarized into ``batch_incidents`` on ``corpus_run_summary.json`` so ``ok: true`` with
    ``episodes_processed: 0`` is not mistaken for “no issues.” With a pipeline database the
    window is the ``corpus_incidents`` rows after ``incident_high_water``, the mark the batch took
    at its start (``operations_rows.incident_high_water``; batch 3 item 46), not the file's bytes.

    Returns:
        The ``corpus_run_summary.json`` document (``feeds`` may be empty when no rows were
        recorded). When the parent index build was attempted and failed, the returned document (not
        the file) also carries ``corpus_index: "failed"``; callers read it with
        :func:`corpus_index_failed` and fail the run, as this function does not raise for it: the
        manifest and summary above are already written, and the rest of the run finishes first.
    """
    overall_ok = all(fr.ok for fr in feed_results) if feed_results else True
    # Merged as the single-feed upsert merges: a batch over some feeds keeps the others' rows in
    # the manifest and the corpus_meta row the dashboard and health read (fable review P-M1).
    parent = Path(filesystem.validate_and_normalize_output_dir(corpus_parent))
    stored = _stored_manifest_results(parent, f"this batch's {len(feed_results)} feed(s)")
    write_corpus_manifest(str(parent), _merged_feed_results(stored, list(feed_results)))
    inc_path = (incident_log_path or "").strip() or _default_corpus_incident_log_path(corpus_parent)
    # Before the incident window is read, so this batch's EpisodeParked rows are in its summary.
    from podcast_scraper.workflow import episode_park

    episode_park.commit_batch(
        inc_path,
        int(getattr(template_cfg, "transcription_park_after_failures", 2)),
    )
    window: Dict[str, Any]
    if incident_high_water is not None:
        from podcast_scraper.db.operations_rows import incidents_after

        records = incidents_after(incident_high_water)
        window = {
            "window_after_incident_id": int(incident_high_water),
            "window_source": "corpus_incidents",
        }
    else:
        records, end_off = parse_corpus_incident_jsonl_window(
            inc_path, int(incident_log_start_offset)
        )
        window = {
            "window_start_offset_bytes": int(incident_log_start_offset),
            "window_end_offset_bytes": int(end_off),
        }
    batch_counts, per_feed_inc = rollup_corpus_incidents_for_multi_feed_summary(records)
    ep_u = batch_counts["episode_incidents_unique"]
    pol = int(ep_u.get("policy", 0))
    sft = int(ep_u.get("soft", 0))
    hrd = int(ep_u.get("hard", 0))
    batch_incidents: Dict[str, Any] = {
        "log_path": inc_path,
        **window,
        "lines_in_window": len(records),
        "episode_incidents_unique": {
            "policy": pol,
            "soft": sft,
            "hard": hrd,
        },
        "feed_incidents_unique": {
            "policy": int(batch_counts["feed_incidents_unique"].get("policy", 0)),
            "soft": int(batch_counts["feed_incidents_unique"].get("soft", 0)),
            "hard": int(batch_counts["feed_incidents_unique"].get("hard", 0)),
        },
        "episodes_documented_skips_unique": pol,
        "episodes_other_incidents_unique": sft + hrd,
        "semantics_note": (
            "episodes_processed is per-feed success count from the pipeline (no feed-level "
            "exception). It can be 0 while ok is true when work finished without throw but no "
            "episode reached a full success path. episode_incidents_unique uses distinct "
            "(feed_url, episode_id or episode_idx) from episode-scoped corpus_incidents "
            "rows in this batch's window: policy=documented skips (e.g. API audio limits); "
            "soft/hard "
            "follow incident category. feed_incidents_unique counts distinct feed_url rows for "
            "feed-scoped incidents."
        ),
    }
    summary_doc = write_corpus_run_summary(
        corpus_parent,
        feed_results,
        overall_ok=overall_ok,
        batch_incidents=batch_incidents,
        per_feed_incidents=per_feed_inc,
    )
    log_multi_feed_summary_structured(feed_results, batch_incidents=batch_incidents)

    if not feed_results:
        return summary_doc

    stage_hooks.batch_finalized(Path(corpus_parent))

    # Enqueue the corpus-level enrichment follow-up against the CORPUS ROOT (#1811 E4).
    #
    # The bug this closes: each per-feed pipeline step ALSO calls
    # ``_maybe_spawn_enrichment_after_pipeline``, but for a multi-feed batch that step's
    # ``_corpus_finalize_dir`` resolves to the per-feed run scratch dir
    # (``<corpus>/feeds/<slug>/run_<id>/``), so the enqueue landed in THAT dir's
    # ``.viewer/jobs.jsonl``, a registry the API server never drained (the registry is the
    # ``corpus.jobs`` table now, one per database, so that split cannot recur). Box-confirmed
    # (2026-08-23): the 2026-08-22 reprocess logged ~17 "enqueued corpus_enrichment" lines,
    # every one of them orphaned in a per-run registry, and the drainable corpus-root
    # registry gained zero enrichment rows — so the 127-incident re-enrichment silently
    # no-op'd for days. The batch owns corpus integration (index/clusters above); it must
    # own the enrichment enqueue too, targeting ``corpus_parent`` so the API drains it.
    #
    # Runs BEFORE the vector_search guard: enrichment reads gi/kg/summary, not the LanceDB
    # index, so it must fire even when vector search is off. The enqueue is async (a QUEUED
    # row the API promotes later), so ordering vs the index/clusters rebuild below is moot.
    # Function-local import breaks the orchestration<->corpus_operations cycle.
    from podcast_scraper.workflow.orchestration import _maybe_spawn_enrichment_after_pipeline

    _maybe_spawn_enrichment_after_pipeline(template_cfg, corpus_parent)

    # Corpus-wide derivations read segments, not the LanceDB index, so they run before the
    # vector_search guard.
    stage_hooks.corpus_derived(Path(corpus_parent))
    if template_cfg.vector_search is not True:
        return summary_doc

    # Indexing runs in an ISOLATED subprocess, not in-process. The Arrow/LanceDB layer can crash
    # natively (pyarrow's mimalloc segfaults in mi_thread_init under pthread-TLS pressure from the
    # full run's torch/gRPC/sentry/langfuse threads); a native signal is uncatchable and would take
    # the whole run down, defeating this step's "non-fatal" contract. The subprocess turns any such
    # crash into a non-zero exit we log and survive — the corpus stays rebuildable via `reindex`.
    from podcast_scraper.search.reindex import run_index_in_subprocess

    # RFC-118: one corpus delta for the whole batch's derivations (index + clusters here;
    # the enrichment enqueue above consumes it from PR1 on). Computed against the corpus
    # parent — the shared root all derivations target. Non-fatal: a backbone failure
    # degrades every consumer to its pre-backbone full behaviour.
    corpus_delta = None
    try:
        from podcast_scraper.corpus_delta import compute_corpus_delta

        corpus_delta = compute_corpus_delta(Path(corpus_parent))
        logger.info("corpus_delta: %s", json.dumps(corpus_delta.summary(), sort_keys=True))
    except Exception as exc:  # noqa: BLE001 — scoping infra must never fail the batch
        logger.warning("corpus_delta: could not compute (%s); derivations run unscoped", exc)

    first_url = feed_results[0].feed_url or template_cfg.rss_url
    idx_cfg = template_cfg.model_copy(
        update={
            "output_dir": corpus_parent,
            "rss_url": first_url,
            "rss_urls": None,
            "skip_auto_vector_index": False,
        }
    )
    from podcast_scraper.workflow import chain

    if chain.armed():
        # RFC-145: the index, the themes, corpus_indexed and the manifest run in the chain's next
        # two links, each a fresh process in this container; cli.main execs the first of them
        # after the batch-end hooks and the run's own exit code.
        handoff = chain.start_pipeline_chain(
            Path(corpus_parent), config_dump=idx_cfg.model_dump(mode="json"), delta=corpus_delta
        )
        logger.info("Corpus index and derivations: chained (%s)", handoff.parent.name)
        return summary_doc
    # This process waits for the index child in the same memory cgroup, holding what the run left:
    # give back what it freed first, and log what it still holds (batch 5 row 45).
    memory.release_before_child("corpus index")
    index_ok = run_index_in_subprocess(
        corpus_parent,
        idx_cfg,
        backbone_changed_relpaths=(
            corpus_delta.changed_metadata_relpaths(Path(corpus_parent))
            if corpus_delta is not None
            else None
        ),
    )
    if not index_ok:
        logger.error("Parent corpus vector index did not complete; the run will exit non-zero")
        summary_doc["corpus_index"] = "failed"
    else:
        # Re-derive corpus topic clusters off the freshly-built parent index so an incremental
        # multi-feed add joins the semantic clusters. The index build alone does NOT rebuild
        # ``search/topic_clusters.json``, and per-feed runs skip clustering (they have no per-feed
        # index), so without this the corpus clusters go stale on every multi-feed add. Mirrors the
        # single-feed finalize and ``POST /api/index/rebuild``. Non-fatal, like the index.
        clusters_ok = False
        try:
            from podcast_scraper.search.groupings import build_topic_clusters_for_corpus
            from podcast_scraper.search.hybrid_search import lance_index_dir
            from podcast_scraper.workflow.orchestration import (
                skip_topic_clusters_on_empty_delta,
            )

            _corpus = Path(corpus_parent).resolve()
            _index_dir = _corpus / "search"
            if not (
                corpus_delta is not None
                and corpus_delta.is_empty
                and skip_topic_clusters_on_empty_delta(_index_dir, lance_index_dir(_corpus))
            ):
                cl_kwargs: Dict[str, Any] = {}
                thr = getattr(template_cfg, "topic_cluster_threshold", None)
                if thr is not None:
                    cl_kwargs["threshold"] = thr
                build_topic_clusters_for_corpus(corpus_parent, **cl_kwargs)
            clusters_ok = True
        except Exception as exc:  # noqa: BLE001 — clusters are non-fatal like the index build
            logger.warning(
                "Parent corpus topic-clusters rebuild did not complete (non-fatal): %s", exc
            )
        stage_hooks.corpus_indexed(Path(corpus_parent))
        # Advance the fingerprint manifest only after ALL synchronous derivations succeeded.
        # A failed index OR a failed cluster build leaves it untouched, so the next batch
        # still sees the episodes as changed and re-derives — advancing past a failed
        # cluster build would make the empty-delta skip-gate reuse a STALE clusters
        # artifact forever (review M2).
        if corpus_delta is not None and clusters_ok:
            from podcast_scraper.corpus_delta import write_fingerprint_manifest

            write_fingerprint_manifest(Path(corpus_parent), corpus_delta.fingerprints)
    return summary_doc
