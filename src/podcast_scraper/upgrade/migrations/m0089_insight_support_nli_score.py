"""0089 — each quote's support of an insight keeps the score GI gave it (batch 4 item A7).

Record: ``docs/changes/0089_insight_support_nli_score.md``. GI writes each ``SUPPORTED_BY`` edge's
``properties.nli_score``; the row import kept only its place (``ord``), so ``insight_support`` had
no score until corpus_0042 added a nullable ``nli_score``. This backfills it from the GI files
stored beside the corpus (``upgrade run --database --corpus-dir PATH``, every ``*.gi.json`` under
it), on rows, without any model: the scores are the ones GI already wrote.

An edge maps to a row by ``insights.natural_id`` (its ``from``) and ``evidence.natural_id`` (its
``to``), both unique, so to one row or none. Only an edge with a score that maps to a support row
is written. When a 4.0 and a 3.1 file both match a row, the 4.0 file's score wins (the current
artifact). Every edge not written is logged by a hashed id (no text, no natural id) and its
cause: ``no_insight_row``, ``no_support_row``, ``many_rows`` (kept for the record's count; the
unique keys make it 0) or ``unscored``. Writes ``insight_support.nli_score`` only.

Verify, in the apply's transaction: the files are read again and every support row holds exactly
its edge's score, NULL where none maps. Undo restores the receipts (NULL).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.engine import Connection

from ..rows import RowContext, RowMigration, RowResult

MIGRATION_ID = "0089_insight_support_nli_score"

#: The GI schema whose score wins when two files match a row.
CURRENT = "4.0"
_CAUSES = ("no_insight_row", "no_support_row", "many_rows", "unscored")
_COUNTS = (
    "files",
    "edges",
    "edges_mapped",
    "rows_written",
    "both_files",
    "both_files_differ",
    "agree",
    "disagree",
    *_CAUSES,
)

_SUPPORT = text(
    "select i.natural_id as insight, e.natural_id as quote, s.insight_id, s.evidence_id,"
    " s.nli_score, i.item_id from corpus.insight_support s"
    " join corpus.insights i on i.insight_id = s.insight_id"
    " join corpus.evidence e on e.evidence_id = s.evidence_id"
)
_INSIGHTS = text("select natural_id from corpus.insights")
#: Insights whose stored ``grounding_confidence`` is, or is not, the best of their supports' scores.
_AGREEMENT = text(
    "select count(*) filter (where s.m is distinct from i.grounding_confidence) as disagree,"
    " count(*) filter (where s.m = i.grounding_confidence) as agree"
    " from corpus.insights i left join (select insight_id, max(nli_score) as m"
    " from corpus.insight_support group by insight_id) s on s.insight_id = i.insight_id"
    " where i.grounding_confidence is not null"
)


def edge_hash(source: str, target: str) -> str:
    """The id an edge is listed by: no text and no natural id leave the run."""
    return hashlib.sha256(f"{source}\x00{target}".encode("utf-8")).hexdigest()[:16]


def _gi_files(root: Path) -> Iterator[Path]:
    """Every GI file under ``root`` by the corpus walk's rule (no dot-directory, no
    ``sources/``), in path order."""
    from podcast_scraper.utils.corpus_walk import corpus_rglob

    yield from sorted(corpus_rglob(root, "*.gi.json"))


def _edges(path: Path) -> Tuple[str, List[Tuple[str, str, Optional[float]]]]:
    """A GI file's schema version and its ``SUPPORTED_BY`` edges as ``(from, to, score)``."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str, Optional[float]]] = []
    for edge in doc.get("edges") or []:
        if not isinstance(edge, dict) or edge.get("type") != "SUPPORTED_BY":
            continue
        score = (edge.get("properties") or {}).get("nli_score")
        out.append(
            (
                str(edge.get("from")),
                str(edge.get("to")),
                float(score) if isinstance(score, (int, float)) else None,
            )
        )
    return str(doc.get("schema_version") or ""), out


@dataclass
class Plan:
    """What the files say: each support row's score, and every edge not written with its cause."""

    scores: Dict[Tuple[int, int], float] = field(default_factory=dict)
    items: Dict[Tuple[int, int], int] = field(default_factory=dict)
    not_written: List[Tuple[str, str]] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=lambda: {k: 0 for k in _COUNTS})


def plan(conn: Connection, root: Path) -> Plan:
    """Read every GI file under ``root`` against the support rows: one score per row, the 4.0
    file's when a 4.0 and a 3.1 file both match it."""
    rows = {(r.insight, r.quote): r for r in conn.execute(_SUPPORT).all()}
    known = set(conn.execute(_INSIGHTS).scalars())
    out = Plan()
    found: Dict[Tuple[int, int], Dict[str, float]] = {}
    for path in _gi_files(root):
        out.counts["files"] += 1
        version, edges = _edges(path)
        for source, target, score in edges:
            out.counts["edges"] += 1
            row = rows.get((source, target))
            cause: Optional[str] = None
            if score is None:
                cause = "unscored"
            elif source not in known:
                cause = "no_insight_row"
            elif row is None:
                cause = "no_support_row"
            if cause is not None or row is None or score is None:
                out.counts[cause or "no_support_row"] += 1
                out.not_written.append((edge_hash(source, target), cause or "no_support_row"))
                continue
            out.counts["edges_mapped"] += 1
            key = (row.insight_id, row.evidence_id)
            # One score per schema per row: a second edge of the same schema keeps the first.
            found.setdefault(key, {}).setdefault(
                "current" if version == CURRENT else "older", score
            )
            out.items[key] = row.item_id
    for key, by in found.items():
        if len(by) == 2:
            out.counts["both_files"] += 1
            out.counts["both_files_differ"] += int(by["current"] != by["older"])
        out.scores[key] = by["current"] if "current" in by else by["older"]
    return out


def _root(options: Any) -> Path:
    raw = options.get("corpus_dir") if options else None
    if not raw:
        raise ValueError(
            f"{MIGRATION_ID} reads the stored GI files: upgrade run --database --corpus-dir PATH"
        )
    root = Path(str(raw))
    if not root.is_dir():
        raise ValueError(f"{MIGRATION_ID}: corpus_dir is not a directory: {root}")
    return root


def _same(stored: Any, score: Optional[float]) -> bool:
    """REAL is float4: a stored score equals its edge's within float4's precision."""
    if stored is None or score is None:
        return stored is None and score is None
    return abs(float(stored) - score) <= 1e-6 * max(1.0, abs(score))


class InsightSupportNliScoreMigration(RowMigration):
    """0089: each support row takes its ``SUPPORTED_BY`` edge's score from the stored GI files."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 onwards.
    to_version = "2.8.39"
    description = "Store each quote's support score from the GI files beside the corpus"

    def __init__(self, corpus_dir: Optional[Path] = None) -> None:
        self._root = corpus_dir

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Write each mapped row's score, one receipt per row changed; list every edge not
        written by hashed id and cause."""
        self._root = _root(ctx.options)
        found = plan(ctx.conn, self._root)
        for hashed, cause in found.not_written:
            ctx.logger.info("0089 not written %s %s", hashed, cause)
        items = set()
        for (insight_id, evidence_id), score in sorted(found.scores.items()):
            key = {"insight_id": insight_id, "evidence_id": evidence_id}
            item = found.items[(insight_id, evidence_id)]
            if ctx.rows.update("insight_support", key, {"nli_score": score}, item=item):
                found.counts["rows_written"] += 1
                items.add(item)
        agreement = ctx.conn.execute(_AGREEMENT).one()
        found.counts["agree"] = int(agreement.agree)
        found.counts["disagree"] = int(agreement.disagree)
        c = found.counts
        return RowResult(
            item_ids=items,
            message=(
                f"{c['rows_written']} support row(s) given their edge's score from {c['files']}"
                f" GI file(s); {len(found.not_written)} edge(s) not written"
            ),
            counts=dict(c),
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """The files read again: every support row holds its edge's score, NULL where none maps."""
        if self._root is None:
            return False, f"{MIGRATION_ID}: no corpus_dir to verify against"
        want = plan(conn, self._root).scores
        bad = [
            (r.insight_id, r.evidence_id)
            for r in conn.execute(_SUPPORT).all()
            if not _same(r.nli_score, want.get((r.insight_id, r.evidence_id)))
        ]
        if bad:
            return False, (
                f"{len(bad)} support row(s) do not hold their edge's score, e.g. {bad[:5]}"
            )
        return True, f"every support row holds its edge's score ({len(want)} scored)"
