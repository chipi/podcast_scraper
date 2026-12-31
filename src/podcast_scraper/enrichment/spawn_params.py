"""Derive the enrichment child's ``--profile`` / ``--with-ml`` from the operator YAML.

The pipeline's post-run auto-chain has always derived these from config
(``_maybe_spawn_enrichment_after_pipeline``): the PROFILE decides which enrichers run,
and ``--with-ml`` follows from whether any enabled enricher declares a
``provider_requirement`` (or the operator YAML carries an explicit ``provider:``
block). The operator-triggered surfaces — ``POST /api/jobs/enrichment`` and the MCP
``reenrich`` tool — enqueue the same child but had no equivalent derivation, so a
UI/MCP force re-derive silently warn-skipped ``topic_similarity`` /
``topic_consensus``: the exact two enrichers RFC-118 exists for. One derivation,
every trigger surface.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — unreadable/corrupt YAML fails open (child stays loud)
        return {}
    return raw if isinstance(raw, dict) else {}


def needs_ml(manifest: Any, enricher_config: Any) -> bool:
    """Whether an enabled enricher makes the child need ``--with-ml``: a ``provider_requirement``
    it must be given. A deterministic-tier enricher may declare one and run without a provider
    (``topic_theme_clusters`` takes the storyline gate only when configured, CRFC-009), so it
    counts only when its resolved config gives it a ``provider:`` block."""
    if manifest is None or getattr(manifest, "provider_requirement", None) is None:
        return False
    from podcast_scraper.enrichment.protocol import EnricherTier

    if getattr(manifest, "tier", None) is EnricherTier.DETERMINISTIC:
        return isinstance(enricher_config, dict) and isinstance(
            enricher_config.get("provider"), dict
        )
    return True


def derive_enrichment_job_params(operator_yaml: Optional[Path]) -> Tuple[Optional[str], bool]:
    """``(profile, with_ml)`` for an operator-triggered enrichment job.

    Mirrors the pipeline auto-chain's derivation, sourced from the operator YAML:

    * ``profile`` — the YAML's top-level ``profile:`` (or ``enrichment.profile``).
    * ``with_ml`` — True when the YAML declares an explicit per-enricher
      ``provider:`` block, OR the resolved profile's enricher set enables an
      enricher that :func:`needs_ml` (a deterministic one only when given a ``provider:``).

    Fail-open to ``(None, False)`` on any parse/resolution problem — the child then
    behaves exactly as before this derivation existed, and the #1648 loud-failure
    still catches a truly empty configuration.
    """
    if operator_yaml is None or not operator_yaml.is_file():
        return None, False
    doc = _load_yaml(operator_yaml)
    block_raw = doc.get("enrichment")
    block: dict[str, Any] = block_raw if isinstance(block_raw, dict) else {}
    profile_raw = doc.get("profile") or block.get("profile")
    profile = str(profile_raw) if profile_raw else None

    enrichers_raw = block.get("enrichers")
    enrichers_block: dict[str, Any] = enrichers_raw if isinstance(enrichers_raw, dict) else {}
    operator_has_provider = any(
        isinstance(cfg, dict) and isinstance(cfg.get("provider"), dict)
        for cfg in enrichers_block.values()
    )

    profile_needs_ml = False
    if profile and not operator_has_provider:
        try:
            from podcast_scraper.enrichment.eval.admission import known_enricher_manifests
            from podcast_scraper.enrichment.profile_sets import enricher_set_for_profile

            resolved = enricher_set_for_profile(profile)
            manifests = known_enricher_manifests()
            for eid in resolved.enabled_enrichers:
                if needs_ml(manifests.get(eid), resolved.per_enricher_config.get(eid)):
                    profile_needs_ml = True
                    break
        except Exception:  # noqa: BLE001 — unknown profile etc.: fail open, child stays loud
            logger.debug("enrichment spawn params: profile %r did not resolve", profile)
            profile_needs_ml = False

    return profile, bool(operator_has_provider or profile_needs_ml)


def operator_declares_enrichers(operator_yaml: Optional[Path]) -> bool:
    """Whether the operator YAML names enrichers itself (a non-empty ``enrichment.enrichers``).

    With no profile this is the only other way a child resolves a non-empty enricher set; when
    both are missing the child fails with "resolved ZERO enrichers" (#1648), so the route refuses
    the job at submit instead of accepting one that cannot run.
    """
    if operator_yaml is None or not operator_yaml.is_file():
        return False
    block = _load_yaml(operator_yaml).get("enrichment")
    enrichers = block.get("enrichers") if isinstance(block, dict) else None
    return isinstance(enrichers, dict) and bool(enrichers)


#: The 400 detail when an enrichment submit has nothing to run.
NOTHING_TO_RUN_DETAIL = (
    "No enrichers to run: the corpus operator config (viewer_operator.yaml) sets no "
    "profile and no enrichment.enrichers block. Save a job profile in the viewer, "
    "or PUT /api/operator-config with a `profile:` line, then submit again."
)


def enrichment_submit_refusal(
    profile: Optional[str], operator_yaml: Optional[Path]
) -> Optional[str]:
    """The reason to refuse an enrichment submit (the 400 detail), or ``None`` to accept it.

    A job with no profile and no enricher named in the operator YAML resolves an empty set and
    fails with "resolved ZERO enrichers" (#1648) after a 202; the route refuses it instead, as it
    already does for a disallowed profile.
    """
    if profile is None and not operator_declares_enrichers(operator_yaml):
        return NOTHING_TO_RUN_DETAIL
    return None


__all__ = [
    "NOTHING_TO_RUN_DETAIL",
    "derive_enrichment_job_params",
    "enrichment_submit_refusal",
    "operator_declares_enrichers",
]
