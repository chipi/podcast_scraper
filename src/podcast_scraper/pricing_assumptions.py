"""Load external USD pricing assumptions for LLM cost estimates (optional YAML).

The YAML is the single source of truth for rates (#651); provider code holds no rate constants.
Edit ``config/pricing_assumptions.yaml`` (default; the wheel packages a fallback copy) or set
``pricing_assumptions_file`` / ``PRICING_ASSUMPTIONS_FILE`` to change rates without code changes.
When no file resolves, no rates are found and cost estimates are unpriced (empty rate dicts).
"""

from __future__ import annotations

import datetime as _dt
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

_cache_resolved: Optional[str] = None
_cache_mtime: Optional[float] = None
_cache_payload: Optional[Dict[str, Any]] = None

_RATE_KEYS = (
    "cost_per_minute",
    "cost_per_second",
    "input_cost_per_1m_tokens",
    "output_cost_per_1m_tokens",
    "cache_hit_input_cost_per_1m_tokens",
    "cost_per_hour",
)


def clear_pricing_assumptions_cache() -> None:
    """Reset loader cache (for tests)."""
    global _cache_resolved, _cache_mtime, _cache_payload
    _cache_resolved = None
    _cache_mtime = None
    _cache_payload = None


def bundled_assumptions_path() -> Optional[Path]:
    """Packaged fallback shipped in the wheel (pipeline containers, #823)."""
    try:
        from importlib import resources

        ref = resources.files("podcast_scraper").joinpath("data/pricing_assumptions.yaml")
        with resources.as_file(ref) as extracted:
            p = Path(extracted)
            return p if p.is_file() else None
    except (ImportError, FileNotFoundError, TypeError, OSError):
        return None


# Well-known paths when CWD is /app/output and repo config/ is not on disk.
_CONTAINER_FALLBACK_PATHS: tuple[Path, ...] = (Path("/app/config/pricing_assumptions.yaml"),)

_DEFAULT_CONFIGURED_PATH = "config/pricing_assumptions.yaml"


def pricing_file_for(cfg: Any = None) -> str:
    """The configured ``pricing_assumptions_file``, or the default when no config is given."""
    return str(getattr(cfg, "pricing_assumptions_file", "") or _DEFAULT_CONFIGURED_PATH)


def _pricing_path_fallbacks() -> Optional[Path]:
    return _first_existing_pricing_path(_CONTAINER_FALLBACK_PATHS) or bundled_assumptions_path()


def resolve_assumptions_path(configured: str, *, cwd: Optional[Path] = None) -> Optional[Path]:
    """Resolve ``configured`` to an existing file path, or None."""
    raw = (configured or "").strip()
    if not raw:
        return _pricing_path_fallbacks()
    path = Path(raw)
    if path.is_absolute():
        if path.is_file():
            return path
        if raw == _DEFAULT_CONFIGURED_PATH:
            return _pricing_path_fallbacks()
        return None
    start = cwd or Path.cwd()
    candidate = start / path
    if candidate.is_file():
        return candidate
    for base in [start, *start.parents]:
        c = base / path
        if c.is_file():
            return c
    if raw == _DEFAULT_CONFIGURED_PATH:
        return _pricing_path_fallbacks()
    return None


def _first_existing_pricing_path(paths: tuple[Path, ...]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def _coerce_rates(entry: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in _RATE_KEYS:
        if key in entry and entry[key] is not None:
            out[key] = float(entry[key])
    return out


def _match_model_section(section: Any, model: str) -> Optional[Dict[str, float]]:
    if not isinstance(section, dict) or not model:
        return None
    ml = model.lower().strip()
    if not ml:
        return None
    # Exact (case-insensitive) key match
    for k, v in section.items():
        if str(k).lower() == "default":
            continue
        if str(k).lower() == ml and isinstance(v, dict):
            rates = _coerce_rates(v)
            return rates or None
    # Longest substring match: YAML key appears in model id (e.g. gpt-4o-mini before gpt-4o)
    best: Optional[Dict[str, float]] = None
    best_len = -1
    for k, v in section.items():
        if str(k).lower() == "default" or not isinstance(v, dict):
            continue
        kl = str(k).lower()
        if kl in ml and len(kl) > best_len:
            cand = _coerce_rates(v)
            if cand:
                best = cand
                best_len = len(kl)
    if best is not None:
        return best
    default = section.get("default")
    if isinstance(default, dict):
        rates = _coerce_rates(default)
        return rates or None
    return None


def lookup_external_pricing(
    payload: Dict[str, Any], provider_type: str, capability: str, model: str
) -> Optional[Dict[str, float]]:
    """Return rate dict from loaded YAML, or None."""
    providers = payload.get("providers")
    if not isinstance(providers, dict):
        return None
    prov = providers.get(provider_type)
    if not isinstance(prov, dict):
        return None
    if capability == "transcription":
        section = prov.get("transcription")
        return _match_model_section(section, model)
    # Every text-generation capability prices off the provider's ``text`` section. This list used to
    # be just ("speaker_detection", "summarization"), which silently returned None for gi / evidence
    # / cleaning / kg calls — so those (the bulk of GI spend) were unpriced and their cost events
    # dropped. That was the Mistral "12× undercount" (only summarization logged). Any text
    # capability → text pricing.
    if capability in (
        "speaker_detection",
        "summarization",
        "gi",
        "evidence",
        "cleaning",
        "kg",
    ):
        section = prov.get("text")
        return _match_model_section(section, model)
    return None


def load_pricing_assumptions_payload(path: Path) -> Dict[str, Any]:
    """Parse YAML file; raises if invalid or PyYAML missing."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load pricing assumptions")
    text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError("pricing assumptions root must be a mapping")
    return data


def get_loaded_table(
    configured_path: str, *, cwd: Optional[Path] = None
) -> Tuple[Optional[dict], Optional[Path]]:
    """Load (and cache) pricing table from disk.

    Returns:
        (payload dict with 'providers' etc., resolved path) or (None, None) if disabled/missing.
    """
    global _cache_resolved, _cache_mtime, _cache_payload
    resolved = resolve_assumptions_path(configured_path, cwd=cwd)
    if resolved is None:
        return None, None
    key = str(resolved.resolve())
    try:
        mtime = resolved.stat().st_mtime
    except OSError:
        return None, None
    if _cache_resolved == key and _cache_mtime == mtime and _cache_payload is not None:
        return _cache_payload, resolved
    payload = load_pricing_assumptions_payload(resolved)
    _cache_resolved = key
    _cache_mtime = mtime
    _cache_payload = payload
    logger.debug("Loaded pricing assumptions from %s", resolved)
    return payload, resolved


def _parse_iso_date(value: Any) -> Optional[_dt.date]:
    if value is None or value == "":
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return _dt.date.fromisoformat(s[:10])
    except ValueError:
        return None


def check_staleness(
    payload: Dict[str, Any],
    *,
    today: Optional[_dt.date] = None,
) -> Tuple[bool, List[str]]:
    """Return (is_stale, human-readable messages)."""
    day = today or _dt.date.today()
    messages: List[str] = []
    meta = payload.get("metadata")
    if not isinstance(meta, dict):
        return False, messages
    last = _parse_iso_date(meta.get("last_reviewed"))
    threshold_days = meta.get("stale_review_after_days")
    try:
        td = int(threshold_days) if threshold_days is not None else None
    except (TypeError, ValueError):
        td = None
    if last is not None and td is not None and td > 0:
        age = (day - last).days
        if age > td:
            messages.append(
                f"last_reviewed ({last}) is older than stale_review_after_days ({td}); "
                f"verify vendor pricing and update the YAML."
            )
    return bool(messages), messages


def format_status_report(
    configured_path: str,
    *,
    cwd: Optional[Path] = None,
    today: Optional[_dt.date] = None,
) -> str:
    """Human-readable report for CLI."""
    lines: List[str] = []
    lines.append("Pricing assumptions")
    lines.append("=" * 40)
    lines.append(f"Configured path: {configured_path!r}")
    payload, resolved = get_loaded_table(configured_path, cwd=cwd)
    if resolved is None:
        lines.append(
            "Resolved file: (not found — no rates are loaded, so cost estimates are unpriced)"
        )
        return "\n".join(lines) + "\n"
    lines.append(f"Resolved file: {resolved}")
    if payload:
        ver = payload.get("schema_version", "?")
        lines.append(f"schema_version: {ver}")
        meta = payload.get("metadata")
        if isinstance(meta, dict):
            for key in (
                "last_reviewed",
                "pricing_effective_date",
                "stale_review_after_days",
            ):
                if key in meta:
                    lines.append(f"{key}: {meta[key]}")
            urls = meta.get("source_urls")
            if isinstance(urls, dict):
                lines.append("source_urls:")
                for k, u in sorted(urls.items()):
                    lines.append(f"  {k}: {u}")
        stale, msgs = check_staleness(payload, today=today)
        if msgs:
            lines.append("")
            lines.append("Staleness:" if stale else "Note:")
            for m in msgs:
                lines.append(f"  - {m}")
    return "\n".join(lines) + "\n"
