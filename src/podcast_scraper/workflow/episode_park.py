"""Park an item whose processing keeps failing, so the nightly stops retrying it.

A failure is held in memory until the batch ends, under the stage it failed at: ``transcription``
for a podcast episode, ``fetch`` or ``metadata`` for a text item (``workflow.text_in``).
``commit_batch`` then counts it, but only when some other item in the same batch passed that
stage: a failure in a batch where nothing passed it is an endpoint outage, not this item, and
counting it would park the whole batch. An item that reaches
``Config.transcription_park_after_failures`` counted failures is parked: skipped before its
download or fetch from then on, with an error log line, a GlitchTip event and a policy incident
when it is parked. An item that passes clears its count. A parked item is released only by hand
(``parked-episodes --release``); an operator can also park one by hand (``--park``).

State lives in ``parked_items`` with a pipeline database configured (batch 3 item 46): one row
per item, for the whole corpus. ``parked_episodes.json`` beside the run's ``corpus_incidents.jsonl``
(the corpus parent for a multi-feed batch) is still written from the same state, and is what is read
without a database. A run that keeps no incident log parks nothing, either way.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, TypeVar

from podcast_scraper.utils.log_redaction import redact_for_log

logger = logging.getLogger(__name__)

PARK_AFTER_FAILURES = 2
STATE_FILE = "parked_episodes.json"
SCHEMA_VERSION = 1
LOG_MARKER = "EPISODE_PARKED"
TRANSCRIPTION = "transcription"

_lock = threading.Lock()
# state path -> episode id -> failure seen in this batch (with the stage it failed at)
_pending_failures: Dict[str, Dict[str, Dict[str, Any]]] = {}
# state path -> stage -> ids that passed that stage in this batch
_passed: Dict[str, Dict[str, set]] = {}

T = TypeVar("T")


def _on_rows() -> bool:
    from podcast_scraper.db.settings import pipeline_is_configured

    return pipeline_is_configured()


def _change_state(
    path: str, mutate: Callable[[Dict[str, Any]], T], **doc_fields: Any
) -> Tuple[Optional[T], Dict[str, Any]]:
    """Apply ``mutate`` to the state's ``episodes`` and save it: on rows in one transaction (the
    file then written from the same state), else on the file. Returns ``mutate``'s result and the
    document written; the result is ``None`` when the rows could not be changed (logged; raised
    under the strict setting), and the file is then left as it was."""
    if _on_rows():
        from podcast_scraper.db.operations_rows import apply_park_state

        held: Dict[str, Any] = {}

        def on_rows(episodes: Dict[str, Any]) -> T:
            out = mutate(episodes)
            held["episodes"] = episodes
            return out

        result = apply_park_state(on_rows)
        if "episodes" not in held or result is None:
            return None, {}
        doc = {"schema_version": SCHEMA_VERSION, **doc_fields, "episodes": held["episodes"]}
    else:
        doc = _load(path)
        result = mutate(doc["episodes"])
        doc.update(schema_version=SCHEMA_VERSION, **doc_fields)
    _save(path, doc)
    return result, doc


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def state_path_for(incident_log_path: Optional[str]) -> Optional[str]:
    """``parked_episodes.json`` beside the incident log; None when the run keeps no log."""
    if not incident_log_path or not str(incident_log_path).strip():
        return None
    return str(Path(incident_log_path).parent / STATE_FILE)


def _load(path: str) -> Dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema_version": SCHEMA_VERSION, "episodes": {}}
    if not isinstance(doc, dict) or not isinstance(doc.get("episodes"), dict):
        raise ValueError(f"{path}: not a parked-episodes file")
    return doc


def _save(path: str, doc: Dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".parked_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, target)


def parked_entry(incident_log_path: Optional[str], episode_id: Optional[str]) -> Optional[Dict]:
    """The episode's record when it is parked, else None."""
    path = state_path_for(incident_log_path)
    if path is None or not episode_id:
        return None
    try:
        if _on_rows():
            from podcast_scraper.db.operations_rows import park_entries

            entry = park_entries().get(episode_id)
        else:
            entry = _load(path)["episodes"].get(episode_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable state must not stop the nightly
        # Logged, and nothing is parked.
        logger.error("parked-episodes state unreadable, nothing parked: %s", exc)
        return None
    if isinstance(entry, dict) and entry.get("parked_at"):
        return entry
    return None


def note_failure(
    incident_log_path: Optional[str],
    episode_id: Optional[str],
    *,
    feed_url: Optional[str],
    exception_type: str,
    message: str,
    stage: str = TRANSCRIPTION,
) -> None:
    """Hold one failure at ``stage`` for this batch; ``commit_batch`` decides if it counts."""
    path = state_path_for(incident_log_path)
    if path is None or not episode_id:
        return
    with _lock:
        _pending_failures.setdefault(path, {})[episode_id] = {
            "at": _now(),
            "feed_url": feed_url,
            "exception_type": exception_type,
            "message": redact_for_log(message, max_len=500),
            "stage": stage,
        }


def note_passed(
    incident_log_path: Optional[str], episode_id: Optional[str], stage: str = TRANSCRIPTION
) -> None:
    """Record an item that passed ``stage`` in this batch (clears its count, and lets the batch's
    failures at that stage count)."""
    path = state_path_for(incident_log_path)
    if path is None or not episode_id:
        return
    with _lock:
        _passed.setdefault(path, {}).setdefault(stage, set()).add(episode_id)


def note_transcribed(incident_log_path: Optional[str], episode_id: Optional[str]) -> None:
    """Record a transcription that succeeded in this batch (clears the episode's count)."""
    note_passed(incident_log_path, episode_id, TRANSCRIPTION)


def _alert_parked(episode_id: str, entry: Dict[str, Any], state_path: str) -> None:
    last = entry["failures"][-1]
    stage = str(last.get("stage") or TRANSCRIPTION)
    logger.error(
        "%s episode_id=%s feed_url=%s failures=%d last=%s: %s; skipped until released with "
        "`parked-episodes --output-dir %s --release %s`",
        LOG_MARKER,
        episode_id,
        entry.get("feed_url"),
        len(entry["failures"]),
        last["exception_type"],
        last["message"],
        Path(state_path).parent,
        episode_id,
    )
    try:
        from podcast_scraper.utils.sentry_init import capture_enrichment_message

        capture_enrichment_message(
            f"Episode parked after {len(entry['failures'])} {stage} failures: {episode_id}",
            level="error",
            tags={"stage": stage, "episode_id": episode_id, "park": "parked"},
        )
    except Exception:  # pragma: no cover - telemetry must never break the pipeline
        logger.debug("park alert to GlitchTip skipped", exc_info=True)


def commit_batch(
    incident_log_path: Optional[str], park_after: int = PARK_AFTER_FAILURES
) -> Dict[str, Any]:
    """Count this batch's failures and park the episodes that reached ``park_after`` (0: off).

    Returns what it did: ``counted`` (bool), ``parked`` and ``cleared`` (episode ids).
    """
    path = state_path_for(incident_log_path)
    with _lock:
        failures = _pending_failures.pop(path, {}) if path else {}
        passed = _passed.pop(path, {}) if path else {}
    result: Dict[str, Any] = {"counted": False, "parked": [], "cleared": []}
    if path is None or park_after <= 0 or (not failures and not passed):
        return result
    # A stage's failures count only when another item passed that stage in the batch.
    uncounted: Dict[str, List[str]] = {}
    for eid, failure in list(failures.items()):
        stage = str(failure.get("stage") or TRANSCRIPTION)
        if not passed.get(stage):
            uncounted.setdefault(stage, []).append(eid)
            del failures[eid]
    for stage, eids in sorted(uncounted.items()):
        logger.warning(
            "park: %d %s failure(s) not counted, no item passed %s in this batch "
            "(an endpoint outage is not the item's fault): %s",
            len(eids),
            stage,
            stage,
            ", ".join(sorted(eids)),
        )
    if not failures and not any(passed.values()):
        return result

    def count(episodes: Dict[str, Any]) -> Dict[str, Any]:
        _count_batch(episodes, failures, passed, park_after, result)
        return result

    try:
        done, doc = _change_state(path, count, park_after_failures=park_after)
    except (OSError, ValueError) as exc:
        logger.error("parked-episodes state unreadable, this batch not counted: %s", exc)
        return {"counted": False, "parked": [], "cleared": []}
    if done is None:
        logger.error("parked-episodes rows not changed, this batch not counted")
        return {"counted": False, "parked": [], "cleared": []}
    result["counted"] = True
    episodes = doc["episodes"]
    for eid in result["parked"]:
        _alert_parked(eid, episodes[eid], path)
        from podcast_scraper.utils.corpus_incidents import append_corpus_incident

        stage = str(episodes[eid]["failures"][-1].get("stage") or TRANSCRIPTION)
        append_corpus_incident(
            incident_log_path,
            scope="episode",
            category="policy",
            message=f"parked after {len(episodes[eid]['failures'])} {stage} failures",
            exception_type="EpisodeParked",
            stage=stage,
            feed_url=episodes[eid].get("feed_url"),
            episode_id=eid,
        )
    return result


def _count_batch(
    episodes: Dict[str, Any],
    failures: Dict[str, Dict[str, Any]],
    passed: Dict[str, set],
    park_after: int,
    result: Dict[str, Any],
) -> None:
    """Count the batch into ``episodes``: clear what passed, add what failed, park at the limit."""
    # A pass clears only that stage's failures: a text item whose fetch passed and whose
    # metadata failed keeps counting its metadata failures.
    for stage, passed_ids in sorted(passed.items()):
        for eid in sorted(passed_ids):
            entry = episodes.get(eid)
            if entry is None or entry.get("parked_at"):
                continue
            kept = [f for f in entry["failures"] if (f.get("stage") or TRANSCRIPTION) != stage]
            if len(kept) == len(entry["failures"]):
                continue
            if kept:
                entry["failures"] = kept
            else:
                del episodes[eid]
            if eid not in result["cleared"]:
                result["cleared"].append(eid)
    for eid, failure in sorted(failures.items()):
        entry = episodes.setdefault(
            eid, {"feed_url": failure.get("feed_url"), "failures": [], "parked_at": None}
        )
        if entry.get("parked_at"):
            continue
        entry["failures"].append(
            {k: failure[k] for k in ("at", "exception_type", "message", "stage")}
        )
        if len(entry["failures"]) >= park_after:
            entry["parked_at"] = _now()
            result["parked"].append(eid)


def list_episodes(corpus_dir: str) -> Dict[str, Any]:
    """The park state: parked episodes and those still counting (the rows, else the corpus
    parent's state file)."""
    if _on_rows():
        from podcast_scraper.db.operations_rows import park_entries

        return {"schema_version": SCHEMA_VERSION, "episodes": park_entries()}
    return _load(str(Path(corpus_dir) / STATE_FILE))


def park(corpus_dir: str, episode_ids: Iterable[str], *, reason: str) -> List[str]:
    """Park episodes by hand (an operator who already knows an episode hangs).

    Returns the ids newly parked; one already parked is left as it is.
    """
    path = str(Path(corpus_dir) / STATE_FILE)
    wanted = list(dict.fromkeys(episode_ids))

    def park_them(episodes: Dict[str, Any]) -> List[str]:
        newly = []
        for eid in wanted:
            entry = episodes.setdefault(eid, {"feed_url": None, "failures": [], "parked_at": None})
            if entry.get("parked_at"):
                continue
            entry["failures"].append(
                {"at": _now(), "exception_type": "ParkedByHand", "message": reason}
            )
            entry["parked_at"] = _now()
            newly.append(eid)
        return newly

    with _lock:
        newly, _doc = _change_state(path, park_them)
    for eid in newly or []:
        logger.warning("%s parked by hand episode_id=%s: %s", LOG_MARKER, eid, reason)
    return newly or []


def release(corpus_dir: str, episode_ids: Iterable[str], *, all_parked: bool = False) -> List[str]:
    """Drop parked episodes (and their failure history) so the next batch tries them again.

    Raises KeyError naming any id that is not parked; nothing is changed then.
    """
    path = str(Path(corpus_dir) / STATE_FILE)
    asked = list(dict.fromkeys(episode_ids))

    def release_them(episodes: Dict[str, Any]) -> Tuple[List[str], List[str]]:
        # Returns (released, unknown); with an unknown id nothing is changed. Not raised here, so
        # a refusal is not taken for a failed write of the rows.
        parked = sorted(e for e, v in episodes.items() if v.get("parked_at"))
        wanted = parked if all_parked else asked
        unknown = [e for e in wanted if e not in parked]
        if unknown:
            return [], unknown
        for eid in wanted:
            del episodes[eid]
        return wanted, []

    with _lock:
        done, _doc = _change_state(path, release_them)
    released, unknown = done or ([], [])
    if unknown:
        raise KeyError(", ".join(unknown))
    for eid in released:
        logger.warning("%s released episode_id=%s", LOG_MARKER, eid)
    return released


def _reset_for_tests() -> None:
    with _lock:
        _pending_failures.clear()
        _passed.clear()
