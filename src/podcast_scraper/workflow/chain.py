"""The nightly as a chain of processes (RFC-145): pipeline, then index, then derive.

Each link replaces itself with the next (``os.execv``), in the same container and memory limit, so
only one link's memory is ever charged. This module is what the links share: the handoff directory
(``<corpus>/.podcast_scraper/chain/<chain_id>/``) that carries what the next link needs and every
link's step, the chain's one exit code, and :func:`exec_next`. Every file is written to a temporary
name and renamed. Off unless ``PODCAST_NIGHTLY_CHAIN`` is set: then every path keeps its old shape.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

from podcast_scraper.obs.events import emit_event

logger = logging.getLogger(__name__)

CHAIN_ENV = "PODCAST_NIGHTLY_CHAIN"
SCHEMA = 1

LINK_PIPELINE = "pipeline"
LINK_INDEX = "index"
LINK_DERIVE = "derive"

#: Where the chain started: a pipeline run, or ``cli index --with-clusters`` (the queued index job).
ORIGIN_PIPELINE = "pipeline"
ORIGIN_INDEX_CLI = "index_cli"
#: `cli index`'s codes for a lock give-up and a failed build, kept on that path (§5).
INDEX_CLI_BUSY = 5
INDEX_CLI_FAILED = 6

#: The module each link runs as, with ``--chain <handoff>``.
LINK_MODULES = {
    LINK_INDEX: "podcast_scraper.search.reindex",
    LINK_DERIVE: "podcast_scraper.workflow.derive",
}

#: A chain directory is kept this long after a failed chain, for diagnosis.
KEEP_FAILED_DAYS = 7

_HANDOFF = "handoff.json"
_CONFIG = "config.json"
_CHANGED = "changed.json"
_FINGERPRINTS = "fingerprints.json"
#: ``leases.kept_alive`` names its heartbeat thread ``lease-heartbeat-<holder>``.
_LEASE_THREAD_PREFIX = "lease-heartbeat-"


class HandoffError(RuntimeError):
    """The handoff is missing, unreadable or of another schema: the link cannot run."""


class LeaseHeldAtExec(RuntimeError):
    """A database lease is kept alive in this process; its heartbeat would die at the exec and the
    lease would stay taken until its time to live ran out."""


def chain_enabled() -> bool:
    """``PODCAST_NIGHTLY_CHAIN`` is on (``1``, ``true``, ``yes``, ``on``)."""
    return os.environ.get(CHAIN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def chain_root(corpus_parent: Path) -> Path:
    """The directory that holds every chain directory of ``corpus_parent``."""
    return Path(corpus_parent) / ".podcast_scraper" / "chain"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, data: Any) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HandoffError(f"chain: cannot read {path}: {exc}") from exc


def new_chain(
    corpus_parent: Path,
    *,
    config_dump: Dict[str, Any],
    delta: Any,
    origin: str,
    rebuild: bool = False,
) -> Path:
    """Write a new chain directory for ``corpus_parent`` and return its handoff's path.

    ``config_dump`` is the index ``Config``'s ``model_dump(mode="json")``. ``delta`` is the run's
    ``CorpusDelta``, or None when it could not be computed (the index then runs unscoped, and the
    themes' empty-delta skip does not apply)."""
    chain_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    directory = chain_root(corpus_parent) / chain_id
    directory.mkdir(parents=True)
    _write_json(directory / _CONFIG, config_dump)
    corpus_delta: Dict[str, Any] = {"computed": False, "is_empty": False, "summary": None}
    if delta is not None:
        _write_json(directory / _CHANGED, delta.changed_metadata_relpaths(Path(corpus_parent)))
        _write_json(directory / _FINGERPRINTS, dict(delta.fingerprints))
        corpus_delta = {
            "computed": True,
            "is_empty": bool(delta.is_empty),
            "summary": delta.summary(),
            "changed_metadata_relpaths": _CHANGED,
            "fingerprints": _FINGERPRINTS,
        }
    handoff = directory / _HANDOFF
    _write_json(
        handoff,
        {
            "schema": SCHEMA,
            "chain_id": chain_id,
            "origin": origin,
            "corpus_parent": str(corpus_parent),
            "config_json": _CONFIG,
            "rebuild": bool(rebuild),
            "corpus_delta": corpus_delta,
            "index_lock_fd": None,
            "steps": [],
            "next": LINK_INDEX,
        },
    )
    return handoff


def read_handoff(handoff: Path) -> Dict[str, Any]:
    """The handoff, or :class:`HandoffError`."""
    data = _read_json(Path(handoff))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise HandoffError(f"chain: {handoff} is not a schema {SCHEMA} handoff")
    return data


def _update(handoff: Path, **fields: Any) -> Dict[str, Any]:
    data = read_handoff(handoff)
    data.update(fields)
    _write_json(Path(handoff), data)
    return data


def handoff_config(handoff: Path) -> Dict[str, Any]:
    """The index ``Config`` dump the chain was started with."""
    data = read_handoff(handoff)
    loaded = _read_json(Path(handoff).parent / str(data["config_json"]))
    if not isinstance(loaded, dict):
        raise HandoffError(f"chain: {handoff}'s config is not an object")
    return loaded


def handoff_changed_paths(handoff: Path) -> Optional[List[str]]:
    """The metadata paths the delta marked changed, or None without a delta."""
    delta = read_handoff(handoff)["corpus_delta"]
    if not delta.get("computed"):
        return None
    return [str(p) for p in _read_json(Path(handoff).parent / delta["changed_metadata_relpaths"])]


def handoff_fingerprints(handoff: Path) -> Optional[Dict[str, str]]:
    """The fingerprints the manifest advances to, or None without a delta."""
    delta = read_handoff(handoff)["corpus_delta"]
    if not delta.get("computed"):
        return None
    loaded = _read_json(Path(handoff).parent / delta["fingerprints"])
    return {str(k): str(v) for k, v in dict(loaded).items()}


def begin_step(handoff: Path, link: str) -> None:
    """Open ``link``'s step as ``running``: a link that dies leaves it so, naming the link."""
    data = read_handoff(handoff)
    data["steps"].append(
        {"link": link, "status": "running", "rc": None, "started_at": _now(), "ended_at": None}
    )
    _write_json(Path(handoff), data)


def end_step(handoff: Path, link: str, *, status: str, rc: int) -> None:
    """Close ``link``'s open step with its status (``succeeded`` or ``failed``) and code."""
    data = read_handoff(handoff)
    for step in reversed(data["steps"]):
        if step["link"] == link and step["ended_at"] is None:
            step.update(status=status, rc=int(rc), ended_at=_now())
            break
    else:
        raise HandoffError(f"chain: {handoff} has no open {link} step")
    _write_json(Path(handoff), data)


def record_index_lock_fd(handoff: Path, fd: int) -> None:
    """Record the inherited descriptor that holds the index write lock, for the derive link."""
    _update(handoff, index_lock_fd=int(fd))


def _step(data: Dict[str, Any], link: str) -> Optional[Dict[str, Any]]:
    found = [s for s in data.get("steps", []) if s.get("link") == link]
    return found[-1] if found else None


def chain_exit_code(data: Dict[str, Any]) -> int:
    """The chain's one exit code (RFC-145 §5), computed by the last link that runs.

    From ``cli index``: the index's own code (5 a lock give-up, 6 a failed build), which the job
    row's ``error_reason`` is read from. From a pipeline run: 1 when the pipeline link returned
    non-zero or the index failed, else 0. A failed derivation never changes it (Decision 2)."""
    index = _step(data, LINK_INDEX)
    index_rc = int(index["rc"]) if index and index.get("rc") is not None else 1
    if data.get("origin") == ORIGIN_INDEX_CLI:
        return index_rc
    pipeline = _step(data, LINK_PIPELINE)
    pipeline_rc = int(pipeline["rc"]) if pipeline and pipeline.get("rc") is not None else 0
    return 1 if pipeline_rc != 0 or index_rc != 0 else 0


#: Each link's run event (RFC-145 §5); an alert keys on ``status`` being exactly ``failed``.
LINK_EVENTS = {LINK_INDEX: "corpus_index.completed", LINK_DERIVE: "corpus_derive.completed"}


def link_completed(
    handoff: Path,
    link: str,
    *,
    status: str,
    duration_s: float,
    error_class: Optional[str] = None,
) -> None:
    """Emit ``link``'s completed event: ``status`` is ``succeeded`` or ``failed``, nothing else."""
    if status not in {"succeeded", "failed"}:
        raise ValueError(f"chain: a link's status is succeeded or failed, not {status!r}")
    emit_event(
        LINK_EVENTS[link],
        chain_id=read_handoff(handoff)["chain_id"],
        status=status,
        duration_s=round(duration_s, 3),
        error_class=error_class,
    )


def finish(handoff: Path) -> int:
    """End the chain: emit ``nightly_chain.completed`` with every step, remove the directory when
    every step succeeded, and return the exit code. Only the last link that runs calls it."""
    data = read_handoff(handoff)
    code = chain_exit_code(data)
    emit_event(
        "nightly_chain.completed",
        chain_id=data["chain_id"],
        origin=data.get("origin"),
        exit_code=code,
        steps=[
            {"link": s.get("link"), "status": s.get("status"), "rc": s.get("rc")}
            for s in data["steps"]
        ],
    )
    if all(s.get("status") == "succeeded" for s in data["steps"]):
        shutil.rmtree(Path(handoff).parent, ignore_errors=True)
    return code


def prune_old_chains(corpus_parent: Path, *, days: int = KEEP_FAILED_DAYS) -> int:
    """Remove chain directories older than ``days`` (the pipeline link's start); return how many."""
    root = chain_root(corpus_parent)
    if not root.is_dir():
        return 0
    cutoff = time.time() - days * 86400
    removed = 0
    for directory in root.iterdir():
        try:
            if directory.is_dir() and directory.stat().st_mtime < cutoff:
                shutil.rmtree(directory)
                removed += 1
        except OSError as exc:
            logger.warning("chain: could not prune %s: %s", directory, exc)
    return removed


#: Set by ``cli.main``: only a process that will exec the next link may start a chain, so no
#: other entry (a test, an in-process run) writes a handoff nothing would exec.
_ARMED = False
#: The handoff a finalize or ``cli index`` wrote in this process, for ``cli.main`` to exec.
_PENDING: Optional[Path] = None


def arm() -> None:
    """``cli.main``'s call at its start: this process execs a chain a finalize starts."""
    global _ARMED, _PENDING
    _ARMED = True
    _PENDING = None


def armed() -> bool:
    """A finalize starts a chain instead of indexing: the flag is on and ``cli.main`` armed it."""
    return _ARMED and chain_enabled()


def _reset_for_tests() -> None:
    global _ARMED, _PENDING
    _ARMED = False
    _PENDING = None


def start_pipeline_chain(corpus_parent: Path, *, config_dump: Dict[str, Any], delta: Any) -> Path:
    """A finalize's start of a chain where it indexed before: prune old chain directories, write
    the handoff, open the pipeline link's step (``cli.main`` closes it with the run's code), and
    leave the handoff for ``cli.main`` to exec."""
    global _PENDING
    prune_old_chains(Path(corpus_parent))
    handoff = new_chain(
        Path(corpus_parent), config_dump=config_dump, delta=delta, origin=ORIGIN_PIPELINE
    )
    begin_step(handoff, LINK_PIPELINE)
    _PENDING = handoff
    return handoff


def start_index_cli_chain(
    corpus_parent: Path, *, config_dump: Dict[str, Any], rebuild: bool
) -> Path:
    """``cli index --with-clusters``'s start of a chain: the chain without its pipeline link."""
    global _PENDING
    prune_old_chains(Path(corpus_parent))
    handoff = new_chain(
        Path(corpus_parent),
        config_dump=config_dump,
        delta=None,
        origin=ORIGIN_INDEX_CLI,
        rebuild=rebuild,
    )
    _PENDING = handoff
    return handoff


def take_pending() -> Optional[Path]:
    """The handoff this process wrote and has not exec'd, cleared."""
    global _PENDING
    handoff, _PENDING = _PENDING, None
    return handoff


def run_pending(rc: int) -> int:
    """``cli.main``'s end, after ``pipeline_run.completed``: exec the index link when this
    process started a chain, else return ``rc``. The pipeline link's step closes with ``rc``.

    A lease kept alive here closes the index step as failed and ends the chain."""
    handoff = take_pending()
    if handoff is None:
        return rc
    from_cli = read_handoff(handoff).get("origin") == ORIGIN_INDEX_CLI
    if not from_cli:
        end_step(handoff, LINK_PIPELINE, status="succeeded" if rc == 0 else "failed", rc=int(rc))
    try:
        exec_next(handoff, LINK_INDEX)
    except LeaseHeldAtExec as exc:
        logger.error("chain: index link not started: %s", exc)
        begin_step(handoff, LINK_INDEX)
        end_step(handoff, LINK_INDEX, status="failed", rc=INDEX_CLI_FAILED if from_cli else 1)
        link_completed(
            handoff, LINK_INDEX, status="failed", duration_s=0.0, error_class=type(exc).__name__
        )
        return finish(handoff)


def _chain_started(chain_id: str) -> Optional[datetime]:
    try:
        return datetime.strptime(chain_id.split("-", 1)[0], "%Y%m%dT%H%M%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError:
        return None


def chain_after_exit(corpus_parent: Path, *, since: Optional[str]) -> Optional[Dict[str, Any]]:
    """For the API's job monitor after a non-zero exit: the newest chain of ``corpus_parent``
    started at or after ``since`` (the job's ISO start), as its ``chain_id`` and its last step's
    ``link``, ``status`` and ``rc``; None when the job started no chain. A link the kernel killed
    leaves its step ``running``."""
    if not since:
        return None
    try:
        start = datetime.fromisoformat(str(since).replace("Z", "+00:00")).replace(microsecond=0)
    except ValueError:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    root = chain_root(Path(corpus_parent))
    if not root.is_dir():
        return None
    candidates = []
    for directory in root.iterdir():
        begun = _chain_started(directory.name)
        if begun is not None and begun >= start and (directory / _HANDOFF).is_file():
            candidates.append((begun, directory.name, directory))
    for _, _, directory in sorted(candidates, reverse=True):
        try:
            data = read_handoff(directory / _HANDOFF)
        except HandoffError:
            continue
        steps = data.get("steps") or []
        last = steps[-1] if steps else {}
        return {
            "chain_id": data.get("chain_id", directory.name),
            "corpus_parent": data.get("corpus_parent"),
            "link": last.get("link"),
            "status": last.get("status"),
            "rc": last.get("rc"),
        }
    return None


def _kept_alive_leases() -> List[str]:
    return [
        t.name[len(_LEASE_THREAD_PREFIX) :]
        for t in threading.enumerate()
        if t.is_alive() and t.name.startswith(_LEASE_THREAD_PREFIX)
    ]


def exec_next(handoff: Path, link: str) -> NoReturn:
    """Replace this process with ``link``: ``python -m <module> --chain <handoff>``.

    Refuses (:class:`LeaseHeldAtExec`) while a database lease is kept alive here. Then it runs the
    ``atexit`` handlers (logging, the error reporter's flush, the trace exporter), flushes standard
    output and error, and execs. The process id, the container, its memory cgroup and the open
    standard streams carry over; other threads and non-inheritable descriptors do not."""
    held = _kept_alive_leases()
    if held:
        raise LeaseHeldAtExec(f"chain: leases kept alive at the exec to {link}: {', '.join(held)}")
    _update(handoff, next=link)
    argv = [sys.executable, "-m", LINK_MODULES[link], "--chain", str(handoff)]
    logger.info("chain: exec %s", " ".join(argv[1:]))
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, argv)
    raise AssertionError("os.execv returned")  # pragma: no cover
