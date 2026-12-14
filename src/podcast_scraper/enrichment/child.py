"""One corpus enricher's run in a child process (docs/wip/ENRICHMENT-CORPUS-CHILD-PROCESSES.md).

As threads of one process the corpus enrichers share one interpreter lock: prod's run b333828f
(2026-12-10) used at most 1.04 cores and two enrichers passed their 300 s caps; on a rehearsal
clone the six took 245.9 s as threads and 77.3 s as processes. A cap that fires on a thread
leaves it running. A child is killed with its process group.

The parent (:func:`run_in_child`) sends the pickled enricher, its call and the run context over
stdin and reads the pickled result, or the exception to re-raise, from stdout. The child
(:func:`main`, ``python -m podcast_scraper.enrichment.child``) logs to stderr. It reads corpus
rows over one ``corpus_ro`` connection and opens no ``pipeline_rw`` engine: the parent publishes.

Cancellation: the child's ``ctx.cancel_event`` is a fresh event that nothing sets (:func:`_call`),
so a walk's cancel checks never fire here; a cap or a cancel ends the child by killing its
process group (SIGTERM, then SIGKILL after :data:`KILL_GRACE_S`). Fable review P-L3.

One connection, no overflow (:func:`child_env`): a second read while one is open waits for the
pool and then fails. Only deterministic corpus enrichers run here (``executor._runs_in_child``),
and in Common's (checked 2026-12-14, fable review P-L4) each one reads from one thread at a time:
a ``sync_enricher`` body, or one ``asyncio.to_thread`` awaited before the next
(``topic_consensus``, ``topic_similarity``); none uses ``gather`` or a thread pool. Not checked: a
read nested inside another on the same thread, which would also need a second connection.
"""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
import signal
import sys
from dataclasses import fields
from typing import Any

from podcast_scraper.db import engines, settings
from podcast_scraper.enrichment.protocol import EnricherResult, RunContext

logger = logging.getLogger(__name__)

#: A child's ``application_name`` is this and its enricher id, so ``pg_stat_activity`` counts them.
CHILD_APPLICATION_PREFIX = "enrich-child:"
#: How often the server checks that a child's connection still has its client, in ms.
CLIENT_CHECK_INTERVAL_MS = 1000
#: How long a child has between SIGTERM and SIGKILL.
KILL_GRACE_S = 5.0
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def child_env(enricher_id: str) -> dict[str, str]:
    """The child's environment: the parent's, with one ``corpus_ro`` connection, its name, the
    server-side client check and the parent's import path."""
    env = dict(os.environ)
    env[settings.ENV_CORPUS_POOL_SIZE] = "1"
    env[settings.ENV_CORPUS_MAX_OVERFLOW] = "0"
    env[engines.ENV_APPLICATION_NAME] = f"{CHILD_APPLICATION_PREFIX}{enricher_id}"[:63]
    env[engines.ENV_CLIENT_CHECK_INTERVAL_MS] = str(CLIENT_CHECK_INTERVAL_MS)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    return env


async def run_in_child(
    python: str,
    enricher: Any,
    method: str,
    kwargs: dict[str, Any],
    ctx: RunContext,
) -> EnricherResult:
    """``enricher.<method>(**kwargs, ctx=ctx)`` in a child process; its result, or its exception
    raised here. Cancelling this (the executor's cap, a cancelled run) kills the child's process
    group before the cancel goes on."""
    context = {f.name: getattr(ctx, f.name) for f in fields(ctx) if f.name != "cancel_event"}
    payload = pickle.dumps(
        {
            "enricher": enricher,
            "method": method,
            "kwargs": kwargs,
            "ctx": context,
            "log_level": logging.getLogger().getEffectiveLevel(),
        }
    )
    proc = await asyncio.create_subprocess_exec(
        python,
        "-m",
        "podcast_scraper.enrichment.child",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env=child_env(ctx.enricher_id),
        start_new_session=True,
    )
    try:
        out, _ = await proc.communicate(payload)
    finally:
        if proc.returncode is None:
            await _kill_group(proc)
    if proc.returncode != 0 or not out:
        raise ChildFailed(f"{ctx.enricher_id}: child exited {proc.returncode} without a result")
    # From this process's own child, over its private pipe, written by this same code.
    kind, value = pickle.loads(out)  # nosec B301
    if kind == "raise":
        raise value
    result: EnricherResult = value
    return result


class ChildFailed(RuntimeError):
    """The child ended without a result (killed, crashed before answering)."""


async def _kill_group(proc: asyncio.subprocess.Process) -> None:
    """SIGTERM to the child's process group, SIGKILL after :data:`KILL_GRACE_S`; reaps the child.
    Its grandchildren are in the group too."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=KILL_GRACE_S)
    except asyncio.TimeoutError:
        pass
    # The group outlives the child while any member does (a grandchild that ignored SIGTERM).
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()
    logger.warning("enrichment: killed child %s and its process group", proc.pid)


def main() -> int:
    """Read the call from stdin, run it, write ``("ok", result)`` or ``("raise", exc)``."""
    out = os.fdopen(os.dup(1), "wb")
    # Anything the enricher prints goes to stderr; stdout carries only the answer.
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    # From the parent that started this process, over its private pipe (run_in_child).
    call = pickle.loads(sys.stdin.buffer.read())  # nosec B301
    logging.basicConfig(level=call["log_level"], format=_LOG_FORMAT, stream=sys.stderr)
    engines.refuse_pipeline_engine(
        "an enricher's child process does not write corpus rows; its parent publishes them"
    )
    try:
        answer: tuple[str, Any] = ("ok", asyncio.run(_call(call)))
    except Exception as exc:  # noqa: BLE001 - every failure goes back to the parent
        answer = ("raise", exc)
    try:
        data = pickle.dumps(answer)
    except Exception as exc:  # noqa: BLE001 - an exception that does not pickle
        data = pickle.dumps(("raise", RuntimeError(f"{type(answer[1]).__name__}: {answer[1]}")))
        logger.debug("enrichment child: answer did not pickle: %s", exc)
    out.write(data)
    out.flush()
    return 0


async def _call(call: dict[str, Any]) -> EnricherResult:
    ctx = RunContext(**call["ctx"], cancel_event=asyncio.Event())
    method = getattr(call["enricher"], call["method"])
    result: EnricherResult = await method(**call["kwargs"], ctx=ctx)
    return result


__all__ = [
    "CHILD_APPLICATION_PREFIX",
    "ChildFailed",
    "child_env",
    "main",
    "run_in_child",
]

if __name__ == "__main__":
    sys.exit(main())
