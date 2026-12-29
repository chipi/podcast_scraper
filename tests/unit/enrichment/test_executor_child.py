"""Corpus enrichers of the deterministic tier run in child processes
(docs/wip/ENRICHMENT-CORPUS-CHILD-PROCESSES.md).

Prod's run b333828f (2026-12-10) ran its corpus enrichers as threads of one process: at most 1.04
cores, two of them past their 300 s caps. On the rehearsal clone the six took 245.9 s as threads
and 77.3 s as processes. A cap that fires on a thread leaves it running; on a child it kills the
child's process group, and Postgres drops the child's statement once its client is gone.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import text

from podcast_scraper.db import engines, enrichment_rows, settings
from podcast_scraper.enrichment.executor import CHILD_APPLICATION_PREFIX, EnrichmentExecutor
from podcast_scraper.enrichment.protocol import (
    EnricherManifest,
    EnricherResult,
    EnricherScope,
    EnricherSet,
    EnricherTier,
    EpisodeArtifactBundle,
    RunContext,
    STATUS_OK,
)
from podcast_scraper.enrichment.registry import EnricherRegistry
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401


def _manifest(eid: str, tier: EnricherTier = EnricherTier.DETERMINISTIC) -> EnricherManifest:
    return EnricherManifest(
        id=eid,
        version="1.0.0",
        scope=EnricherScope.CORPUS,
        tier=tier,
        reads=[".kg.json"],
        writes=f"{eid}.json",
        description="test",
    )


class Probe:
    """Says where it ran, and on request waits for others to start, holds its slot, starts a
    grandchild, sleeps in Postgres or asks for a ``pipeline_rw`` engine."""

    def __init__(
        self,
        eid: str,
        *,
        tier: EnricherTier = EnricherTier.DETERMINISTIC,
        meet: int = 0,
        hold_s: float = 0.0,
        grandchild: bool = False,
        pg_sleep_s: float = 0.0,
        pipeline: bool = False,
    ) -> None:
        self._manifest = _manifest(eid, tier)
        self.meet = meet
        self.hold_s = hold_s
        self.grandchild = grandchild
        self.pg_sleep_s = pg_sleep_s
        self.pipeline = pipeline

    @property
    def manifest(self) -> EnricherManifest:
        return self._manifest

    async def enrich(
        self,
        *,
        bundle: EpisodeArtifactBundle | None,
        corpus_root: Path,
        all_bundles: Any,
        config: dict,
        ctx: RunContext,
    ) -> EnricherResult:
        eid = self._manifest.id
        marks = corpus_root / "marks"
        marks.mkdir(exist_ok=True)
        started = time.time()
        (marks / f"{eid}.pid").write_text(str(os.getpid()))
        if self.grandchild:
            sleeper = subprocess.Popen(["sleep", "60"])
            (marks / f"{eid}.grandchild").write_text(str(sleeper.pid))
        if self.pipeline:
            engines.pipeline_rw_engine()
        if self.pg_sleep_s:
            with engines.corpus_ro_engine().connect() as conn:
                conn.execute(text("SELECT pg_sleep(:s)"), {"s": self.pg_sleep_s})
        if self.meet:
            (marks / f"{eid}.started").touch()
            deadline = time.monotonic() + MEET_S
            while len(list(marks.glob("*.started"))) < self.meet and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
        await asyncio.sleep(self.hold_s)
        data = {
            "pid": os.getpid(),
            "pgid": os.getpgid(0),
            "started": started,
            "ended": time.time(),
            "corpus_ro_connections": int(os.environ.get(settings.ENV_CORPUS_POOL_SIZE, "-1"))
            + int(os.environ.get(settings.ENV_CORPUS_MAX_OVERFLOW, "-1")),
            "application_name": engines.application_name_args().get("application_name"),
        }
        return EnricherResult(status=STATUS_OK, data=data, records_written=1)


# A cap counts from the child's spawn, start-up included. Under coverage a child took 1.56 to
# 1.71 s to write its first mark on a laptop (2026-12-15), and longer on CI's runner, so a 2 s cap
# could end the run before the probe started: the cap test then found no marks, and the cancel
# test waited for one forever (test-unit's 25-minute timeout, run 49479059598). A cap a test
# means to reach is CAP_S; one it must not reach is NO_CAP_S.
CAP_S = 8
NO_CAP_S = 120
# A probe that meets others waits this long at most for them to start. On CI's runner children
# started up to 2.8 s apart, so four 0.5 s holds never overlapped and the cap test saw 1 at once
# (job 157473337031, 2026-12-22).
MEET_S = 60


def _executor(root: Path, probes: list[Probe], children: int, cap_s: int = 2) -> EnrichmentExecutor:
    registry = EnricherRegistry()
    for p in probes:
        registry.register(p)
    return EnrichmentExecutor(
        corpus_root=root,
        registry=registry,
        enricher_set=EnricherSet(
            enabled_enrichers=[p.manifest.id for p in probes],
            per_enricher_config={
                p.manifest.id: {"expected_duration_s": cap_s}
                for p in probes
                if p.pg_sleep_s or p.grandchild
            },
        ),
        child_processes=children,
    )


def _run(root: Path, probes: list[Probe], children: int, cap_s: int = 2) -> Any:
    return asyncio.run(_executor(root, probes, children, cap_s).run())


#: What each enricher's publish was given in the test's run, by enricher id (the parent publishes
#: a child's result).
_PUBLISHED: dict[str, enrichment_rows.RunOutputs] = {}


@pytest.fixture(autouse=True)
def _held_publishes(monkeypatch: pytest.MonkeyPatch) -> None:
    _PUBLISHED.clear()

    def publish(_root: Path, enricher_id: str, *, run: enrichment_rows.RunOutputs) -> str:
        _PUBLISHED[enricher_id] = run
        return "published"

    monkeypatch.setattr(enrichment_rows, "publish_after_run", publish)


def _data(root: Path, eid: str) -> dict[str, Any]:
    envelope = _PUBLISHED[eid].envelopes[f"enrichments/{eid}.json"]
    data: dict[str, Any] = envelope["data"]
    return data


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child of this process stays a zombie until reaped; a zombie holds nothing.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]
    except (FileNotFoundError, IndexError):
        return False
    return state != "Z"


def _gone_within(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def test_a_corpus_enricher_runs_in_its_own_process_group(tmp_path: Path) -> None:
    result = _run(tmp_path, [Probe("probe")], children=2)
    assert result.status == STATUS_OK
    data = _data(tmp_path, "probe")
    assert data["pid"] != os.getpid()
    assert data["pgid"] == data["pid"] != os.getpgid(0)


def test_with_no_children_it_runs_in_process_as_before(tmp_path: Path) -> None:
    _run(tmp_path, [Probe("probe")], children=0)
    assert _data(tmp_path, "probe")["pid"] == os.getpid()


def test_other_tiers_stay_in_process(tmp_path: Path) -> None:
    _run(tmp_path, [Probe("web", tier=EnricherTier.WEB)], children=2)
    assert _data(tmp_path, "web")["pid"] == os.getpid()


def test_no_more_children_run_at_once_than_the_cap(tmp_path: Path) -> None:
    # Each waits until two have started, so the cap's two always overlap however slowly a child
    # starts; a third at once overlaps them only within the 0.5 s hold.
    probes = [Probe(f"p{i}", meet=2, hold_s=0.5) for i in range(4)]
    _run(tmp_path, probes, children=2)
    spans = [
        (_data(tmp_path, p.manifest.id)["started"], _data(tmp_path, p.manifest.id)["ended"])
        for p in probes
    ]
    most = max(sum(1 for s, e in spans if s <= t < e) for t, _ in spans)
    assert most == 2, spans


def test_a_child_has_one_corpus_ro_connection_and_names_itself(tmp_path: Path) -> None:
    _run(tmp_path, [Probe("probe")], children=1)
    data = _data(tmp_path, "probe")
    assert data["corpus_ro_connections"] == 1
    assert data["application_name"] == f"{CHILD_APPLICATION_PREFIX}probe"


def test_the_cap_kills_the_child_and_its_process_group(tmp_path: Path) -> None:
    result = _run(tmp_path, [Probe("stuck", hold_s=60, grandchild=True)], children=1, cap_s=CAP_S)
    assert result.per_enricher_metrics["stuck"].runs_timeout == 1
    child = int((tmp_path / "marks" / "stuck.pid").read_text())
    grandchild = int((tmp_path / "marks" / "stuck.grandchild").read_text())
    assert _gone_within(child, 5)
    assert _gone_within(grandchild, 5)


def test_a_cancelled_run_kills_the_child_and_its_process_group(tmp_path: Path) -> None:
    executor = _executor(
        tmp_path, [Probe("long", hold_s=60, grandchild=True)], children=1, cap_s=NO_CAP_S
    )
    marks = tmp_path / "marks"

    async def run_then_cancel() -> None:
        task = asyncio.create_task(executor.run())
        deadline = time.monotonic() + 30
        while not (marks / "long.grandchild").exists():
            assert not task.done(), "the run ended before the probe started its grandchild"
            assert time.monotonic() < deadline, "the probe started no grandchild in 30 s"
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run_then_cancel())
    assert _gone_within(int((marks / "long.pid").read_text()), 5)
    assert _gone_within(int((marks / "long.grandchild").read_text()), 5)


@pytest.fixture
def corpus_ro(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:  # noqa: F811
    """corpus_ro at the test database, without the 5 s statement timeout, so only the cap and
    the kill can end a child's statement."""
    monkeypatch.setenv(settings.ENV_CORPUS_RO_URL, url)
    monkeypatch.setenv(settings.ENV_CORPUS_STATEMENT_TIMEOUT_MS, "0")
    engines.reset_engines()
    yield url
    engines.reset_engines()


def _backends(url: str, name: str) -> int:  # noqa: F811
    from sqlalchemy import create_engine

    engine = create_engine(settings.normalize_url(url))
    try:
        with engine.connect() as conn:
            return int(
                conn.execute(
                    text("SELECT count(*) FROM pg_stat_activity WHERE application_name = :n"),
                    {"n": name},
                ).scalar_one()
            )
    finally:
        engine.dispose()


def test_a_child_opens_no_pipeline_rw_engine(
    tmp_path: Path, corpus_ro: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A reachable pipeline_rw URL: in-process the probe would open the engine and succeed.
    monkeypatch.setenv(settings.ENV_PIPELINE_RW_URL, corpus_ro)
    result = _run(tmp_path, [Probe("writer", pipeline=True)], children=1)
    assert result.per_enricher_metrics["writer"].runs_failed == 1
    assert "writer" not in _PUBLISHED
    assert _backends(corpus_ro, f"{CHILD_APPLICATION_PREFIX}writer") == 0


def _sleeping(url: str, name: str) -> int:  # noqa: F811
    from sqlalchemy import create_engine

    engine = create_engine(settings.normalize_url(url))
    try:
        with engine.connect() as conn:
            return int(
                conn.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity WHERE application_name = :n"
                        " AND state = 'active' AND query LIKE 'SELECT pg_sleep%'"
                    ),
                    {"n": name},
                ).scalar_one()
            )
    finally:
        engine.dispose()


def test_a_killed_child_leaves_no_statement_running(tmp_path: Path, corpus_ro: str) -> None:
    executor = _executor(tmp_path, [Probe("sleeper", pg_sleep_s=60)], children=1, cap_s=CAP_S)
    name = f"{CHILD_APPLICATION_PREFIX}sleeper"

    async def run_seeing_the_statement() -> Any:
        # The cap must kill a child whose statement is running: one that ends the run before
        # pg_sleep starts leaves no statement either, and the test would pass on nothing.
        task = asyncio.create_task(executor.run())
        deadline = time.monotonic() + CAP_S
        while not await asyncio.to_thread(_sleeping, corpus_ro, name):
            assert not task.done(), "the run ended before the child's pg_sleep started"
            assert time.monotonic() < deadline, "the child's pg_sleep did not start before the cap"
            await asyncio.sleep(0.1)
        return await task

    result = asyncio.run(run_seeing_the_statement())
    assert result.per_enricher_metrics["sleeper"].runs_timeout == 1
    deadline = time.monotonic() + 5
    while _backends(corpus_ro, name) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert _backends(corpus_ro, name) == 0


def test_a_child_that_cannot_start_fails_the_run_instead_of_running_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("podcast_scraper.enrichment.executor.CHILD_PYTHON", "/nonexistent/python")
    result = _run(tmp_path, [Probe("probe")], children=1)
    assert result.per_enricher_metrics["probe"].runs_failed == 1
    assert "probe" not in _PUBLISHED
