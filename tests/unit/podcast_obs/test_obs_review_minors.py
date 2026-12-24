"""Public's re-review of 7f0bde9eb: four minors in the bounded NDJSON read and the trace tools.

- httpx asks for gzip by default and decodes each raw chunk whole, so a 64 KB chunk of repetitive
  rows decodes to tens of MB before the byte cap is looked at. The read asks for ``identity``.
- The connect, read and pool waits are each the remaining deadline, spelled out.
- ``traces_by_run`` says how many of the traces it found its second query did not count.
- ``_clamp`` takes None or a non-number; ``events``, ``recent_logs`` and ``cost_rollup`` refuse a
  window that is not a duration, as the trace tools do.
"""

from __future__ import annotations

import contextlib
import time
import tracemalloc
import zlib
from typing import Any, Callable, Iterator, List

import httpx
import pytest

from podcast_obs import _http
from podcast_obs.config import TargetConfig
from podcast_obs.sources import victoria

from .test_victoria_traces_follow_up import _fake_ndjson

pytestmark = pytest.mark.unit

_T = TargetConfig(name="t", victoriatraces_url="http://traces.test:10428", timeout=10.0)
_LOGS = TargetConfig(name="t", victorialogs_url="http://logs.test:9428")
CHUNK = 64 * 1024
ROW = b'{"v": "' + b"a" * 100 + b'"}\n'
PLAIN_BYTES = 40 * 1024 * 1024


def _plain() -> Iterator[bytes]:
    block = ROW * (CHUNK // len(ROW))
    for _ in range(PLAIN_BYTES // len(block)):
        yield block


@pytest.fixture(scope="module")
def gzipped() -> bytes:
    z = zlib.compressobj(wbits=31)
    return b"".join(z.compress(b) for b in _plain()) + z.flush()


def _server(monkeypatch, gzipped: bytes, seen: List[dict]) -> None:
    """A server that gzips unless the request says ``Accept-Encoding: identity``, as httpx's
    default request (no such header) lets a real one do."""

    @contextlib.contextmanager
    def _stream(method: str, url: str, *, headers: Any = None, timeout: Any = None, **_: Any):
        seen.append({"headers": dict(headers or {}), "timeout": timeout})
        req = httpx.Request(method, url)
        if (headers or {}).get("Accept-Encoding") == "identity":
            yield httpx.Response(200, content=_plain(), request=req)
        else:
            yield httpx.Response(
                200,
                headers={"content-encoding": "gzip"},
                content=(gzipped[i : i + CHUNK] for i in range(0, len(gzipped), CHUNK)),
                request=req,
            )

    monkeypatch.setattr(httpx, "stream", _stream)


# --- 1. gzip ------------------------------------------------------------------------------


def test_the_read_asks_for_the_identity_encoding(monkeypatch, gzipped) -> None:
    seen: List[dict] = []
    _server(monkeypatch, gzipped, seen)
    _http.get_ndjson("http://h/x", max_bytes=1024)
    assert seen[0]["headers"]["Accept-Encoding"] == "identity"


def test_a_caller_header_is_kept_beside_the_encoding(monkeypatch, gzipped) -> None:
    seen: List[dict] = []
    _server(monkeypatch, gzipped, seen)
    _http.get_ndjson("http://h/x", headers={"Authorization": "Bearer t"}, max_bytes=1024)
    assert seen[0]["headers"] == {"Authorization": "Bearer t", "Accept-Encoding": "identity"}


def test_a_40_mb_reply_gzipped_to_64_kb_chunks_is_not_decoded_whole(monkeypatch, gzipped) -> None:
    # one 64 KB network chunk of it decodes to about 19 MB, over four times the byte cap
    assert PLAIN_BYTES // len(gzipped) * CHUNK > 4 * _http.NDJSON_MAX_BYTES
    _server(monkeypatch, gzipped, [])
    tracemalloc.start()
    try:
        rows = _http.get_ndjson("http://h/x")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert rows.capped is True and 0 < len(rows) <= _http.NDJSON_MAX_BYTES // len(ROW)
    assert peak < 16 * 1024 * 1024, f"peak {peak / 2**20:.0f} MiB"


# --- 2. the waits and the deadline ---------------------------------------------------------


def test_connect_read_and_pool_waits_are_each_the_remaining_deadline(monkeypatch, gzipped) -> None:
    seen: List[dict] = []
    _server(monkeypatch, gzipped, seen)
    _http.get_ndjson("http://h/x", timeout=2.5, max_bytes=1024)
    t = seen[0]["timeout"]
    assert isinstance(t, httpx.Timeout)
    assert (t.connect, t.read, t.pool) == (2.5, 2.5, 2.5)


def test_a_dripping_server_is_cut_off_within_one_wait_of_the_deadline(monkeypatch) -> None:
    wait = 0.05

    def drip() -> Iterator[bytes]:
        for _ in range(40):
            time.sleep(wait)
            yield b'{"a": 1}\n'

    @contextlib.contextmanager
    def _stream(method: str, url: str, **_: Any):
        yield httpx.Response(200, content=drip(), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", _stream)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        _http.get_ndjson("http://h/x", timeout=0.2)
    # the deadline is looked at when a chunk arrives, so a call can end one wait late, no more
    assert time.monotonic() - t0 < 0.2 + wait + 0.15


# --- 3. traces_by_run counts what it could not count ---------------------------------------


def _by_run(monkeypatch, found: int, counted: int) -> dict:
    def rows(q: str) -> list:
        n = counted if "trace_id:in(" in q else found
        return [{"trace_id": f"t{i}", "spans": "1", "errors": "0"} for i in range(n)]

    _fake_ndjson(monkeypatch, rows)
    data: dict = victoria.traces_by_run(_T, "r")["data"]
    return data


def test_the_traces_the_second_query_lost_are_counted(monkeypatch) -> None:
    data = _by_run(monkeypatch, found=5, counted=3)
    assert data["not_counted"] == 2 and data["count"] == 3


def test_no_trace_lost_reads_zero(monkeypatch) -> None:
    assert _by_run(monkeypatch, found=4, counted=4)["not_counted"] == 0


def test_no_trace_found_reads_zero(monkeypatch) -> None:
    assert _by_run(monkeypatch, found=0, counted=0)["not_counted"] == 0


# --- 4. limit that is not a number; window on the log tools ----------------------------------


@pytest.mark.parametrize("bad", [None, "many", [], {}, float("nan"), float("inf")], ids=repr)
def test_a_limit_that_is_not_a_number_takes_the_default(monkeypatch, bad: Any) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    recent = victoria.traces_recent(_T, "s", limit=bad)
    run = victoria.traces_by_run(_T, "r", limit=bad)
    assert recent["ok"] and recent["data"]["limit"] == 10 and recent["data"]["limit_hit"] is False
    assert run["ok"] and run["data"]["limit"] == 20
    assert seen[0]["query"].endswith("| limit 10")


def test_a_limit_that_is_not_a_number_still_reports_limit_hit(monkeypatch) -> None:
    rows = [{"trace_id": f"t{i}", "spans": "1"} for i in range(10)]
    _fake_ndjson(monkeypatch, lambda q: rows)
    nothing: Any = None
    assert victoria.traces_recent(_T, "s", limit=nothing)["data"]["limit_hit"] is True


BAD_WINDOWS = ["1h; drop", "h", "5", "1 h", "-1h", "1H", "1h\n", "", "1hh"]
LOG_TOOLS: List[tuple[str, Callable[[str], dict]]] = [
    ("events", lambda w: victoria.events(_LOGS, "pipeline_stage", window=w)),
    ("recent_logs", lambda w: victoria.recent_logs(_LOGS, window=w)),
    ("cost_rollup", lambda w: victoria.cost_rollup(_LOGS, window=w)),
]


@pytest.mark.parametrize("window", BAD_WINDOWS)
@pytest.mark.parametrize(("name", "call"), LOG_TOOLS, ids=[n for n, _ in LOG_TOOLS])
def test_the_log_tools_refuse_a_window_that_is_not_a_duration(
    monkeypatch, name: str, call: Callable[[str], dict], window: str
) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    result = call(window)
    assert result["ok"] is False and "invalid window" in result["error"] and not seen


@pytest.mark.parametrize("window", ["30s", "15m", "24h", "7d", "2w"])
@pytest.mark.parametrize(("name", "call"), LOG_TOOLS, ids=[n for n, _ in LOG_TOOLS])
def test_the_log_tools_take_a_duration_window(
    monkeypatch, name: str, call: Callable[[str], dict], window: str
) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    assert call(window)["ok"] and f"_time:{window}" in seen[0]["query"]
