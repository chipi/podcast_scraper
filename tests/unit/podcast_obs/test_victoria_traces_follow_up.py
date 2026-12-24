"""The trace tools after the OOM fix: a reply is read in bounded size, and the answers are honest.

Review of 1fc16554d found two majors and some minors, each pinned here:

- ``get_ndjson`` buffered a whole reply, so one huge LogsQL reply (200 error spans carrying a
  253 KB ``db.statement`` each is 50 MB) could still take player-obs down. It now reads at most
  ``NDJSON_MAX_BYTES``, skips a line over ``NDJSON_MAX_LINE_BYTES`` and says what it left out.
- The roots query missed a trace with no parentless span (5,848 of 539,055 player-api traces,
  1.08%, 2026-12-24); the summary now groups every span of the window by trace id.
- A missing count reads None, not 0; ``limit`` is held to 1..100 and ``limit_hit`` says it bound; a
  window must be a duration; one deadline spans the calls a tool makes; quotes in an id are escaped.
"""

from __future__ import annotations

import contextlib
import json
import time
import tracemalloc
from typing import Any, Callable, Iterable, Iterator, List

import httpx
import pytest

from podcast_obs import _http
from podcast_obs.config import TargetConfig
from podcast_obs.sources import victoria

from .test_victoria_traces_bounded import _logsql, _span

pytestmark = pytest.mark.unit

CHUNK = 64 * 1024
_T = TargetConfig(name="t", victoriatraces_url="http://traces.test:10428", timeout=10.0)


class _Net:
    """A server for ``httpx.stream`` and ``httpx.get`` that counts the bytes a reader takes.

    ``handler(query, limit)`` answers each request with an iterable of byte chunks. A streamed
    reply is counted as it is iterated; ``httpx.get`` takes the whole body, as the old code did.
    """

    def __init__(self, handler: Callable[[str, int], Iterable[bytes]]) -> None:
        self.handler = handler
        self.read = 0
        self.queries: List[str] = []

    def _chunks(self, parts: Iterable[bytes]) -> Iterator[bytes]:
        for part in parts:
            self.read += len(part)
            yield part

    def _body(self, url: str, params: Any) -> Iterable[bytes]:
        self.queries.append(params["query"])
        return self.handler(params["query"], int(params["limit"]))

    def install(self, monkeypatch) -> "_Net":
        @contextlib.contextmanager
        def _stream(method: str, url: str, *, params: Any = None, **_: Any):
            req = httpx.Request(method, url)
            yield httpx.Response(200, content=self._chunks(self._body(url, params)), request=req)

        def _get(url: str, *, params: Any = None, **_: Any) -> httpx.Response:
            body = b"".join(self._body(url, params))
            self.read += len(body)
            return httpx.Response(200, content=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx, "stream", _stream)
        monkeypatch.setattr(httpx, "get", _get)
        return self


def _slices(body: bytes) -> Iterator[bytes]:
    for i in range(0, len(body), CHUNK):
        yield body[i : i + CHUNK]


def _lines(*rows: Any) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in rows)


def _read(monkeypatch, body: bytes, **kw: Any) -> Any:
    _Net(lambda q, n: _slices(body)).install(monkeypatch)
    return _http.get_ndjson("http://h/select/logsql/query", params={"query": "q", "limit": 1}, **kw)


# --- the byte cap and the line cap ---------------------------------------------------


def test_a_reply_over_the_byte_cap_stops_there_and_says_so(monkeypatch) -> None:
    row = {"v": "x" * 1000}
    body = _lines(*([row] * 50))
    rows = _read(monkeypatch, body, max_bytes=10_500)
    assert len(rows) == 10 and rows.capped is True
    # the 11th row was cut in half by the cap: it is left out, the 39 after it were never read
    assert rows.left_out == 1


def test_a_reply_under_the_byte_cap_is_whole(monkeypatch) -> None:
    rows = _read(monkeypatch, _lines({"a": 1}, {"a": 2}))
    assert rows == [{"a": 1}, {"a": 2}] and rows.capped is False and rows.left_out == 0


def test_a_line_over_the_line_cap_is_skipped_unparsed_and_counted(monkeypatch) -> None:
    big = {"v": "y" * 300_000}
    body = _lines({"a": 1}, big, {"a": 2}, big, {"a": 3})
    rows = _read(monkeypatch, body, max_line_bytes=100_000)
    assert rows == [{"a": 1}, {"a": 2}, {"a": 3}]
    assert rows.left_out == 2 and rows.capped is False


def test_a_malformed_line_is_left_out_and_counted(monkeypatch) -> None:
    rows = _read(monkeypatch, b'{"a": 1}\nnot json\n\n{"a": 2}\n')
    assert rows == [{"a": 1}, {"a": 2}] and rows.left_out == 1


def test_a_last_line_without_a_newline_is_read(monkeypatch) -> None:
    assert _read(monkeypatch, b'{"a": 1}\n{"a": 2}') == [{"a": 1}, {"a": 2}]


def test_the_timeout_bounds_the_whole_read_not_each_wait(monkeypatch) -> None:
    def slow() -> Iterator[bytes]:
        for i in range(20):
            time.sleep(0.02)
            yield b'{"a": 1}\n'

    _Net(lambda q, n: slow()).install(monkeypatch)
    with pytest.raises(TimeoutError):
        _http.get_ndjson("http://h/x", params={"query": "q", "limit": 1}, timeout=0.1)


def test_a_non_2xx_reply_raises(monkeypatch) -> None:
    @contextlib.contextmanager
    def _stream(method: str, url: str, **_: Any):
        yield httpx.Response(503, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", _stream)
    with pytest.raises(httpx.HTTPStatusError):
        _http.get_ndjson("http://h/x")


# --- what was left out reaches the caller ---------------------------------------------------


def _cut(rows: list, left_out: int = 0, capped: bool = False) -> _http.NdjsonRows:
    out = _http.NdjsonRows(rows)
    out.left_out, out.capped = left_out, capped
    return out


def test_events_and_logs_and_cost_say_what_was_left_out(monkeypatch) -> None:
    t = TargetConfig(name="t", victorialogs_url="http://logs.test:9428")
    monkeypatch.setattr(victoria, "get_ndjson", lambda url, **kw: _cut([{"a": 1}], 3, True))
    for data in (
        victoria.events(t, "pipeline_stage")["data"],
        victoria.recent_logs(t)["data"],
        victoria.cost_rollup(t)["data"],
    ):
        assert data["left_out"] == 3 and data["capped"] is True


def test_a_clean_reply_adds_nothing_to_events_logs_or_cost(monkeypatch) -> None:
    t = TargetConfig(name="t", victorialogs_url="http://logs.test:9428")
    monkeypatch.setattr(victoria, "get_ndjson", lambda url, **kw: [{"a": 1}])
    for data in (
        victoria.events(t, "pipeline_stage")["data"],
        victoria.recent_logs(t)["data"],
        victoria.cost_rollup(t)["data"],
    ):
        assert "left_out" not in data and "capped" not in data


def test_the_trace_tools_report_what_their_queries_left_out(monkeypatch) -> None:
    _fake_ndjson(monkeypatch, lambda q: _cut([{"trace_id": "t1", "spans": "1"}], 2, False))
    assert victoria.traces_recent(_T, "s")["data"]["left_out"] == 2
    # two queries, each leaving two out
    assert victoria.traces_by_run(_T, "r")["data"]["left_out"] == 4
    assert victoria.traces_recent(_T, "s")["data"]["capped"] is False


# --- a huge reply is not held whole ----------------------------------------------------


def _error_span(i: int) -> bytes:
    row = {
        "trace_id": "d" * 32,
        "span_id": f"{i:016x}",
        "name": "SELECT closelistening",
        "start_time_unix_nano": str(1_000 + i),
        "duration": "500",
        "status_code": "2",
        "span_attr:db.statement": "s" * 253_000,
    }
    return json.dumps(row).encode() + b"\n"


def test_the_caps_sit_between_a_prod_span_row_and_a_few_megabytes() -> None:
    # Prod's longest db.statement was 252,885 characters: a row that size must still parse.
    assert _http.NDJSON_MAX_LINE_BYTES >= 2 * 252_885
    assert _http.NDJSON_MAX_LINE_BYTES < _http.NDJSON_MAX_BYTES <= 8 * 1024 * 1024


def test_200_error_spans_of_253_kb_are_not_held_whole(monkeypatch) -> None:
    line = _error_span(0)

    def handler(query: str, limit: int) -> Iterable[bytes]:
        if "| stats count()" in query:
            return [_lines({"spans": "15000", "errors": "200"})]
        return (piece for i in range(200) for piece in _slices(_error_span(i)))

    net = _Net(handler).install(monkeypatch)
    tracemalloc.start()
    try:
        result = victoria.trace_by_id(_T, "d" * 32)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result["ok"], result
    data = result["data"]
    # Two row queries were each answered with 200 x 253 KB (50 MB). The reader took a few MB of
    # each, not the 100 MB, and never held more than that.
    assert net.read < 2 * 5 * 1024 * 1024, f"read {net.read / 2**20:.0f} MiB"
    assert peak < 16 * 1024 * 1024, f"peak {peak / 2**20:.0f} MiB"
    # Each reply was cut inside a row: one line left out per reply, and the reply says it was cut.
    assert data["capped"] is True and data["left_out"] == 2
    assert len(data["trace"]) == _http.NDJSON_MAX_BYTES // len(line)
    assert data["spans_total"] == 15_000 and data["truncated"] is True


# --- a trace with no parentless span ----------------------------------------------------


def _serve_rows(monkeypatch, rows: List[dict]) -> _Net:
    def handler(query: str, limit: int) -> Iterable[bytes]:
        return [_lines(*_logsql(rows, query, limit))]

    return _Net(handler).install(monkeypatch)


def test_a_trace_with_no_parentless_span_is_listed(monkeypatch) -> None:
    orphan = "c" * 32
    rows = [_span(orphan, i, 1_800_000_000_000_000_000) for i in (1, 2, 3)]
    assert all("parent_span_id" in r for r in rows)
    _serve_rows(monkeypatch, rows)
    result = victoria.traces_recent(_T, "podcast-pipeline", window="1h")
    assert result["ok"], result
    [trace] = result["data"]["traces"]
    assert trace["trace_id"] == orphan and trace["spans"] == 3 and trace["errors"] == 0
    # no root exists, so the earliest span stands in for it
    assert trace["root"] == "SELECT closelistening"


def test_the_summary_is_one_stats_query_with_no_roots_query(monkeypatch) -> None:
    net = _serve_rows(monkeypatch, [_span("a" * 32, 0, 1_800_000_000_000_000_000)])
    victoria.traces_recent(_T, "podcast-api", window="2h", limit=7)
    [query] = net.queries
    assert query.startswith(
        '_time:2h "resource_attr:service.name":="podcast-api" | stats by (trace_id)'
    )
    assert "count() spans" in query and "count() if (status_code:=2) errors" in query
    assert "min(start_time_unix_nano)" in query and "max(end_time_unix_nano)" in query
    assert "row_min(start_time_unix_nano, name)" in query
    assert query.endswith("| sort by (started desc) | limit 7")
    assert "parent_span_id" not in query


def test_a_runs_second_query_counts_each_trace_whole(monkeypatch) -> None:
    # run_id sits only on the episode.process root span; counting the spans that match it would
    # report one span per trace, so the traces are found by run and then counted by id.
    root = _span("e" * 32, 0, 1_800_000_000_000_000_000)
    root["span_attr:run_id"] = "run-1"
    child = _span("e" * 32, 1, 1_800_000_000_000_000_000)
    child["span_attr:run_id"] = ""
    net = _serve_rows(monkeypatch, [root, child])
    result = victoria.traces_by_run(_T, "run-1")
    assert result["ok"], result
    assert result["data"]["traces"][0]["spans"] == 2
    assert len(net.queries) == 2 and f'trace_id:in("{"e" * 32}")' in net.queries[1]
    assert "run_id" not in net.queries[1]


# --- minors --------------------------------------------------------------------------------


def _fake_ndjson(monkeypatch, rows_for: Callable[[str], list]) -> List[dict]:
    seen: List[dict] = []

    def _fake(url, **kw):
        seen.append({"query": kw["params"]["query"], "timeout": kw["timeout"]})
        return rows_for(kw["params"]["query"])

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    return seen


def test_a_missing_count_row_reads_none_not_zero(monkeypatch) -> None:
    _fake_ndjson(monkeypatch, lambda q: [] if "| stats count()" in q else [{"span_id": "s1"}])
    data = victoria.trace_by_id(_T, "abc")["data"]
    assert data["spans_total"] is None and data["errors"] is None
    assert data["trace"] == [{"span_id": "s1"}]


def test_a_full_cap_of_spans_with_no_count_row_says_truncated(monkeypatch) -> None:
    full = [{"span_id": f"s{i}"} for i in range(victoria.TRACE_SPAN_CAP)]
    _fake_ndjson(monkeypatch, lambda q: [] if "| stats count()" in q else full)
    data = victoria.trace_by_id(_T, "abc")["data"]
    assert data["spans_total"] is None and data["truncated"] is True


def test_a_summary_row_missing_its_counts_reads_none(monkeypatch) -> None:
    _fake_ndjson(monkeypatch, lambda q: [{"trace_id": "t1", "first_span": '{"name": "r"}'}])
    [trace] = victoria.traces_recent(_T, "podcast-api")["data"]["traces"]
    assert trace["spans"] is None and trace["errors"] is None and trace["duration_ms"] is None
    assert trace["root"] == "r"


def test_a_count_of_zero_stays_zero(monkeypatch) -> None:
    _fake_ndjson(monkeypatch, lambda q: [{"spans": "0", "errors": "0"}] if "stats" in q else [])
    data = victoria.trace_by_id(_T, "abc")["data"]
    assert data["spans_total"] == 0 and data["errors"] == 0


@pytest.mark.parametrize(
    ("asked", "sent"), [(500, 100), (100, 100), (0, 1), (-5, 1), (7, 7)], ids=str
)
def test_limit_is_held_to_1_through_100(monkeypatch, asked: int, sent: int) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    result = victoria.traces_recent(_T, "podcast-api", limit=asked)
    assert seen[0]["query"].endswith(f"| limit {sent}"), seen[0]["query"]
    assert result["data"]["limit"] == sent


def test_limit_hit_says_the_limit_bound(monkeypatch) -> None:
    rows = [{"trace_id": f"t{i}", "spans": "1", "errors": "0"} for i in range(3)]
    _fake_ndjson(monkeypatch, lambda q: rows)
    assert victoria.traces_recent(_T, "s", limit=3)["data"]["limit_hit"] is True
    assert victoria.traces_recent(_T, "s", limit=4)["data"]["limit_hit"] is False
    assert victoria.traces_recent(_T, "s", limit=2)["data"]["limit_hit"] is True
    assert victoria.traces_by_run(_T, "r", limit=3)["data"]["limit_hit"] is True


@pytest.mark.parametrize(
    "window", ["1h; drop", "h", "5", "1 h", "-1h", "1H", "1h\n", "", "1.5h", "1hh", "٣h"]
)
@pytest.mark.parametrize("call", ["recent", "run", "one"])
def test_a_window_that_is_not_a_duration_is_refused(monkeypatch, call: str, window: str) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    fn = {
        "recent": lambda: victoria.traces_recent(_T, "s", window=window),
        "run": lambda: victoria.traces_by_run(_T, "r", window=window),
        "one": lambda: victoria.trace_by_id(_T, "t", window=window),
    }[call]
    result = fn()
    assert result["ok"] is False and "invalid window" in result["error"] and not seen


@pytest.mark.parametrize("window", ["30s", "15m", "24h", "7d", "2w", "100d"])
def test_a_duration_window_goes_into_the_query(monkeypatch, window: str) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    assert victoria.traces_recent(_T, "s", window=window)["ok"]
    assert seen[0]["query"].startswith(f"_time:{window} ")


def test_one_deadline_spans_the_calls_one_tool_makes(monkeypatch) -> None:
    clock = [1_000.0]
    monkeypatch.setattr(victoria, "_now", lambda: clock[0], raising=False)
    seen: List[float] = []

    def _fake(url, **kw):
        seen.append(kw["timeout"])
        clock[0] += 6.0
        return []

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    result = victoria.trace_by_id(_T, "abc")
    # 10 s allowed: the first call gets 10, the second the 4 left, the third finds none left
    assert seen == [10.0, 4.0], seen
    assert result["ok"] is False and "deadline" in result["error"]


def test_a_runs_two_queries_share_one_deadline(monkeypatch) -> None:
    clock = [50.0]
    monkeypatch.setattr(victoria, "_now", lambda: clock[0], raising=False)
    seen: List[float] = []

    def _fake(url, **kw):
        seen.append(kw["timeout"])
        clock[0] += 3.0
        return [{"trace_id": "t1", "spans": "1", "errors": "0"}]

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    assert victoria.traces_by_run(_T, "r")["ok"]
    assert seen == [10.0, 7.0], seen


# --- quotes and backslashes in an id ---------------------------------------------------------

HOSTILE = 'a"b\\c" OR x:"y'
QUOTED = '"a\\"b\\\\c\\" OR x:\\"y"'


def test_quotes_and_backslashes_in_a_run_id_and_service_are_escaped(monkeypatch) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [{"trace_id": HOSTILE, "spans": "1"}])
    victoria.traces_by_run(_T, HOSTILE, service=HOSTILE)
    found, counted = (s["query"] for s in seen)
    assert f'"resource_attr:service.name":={QUOTED} "span_attr:run_id":={QUOTED} |' in found
    assert f"trace_id:in({QUOTED})" in counted


def test_quotes_and_backslashes_in_a_service_are_escaped(monkeypatch) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    victoria.traces_recent(_T, HOSTILE)
    assert f'"resource_attr:service.name":={QUOTED} |' in seen[0]["query"]


def test_quotes_and_backslashes_in_a_trace_id_are_escaped(monkeypatch) -> None:
    seen = _fake_ndjson(monkeypatch, lambda q: [])
    victoria.trace_by_id(_T, f"  {HOSTILE}  ")
    assert len(seen) == 3
    assert all(f"trace_id:={QUOTED} " in s["query"] for s in seen), [s["query"] for s in seen]
