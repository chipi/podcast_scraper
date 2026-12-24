"""Every VictoriaTraces call answers in bounded memory and size, however big the traces are.

player-obs-1 (512 MiB) was OOM-killed four times on 2026-12-24, 06:16-06:17Z: prod_summary and
obs_surface fetched full traces from the Jaeger API, a podcast-pipeline trace holds about 15,000
spans, and the 24 h limit=10 reply was 145 MB. Parsing a 100 MB reply alone peaks at 661 MiB.

The store here holds two traces of 15,000 spans each. Its Jaeger routes return them whole, as
VictoriaTraces does. Its LogsQL route answers one row per span, the way the live VictoriaTraces
did on 2026-12-24: ``parent_span_id`` absent on a root, ``status_code`` "2" on an error, the
``limit`` argument capping the rows, and ``stats`` / ``sort`` computed server-side. The replies
are streamed, as ``httpx.stream`` does, so what a reader takes is the bytes it asks for.
"""

from __future__ import annotations

import contextlib
import json
import re
import tracemalloc
from typing import Any, Dict, List

import httpx
import pytest

from podcast_obs.config import TargetConfig
from podcast_obs.sources import victoria

pytestmark = pytest.mark.unit

SPANS = 15_000
TRACES = ("a" * 32, "b" * 32)
ERRORS = {7, 4_242, 14_999}
REPLY_BYTES = 512 * 1024
PEAK_BYTES = 16 * 1024 * 1024
#: Prod's longest db.statement on 2026-12-24 was 252,885 characters; this is 253,000.
LONG_STATEMENT = "a long attribute value " * 11_000


def _span(trace: str, i: int, start: int) -> Dict[str, Any]:
    dur = {0: 38_000_000_000, 1: 20_000_000_000}.get(i, 500 + i)
    row = {
        "trace_id": trace,
        "span_id": f"{trace[:8]}{i:08x}",
        "name": "board_summarizer.cycle" if i == 0 else "SELECT closelistening",
        "start_time_unix_nano": str(start + i * 1_000),
        "end_time_unix_nano": str(start + i * 1_000 + dur),
        "duration": str(dur),
        "status_code": "2" if i in ERRORS else "0",
        "resource_attr:service.name": "podcast-pipeline",
        "span_attr:db.statement": (
            LONG_STATEMENT if i == 1 else "SELECT id, slug FROM corpus.episodes"
        ),
        "span_attr:run_id": "run-9",
    }
    if i:
        row["parent_span_id"] = f"{trace[:8]}{0:08x}"
    return row


@pytest.fixture(scope="module")
def store() -> Dict[str, Any]:
    rows = [
        _span(t, i, 1_798_095_060_000_000_000 - n * 300_000_000_000)
        for n, t in enumerate(TRACES)
        for i in range(SPANS)
    ]
    jaeger = {
        t: {
            "traceID": t,
            "spans": [
                {
                    "traceID": t,
                    "spanID": r["span_id"],
                    "operationName": r["name"],
                    "references": [],
                    "startTime": int(r["start_time_unix_nano"]) // 1000,
                    "duration": int(r["duration"]) // 1000,
                    "tags": [{"key": k, "type": "string", "value": v} for k, v in r.items()],
                    "logs": [],
                    "processID": "p1",
                }
                for r in rows
                if r["trace_id"] == t
            ],
            "processes": {"p1": {"serviceName": "podcast-pipeline", "tags": []}},
        }
        for t in TRACES
    }
    return {
        "rows": rows,
        "jaeger_list": json.dumps({"data": list(jaeger.values())}).encode(),
        "jaeger_one": {t: json.dumps({"data": [jaeger[t]]}).encode() for t in TRACES},
    }


def _logsql(rows: List[Dict[str, Any]], query: str, limit: int) -> List[Dict[str, Any]]:
    ids = re.findall(r'"([0-9a-f]{32})"', query)
    if ids:
        rows = [r for r in rows if r["trace_id"] in ids]
    run = re.search(r'"span_attr:run_id":="([^"]*)"', query)
    if run:
        rows = [r for r in rows if r.get("span_attr:run_id") == run.group(1)]
    if "| stats by (trace_id)" in query:
        out: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            c = out.setdefault(
                r["trace_id"],
                {"trace_id": r["trace_id"], "spans": 0, "errors": 0, "first": r},
            )
            c["spans"] += 1
            c["errors"] += r["status_code"] == "2"
            c["started"] = min(c.get("started", 1 << 80), int(r["start_time_unix_nano"]))
            c["ended"] = max(c.get("ended", 0), int(r["end_time_unix_nano"]))
            if int(r["start_time_unix_nano"]) < int(c["first"]["start_time_unix_nano"]):
                c["first"] = r
        groups = sorted(out.values(), key=lambda c: -c["started"])
        return [
            {
                "trace_id": c["trace_id"],
                "spans": str(c["spans"]),
                "errors": str(c["errors"]),
                "started": str(c["started"]),
                "ended": str(c["ended"]),
                "first_span": json.dumps(
                    {
                        "start_time_unix_nano": c["first"]["start_time_unix_nano"],
                        "name": c["first"]["name"],
                    }
                ),
            }
            for c in groups
        ][:limit]
    if "| stats count()" in query:
        total = {"spans": str(len(rows))}
        if "count() if (status_code:=2) errors" in query:
            total["errors"] = str(sum(r["status_code"] == "2" for r in rows))
        return [total]
    if '(status_code:=2 OR parent_span_id:"")' in query:
        rows = [r for r in rows if r["status_code"] == "2" or "parent_span_id" not in r]
    elif 'parent_span_id:""' in query:
        rows = [r for r in rows if "parent_span_id" not in r]
    if "sort by (start_time_unix_nano desc)" in query:
        rows = sorted(rows, key=lambda r: -int(r["start_time_unix_nano"]))
    elif "sort by (duration desc)" in query:
        rows = sorted(rows, key=lambda r: -int(r["duration"]))
    fields = re.search(r"\| fields (.+)$", query)
    if fields:
        keep = [f.strip().strip('"') for f in fields.group(1).split(",")]
        rows = [{k: r[k] for k in keep if k in r} for r in rows]
    return rows[:limit]


@pytest.fixture()
def served(monkeypatch, store) -> List[str]:
    asked: List[str] = []

    @contextlib.contextmanager
    def _stream(method: str, url: str, *, params: Any = None, **_: Any):
        asked.append(url)
        if url.endswith("/select/jaeger/api/traces"):
            body = store["jaeger_list"]
        elif "/select/jaeger/api/traces/" in url:
            body = store["jaeger_one"][url.rsplit("/", 1)[1]]
        elif url.endswith("/select/logsql/query"):
            rows = _logsql(store["rows"], params["query"], int(params["limit"]))
            body = "".join(json.dumps(r) + "\n" for r in rows).encode()
        else:
            yield httpx.Response(404, request=httpx.Request(method, url))
            return
        yield httpx.Response(200, content=body, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", _stream)
    return asked


def _measured(call) -> tuple[dict, int]:
    tracemalloc.start()
    try:
        result = call()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak


_T = TargetConfig(name="t", victoriatraces_url="http://traces.test:10428")


def test_recent_traces_are_summaries_in_bounded_memory(served) -> None:
    result, peak = _measured(
        lambda: victoria.traces_recent(_T, "podcast-pipeline", window="24h", limit=10)
    )
    assert result["ok"], result
    assert len(json.dumps(result)) < REPLY_BYTES
    assert peak < PEAK_BYTES, f"peak {peak / 2**20:.0f} MiB"
    traces = result["data"]["traces"]
    assert [t["trace_id"] for t in traces] == list(TRACES)
    assert all(t["spans"] == SPANS and t["errors"] == len(ERRORS) for t in traces)
    assert traces[0]["root"] == "board_summarizer.cycle" and traces[0]["duration_ms"] == 38_000.0


def test_a_runs_traces_are_summaries_in_bounded_memory(served) -> None:
    result, peak = _measured(lambda: victoria.traces_by_run(_T, "run-9"))
    assert result["ok"], result
    assert len(json.dumps(result)) < REPLY_BYTES
    assert peak < PEAK_BYTES, f"peak {peak / 2**20:.0f} MiB"
    assert result["data"]["count"] == len(TRACES) and result["data"]["run_id"] == "run-9"
    assert all(t["spans"] == SPANS for t in result["data"]["traces"])


def test_one_trace_drill_down_is_capped_and_says_so(served) -> None:
    result, peak = _measured(lambda: victoria.trace_by_id(_T, TRACES[0]))
    assert result["ok"], result
    assert len(json.dumps(result)) < REPLY_BYTES
    assert peak < PEAK_BYTES, f"peak {peak / 2**20:.0f} MiB"
    data = result["data"]
    assert data["spans_total"] == SPANS and data["errors"] == len(ERRORS) and data["truncated"]
    names = [s["span_id"] for s in data["trace"]]
    assert len(names) == len(set(names)) <= 200
    first = {s["span_id"] for s in data["trace"][: len(ERRORS) + 1]}
    assert first == {f"{TRACES[0][:8]}{i:08x}" for i in ERRORS | {0}}
    long = next(s for s in data["trace"] if s["span_id"] == f"{TRACES[0][:8]}{1:08x}")
    assert long["span_attr:db.statement"] == (
        f"{LONG_STATEMENT[: victoria.TRACE_VALUE_CAP]}… [{len(LONG_STATEMENT)} chars]"
    )


def test_no_trace_call_asks_for_whole_traces(served) -> None:
    victoria.traces_recent(_T, "podcast-pipeline", window="24h")
    victoria.traces_by_run(_T, "run-9")
    victoria.trace_by_id(_T, TRACES[0])
    assert served and not [u for u in served if "/select/jaeger/" in u], served
