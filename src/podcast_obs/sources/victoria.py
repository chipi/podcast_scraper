"""Current-stack sources: self-hosted Victoria* on the homelab box (o11y re-alignment gap #1/#2/#4).

Three backends the legacy sources don't speak:

- **VictoriaLogs** (LogsQL, ``/select/logsql/query``) — the ``emit_event`` stream (``llm_cost`` /
  ``pipeline_stage`` / ``search_query``) + container logs; a streaming newline-delimited-JSON query
  API. The self-hosted logs backend for this deployment (there is no Grafana-Cloud Loki).
- **VictoriaMetrics** (PromQL, ``/api/v1/query``) — RED / resource metrics. No source existed.
- **VictoriaTraces** (its LogsQL API over spans, ``/select/logsql/query``) — trace summaries and a
  capped one-trace drill-down for the API + pipeline services (vs Langfuse, which only sees LLM
  calls). Never the Jaeger API's whole traces: see the VictoriaTraces section below.

Auth is an optional bearer (``victoria_token``) if the tailnet endpoints are fronted by one.
All functions return the shared ``ok``/``err`` envelope and degrade gracefully when unconfigured.
"""

from __future__ import annotations

import json
import re
import time
from typing import Optional

from .._http import get_json, get_ndjson
from ..config import TargetConfig
from ..result import err, ok

_LOGS = "victorialogs.events"
_LOGSRAW = "victorialogs.logs"
_COST = "victorialogs.cost_rollup"
_METRICS = "victoriametrics.query"
_TRACES = "victoriatraces.traces"
_TRACE = "victoriatraces.trace"

_ERROR_RE = "(?i)(error|critical|exception|traceback|fatal)"
_WINDOW_MULT = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
# The window goes into a LogsQL query unquoted, so only a duration is let through.
_WINDOW_RE = re.compile(r"[0-9]+[smhdw]")


def _headers(target: TargetConfig) -> dict:
    return {"Authorization": f"Bearer {target.victoria_token}"} if target.victoria_token else {}


def _window_seconds(window: str, default: int = 3600) -> int:
    try:
        return int(window[:-1]) * _WINDOW_MULT.get(window[-1], 0) or default
    except (ValueError, IndexError):
        return default


def _left_out(rows: object) -> dict:
    """What ``get_ndjson`` left out of *rows*; empty when it left nothing out."""
    left, capped = getattr(rows, "left_out", 0), getattr(rows, "capped", False)
    return {"left_out": left, "capped": capped} if left or capped else {}


def _q(value: str) -> str:
    """LogsQL quoted phrase — escape backslashes then double-quotes."""
    escaped = value.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))
    return f'"{escaped}"'


# --- VictoriaLogs (LogsQL) ---------------------------------------------------------


def events(
    target: TargetConfig,
    event_type: str,
    *,
    surface: Optional[str] = None,
    run_id: Optional[str] = None,
    episode_id: Optional[str] = None,
    window: str = "1h",
    limit: int = 50,
) -> dict:
    """Query the canonical ``emit_event`` stream by ``event_type`` (llm_cost / pipeline_stage / …).

    Optional ``surface`` (api/pipeline) matches either the ``surface`` or ``component`` label; and
    ``run_id`` / ``episode_id`` scope to one run/episode for correlation.
    """
    base = target.victorialogs_url
    if not base:
        return err(_LOGS, "victorialogs_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_LOGS, bad)
    # emit_event ships with `_msg_field: event_type` (dev_push.py), so VictoriaLogs stores the
    # event type as the built-in `_msg` message field and keeps NO `event_type` field to filter on.
    # In prod (Alloy tails raw stdout) `_msg` is the whole JSON line, which still contains the type
    # as a phrase — so `_msg:"pipeline_stage"` matches both shipping paths. Live-verified: an
    # `event_type:` filter returns 0 against real pushed data.
    # Since 2026-10-15 prod's Alloy parses the JSON line into fields and leaves no `_msg`, so the
    # phrase alone matched nothing there while 1,151 pipeline_stage events landed on 10-18.
    # A trailing ``*`` is a prefix: ``pipeline_run.*`` is every run event (started, completed,
    # skipped). LogsQL's prefix form is ``field:"prefix"*`` (live-verified 2026-11-08).
    if event_type.endswith("*"):
        stem = _q(event_type[:-1])
        type_filter = f"(event_type:{stem}* OR _msg:{stem}*)"
    else:
        type_filter = f"(event_type:{_q(event_type)} OR _msg:{_q(event_type)})"
    filters = [type_filter, f"_time:{window}"]
    if surface:
        filters.append(f"(surface:{_q(surface)} OR component:{_q(surface)})")
    # SAME TWO SHIPPING PATHS AS ``event_type`` ABOVE, and the field-only filter failed for the
    # same reason. Under Alloy (prod) ``_msg`` is the raw JSON line and there is no ``run_id``
    # field, so ``run_id:"…"`` matched nothing: measured 2026-09-28 against a real 50-episode
    # repair run, where events(run_id=…) returned 0 while the events were plainly in VictoriaLogs
    # with the id inside ``_msg``. That is worse than an error — the join key documented in
    # ``server/jobs.py`` ("a single join key across the Jobs API and observability") reported an
    # empty, healthy-looking result for a run that had emitted hundreds of events.
    #
    # Matching field OR phrase covers both paths, exactly as ``surface``/``component`` does: dev
    # pushes keep real fields, Alloy keeps the id in the message text.
    if run_id:
        filters.append(f"(run_id:{_q(run_id)} OR _msg:{_q(run_id)})")
    if episode_id:
        filters.append(f"(episode_id:{_q(episode_id)} OR _msg:{_q(episode_id)})")
    query = " AND ".join(filters)
    url = f"{base.rstrip('/')}/select/logsql/query"
    try:
        rows = get_ndjson(
            url,
            params={"query": query, "limit": max(limit, 1)},
            headers=_headers(target),
            timeout=target.timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return err(_LOGS, f"victorialogs query failed: {exc}")
    return ok(
        _LOGS,
        {
            "event_type": event_type,
            "surface": surface,
            "window": window,
            "count": len(rows),
            "events": rows,
            **_left_out(rows),
        },
    )


def cost_rollup(target: TargetConfig, *, window: str = "24h") -> dict:
    """LLM calls, tokens and cost per provider + model over ``window``, summed in VictoriaLogs.

    The raw ``llm_cost`` events were 766 KB for one prod day (2026-10-27), too large for an MCP
    answer. No de-dup by request_id: 585 of 960 prod events that day carried none, so grouping by
    it folds those into one bucket (376 calls instead of 960); the 375 that do were all distinct.
    """
    base = target.victorialogs_url
    if not base:
        return err(_COST, "victorialogs_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_COST, bad)
    query = (
        f"_time:{window} event_type:llm_cost | stats by (provider, model) count() calls, "
        "sum(estimated_cost_usd) cost_usd, sum(prompt_tokens) prompt_tokens, "
        "sum(completion_tokens) completion_tokens"
    )
    url = f"{base.rstrip('/')}/select/logsql/query"
    try:
        rows: list = get_ndjson(
            url, params={"query": query}, headers=_headers(target), timeout=target.timeout
        )
    except Exception as exc:  # noqa: BLE001
        return err(_COST, f"victorialogs query failed: {exc}")

    def _num(row: dict, key: str) -> float:
        return float(row.get(key) or 0)

    dropped = _left_out(rows)
    rows = sorted(rows, key=lambda r: (-_num(r, "cost_usd"), -_num(r, "calls")))
    by_model = [
        {
            "provider": r.get("provider") or None,
            "model": r.get("model") or None,
            "calls": int(_num(r, "calls")),
            "cost_usd": round(_num(r, "cost_usd"), 6),
            "prompt_tokens": int(_num(r, "prompt_tokens")),
            "completion_tokens": int(_num(r, "completion_tokens")),
        }
        for r in rows
    ]
    return ok(
        _COST,
        {
            "window": window,
            "total_cost_usd": round(sum(_num(r, "cost_usd") for r in rows), 6),
            "total_calls": int(sum(_num(r, "calls") for r in rows)),
            "by_model": by_model,
            **dropped,
        },
    )


def recent_logs(
    target: TargetConfig,
    *,
    surface: Optional[str] = None,
    level: str = "error",
    window: str = "1h",
    limit: int = 50,
    contains: Optional[str] = None,
    selector: Optional[str] = None,
) -> dict:
    """Recent container log lines (error-ish by default), optionally scoped to a surface.

    ``selector`` is a LogsQL filter that replaces the ``surface`` one — what the MCP surfaces use,
    because the log label ``surface`` is a sub-part (api/mcp/app/…), not an MCP surface.
    """
    base = target.victorialogs_url
    if not base:
        return err(_LOGSRAW, "victorialogs_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_LOGSRAW, bad)
    filters = [f"_time:{window}"]
    if selector:
        filters.append(f"({selector})")
    elif surface:
        filters.append(f"(surface:{_q(surface)} OR component:{_q(surface)})")
    if level and level.lower() == "error":
        filters.append(f"_msg:~{_q(_ERROR_RE)}")
    if contains:
        filters.append(f"_msg:{_q(contains)}")
    query = " AND ".join(filters)
    url = f"{base.rstrip('/')}/select/logsql/query"
    try:
        rows = get_ndjson(
            url,
            params={"query": query, "limit": max(limit, 1)},
            headers=_headers(target),
            timeout=target.timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return err(_LOGSRAW, f"victorialogs query failed: {exc}")
    return ok(
        _LOGSRAW,
        {
            "surface": surface,
            "level": level,
            "window": window,
            "count": len(rows),
            "lines": rows,
            **_left_out(rows),
        },
    )


# --- VictoriaMetrics (PromQL) ------------------------------------------------------


def metrics_instant(target: TargetConfig, query: str) -> dict:
    """Run one PromQL instant query and return the vector result."""
    base = target.victoriametrics_url
    if not base:
        return err(_METRICS, "victoriametrics_url not configured", configured=False)
    url = f"{base.rstrip('/')}/api/v1/query"
    try:
        data = get_json(
            url, params={"query": query}, headers=_headers(target), timeout=target.timeout
        )
    except Exception as exc:  # noqa: BLE001
        return err(_METRICS, f"victoriametrics query failed: {exc}")
    series = []
    try:
        for item in data["data"]["result"]:  # type: ignore[index]
            series.append({"metric": item.get("metric", {}), "value": item.get("value")})
    except (KeyError, TypeError):
        pass
    return ok(_METRICS, {"query": query, "series": series})


def red_metrics(
    target: TargetConfig, job: str, *, window: str = "5m", service: Optional[str] = None
) -> dict:
    """RED-ish snapshot for a surface: request rate, 5xx error rate, p95 latency.

    Filtered by the Prometheus ``job`` label and, when given, ``service``. Prod scrapes the podcast,
    player and operator APIs under one ``job="api"`` and tells them apart by ``service``
    (``podcast-api`` / ``player-api`` / ``operator-public-api``, live-verified 2026-11-08), so a job
    filter alone sums all three. A surface with no HTTP metrics (the pipeline subprocess) returns
    empty series — honest, not an error. Each sub-query degrades independently.
    """
    if not target.victoriametrics_url:
        return err(_METRICS, "victoriametrics_url not configured", configured=False)
    j = job.replace(chr(92), "").replace('"', "")
    sel = f'job="{j}"'
    if service:
        s = service.replace(chr(92), "").replace('"', "")
        sel += f',service="{s}"'
    q_rate = f"sum(rate(http_requests_total{{{sel}}}[{window}]))"
    q_err = f'sum(rate(http_requests_total{{{sel},status=~"5.."}}[{window}]))'
    q_p95 = (
        "histogram_quantile(0.95, sum(rate("
        f"http_request_duration_seconds_bucket{{{sel}}}[{window}])) by (le))"
    )
    return ok(
        _METRICS,
        {
            "job": j,
            "window": window,
            "request_rate": metrics_instant(target, q_rate).get("data"),
            "error_rate_5xx": metrics_instant(target, q_err).get("data"),
            "latency_p95_s": metrics_instant(target, q_p95).get("data"),
        },
    )


# --- VictoriaTraces (its LogsQL API over spans) -------------------------------------
#
# Never a whole trace. The Jaeger API (``/select/jaeger/api/traces``) returns every span of every
# trace it lists, and a podcast-pipeline trace holds about 15,000 spans (each board_summarizer
# cycle, every 5 minutes, and each nightly): the 24 h limit=10 reply was 145 MB on 2026-12-24,
# parsing a 100 MB one peaks at 661 MiB, and player-obs-1 (512 MiB) was OOM-killed four times that
# morning. VictoriaTraces answers LogsQL over its spans (one row per span, ``parent_span_id`` empty
# on a root), so the server counts and the reply holds a fixed number of rows.

#: Spans a single-trace drill-down returns: the error spans and the root first, then the longest.
#: A trace with more error spans than this loses some of them (``truncated`` says so).
TRACE_SPAN_CAP = 200
#: Characters kept of one span value: a pipeline span's ``db.statement`` ran to 252,885 on
#: 2026-12-24, and capped at this the 200 spans of a board_summarizer trace were 254 KB.
TRACE_VALUE_CAP = 2000
#: Most traces one call lists; a summary is about 250 B, so 100 is about 25 KB.
TRACE_LIMIT_MAX = 100

# One span's own fields, and the attributes the pipeline stamps on its spans (``otel_init``) plus
# the SQL text. Named, not ``span_attr:*``: a drill-down row then holds only these, never an
# attribute nobody asked for.
_SPAN_FIELDS = (
    "trace_id, span_id, parent_span_id, name, start_time_unix_nano, end_time_unix_nano, "
    'duration, status_code, status_message, "resource_attr:service.name", "span_attr:run_id", '
    '"span_attr:episode_id", "span_attr:feed_id", "span_attr:db.statement"'
)

_now = time.monotonic


class _Call:
    """One tool call's HTTP reads: a single deadline across them, and what they left out."""

    def __init__(self, target: TargetConfig) -> None:
        self.target = target
        self.end = _now() + target.timeout
        self.left_out = 0
        self.capped = False

    def rows(self, query: str, limit: int) -> list:
        remaining = self.end - _now()
        if remaining <= 0:
            raise TimeoutError(f"deadline of {self.target.timeout}s used up before the next query")
        target = self.target
        url = f"{(target.victoriatraces_url or '').rstrip('/')}/select/logsql/query"
        rows = get_ndjson(
            url,
            params={"query": query, "limit": max(limit, 1)},
            headers=_headers(target),
            timeout=remaining,
        )
        self.left_out += getattr(rows, "left_out", 0)
        self.capped = self.capped or getattr(rows, "capped", False)
        return rows

    def dropped(self) -> dict:
        return {"left_out": self.left_out, "capped": self.capped}


def _opt_int(value: object) -> Optional[int]:
    """An integer a stats row carries as text, or None when it is absent or not a number."""
    try:
        return int(value)  # type: ignore[call-overload,no-any-return]
    except (TypeError, ValueError):
        pass
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None


def _capped(value: object) -> object:
    if isinstance(value, str) and len(value) > TRACE_VALUE_CAP:
        return f"{value[:TRACE_VALUE_CAP]}… [{len(value)} chars]"
    return value


def _window_error(window: str) -> Optional[str]:
    if not isinstance(window, str) or not _WINDOW_RE.fullmatch(window):
        return (
            f"invalid window {window!r}: want digits then s, m, h, d or w, such as 30m, 24h or 7d"
        )
    return None


def _first_span_name(value: object) -> Optional[str]:
    """``row_min`` answers the earliest span as a JSON object in a string."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value.get("name") if isinstance(value, dict) else None


def _trace_stats(call: _Call, filters: str, window: str, limit: int) -> list:
    """One summary per trace, newest first, counted by the server over the spans *filters* match.

    Grouping the spans by ``trace_id`` finds every trace that has spans in the window, with or
    without a parentless span: 5,848 of 539,055 player-api traces (1.08%, 2026-12-24) have none,
    so a roots-first query missed them. The root is the trace's earliest span.
    """
    rows = call.rows(
        f"_time:{window} {filters} | stats by (trace_id) count() spans, "
        "count() if (status_code:=2) errors, min(start_time_unix_nano) started, "
        "max(end_time_unix_nano) ended, row_min(start_time_unix_nano, name) first_span "
        f"| sort by (started desc) | limit {limit}",
        limit,
    )
    out = []
    for r in rows:
        started, ended = _opt_int(r.get("started")), _opt_int(r.get("ended"))
        out.append(
            {
                "trace_id": r.get("trace_id"),
                "root": _first_span_name(r.get("first_span")),
                "start_unix_nano": started,
                "duration_ms": (
                    round((ended - started) / 1e6, 3)
                    if started is not None and ended is not None
                    else None
                ),
                "spans": _opt_int(r.get("spans")),
                "errors": _opt_int(r.get("errors")),
            }
        )
    return out


def _clamp(limit: object, default: int) -> int:
    """*limit* held to 1..``TRACE_LIMIT_MAX``; *default* for None or anything not a number."""
    try:
        return max(1, min(TRACE_LIMIT_MAX, int(limit)))  # type: ignore[call-overload,no-any-return]
    except (TypeError, ValueError, OverflowError):
        return default


def traces_recent(
    target: TargetConfig, service: str, *, window: str = "1h", limit: int = 10
) -> dict:
    """The newest traces of one ``service.name`` (podcast-api / podcast-pipeline), as summaries.

    ``limit`` is held to 1..100; ``limit_hit`` says that many came back, so there may be more.
    """
    if not target.victoriatraces_url:
        return err(_TRACES, "victoriatraces_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_TRACES, bad)
    limit = _clamp(limit, 10)
    call = _Call(target)
    try:
        traces = _trace_stats(call, f'"resource_attr:service.name":={_q(service)}', window, limit)
    except Exception as exc:  # noqa: BLE001
        return err(_TRACES, f"victoriatraces query failed: {exc}")
    return ok(
        _TRACES,
        {
            "service": service,
            "window": window,
            "count": len(traces),
            "limit": limit,
            "limit_hit": len(traces) >= limit,
            "traces": traces,
            **call.dropped(),
        },
    )


def traces_by_run(
    target: TargetConfig,
    run_id: str,
    *,
    service: str = "podcast-pipeline",
    window: str = "24h",
    limit: int = 20,
) -> dict:
    """Traces for a ``run_id``, as summaries: the run→trace pivot on the current stack.

    The pipeline's per-episode ``episode.process`` root span stamps ``run_id`` / ``episode_id`` /
    ``feed_id`` as attributes (``otel_init.episode_span``); VictoriaTraces keeps them as
    ``span_attr:<name>``. Only that span carries the run, so the first query finds the traces and
    a second counts each one's spans whole. ``limit`` is held to 1..100. ``not_counted`` is how
    many of the traces the first query found the second did not return, so are not in ``traces``.
    """
    if not target.victoriatraces_url:
        return err(_TRACES, "victoriatraces_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_TRACES, bad)
    limit = _clamp(limit, 20)
    call = _Call(target)
    try:
        found = _trace_stats(
            call,
            f'"resource_attr:service.name":={_q(service)} "span_attr:run_id":={_q(run_id)}',
            window,
            limit,
        )
        ids = [t["trace_id"] for t in found if t["trace_id"]]
        traces = (
            _trace_stats(call, f"trace_id:in({', '.join(_q(i) for i in ids)})", window, limit)
            if ids
            else []
        )
    except Exception as exc:  # noqa: BLE001
        return err(_TRACES, f"victoriatraces query failed: {exc}")
    return ok(
        _TRACES,
        {
            "run_id": run_id,
            "service": service,
            "count": len(traces),
            "not_counted": max(0, len(ids) - len(traces)),
            "limit": limit,
            "limit_hit": len(found) >= limit,
            "traces": traces,
            **call.dropped(),
        },
    )


def trace_by_id(target: TargetConfig, trace_id: str, *, window: str = "30d") -> dict:
    """One trace's drill-down: its span and error counts and at most ``TRACE_SPAN_CAP`` spans.

    The spans are the error spans and the root first, then the longest, each with its attributes,
    up to ``TRACE_SPAN_CAP``: a trace with that many error spans or more returns ``TRACE_SPAN_CAP``
    of them and no longest spans. A value longer than ``TRACE_VALUE_CAP`` keeps its start and says
    its length. ``truncated`` says the trace has more spans than were returned. ``spans_total``
    and ``errors`` are None when the count query returned no row.
    """
    if not target.victoriatraces_url:
        return err(_TRACE, "victoriatraces_url not configured", configured=False)
    if bad := _window_error(window):
        return err(_TRACE, bad)
    one = f"_time:{window} trace_id:={_q(trace_id.strip())}"
    call = _Call(target)
    try:
        totals = call.rows(f"{one} | stats count() spans, count() if (status_code:=2) errors", 1)
        marked = call.rows(
            f'{one} (status_code:=2 OR parent_span_id:"") | limit {TRACE_SPAN_CAP}'
            f" | fields {_SPAN_FIELDS}",
            TRACE_SPAN_CAP,
        )
        longest = call.rows(
            f"{one} | sort by (duration desc) | limit {TRACE_SPAN_CAP} | fields {_SPAN_FIELDS}",
            TRACE_SPAN_CAP,
        )
    except Exception as exc:  # noqa: BLE001
        return err(_TRACE, f"victoriatraces trace fetch failed: {exc}")
    spans: list = []
    seen: set = set()
    for row in list(marked) + list(longest):
        if row.get("span_id") in seen or len(spans) >= TRACE_SPAN_CAP:
            continue
        seen.add(row.get("span_id"))
        spans.append({k: _capped(v) for k, v in row.items() if not k.startswith("_")})
    total = totals[0] if totals else {}
    spans_total = _opt_int(total.get("spans"))
    return ok(
        _TRACE,
        {
            "trace_id": trace_id,
            "spans_total": spans_total,
            "errors": _opt_int(total.get("errors")),
            "truncated": (
                len(spans) >= TRACE_SPAN_CAP if spans_total is None else spans_total > len(spans)
            ),
            "trace": spans,
            **call.dropped(),
        },
    )
