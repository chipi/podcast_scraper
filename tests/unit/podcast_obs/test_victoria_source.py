"""Phase-A: VictoriaLogs/Metrics/Traces sources + GlitchTip base-url + config fields."""

from __future__ import annotations

from podcast_obs.config import ObservabilityConfig, TargetConfig
from podcast_obs.sources import sentry, victoria


def _t(**kw) -> TargetConfig:
    return TargetConfig(name="t", **kw)


# --- VictoriaLogs events -----------------------------------------------------------


def test_events_not_configured() -> None:
    r = victoria.events(_t(), "pipeline_stage")
    assert r["ok"] is False and r["configured"] is False


def test_events_builds_logsql_with_surface_and_correlation(monkeypatch) -> None:
    seen = {}

    def _fake(url, **kw):
        seen["url"] = url
        seen["query"] = kw["params"]["query"]
        return [{"event_type": "pipeline_stage", "stage": "asr"}]

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    r = victoria.events(
        _t(victorialogs_url="http://obs.test:9428"),
        "pipeline_stage",
        surface="pipeline",
        run_id="run-1",
        episode_id="ep-1",
    )
    assert r["ok"] and r["data"]["count"] == 1
    q = seen["query"]
    # Field OR phrase: the dev push stores the type only in `_msg` (`_msg_field: event_type`,
    # dev_push.py), while prod's Alloy has parsed the JSON into fields with no `_msg` since
    # 2026-10-15. Either filter alone returns 0 on one of the two paths.
    assert '(event_type:"pipeline_stage" OR _msg:"pipeline_stage")' in q
    assert 'surface:"pipeline"' in q and 'component:"pipeline"' in q  # surface OR component
    # Correlation ids must match BOTH shipping paths, for the same reason the event type does.
    # Asserting only the field form is what let the prod defect stand — see
    # ``test_correlation_ids_match_the_alloy_shape_not_only_a_field``.
    assert 'run_id:"run-1"' in q and '_msg:"run-1"' in q
    assert 'episode_id:"ep-1"' in q and '_msg:"ep-1"' in q
    assert seen["url"].endswith("/select/logsql/query")


def test_correlation_ids_match_the_alloy_shape_not_only_a_field(monkeypatch) -> None:
    """THE PROD DEFECT (2026-09-28): events(run_id=…) returned 0 for a run full of events.

    Under Alloy (prod) ``_msg`` is the raw JSON line and there is NO ``run_id`` field, so a
    field-only ``run_id:"…"`` filter matches nothing. The events were plainly in VictoriaLogs with
    the id inside ``_msg`` — a 50-episode repair run whose ``pipeline_stage`` and ``llm_cost``
    events were unreachable through the join key ``server/jobs.py`` advertises as "a single join key
    across the Jobs API and observability". An empty ok=True result is worse than an error: it reads
    as "this run emitted nothing".
    """
    seen = {}

    def _fake(url, **kw):  # noqa: ARG001
        seen["query"] = kw["params"]["query"]
        return []

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    rid = "e7ff4cf2-dcf4-483d-996a-052caf0a2082"
    victoria.events(_t(victorialogs_url="http://obs.test:9428"), "pipeline_stage", run_id=rid)
    q = seen["query"]
    # The phrase branch is the one that reaches an Alloy-shipped row…
    assert f'_msg:"{rid}"' in q
    # …the field branch is kept so dev pushes (real fields) still match…
    assert f'run_id:"{rid}"' in q
    # …and both must be ONE disjunction, or the paths would be ANDed and match neither.
    assert f'(run_id:"{rid}" OR _msg:"{rid}")' in q


def test_an_episode_id_alone_is_also_matched_both_ways(monkeypatch) -> None:
    """``episode_id`` carried the identical defect and takes the identical fix."""
    seen = {}

    def _fake(url, **kw):  # noqa: ARG001
        seen["query"] = kw["params"]["query"]
        return []

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    victoria.events(_t(victorialogs_url="http://h:9428"), "llm_cost", episode_id="ep-xyz")
    assert '(episode_id:"ep-xyz" OR _msg:"ep-xyz")' in seen["query"]


def test_no_correlation_id_adds_no_id_filter(monkeypatch) -> None:
    """The fix must not widen an unscoped query — no id given, no id filter."""
    seen = {}

    def _fake(url, **kw):  # noqa: ARG001
        seen["query"] = kw["params"]["query"]
        return []

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    victoria.events(_t(victorialogs_url="http://h:9428"), "pipeline_stage")
    q = seen["query"]
    assert "run_id:" not in q and "episode_id:" not in q
    assert q.count("_msg:") == 1  # only the event-type phrase


# --- VictoriaMetrics ---------------------------------------------------------------


def test_metrics_instant_parses_series(monkeypatch) -> None:
    monkeypatch.setattr(
        victoria,
        "get_json",
        lambda url, **_: {
            "data": {"result": [{"metric": {"service": "podcast-api"}, "value": [0, "3.5"]}]}
        },
    )
    r = victoria.metrics_instant(_t(victoriametrics_url="http://obs.test:8428"), "up")
    assert r["ok"] and r["data"]["series"][0]["value"] == [0, "3.5"]


def test_red_metrics_builds_three_queries(monkeypatch) -> None:
    queries = []

    def _fake(url, **kw):
        queries.append(kw["params"]["query"])
        return {"data": {}}

    monkeypatch.setattr(victoria, "get_json", _fake)
    r = victoria.red_metrics(_t(victoriametrics_url="http://h:8428"), "podcast-api")
    assert r["ok"]
    assert any("http_requests_total" in q for q in queries)
    assert any('status=~"5.."' in q for q in queries)  # error rate
    assert any("histogram_quantile(0.95" in q for q in queries)  # p95


# --- VictoriaTraces ----------------------------------------------------------------


def test_traces_recent_not_configured() -> None:
    assert victoria.traces_recent(_t(), "podcast-api")["configured"] is False


def test_trace_by_id_reads_one_trace_through_logsql(monkeypatch) -> None:
    # Never the Jaeger API's whole trace (player-obs OOM, 2026-12-24): the drill-down asks the
    # LogsQL span API for one trace id, so the server counts and caps the rows.
    seen = []

    def _fake(url, **kw):
        seen.append((url, kw["params"]["query"]))
        if "| stats count()" in kw["params"]["query"]:
            return [{"spans": "1", "errors": "0"}]
        return [{"span_id": "s1", "name": "root", "_stream": "x"}]

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    r = victoria.trace_by_id(_t(victoriatraces_url="http://h:10428"), "abc123")
    assert r["ok"] and r["data"]["trace"] == [{"span_id": "s1", "name": "root"}]
    assert r["data"]["spans_total"] == 1 and r["data"]["truncated"] is False
    assert seen and all(u.endswith("/select/logsql/query") for u, _ in seen)
    assert all('trace_id:="abc123"' in q for _, q in seen)
    # The two row queries name the fields they want, so a reply never carries a whole span row.
    rows = [q for _, q in seen if "| stats" not in q]
    assert len(rows) == 2 and all("| fields trace_id, span_id," in q for q in rows)


def test_traces_by_run_not_configured() -> None:
    assert victoria.traces_by_run(_t(), "run-1")["configured"] is False


def test_traces_by_run_filters_by_run_id_attribute(monkeypatch) -> None:
    # The run→trace pivot: the traces holding a span whose run_id attribute is this run (stamped
    # by the episode.process root span), scoped to the pipeline service, then each one's counts
    # over the whole trace. No query asks for a parentless span: a trace without one has no root
    # to find (1.08% of player-api's traces).
    queries = []

    def _fake(url, **kw):
        queries.append(kw["params"]["query"])
        if "| stats by (trace_id)" in kw["params"]["query"]:
            return [{"trace_id": "t1", "spans": "3", "errors": "1"}]
        return [{"trace_id": "t1", "name": "episode.process", "duration": "2000000"}]

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    r = victoria.traces_by_run(_t(victoriatraces_url="http://h:10428"), "run-9")
    assert r["ok"] and r["data"]["count"] == 1 and r["data"]["run_id"] == "run-9"
    assert r["data"]["traces"][0]["spans"] == 3 and r["data"]["traces"][0]["errors"] == 1
    found, counted = queries
    assert '"resource_attr:service.name":="podcast-pipeline"' in found
    assert '"span_attr:run_id":="run-9"' in found
    assert "| stats by (trace_id)" in found and "| stats by (trace_id)" in counted
    assert 'trace_id:in("t1")' in counted and "run_id" not in counted
    assert not any("parent_span_id" in q for q in queries)


# --- GlitchTip base-url (errors source) --------------------------------------------


def test_sentry_api_base_defaults_to_saas() -> None:
    assert sentry._api_base(_t()) == "https://sentry.io/api/0"


def test_sentry_api_base_uses_glitchtip_url() -> None:
    t = _t(sentry_url="http://obs.test:8090")
    assert sentry._api_base(t) == "http://obs.test:8090/api/0"


# --- config wiring -----------------------------------------------------------------


def test_env_populates_victoria_and_sentry_url(monkeypatch) -> None:
    for k in ("VICTORIALOGS_URL", "VICTORIAMETRICS_URL", "VICTORIATRACES_URL", "SENTRY_URL"):
        monkeypatch.setenv(f"PODCAST_OBS_{k}", f"http://h/{k.lower()}")
    monkeypatch.delenv("PODCAST_OBS_CONFIG", raising=False)
    t = ObservabilityConfig.from_env().target()
    assert t.victorialogs_url == "http://h/victorialogs_url"
    assert t.victoriametrics_url == "http://h/victoriametrics_url"
    assert t.victoriatraces_url == "http://h/victoriatraces_url"
    assert t.sentry_url == "http://h/sentry_url"


def test_recent_logs_selector_replaces_the_surface_filter(monkeypatch) -> None:
    seen = {}

    def _fake(url, **kw):
        seen["query"] = kw["params"]["query"]
        return []

    monkeypatch.setattr(victoria, "get_ndjson", _fake)
    victoria.recent_logs(_t(victorialogs_url="http://h:9428"), selector="app:player", level="error")
    assert "(app:player)" in seen["query"]
    assert "surface:" not in seen["query"]
