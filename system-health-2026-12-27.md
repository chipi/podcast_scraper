# System health report — 2026-12-27 ~06:15 UTC (scheduled check)

**Verdict: NOT nominal.** Several live signals; the observability MCP (Close-Listening-Obs) began returning `Bad Gateway` partway through, so coverage is partial (see "Not covered").

## 1. Active incidents / alerts
| Sev | Service | Item | Source |
|---|---|---|---|
| HIGH | prod-podcast host | Host memory critical (<5%) escalation, plus earlier <10% warning; fleet could not tell real OOM from a monitoring gap | GH #2834 (escalated, open), #2826 |
| HIGH | prod-podcast monitoring | Postgres exporter "not scraped (10m)" and `cl-swap-converge` silent 30m (alerts fired 02:45Z / 03:04Z). Both show empty service_logs for prod-podcast. | GH #2838, #2839 |
| MED | pipeline | Nightly corpus index step fails (non-fatal, run reports OK; search results stale) | GH #2828 |
| MED | pipeline | GlitchTip `ProviderAuthError: OpenAI authentication failed` — 93 events in 24h, last 01:26Z | https://glitchtip.tail6d0ed4.ts.net/podcast-pipeline/issues/608 · GH #2371 (open) |
| MED | deploys (chipi/infra) | `deploy-player.yml` failed 3 times on 12-26 (runs 18, 19, 20); latest https://github.com/chipi/infra/actions/runs/51945681583. 6 of 15 recent deploys failed (reported failure_rate 0.4). | GH #2415 (player post-deploy smoke test) is related, not the same run |
| LOW | stage API | `permission denied for schema corpus` (14 events, 12-25 21:20Z) | GH #2837 |
| LOW | macbook | Grafana: disk3 below 10% free, firing since 12-26 14:31Z | none |
| LOW | n8n | Grafana: egress proxy silent, firing since 12-21 20:51Z (6 days) | none |
| LOW | api | OTLP span export timeouts, ~every 20s through 03:39Z | GH #1349 (open) |

## 2. Errors and warnings
- Sentry/GlitchTip (24h, prod): only the OpenAI auth issue above; podcast-api, player, gi-kg-viewer have 0 issues.
- API error logs (24h): only OTLP exporter timeouts and urllib3 retry warnings.
- `/api/health`: `status: ok`, corpus_revision 3614, corpus produced 2026-12-27 01:31Z, no version warning.

## 3. Performance
- API: 0.063 req/s, p95 0.0095 s, no 5xx series (5m window). Healthy.
- Postgres (prod): `pg_up=1`, exporter scrape error 0, 39 idle connections of 60 max, no long transactions, no missing/unindexed search-index rows. Note: this contradicts alert #2838 (exporter unreachable), so the alert is either stale or flapping. Not resolved by me.
- Dead tuples highest on `corpus.migration_receipts` (8.9k, table+index ~1.08 GB). Not alarming.
- Could not read host memory directly (the MCP failed). #2834 is unconfirmed either way.
- Not read: pipeline surface, run history, circuit breakers (all failed with Bad Gateway).

## 4. Resolved since last check
- #2832 (KG extension edge types) closed 12-24. Not an incident.
- Earlier triage-fleet items #2756 and #2761 (nightly pipeline missed slot / pipeline down) closed 12-09. #2795 (same failure, regression) is still open.
- I found no alert or incident resolved in the last 24h.

## 5. Cross-correlation with triage-fleet GitHub issues
**Found by both (monitoring and fleet):** host memory (#2826, #2834), Postgres exporter gap (#2838), swap-converge silent (#2839), nightly index failure (#2828), stage corpus permission error (#2837), statement_timeout cancellations (#2825, though live DB stats today show no slow statements), nightly not starting (#2795).

**Found only by me (no GH issue by the fleet):**
1. GlitchTip OpenAI auth error, 93 events/24h. Manual issue #2371 covers it and is open, but the fleet has not filed or escalated it.
2. `deploy-player.yml` 3 consecutive failures on 12-26 and the 40% recent deploy failure rate. #2415 is related but is about the smoke test on sha-ba5e9a7, not these runs.
3. Grafana `Host disk low` on macbook (disk3), active ~16h. No issue.
4. Grafana `n8n egress proxy silent`, active 6 days. No issue.
5. OTLP exporter timeouts: #1349 exists (manual), not fleet-filed.

**In GH but not visible in live signals today:** the fleet backlog contains many `stale-candidate` issues (#2742–#2787: lxml empty feed, iOS 500/503, pool oversubscription, idle-in-transaction, digest scheduler, localhost audio source). I saw no matching live errors, so they may be resolved. Not confirmed.

## Not covered
- Datadog connector needs authorization; PagerDuty and the GitHub plugin MCP failed (proxy 403); `local-dev-observability` and `local-dev-content` connection closed. No PagerDuty or Datadog data was checked.
- Close-Listening-Obs returned Bad Gateway for prod_summary, prod_resilience, prod_recent_runs, pipeline surface, obs_events and obs_metrics after the first successful calls, so pipeline run status, LLM breakers and host metrics are unchecked.
- Fleet issue bodies read: only 8. The others were judged by title and labels.
- Stale-candidate status was not verified against live data.
