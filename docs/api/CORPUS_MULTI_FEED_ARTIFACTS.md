# Multi-feed corpus artifacts (GitHub #505 / #506)

JSON files written at the **corpus parent** — the directory passed as `output_dir` when running
**two or more feeds** in one batch (CLI repeated `--rss` / positional feeds, or config `feeds` /
`rss_urls` with ≥2 URLs). Single-feed runs may also upsert `corpus_manifest.json` (including
`produced_by`) when the output layout is a corpus parent ([#807](https://github.com/chipi/podcast_scraper/issues/807)).

See also [RFC-063](../rfc/RFC-063-multi-feed-corpus-append-resume.md) §7 and
[SEMANTIC_SEARCH_GUIDE.md](../guides/SEMANTIC_SEARCH_GUIDE.md) (unified index at
`<corpus_parent>/search`).

## `corpus_manifest.json`

Rolling **per-feed operational** snapshot (updated each multi-feed finalize).

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `schema_version` | string | yes | Contract version; currently `1.1.0` (cost rollup on finalize). |
| `tool_version` | string | yes | `podcast_scraper` package version when written. |
| `produced_by` | object | yes | Code/content stamp written on each multi-feed finalize ([#796](https://github.com/chipi/podcast_scraper/issues/796)): `code_version`, `git_sha`, `produced_at` (UTC ISO 8601 `Z`). |
| `corpus_parent` | string | yes | Absolute, normalized corpus parent path. |
| `updated_at` | string | yes | UTC ISO 8601 with `Z` when the manifest was written. |
| `feeds` | array | yes | One object per feed row in the batch (see below). |
| `cost_rollup` | object | yes | Aggregated LLM cost across corpus runs (see `corpus_cost_aggregation`). |

**`feeds[]` object:**

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `feed_url` | string | yes | RSS URL for that row. |
| `stable_feed_dir` | string | yes | Directory name under `feeds/` (stable id from URL). |
| `last_run_finished_at` | string | yes | When that feed’s row finished (per-feed timestamp from the runner; ISO 8601 `Z`). |
| `ok` | boolean | yes | Whether the feed pipeline completed without exception. |
| `error` | string or null | yes | Redacted / short error string when `ok` is false; else null. |
| `episodes_processed` | integer | yes | Episodes processed for that feed in this batch. |

## `corpus_run_summary.json`

**Batch-oriented** summary for automation (same timing as manifest; complements structured log line
`corpus_multi_feed_summary`).

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `schema_version` | string | yes | Contract version; currently `1.2.0` (`cost_rollup` added). |
| `corpus_parent` | string | yes | Absolute, normalized corpus parent path. |
| `finished_at` | string | yes | UTC ISO 8601 with `Z` when the summary document was written (batch finalize). |
| `overall_ok` | boolean | yes | True only if every feed row has `ok: true` and the corpus index build did not fail (`corpus_index` is absent). |
| `corpus_index` | string | optional | `"failed"` when the batch's corpus index build was attempted and failed; absent otherwise. It is the reason `overall_ok` is false when every feed row is `ok: true`. |
| `feeds` | array | yes | Per-feed outcomes (see below). |
| `cost_rollup` | object | yes | Aggregated LLM cost across corpus runs, as in the manifest. |
| `batch_incidents` | object | yes | Rollup of the incidents recorded during this multi-feed batch only: the `corpus_incidents` rows after the batch's start mark with a pipeline database, else the file's byte window. |

**`feeds[]` object:**

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `feed_url` | string | yes | RSS URL. |
| `ok` | boolean | yes | Feed pipeline success. |
| `error` | string or null | yes | Error message when `ok` is false; else null. |
| `episodes_processed` | integer | yes | Count for that feed. |
| `finished_at` | string | optional | Present when the runner recorded a per-feed completion time (ISO 8601 `Z`). |
| `failure_kind` | string | optional | When `ok` is false: `soft` or `hard` (GitHub #559 classification). |
| `episode_incidents_unique` | object | yes | Distinct episode-scoped incident rows in the batch window for this feed URL: `policy`, `soft`, `hard` (see `batch_incidents`). |

**`batch_incidents` object:**

| Field | Type | Required | Description |
| ----- | ---- | -------- | ----------- |
| `log_path` | string | yes | Path to `corpus_incidents.jsonl` used for the rollup. |
| `window_after_incident_id` | integer | with a database | The newest `corpus_incidents` row id at batch start; the rows after it belong to this batch. |
| `window_source` | string | with a database | `corpus_incidents`. |
| `window_start_offset_bytes` | integer | without a database | File size at batch start; lines appended after this offset belong to this batch. |
| `window_end_offset_bytes` | integer | without a database | File size when finalize ran. |
| `lines_in_window` | integer | yes | Number of incidents in the window. |
| `episode_incidents_unique` | object | yes | Distinct episode keys per category: `policy`, `soft`, `hard`. |
| `feed_incidents_unique` | object | yes | Distinct feed URLs with feed-scoped rows per category: `policy`, `soft`, `hard`. |
| `episodes_documented_skips_unique` | integer | yes | Operator shortcut: same value as `episode_incidents_unique.policy`. |
| `episodes_other_incidents_unique` | integer | yes | Sum of `episode_incidents_unique.soft` and `episode_incidents_unique.hard`. |
| `semantics_note` | string | yes | Short prose on how to read `episodes_processed` vs incidents. |

### Reading `ok`, `episodes_processed`, and incidents

A feed can show **`ok: true`** and **`episodes_processed: 0`** when the pipeline exited without a
feed-level exception but no episode completed the full success path (for example every episode hit a
documented policy skip). **`batch_incidents`** and per-feed **`episode_incidents_unique`** summarize
`corpus_incidents.jsonl` for this batch only so “all feeds ok” is not confused with “every episode
produced a transcript.”

## On a corpus served from the database

With `PODCAST_CORPUS_SERVED_FROM_ROWS` set, both documents are also written to the corpus
database's `corpus_meta` rows `corpus_manifest` and `corpus_run_summary`, the row before the file,
so a failed row write leaves the file unchanged. The dashboard reads the rows.

- **A lost manifest is not rebuilt from one feed.** When `corpus_manifest.json` is missing or
  unreadable but the corpus had one (its `corpus_manifest` row exists), a feed's finalize raises
  `CorpusManifestMissing` instead of rewriting the manifest with that feed's row alone and losing
  every other feed's (`workflow/corpus_operations.py`).
- **Readers see public shows only.** `GET /api/corpus/documents/manifest` and
  `/documents/run-summary` list every feed by its RSS URL, so a reader who is not an admin gets
  only the public shows' rows in `feeds[]`. The corpus-wide totals (`cost_rollup`,
  `batch_incidents`) are kept (`server/routes/corpus_metrics.py`).

## Service API mirror

When using `service.run` / `run_from_config_file` with multi-feed config, the same payload as
`corpus_run_summary.json` is also returned on **`ServiceResult.multi_feed_summary`** (see
[SERVICE.md](SERVICE.md)). Single-feed runs leave this field `null`.

## Partial batches and unified index

If one feed fails, the batch still **writes** manifest and summary, sets `overall_ok` to false, and
(if `vector_search` is true) still runs the **`index_corpus`** pass (in a subprocess, so an index-layer crash cannot take down the run) on the
corpus parent so completed feeds contribute to `<corpus_parent>/search`. Failed feeds contribute
no new metadata until a later successful run.

A failed index build (a Python error, a timeout or a crashed subprocess) does not stop the rest of
the finalize, but it does fail the run: the run logs an ERROR naming the step, skips the topic
clusters and the fingerprint manifest, and exits non-zero (`service.run` returns `success=False`
with `corpus index failed`). The manifest and summary are written first, and the summary is then
rewritten with `overall_ok: false` and `corpus_index: "failed"` (the log line
`corpus_multi_feed_summary` is emitted again with the rewrite; read the last one).

## Hybrid `metadata/` layout (indexing)

If both **`feeds/`** and a top-level **`metadata/`** directory exist under the corpus parent,
episode metadata discovery for the unified index includes **both** trees (legacy or auxiliary
files at the parent plus per-feed metadata under `feeds/<id>/…/metadata/`).
