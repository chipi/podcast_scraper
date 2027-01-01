# HTTP API Reference

The optional **FastAPI** viewer server exposes a JSON HTTP API under the `/api` prefix, consumed by the Vue 3 Workbench. It is **not** part of the programmatic `podcast_scraper` library surface (see [API index](index.md)); install the `[dev]` extra and run it with `make serve` (see the [Server Guide](../guides/SERVER_GUIDE.md) for running, architecture, and extension).

This page is the source-of-truth catalogue of endpoints and response models. The live, always-current spec is the server's own OpenAPI at **`/docs`** (Swagger UI) and **`/openapi.json`**.

## Authentication

Local **dev** server: no auth.

**Production is login-first: every `/api/app/*` route requires a session** and answers
`401` without one. The complete set of exceptions is the allow-list in
`tests/integration/server/test_login_first_matrix.py`, which fails if any other route is
reachable anonymously — treat that test as the source of truth over this page:

Of those, this build serves:

- `/api/app/auth/{login,callback,logout,dev-users,status}`
- `/api/app/auth/email/{request,verify,code}` — the magic-link front door and the store
  reviewer's code sign-in; they create the session
- `/api/app/profile/{user_id}/avatar` — deliberately open: an `<img src>` cannot send a
  bearer header, and the id is an opaque token that is never displayed
- `/api/health`

The test's list also names routes a downstream build mounts (the consumer app's discover, artwork,
unsubscribe, person photo, organisation logo, app-exit and version routes, and an MCP OAuth
server); a public-only server does not serve them.

### The admin surface and cross-site writes

- **Admin routes are restricted to a private network, not on the public edge.** `/api/app/admin/*` (users, access policy),
  `/api/ranking-config` and the `/api/app/graph-events/*`
  readout require an admin session
  (`get_admin_user`: anonymous 401, non-admin 403) AND are never proxied by the public player
  nginx — it answers 404 for them. `POST /api/app/graph-events`
  itself is the player's event ingestion and stays public-facing.
- **Cross-site cookie writes are refused** (`server/app_csrf.py`). A `POST`/`PUT`/`PATCH`/`DELETE`
  that carries the session cookie (whatever else it carries) is answered **403** when its
  `Origin` — or, without one, its `Referer` — is neither this host (by name; the port is not
  compared) nor a trusted web origin (`PODCAST_SERVE_CORS_ORIGINS`; unset, the local dev servers on
  a dev box and NOTHING on a deployed one). The native-shell origins are CORS-allowed but never
  trusted for a cookie write: native auth is a Bearer token. `Origin: null` is refused.
  A request stating no origin passes (browsers always send one cross-site). Exempt: the OAuth
  callback, which Sign in with Apple posts from appleid.apple.com by design.
- **Audit records say who.** Operator-API writes are audited with `via`
  (`operator_key` / `operator_read_key` / `admin_session` / `none`) and, for a session, `by` = the
  user id. Admin writes (`/api/app/admin/*`, ranking config) and operator overrides record who and
  the value before and after. All in the JSONL audit log at `<app_data_dir>/audit.jsonl`.

**NOT covered by this page:** the operator/viewer surface (`/api/corpus/*`, `/api/jobs/*`) has its
own gating, and nothing here describes rate limits, CORS, or the reverse proxy at the edge.

## Endpoints

| Method | Path | Tag | Description | Key query params |
| ------ | ---- | --- | ----------- | ---------------- |
| GET | `/api/health` | health | Liveness and **capability flags**: `status`; core viewer `artifacts_api`, `search_api`, `explore_api`, `index_routes_api`, `corpus_metrics_api`, `cil_queries_api` (default **true** when mounted); the insight stage's `explore_api`, `cil_queries_api` and `corpus_persons_api` are true only when its routers are mounted in this serve posture; `artifact_kinds` lists the per-episode artifact kinds served (`kg`, plus `gi` and `bridge` with the insight stage; absent on older builds); catalog `corpus_library_api`, `corpus_digest_api`, `corpus_binary_api`. **RFC-077 (default false):** `feeds_api`, `operator_config_api`, `jobs_api` when those route groups are mounted. Omit digest flag on older builds → clients treat digest as unavailable. Also: `corpus_coverage_api`, `graph_api`; `content_types` (the content types the corpus serves); auth (`auth_ready`, `auth_providers`, `auth_epoch`); versions (`code_version`, `player_version`, `app_versions`); and the corpus's state (`corpus_revision`, `corpus_produced_by`, `corpus_code_version`, `min_supported_corpus_code_version`, `corpus_version_warning`). The full shape is `HealthResponse` in `server/schemas.py`. | — |
| GET | `/api/health/ready` | health | The **health contract** body (`flotilla.health/1`): `contract`, `status` (the worst status among the components a capability needs), `checked_at`, `version`, `components[]` (`name`, `kind`, `status` `up`/`degraded`/`down`/`unknown`, `since`, `reason`, `latency_ms`, `checked_at`) and `capabilities` (`api`, `search`; each `ready`, `needs[]`, `blocked_by[]`). Components are read by background probes (`podcast_scraper.health_contract`); the call does no IO and always answers 200. The `database` component: `SELECT 1` on the plane and `corpus_ro` engines every 10 s (2 s statement timeout); degraded when one is over 500 ms, connections reach 70% of `max_connections`, a schema is not at the code's head, or a `corpus` exclusive lease is held (its holder in `reason`); down after two failed checks in a row or no success in 30 s. A surface adds its own with `register_component`. Operator surface (H8): with an operator key or platform auth configured it needs `X-Operator-Key` (the operator key, or the GET-only read key derived from it) or an admin session, as `/api/ops` reads do; `/api/health` stays open. | operator |
| GET | `/api/version` | version | **What is running.** Public: `release` (`CL_RELEASE`, the infra release id; null when unset), `image_release` (`PODCAST_RELEASE`, the public image ref), `api` (`version`, `git_sha`, `built_at` from the image's `/app/VERSION.json`), `database` (`configured`; `schema_at_head`), `corpus` (`code_version`, `produced_by`, as `/api/health`). An admin session also gets `modules` (each installed extension's `version_info`: `name`, `version`, `git_sha`, refs) and, in `database`, `plane`, `current_revision`, `head_revision`, `server_version`. Cached per process for 5 s; no corpus walk. Also served at `/api/app/version` for the player's edge. | — |
| GET, PUT | `/api/feeds` | feeds | Read/write structured **`feeds.spec.yaml`** under the resolved corpus root (JSON **`{ "feeds": [...] }`** on PUT). A `PUT` is **400** when a new entry states no `audience` or an entry drops one, and **409** when it changes a stated audience or states `public` for an entry not stored as public: audience changes go through `PUT /api/feeds/audience`. | `path` |
| PUT | `/api/feeds/audience` | feeds | Publish (`public`) or unpublish (`review`) one show: body `{ "audience": "public" \| "review" }`. Writes the spec entry and the show's rows in one transaction, audits the change, and rebuilds the projections when the change moves the corpus revision. **404** with no spec or no entry for `url`; **503** without the pipeline database. Mounted with `--enable-feeds-api`. | `path`, `url` (both required) |
| GET, PUT | `/api/ranking-config` | feeds | The discovery ranking config, `<corpus>/ranking_config.json`. An operator base: every method, reads included, needs an admin session or the operator key; writes are audited. Mounted with `--enable-feeds-api`. | — |
| GET, PUT, DELETE | `/api/feeds/overrides` | feeds | Operator overrides of feed and episode fields, stored in **`overrides.json`** at the corpus root (beside `feeds.spec.yaml`) and applied by the pipeline; `path` must name that root (400 otherwise). **GET** `/api/feeds/overrides` lists them; **PUT/DELETE** `/api/feeds/overrides/feed?url=` and `/api/feeds/overrides/episode?url=&guid=` set or remove one (PUT replaces that entry's fields). Feed fields: `title`, `description`, `authors`, `image_url`, `language`, `hosts`; episode fields add `published_date`, `guests`, `speaker_renames`. An unknown field, a non-ISO language, a non-http image or a blank key is **422**; a language is stored as its ISO code. Same mount and guard as `/api/feeds` (admin session or operator key, reads included); every change is audited with who and the value before and after. | `path`, `url`, `guid` |
| GET, PUT | `/api/operator-config` | operator_config | Read/write **viewer-safe** operator YAML at the server-resolved path. **GET** returns `content`, `operator_config_path`, and **`available_profiles`** (union of packaged `config/profiles/*.yaml` names from **cwd** and **repo** roots, same as `Config` preset resolution; excluding `*.example.yaml`). When the file is **missing or whitespace-only** and the packaged preset **`cloud_balanced`** exists, **GET** **writes** a minimal `profile: cloud_balanced` file first (idempotent if already that content). **PUT** rejects forbidden **secret** keys and top-level **feed** keys (`rss`, `rss_url`, `rss_urls`, `feeds`) — use `/api/feeds` / **`feeds.spec.yaml`** for feeds. See [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md) (Phase 1b) and [PRD-030](../prd/PRD-030-viewer-feed-sources-and-pipeline-jobs.md). | `path` |
| GET, POST | `/api/jobs` | jobs | List (`GET`) or enqueue (`POST`) pipeline jobs for the corpus; **`GET /api/jobs/{id}`**, **`POST /api/jobs/{id}/cancel`**, **`POST /api/jobs/reconcile`**. `POST` supports per-feed scoping (P1.4): `feed` (RSS URL or feed-workspace-dirname slug; omit for full batch — resolved via `feeds.spec.yaml`, **404** on unknown slug), `skip_existing` (bool; skip episodes already present, keyed on stable episode_id/GUID), `append` (bool; episode_id-validated resume into a stable `run_append_*` dir), `max_episodes` (int ≥ 1; cap episodes this run), `episode_offset` (int ≥ 0; skip the newest N before selecting), `episode_order` (`newest` or `oldest`; **400** on any other value). All per-feed knobs require `feed` to be set. | `path`, `feed`, `skip_existing`, `append`, `max_episodes`, `episode_offset`, `episode_order` |
| GET | `/api/scheduled-jobs` | scheduled-jobs | List in-process cron schedules from `viewer_operator.yaml` `scheduled_jobs:`. Each row carries `name`, `cron`, `enabled`, `next_run_at` (UTC ISO; `null` when disabled or invalid cron). Mounts only when **`enable_jobs_api`** is on. Operators add/remove schedules by editing the YAML via **`PUT /api/operator-config`**, which triggers a scheduler reload in-process. | `path` |
| GET | `/api/artifacts` | artifacts | List `*.gi.json`, `*.kg.json`, and `*.bridge.json` (recursive); each item includes `mtime_utc` and `publish_date` (YYYY-MM-DD from episode metadata when present, else UTC calendar day from file mtime). | `path` (required) — corpus output directory |
| GET | `/api/artifacts/{path}` | artifacts | Load and return a single artifact JSON by relative path. | `path` (required) — corpus root for the relative lookup |
| GET | `/api/index/stats` | index | LanceDB index stats, staleness heuristics, and rebuild job flags (`rebuild_in_progress`, `rebuild_last_error`). | `path`, `embedding_model` (optional; compare index to this id, else `Config` default) |
| POST | `/api/index/rebuild` | index | Queue background `index_corpus` (202); mutex per corpus. Poll `GET /api/index/stats`. | `path`, `rebuild`, `embedding_model`, `vector_index_path`, `vector_index_types` (comma-separated) |
| GET | `/api/search` | search | Corpus search: hybrid when a search index exists, `no_index` when none is usable. The hit and response fields are under [Search](#search-get-apisearch). | `q` (required), `path`, `type`, `feed`, `since`, `speaker`, `grounded_only`, `top_k`, `embedding_model`, `dedupe_kg_surfaces` (default `true`: merge same-text `kg_entity` / `kg_topic` rows) |
| GET | `/api/relational/*` | relational | **Relational-query layer** (RFC-094) — read-only traversals over the typed cross-layer `CorpusGraph` that ground the PRD-033 Detail/Digest/Dashboard surfaces. All return a `RelatedNode` projection (`{id, type, text, show_id, episode_id}`); never raise (empty results on a missing id). **Flat lists:** **`/positions`** (`person` → insights they STATED, FR4.1), **`/insights-about`** (`entity` → insights that MENTION it), **`/entities-in`** (`insight` → entities it mentions), **`/topic-entities`** (`topic` → mentioned entities, ranked by frequency, FR4.2), **`/episodes`** (`podcast` → its episodes, HAS_EPISODE), **`/related-insights`** (`insight` → topic/entity siblings), **`/episode-insights`** (`episode` → siblings of its insights, FR4.3). **Grouped** (`{key: [RelatedNode]}`): **`/who-said`** (`topic` → insights per person, FR4.2), **`/cross-show`** (`topic` → top insight per distinct show — the corpus differentiator, FR3.2). `positions` / `insights-about` / `related-insights` re-rank results by an entity-scoped **hybrid** query over structural order (best-effort; degrades to structural order without an index). | `path`; one of `person` / `entity` / `insight` / `topic` / `podcast` / `episode` (per route); `k` (cap); `cross-show` also `per_show` |
| GET | `/api/corpus/query-activity` | dashboard | Daily **search-volume** counts (zero-filled, oldest→newest) from the append-only `search/query_log.jsonl` that `/api/search` writes (timestamp + intent only, no raw query text). Powers the Dashboard search-activity chart (PRD-033 FR6.2; honest scope — volume over time, not query-by-topic). | `path`, `days` (1–365, default 30) |
| POST | `/api/corpus/resolve-episode-artifacts` | corpus | Map logical **`episode_id`** values (from metadata) to corpus-relative **`gi_relative_path`** / **`kg_relative_path`** / **`bridge_relative_path`** from one catalog scan. Rows without GI on disk are listed in **`missing_episode_ids`**. The Workbench’s topic-cluster **sibling auto-load** builds candidate ids from **`topic_clusters.json`** → **`clusters[].members[].episode_ids`** (union per touched cluster). | JSON body: `episode_ids` (required), `path` (optional if server default set) |
| GET | `/api/canonical-insights/{canonical_id}` | canonical-insights | **One statement across episodes**, from the corpus rows only (404 when served from files). Returns the published cluster build's canonical insight: `canonical_id` (UUIDv7), `insight_type`, `representative` (an insight natural id), `member_count`, `item_count`, `speaker_count`, `publisher_count`, `first_published_at`, `last_published_at`, and **`members`**: the members a surface may see on a served episode, newest first, each with its own `text`, `similarity`, episode (`item_natural_id`, `item_slug`, `item_title`, `item_published_at`), `source_title`, its first 3 `quotes` and `quote_count`. A retired id resolves through the build's id history: merged into one current canonical, that one with **`resolved_from`** set to the asked id; split, **409** with `reason: "split"` and the **`canonical_ids`** it became; unknown, 404. | `canonical_id` (path) |
| POST | `/api/corpus/node-episodes` | corpus | **Progressive graph expansion** (cross-episode): for a canonical **`node_id`** (`person:`, `org:`, or `topic:`), scan **`*.bridge.json`** bundles (no full triple-read), then resolve sibling **`*.gi.json`** / **`*.kg.json`** by stem. Returns **`episodes`** (metadata-relative paths when present, optional **`episode_id`**, GI/KG flags) and **`truncated`** when the cap is hit. The Workbench uses this on eligible nodes (**double-tap** expand). | JSON body: `node_id` (required), `path` (optional if server default set), `limit` (optional cap) |
| GET | `/api/corpus/feeds` | corpus | Aggregate feeds: from episode metadata on a file corpus, from the rows on a served one. | `path` (optional if server default set), `audience` |
| GET | `/api/corpus/episodes` | corpus | Paginated episode list (newest-first scan); optional filters. Each item includes **`cil_digest_topics`** as an **empty** array (CIL pills are returned on **digest** rows and **episode detail** only, to avoid per-row bridge reads in the list). GI/KG path fields support graph loads after opening an episode. When **`topic_cluster_only=true`**, the server keeps rows whose **`bridge.json`** topic appears on a multi-member topic-cluster **member** that lists this episode's **`episode_id`** in **`members[].episode_ids`** (reads **`search/topic_clusters.json`** per request; pipeline-built clusters include those ids). A translated episode's or show's source text rides beside its English: `episode_title_original`, `feed_display_title_original`, `feed_description_original`, each null when the served text is the source's. | `path`, `feed_id`, `q` (title substring), `topic_q`, `since` and `until` (`YYYY-MM-DD`), `has_gi`, `has_kg`, `has_video`, `topic_cluster_only` (boolean), `limit` (1–1000, default 50), `cursor`, `sort` (`newest` or `oldest`), `with_cil_topics`, `audience` |
| GET | `/api/corpus/episodes/detail` | corpus | Episode row + summary bullets + GI/KG/bridge paths + **`cil_digest_topics`** (same shape as list / digest). A translated episode's `episode_title` is English, its source in `episode_title_original` (and `episode_description_original` when the English description was kept); both null for an episode in English. The show's `podcast_title_original` and `podcast_description_original` are set when its feed's `show.translation.json` gave the English (`feed_description` is then English). Also: `episode_description` (as served, English when translated), `transcript_original_relative_path` (a translated episode's transcript in its own language), `audio_url` (the feed's enclosure) and `audio_relative_path` (the run's persisted audio, for `/api/corpus/media`). | `path`, `metadata_relpath` (required) |
| GET | `/api/corpus/episodes/similar` | corpus | LanceDB semantic peers for an episode; **200** with `error` when index missing. | `path`, `metadata_relpath` (required), `top_k` (1–25) |
| GET | `/api/corpus/digest` | corpus | Feed-diverse **recent episodes** (metadata + GI/KG flags), optional **`cil_digest_topics`** per row (bridge + topic-cluster order; omitted when `compact=true`), and optional **semantic topic** bands. `compact=true` forces 24h, smaller cap, no topic bands and no CIL pill enrichment. Each row carries `episode_title_original`, `feed_display_title_original` and `feed_description_original` as the list does. | `path`, `window` (`all` (default) / `24h` / `7d` / `1mo` / `since`), `since` (required if `window=since`; `1mo` = previous **calendar month**, UTC), `compact`, `include_topics`, `max_rows` |
| POST | `/api/corpus/topic-clusters/rebuild` | operator | **Operator-gated**: admin session or operator key whenever auth is configured (a creator is refused). (Re)build `search/topic_clusters.json` off the current index without a full reindex; reuses the per-corpus rebuild gate. **202** accepted / **409** a rebuild is already running / **503** LanceDB unavailable. Poll `GET /api/corpus/topic-clusters`. | `path`, `threshold` (default 0.75) |
| DELETE | `/api/corpus/runs/{run_id}` | operator | **Operator-gated** rollback (fails **closed** without a credential). Move a whole run's episodes to `<corpus>/.trash/<ts>/` (recoverable), re-aggregate `corpus_manifest.json` cost, then full `index_corpus(rebuild=True)` via the shared gate (topic-clusters recompute after). **202** with a summary + `/api/index/stats` poll pointer / **400** invalid run_id or missing `confirm` / **404** unknown run_id / **409** a rebuild is already running. | `path`, `confirm` (must equal `run_id`), `dry_run` |
| DELETE | `/api/corpus/episodes/{episode_id}` | operator | **Operator-gated** finer-grained rollback (for `--append` runs that share one `run_append_<hash>` dir): move just that episode's files (transcript/metadata/media/sidecars, all subdirs) to `.trash/`, re-aggregate, reindex. Same status codes as the run rollback. **Note:** `GET /api/corpus/episodes` (the consumer Library list) stays open — only the DELETE is operator-gated. | `path`, `confirm` (must equal `episode_id`), `dry_run` |
| GET | `/api/corpus/text-file` | corpus | Inline file under the corpus root for browser viewing (`.txt`, `.md`, `.vtt`, `.srt`, `.json`). Graph **Quote** node detail uses this for the in-app transcript viewer and the **Open raw transcript in new tab** header link. Pipeline runs that **direct-download** WebVTT/SubRip normalize to **`transcripts/… .txt`** (plus `*.segments.json` for GI timing); metadata usually points at that `.txt`. If `relpath` ends with `.txt` (and is not already `*.cleaned.txt`) and that file is missing, the server tries the sibling `stem.cleaned.txt` (metadata often still references the raw Whisper path). GI `transcript_ref` points at the **ad-free base** (`stem.adfree.txt`); when that is requested but absent (an older corpus without it), the server degrades to the raw `stem.txt`. | `path` (optional if server default set), `relpath` (required) |
| GET | `/api/corpus/stats` | corpus | **Publish-month** histogram (`YYYY-MM` → episode count) from one catalog scan; GI/KG Dashboard. | `path` |
| GET | `/api/corpus/documents/manifest` | corpus | Return `corpus_manifest.json` at corpus root (`null` when the corpus has none). | `path` |
| GET | `/api/corpus/documents/run-summary` | corpus | Return `corpus_run_summary.json` at corpus root (**404** if missing). | `path` |
| GET | `/api/corpus/runs/summary` | corpus | Discover `run.json` under the tree (capped), compact metrics per file for Dashboard. | `path` |
| GET | `/api/corpus/coverage` | corpus | GI/KG sibling-file presence per episode; aggregates by publish month and feed (Dashboard). | `path` |
| GET | `/api/app/auth/login` | app | **Consumer platform auth**: begin the single-provider OAuth code flow — **307** redirect to the provider with a signed CSRF state cookie. **503** when auth is unconfigured (no `APP_SESSION_SECRET` / OAuth creds). | — |
| GET | `/api/app/auth/callback` | app | **Consumer platform auth**: complete OAuth — verify state, exchange code, upsert the user (plain per-user files), set an HMAC-signed session cookie, **307** to `/`. **400** invalid state; **403** account not on the sign-in allowlist; **502** exchange failure. | `code`, `state` |
| POST | `/api/app/auth/logout` | app | **Consumer platform auth**: clear the session cookie (**204**). | — |
| GET | `/api/app/me` | app | **Consumer platform auth**: the signed-in user's `{user_id, email, name}`; **401** when not authenticated. Gate dependency `get_current_user` for per-user routes. | — |
| DELETE | `/api/app/me` | app | Delete the signed-in account at once and for good. The body must be `{"confirm": "DELETE"}`. **204**. | — |
| GET | `/api/app/admin/access-policy` | app-admin | Who may sign in — the persisted policy when there is one, else the startup env policy. | — |
| PUT | `/api/app/admin/access-policy` | app-admin | Replace the sign-in access policy. Takes effect on the NEXT sign-in — no redeploy. | — |
| GET | `/api/app/admin/release` | app-admin | One app's released version, served to its native update prompt (admin only). | `app` |
| PUT | `/api/app/admin/release` | app-admin | Set an app's released version at RUNTIME — no deploy, no restart. | — |
| GET | `/api/app/admin/users` | app-admin | List every platform user (admin-only). | — |
| POST | `/api/app/admin/users` | app-admin | Pre-provision a user with a role. 409 if that identity already exists, 422 on a bad role. | — |
| PATCH | `/api/app/admin/users/{user_id}` | app-admin | Change a user's role and/or active state (admin-only, self-lockout-guarded). | — |
| DELETE | `/api/app/admin/users/{user_id}` | app-admin | Hard-delete a user (admin-only). An admin cannot delete their own account. | — |
| GET | `/api/app/auth/dev-users` | app | Predefined dev identities for the sign-in picker — only when the MOCK provider is active. | — |
| POST | `/api/app/auth/email/code` | app | Sign in the store-review address with its code (see ``app_review_signin``). | — |
| POST | `/api/app/auth/email/request` | app | Send a sign-in link to ``email``. ALWAYS answers 202, whatever the address is. | — |
| GET | `/api/app/auth/email/verify` | app | Consume a sign-in link: create or sign in the account, then redirect. | `token`, `platform`, `return_to` |
| GET | `/api/app/auth/status` | app | Whether platform auth is *configured*, plus the signed-in user (if any) — never 401s. | — |
| GET | `/api/app/graph-events/session/{session_id}` | app | One session's ordered event timeline (admin only) — the step-by-step view + replay source. | — |
| GET | `/api/app/graph-events/sessions` | app | List analytics sessions (admin only), most-recent first — one row per session to inspect. | — |
| GET | `/api/app/graph-events/summary` | app | Aggregate graph analytics across all users (admin only) — usage / size / breakage. | — |
| GET | `/api/app/preferences` | app | Return the current user's preferences payload ({} when unset). | — |
| PUT | `/api/app/preferences` | app | Replace the ENTIRE preferences payload with the request body. | — |
| PATCH | `/api/app/preferences` | app | Shallow-merge the request body into the stored payload, then apply its item-level ``ops``. | — |
| POST | `/api/app/profile/avatar` | app | Store the signed-in user's uploaded avatar (overrides the OAuth one). 415/413/400 on a bad | — |
| POST | `/api/app/profile/name` | app | Set the signed-in user's display name. 400 when nothing usable remains after trimming, when | — |
| GET | `/api/corpus/entity-signals` | corpus_enrichments | Corpus enrichers pre-filtered to ONE graph node's entity (``?path=``-scoped viewer plane). | `kind`, `id`, `path` |
| GET | `/api/enrichment/config` | enrichment-config | Resolved enrichment config view: profile block + operator override + merged. | `path` |
| PUT | `/api/enrichment/config` | enrichment-config | Validate + persist the operator-side ``enrichment:`` block. | `path` |
| GET | `/api/enrichment/config/admission` | enrichment-config | Per-enricher accuracy-gate admission status (the UI leg of the cascade). | — |
| GET | `/api/enrichment/config/schema` | enrichment-config | Full JSON Schema for the ``enrichment:`` block (data-driven UI). | — |
| GET | `/api/enrichment/events` | enrichment | Return a slice of the JSONL event stream (most recent first). | `path`, `enricher_id`, `event_type`, `limit` |
| GET | `/api/enrichment/health` | enrichment | Per-enricher health: failure/circuit state PLUS whether the enricher is switched on. | `path`, `enricher_id` |
| POST | `/api/enrichment/health/{enricher_id}/re-enable` | enrichment | Operator manual recovery — same effect as ``podcast enrich --re-enable``. | `path` |
| GET | `/api/enrichment/metrics` | enrichment | Per-enricher metrics: the last run's summary, and a rollup over ``window``. | `path`, `enricher_id`, `window` |
| GET | `/api/enrichment/provider-types` | enrichment-config | Catalogue of registered provider types grouped by protocol. | — |
| GET | `/api/enrichment/run-summary` | enrichment | GET /api/enrichment/run-summary — last completed run summary. | `path` |
| GET | `/api/enrichment/stats` | enrichment | Corpus enrichment freshness — the enrichment mirror of ``GET /api/index/stats``. | `path` |
| GET | `/api/enrichment/status` | enrichment | Return the current live status (``{}`` when the file is absent / corrupt). | `path` |
| POST | `/api/jobs/enrichment` | enrichment | Enqueue a ``corpus_enrichment`` job (202 + optional queue position). | `path` |
| POST | `/api/jobs/resume` | jobs | Release the hold the stop endpoint set — a brake that cannot be released is a defect. | `path` |
| GET | `/api/jobs/running` | jobs | What is executing right now — the view that used to need ``docker ps`` over SSH. | `path` |
| POST | `/api/jobs/stop` | jobs | The emergency brake: hold the queue, SIGTERM running work, verify, report. | `path`, `verify_seconds` |
| GET | `/api/ops/cache-stats` | ops | Per-namespace hit/miss/size + build-time-saved for the central in-process perf caches | — |
| GET | `/api/ops/corpus/integrity` | ops | GI integrity for every corpus-member episode — counts, defect lists, verdict. | — |
| GET | `/api/ops/corpus/preprocessing` | ops | Preprocessing damage assessment; the repair worklist is returned AS JSON, never written. | — |
| GET | `/api/ops/corpus/usage` | ops | Corpus disk footprint by top-level directory (bytes actually on disk under the root). | — |
| GET | `/api/ops/gateway/auth` | ops | Does the credential THIS CONTAINER actually holds authenticate against the gateway? | — |
| GET | `/api/ops/llm-gateway` | ops | Per-key spend / budget / burn for the configured LiteLLM gateway. | — |
| GET | `/api/ops/secrets/status` | ops | Presence/size/hash-prefix of every staged secret — VALUES NEVER CROSS THIS BOUNDARY. | — |
| GET | `/internal/outbox/pending` | internal | Pending envelopes for a channel — current-consent-filtered, non-expired, oldest-first. | `channel`, `limit` |
| POST | `/internal/outbox/{envelope_id}/status` | internal | Record a terminal status (idempotent per id); suppresses the channel on bounce/complaint. | — |
| GET | `/og/page/{route}/{ident}` | og | The og/twitter tags for one shareable document, for a link-preview bot. | — |
| GET | `/og/{kind}/{ident}.png`, `/og/{kind}/{ident}.jpg` | og | Render ``(kind, ident)`` to a link-preview card. The episode card is a JPEG; its `.png` path still answers for older links. 404 when the entity can't be resolved. | — |
| GET | `/api/corpus/news/items` | news | Shown news items with their publisher and the source they came through (`via`). No news response carries an article body ([ADR-179](../adr/ADR-179-article-text-extracted-never-served.md)). | `path`, `publisher_id`, `via_id`, `since`, `limit` (1–500, default 50), `offset` |
| GET | `/api/corpus/news/item` | news | One news item's detail. | `item_id` (required), `path` |
| GET | `/api/corpus/news/summary` | news | Counts over every shown news item: items, publishers, teasers (and videos), paywalled. | `path` |
| GET | `/api/corpus/news/publishers` | news | Every publisher a shown news item names, with its item count, most items first. | `path` |
| GET | `/api/graph/catalogue` | graph | The graph engine's constants ([ADR-183](../adr/ADR-183-the-graph-api.md)). | — |
| GET | `/api/graph/reference/catalogue` | graph, admin | What the reference layer serves: the ontology's entity types and relationship types, each with the module that declares it, the derived and the candidate edge types, and the bound of `per_group`. Read from the database; never kept by a shared cache. | — |
| GET | `/api/graph/presets/slice.reference` | graph, admin | The reference layer: one catalogued entity with its relationships and neighbours, each with the datasets and releases that state it, as a `graph-slice/1`. `seed` is the id it is shown as; an id that no shown dataset states is in `unknown_seeds`. With `with=derived`, for an event, also an edge of the class `derived` to each one the rule *exposure* says is potentially affected, the closest first, with the level and the path. Computed for each request. | `node`, `per_group`, `with` |
| GET, POST | `/api/graph/presets/{name}` | graph | A graph preset with its parameters (as query strings on `GET`, as a JSON body on `POST` for long id lists). `GET` answers `If-None-Match` with 304; a bad parameter is 422 naming it. | preset parameters |
| GET | `/api/graph/labels` | graph | The shown label of each id. | `ids` (repeats) |
| POST | `/internal/jobs/enrichment`, `/internal/jobs/reindex` | internal | Enqueue an enrichment or reindex job for an agent-tools server that cannot write the job table (202, always queued). Gated by the `X-Internal-Token` header against `INTERNAL_JOBS_TOKEN`: 503 when unset, 401 on mismatch. Mounted with the jobs API. | — |

**Who sees a show.** Each show is `public` or in `review` (admins only), set with
`PUT /api/feeds/audience`. Every reader of served items names who is reading
(`db/viewer.py`), and a reader who is not an admin is served only public shows and their
episodes. On the `full` serve posture, a private operator deployment, every operator-plane
reader counts as the admin; see
[Server Guide — Serve postures](../guides/SERVER_GUIDE.md#serve-postures). For an admin, `/api/corpus/feeds`, `/api/corpus/episodes` and
`/api/search` take `audience=all|review|public` (default `all`) to narrow the answer, and each
feed and episode item carries its `audience`. For anyone else the parameter changes nothing,
and items carry no audience.

Design and response field semantics: [Corpus Digest](../rfc/RFC-068-corpus-digest-api-viewer.md). Topic strings: repo `config/digest_topics.yaml`.

### Search (`GET /api/search`)

The search is **hybrid** when `search/lance_index` exists: two tiers, BM25 and dense sentence
embeddings, fused by RRF over LanceDB, with compound results
([RFC-090](../rfc/RFC-090-hybrid-retrieval.md)). With no usable index the response reports
`no_index`.

**Every hit** carries `source_tier` (`insight`, `segment` or `aux`, derived from `doc_type`).
**The response** carries `query_type`, the detected intent: `entity_lookup`, `raw_evidence`,
`temporal_tracking`, `cross_show_synthesis` or `semantic`, from RFC-090's rules router.

**Transcript hits** may carry `lifted`: the overlapping Quote and its Insight, with speaker and
topic display names from `bridge.json` when present
([Semantic Search Guide — lift](../guides/SEMANTIC_SEARCH_GUIDE.md#chunk-to-insight-lift-and-offset-verification)).
A successful response may carry `lift_stats`: `transcript_hits_returned` and `lift_applied` for
the returned page, after `top_k`.

**Insight hits** may carry `supporting_quotes`, from indexer enrichment. A quote's `speaker_id`
and `speaker_name` mirror `.gi.json`, so they are `null` or absent when the segments have no
diarization labels
([Development Guide — GI quote `speaker_id`](../guides/DEVELOPMENT_GUIDE.md#gi-quote-speaker-id)).

**Served from rows**, insight hits are grouped by canonical insight: one hit per canonical, its
best-ranked member. Every insight hit's `metadata` and every `lifted.insight` carry:

- `canonical_id`;
- `other_episode_count`: served episodes, other than the hit's own, that say the same statement;
- `show_count`.

For an insight in no canonical these are null, 0 and 0. The canonical itself is served by
`GET /api/canonical-insights/{canonical_id}`.

**Each call** appends an event to `search/query_log.jsonl`: the timestamp and `query_type`, no
query text. The Dashboard's search-activity chart reads it through
`GET /api/corpus/query-activity`.

## Response models

Pydantic response schemas are defined in
[`schemas.py`][schemas-py]:

- `HealthResponse`
- `ArtifactListResponse` / `ArtifactItem`
- `IndexStatsEnvelope` / `IndexStatsBody` / `IndexRebuildAccepted`
- `CorpusSearchApiResponse` / `SearchHitModel` (optional **`lifted`** on transcript rows when lift applies; optional **`supporting_quotes`** on insight rows — quote speaker fields follow GI segment/diarization rules)
- `CorpusResolveEpisodesRequest` / `CorpusResolveEpisodesResponse` / `CorpusResolvedEpisodeArtifact`
- `CorpusFeedsResponse` / `CorpusFeedItem` (**`source_id`**: KG's show id, `podcast:` + the slug of `feed_id`, GI 4.0 R3b)
- `CorpusEpisodesResponse` / `CorpusEpisodeListItem` (**`source_id`**, as on feed rows)
- `CorpusEpisodeDetailResponse`
- `CorpusSimilarEpisodesResponse` / `CorpusSimilarEpisodeItem`
- `CorpusDigestResponse` / `CorpusDigestRow` / `CorpusDigestTopicBand` / `CorpusDigestTopicHit`
  (digest rows: **`summary_bullet_graph_topic_ids`** parallel to **`summary_bullets_preview`**;
  topic bands: **`graph_topic_id`** — `topic:{slug}` from the band label for Graph focus, empty
  when no episode names that topic; **`rows_in_window`** — the episodes in the window, of which
  `rows` is a per-show sample)
- `CorpusStatsResponse` / `CorpusRunsSummaryResponse` / `CorpusRunSummaryItem`
- `RelatedNodeModel` / `RelationalListResponse` / `RelationalGroupedResponse` (relational-query layer, RFC-094; cross-show adds **`sources`**: each group key's `source_id` and `source_title`)
- `QueryActivityResponse` / `QueryActivityBucket` (search-activity, PRD-033 FR6.2)

[schemas-py]: https://github.com/chipi/podcast_scraper/blob/main/src/podcast_scraper/server/schemas.py

## Additional shipped endpoints

Rich catalog with response models, auth, and params — extracted from
handler decorators and function signatures. Response-model class names
resolve against [`server/schemas.py`][schemas-py].

| Method | Path | Response model | Auth | Params | Purpose |
| --- | --- | --- | --- | --- | --- |
| GET | `/api/corpus/binary` | binary stream | open | `path`, `relpath` | Serve a corpus-relative binary artifact (audio-thumbnail bytes etc.) with the right Content-Type. |
| GET | `/api/corpus/enrichments` | envelope list | open | `path` | List available corpus-scope enricher envelopes (id + status metadata). |
| GET | `/api/corpus/enrichments/{enricher_id}` | envelope | open | path: `enricher_id`; query: `path` | Full envelope for one corpus-scope enricher. |
| GET | `/api/corpus/episode/enrichments/{enricher_id}` | envelope | open | path: `enricher_id`; query: `metadata_relpath`, `path` | Per-episode enricher output; identify the episode by its `.metadata.json` relative path. |
| GET | `/api/corpus/feed-signals` | `CorpusFeedSignalsResponse` | open | `path`, `feed_id`, `top_k`, `max_episodes` | Feed-level signals for one show (topic distribution, cadence). |
| GET, HEAD | `/api/corpus/media` | binary stream | open | `path`, `relpath` | Locally-persisted audio bytes (RFC-096); `HEAD` answers the same headers without the body. |
| GET | `/api/index/timeseries` | `IndexTimeseriesResponse` | open | `path` | Historical index-rebuild + staleness stats over time. |
| GET | `/api/jobs/subprocess-log` | plain text | open | `job_id`, `path` | Full stdout+stderr of a pipeline job's subprocess. |
| GET | `/api/jobs/subprocess-log-tail` | `PipelineJobLogTailResponse` | open | `job_id`, `path`, `max_bytes` | Tail-slice + optional live polling of a running job's subprocess log. |
| GET | `/api/jobs/{job_id}/log` | plain text | open | path: `job_id`; query: `path` | Full log of the parent job (wraps subprocess log with job envelope). |
| GET | `/api/jobs/{job_id}/log-tail` | `PipelineJobLogTailResponse` | open | path: `job_id`; query: `path`, `max_bytes` | Tail-slice of the parent job log. |
| GET | `/api/knowledge/types` | JSON: `entity_types`, `relationship_types` | admin | — | The declared entity types and relationship types, each with its core type or core parent, its words, its definition, its `properties` (what a source may say of one, with the words and the kind of value to show it by) and its `look` (colour, shape, size, icon; an icon has its `form`, its `media`, its `sha`, its `credit`, and for a drawing to be coloured its `svg`). `looks_by_id` gives the icon of the entities whose id begins with a given text. |
| GET | `/api/knowledge/icons/{id}` | the file of an icon (PNG or SVG) | admin | — | An icon that a loaded module declares, by the SHA-256 of its content. Kept by the browser for good; 404 when no loaded module declares it. |
| GET | `/api/knowledge/datasets` | JSON: `datasets` | admin | — | The loaded datasets with their current release, licence, credit and what may be shown. |
| GET | `/api/knowledge/entities` | JSON: `entities` | admin | `q`, `entity_type`, `limit` | Entities of shown datasets by name, other name or number. What several datasets state of one entity is one result. |
| GET | `/api/knowledge/possibly` | JSON: `entities` | admin | `id` | For an entity found in a text: the catalogued entities of the same name and a fitting type. A suggestion; nothing is stored. |
| GET | `/api/knowledge/facts` | JSON: `total`, `facts` | admin | `q`, `limit`, `offset` | Stated relationships that carry the words they rest on. |
| GET | `/api/attacks` | JSON: `total`, `attacks` | admin | `q`, `touching`, `over`, `limit`, `offset`, `as_of` | Events and conditions, latest first, with how many are stated to depend on what each bears on. `as_of` (a day) reads the releases of that day; a day that has not come is 422. |
| GET | `/api/attacks/one` | JSON: the event, `struck`, `at_risk` with `path`, `behind`, `used`, `measures`, `documented`, `mentioned`, `stated`, `sources`, `same` | admin | `id`, `as_of` | One event: what it bears on, who is potentially affected and by which path, who is said to be behind it, what counters it, where it is documented, and which served items name its entities. 404 when it is no event. |
| GET | `/api/assets` | `InventoryOut` | admin | — | The asset inventory as it is stored: each asset with its picked match and its answers. |
| POST | `/api/assets` | `{id}` | admin | JSON body: `AssetIn` (`kind` software, site or area, `name`, `version`, `cpe`, `purl`, `note`; of a place `country`, `lat`, `lon`; of an area `country`) | Add one asset: software by its product or package identifier, a place by its country with coordinates when it has them, or an area that is a whole country. 400 when its identifier is not a CPE of a product, its name is blank, or it is there already (same name, version, identifier and note); 422 when the body cannot be read (no name, a field too long). |
| DELETE | `/api/assets/{id}` | 204 | admin | path: `id` | Take an asset out, with its answers. 404 when it is not there. |
| POST | `/api/assets/import` | `FileOut` | admin | JSON body: `FileIn` (`text`, `apply`) | What a file would add (a table with a `name` column and, as it has them, `version`, `cpe`, `purl`, `kind`, `country`, `lat`, `lon`; or a CycloneDX document with each component's `cpe` and `purl`, and the components that components hold); with `apply`, add it. 400 when the file is neither. |
| PUT | `/api/assets/{id}/match` | `{matched}` | admin | path: `id`; JSON body: `EntryChoice` (`entity_id` or null) | Say which catalogue entry an asset means, or withdraw it. 400 when no shown catalogue states the entry or it is not a product; 404 when the asset is not there. |
| GET | `/api/assets/findings` | `FindingsOut` | admin | — | The inventory held against the catalogues: each asset with the entry it means or why it is not watched, the findings with level, fixed versions, the stated ranges (each with the update, edition and what it is stated only together with), path and sources, (`outside`) the assets whose version is outside what a source states, by what it is about, and (`reached_by`) the events that a catalogue states of what an asset's product has, in the catalogue's own word (a campaign "targets" a vulnerability). Of a place, the levels are "near the point a source gives" (with `distance_km`, worked out here) and "in a country a source names"; `over` counts events that their sources say no longer matter. Worked out when asked. |
| GET | `/api/assets/map` | `MapOut` | admin | — | Every event of a shown catalogue that gives a point (`lat`, `lon`, whether it is `over`), and the distance within which a point counts as near a place. Nothing of the inventory. |
| GET | `/api/assets/outlines` | object | admin | — | The outlines of countries that the platform ships (Natural Earth, public domain), by ISO 3166 code: polygons of rings of longitude and latitude. For a map drawn in the browser; no map service is asked. |
| PUT | `/api/assets/findings/status` | `{status}` | admin | JSON body: `StatusIn` (`asset_id`, `subject_id`, `status` or null, `justification`) | A person's answer to a finding, in the words of VEX; null takes it back. 400 when "not affected" has no reason; 404 when the asset is not there. |
| GET | `/api/operator-config/profiles` | `OperatorProfilesResponse` | open | — | List packaged `config/profiles/*.yaml` presets available for the `profile:` key in `viewer_operator.yaml`. |
| GET | `/api/ops/summary` | ops summary JSON | open | — | Ops dashboard summary — costs, model spend, provider health. |
| POST | `/api/ops/resilience/reset` | 200 OK | open | `scope` (query) | Force-reset a resilience breaker before its cooldown (ADR-113). |
| GET | `/api/resilience` | resilience-state JSON | open | — | Current resilience-layer state per provider (open breakers, blown fuses). |
| POST | `/api/search/compare` | `SearchCompareResponse` | open | JSON body: `SearchCompareRequest` | Two-subject briefing pack (Search v3 compare operator). |
| GET | `/api/usage` | usage rollup JSON | open | `window`, `provider` | Provider usage rollup — token / spend counters over the current window. |

**Relational sub-routes** (the `/api/relational/*` row above is the
catch-all; each is real and used): `/positions`, `/insights-about`,
`/topic-entities`, `/entities-in`, `/episodes`, `/related-insights`,
`/insight-detail`, `/episode-insights`, `/who-said`, `/cross-show`,
`/topics`, `/co-speakers`, `/related-topics`. All return a
`RelatedNode` projection (`RelationalListResponse` for flat lists,
`RelationalGroupedResponse` for grouped shapes); each takes `path` +
its scope key (`person` / `entity` / `insight` / `topic` / `podcast` /
`episode`) plus an optional `k` cap. Served from rows, each route builds
only its subject's scope: the items naming the subject (plus a second hop
for `/related-insights`, `/episode-insights` and `/co-speakers`), newest
first, at most 500. `truncated: true` in the response says the cap cut it.
