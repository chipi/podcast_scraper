# Corpus artifacts and viewer surfaces

Authoritative map of **what the pipeline writes**, **what the API reads**, and **which viewer tabs depend on which routes**. Used by:

- PROD_RUNBOOK — Code/content compatibility (operator decision tree)
- [GitHub #796](https://github.com/chipi/podcast_scraper/issues/796) (`produced_by`, `/api/health` preflight)
- [GitHub #797](https://github.com/chipi/podcast_scraper/issues/797) (post-deploy smoke)
- [Code/content compatibility matrix](../COMPATIBILITY.md)

Survey baseline: `src/podcast_scraper/server/routes/` and pipeline writers under `src/podcast_scraper/workflow/`, `search/`, `gi/`, `kg/`, `builders/`.

---

## Section 1 — Artifact inventory

| Artifact | Path (relative to corpus root) | Writer | Reader(s) | `schema_version`? | Min code version |
| --- | --- | --- | --- | --- | --- |
| `corpus_manifest.json` | top-level | multi-feed finalize (`write_corpus_manifest`) | metrics routes, `/api/health` preflight (#796) | yes (`1.1.0`) | 2.5+ |
| `corpus_run_summary.json` | top-level | multi-feed finalize | `GET /api/corpus/runs/summary`, metrics | yes (`1.1.0`) | 2.5+ |
| `corpus_incidents.jsonl` | top-level | pipeline incidents | run summary rollup without a pipeline database; with one it reads the `corpus_incidents` rows | n/a (JSONL) | 2.5+ |
| `feeds.spec.yaml` | top-level | operator / seed; `PUT /api/feeds/audience` writes an entry's `audience` (`public` or `review`) | `GET/PUT /api/feeds`, pipeline | n/a | n/a |
| `viewer_operator.yaml` | top-level | operator | `GET/PUT /api/operator-config`, jobs | n/a | n/a |
| Episode metadata | `feeds/<stable>/run_*/metadata/*.metadata.json` | pipeline | library, digest, detail, graph | partial (episode fields) | 2.0+ |
| Transcripts | `feeds/<stable>/run_*/transcripts/<base>.txt` | pipeline / transcription | episode detail | n/a (text) | 2.0+ |
| Transcript sidecars | `feeds/<stable>/run_*/transcripts/<base>.{segments,asr,turns}.json`, `.speakers.diagnostics.json`, `.anon.txt`, `.adfree.*` | pipeline / transcription | reprocess modes, episode detail | n/a | n/a |
| Processing manifest | `feeds/<stable>/run_*/transcripts/<base>.manifest.json` | pipeline (per-episode `asr`, `diarization`, `naming`, `turns`, `translation`, `summary`, `gi`, `kg` blocks, [ADR-132](../adr/ADR-132-per-episode-processing-manifest-schema.md)) | reprocess queries; with a pipeline database the stages read and merge the `processing_manifests` row, and the file is written from it | yes | n/a |
| Translation record and source files | `feeds/<stable>/run_*/transcripts/<base>.translation.json`, `<base>.<lang>.*` | translation stage ([Multilingual Arc](MULTILINGUAL_ARC.md)) | reprocess, episode detail | n/a | n/a |
| Cleaned transcript | `feeds/<stable>/run_*/transcripts/<base>.cleaned.txt` | cleaning (summary path) | summarization, GI, KG | n/a (text) | n/a |
| Context digest | `feeds/<stable>/run_*/metadata/<base>.context.json` | context digest builder | pipeline | n/a | n/a |
| Show record | `feeds/<stable>/show.json` (events in `show_events/<run>.jsonl`) | feed finalize | pipeline; with a pipeline database the events are folded from the `source_events` rows | n/a | n/a |
| Identity ledger | `identity_ledger.json` | refreshed after the enrichment job; after the edge pass of a single-feed run when it rewrote files; at the end of a multi-feed batch that queued no enrichment | enrichment, API | n/a | n/a |
| Derivation fingerprints | `derivation_fingerprints.json` | feed finalize | corpus delta | n/a | n/a |
| Ad signatures | `search/ad_signatures.json` | feed / batch finalize | pipeline | n/a | n/a |
| GIL artifacts | `feeds/<stable>/run_*/metadata/*.gi.json` | GI pipeline | graph, library, detail, artifacts API | yes (`2.0`) | 2.4+ |
| KG artifacts | `feeds/<stable>/run_*/metadata/*.kg.json` | KG pipeline | graph, library, detail, artifacts API | yes (`1.2`) | 2.4+ |
| Bridge artifacts | `feeds/<stable>/run_*/metadata/*.bridge.json` | CIL bridge step | library filters, node-episodes, graph | implicit (bridge builder) | 2.5+ |
| LanceDB two-tier index | `search/lance_index/` (segment + insight + aux tables) | `build_index_from_corpus_rows` (`search/two_tier_rows.py`), from the corpus rows plus `corpus.embeddings` and `corpus.index_fingerprints` | `GET /api/search` (hybrid), explore | n/a (embedded DB) | 2.7+ |
| Index metadata | `search/metadata.json` | `build_two_tier_index` (written next to the LanceDB index) | GIL chunk-offset verifier (char offsets), index stats | n/a | 2.5+ |
| Topic clusters | `search/topic_clusters.json` | post-index cluster build | `GET /api/corpus/topic-clusters`, digest topics, library filter | yes (`2`) | 2.5.5+ |
| Catalog JSON (optional) | `corpus/*.json` (e.g. precomputed catalog exports) | tooling / fixtures | some dashboard paths when present | varies | n/a |

---

## Section 2 — API route → artifact dependency map

| Route | Reads (primary) | Returns empty if missing? | Fails hard if missing? |
| --- | --- | --- | --- |
| `GET /api/health` | optional default corpus `corpus_manifest.json` (#796) | n/a | no |
| `GET /api/artifacts` | `**/*.gi.json`, `**/*.kg.json`, `**/*.bridge.json` | empty `artifacts` list | no |
| `GET /api/artifacts/{path}` | single artifact file | 404 | yes (per file) |
| `GET /api/corpus/feeds` | walks `*.metadata.json` | empty `feeds` | no |
| `GET /api/corpus/episodes` | catalog from metadata (+ optional bridge/clusters) | empty `items` | no |
| `GET /api/corpus/episodes/detail` | metadata, transcript, `.gi.json`, `.kg.json`, bridge | partial fields null | no (per field) |
| `GET /api/corpus/episodes/similar` | LanceDB index + catalog | empty / error in body | soft (search error string) |
| `GET /api/corpus/digest` | catalog rows by publish window | empty `rows` | no |
| `GET /api/corpus/topic-clusters` | `search/topic_clusters.json` | 404 JSON `{available: false}` | yes (404, not 5xx) |
| `GET /api/corpus/persons/top` | GI/KG-derived person index | empty list | no |
| `GET /api/corpus/stats` | catalog | zeroed histograms | no |
| `GET /api/corpus/coverage` | GI/KG presence walk | empty coverage | no |
| `GET /api/corpus/documents/manifest` | `corpus_manifest.json` | `null` (200) | no |
| `GET /api/corpus/documents/run-summary` | `corpus_run_summary.json` | 404 | yes |
| `GET /api/corpus/runs/summary` | run summary + incidents | partial empty | no |
| `GET /api/search` | `search/lance_index/` (two-tier hybrid) | 200 with `error` field (`no_index` when absent) | no (structured error) |
| `GET /api/explore` | LanceDB index + artifacts | empty graph payload | soft |
| `GET /api/index/stats` | `search/` index files | `available: false` | no |
| `POST /api/index/rebuild` | corpus artifacts | async job errors | yes (job failure) |
| `GET/PUT /api/feeds` | `feeds.spec.yaml`; a `PUT` that changes an audience is refused with 409 | empty feeds list | no |
| `PUT /api/feeds/audience` | `feeds.spec.yaml` and the source's rows, in one transaction | error | yes |
| `GET/PUT /api/operator-config` | `viewer_operator.yaml` | defaults | no |
| `POST/GET /api/jobs` | operator YAML + docker | job errors | yes (spawn failure) |
| CIL routes (`/api/persons/*`, `/api/topics/*`) | GI/KG + bridge | empty / 404 per id | per route |

---

## Section 3 — Viewer tab → API route map

| Tab | Primary routes | Secondary routes |
| --- | --- | --- |
| **Library** | `/api/corpus/feeds`, `/api/corpus/episodes` | `/api/corpus/episodes/detail` (rail), `/api/corpus/episodes/similar` |
| **Digest** | `/api/corpus/digest` | `/api/corpus/persons/top`, `/api/search` (topic bands) |
| **Graph** | `/api/artifacts`, `/api/artifacts/{path}` | `/api/corpus/topic-clusters`, `/api/corpus/episodes/detail`, `/api/explore` |
| **Search** | `/api/search` | `/api/index/stats` (index status chip) |
| **Dashboard** | `/api/corpus/stats`, `/api/corpus/runs/summary`, `/api/index/stats` | `/api/corpus/coverage`, `/api/corpus/topic-clusters`, `/api/jobs` (Pipeline sub-tab) |
| **Configuration** (status bar) | `/api/feeds`, `/api/operator-config`, `/api/health` | `/api/jobs`, `/api/scheduled-jobs` |

Post-deploy smoke (operator tooling, not in this repository) hits the **primary** route for Library, Digest, Graph-relevant corpus reads, and Search, plus `/api/health`.

---

## Section 4 — Migration history (append-only)

| Release | Artifact change | Notes |
| --- | --- | --- |
| 2.6.0 | No required schema bumps | Optional fields only; `produced_by` added to `corpus_manifest.json` (#796). |
| 2.5.2 | `corpus_manifest` 1.0 → 1.1 | Added `cost_rollup` — PR #650. |
| 2.5.0 | Multi-feed corpus artifacts | `corpus_manifest.json`, unified `search/` index (#505 / #506). |
| 2.5.x | `topic_clusters.json` | schema `"2"`; built after LanceDB index exists. |
| 2.4.0 | GIL 2.0, KG 1.2 | The cross-layer identity design canonical identity; read-time migrations. |
| 2.4.0 | Bridge artifacts | `*.bridge.json` siblings next to metadata/GI/KG. |

When bumping any `schema_version`, update this table **and** [COMPATIBILITY.md](../COMPATIBILITY.md).
