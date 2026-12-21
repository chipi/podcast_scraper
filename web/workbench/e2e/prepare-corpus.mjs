#!/usr/bin/env node
/**
 * Prepare the corpus the viewer e2e API serves (#1619). Runs as the FIRST half of that server's
 * `webServer.command`, not as Playwright's `globalSetup`.
 *
 * That distinction is the whole point of this file. Playwright starts `webServer` BEFORE it runs
 * `globalSetup`, so seeding from globalSetup loses the race every time — the server came up first,
 * found no corpus and exited 2:
 *
 *     [WebServer] Output directory does not exist or is not a directory: …/.e2e-corpus/v3
 *     Error: Process from config.webServer was not able to start. Exit code: 2
 *
 * Chaining it into the server's own command is what makes the precondition unskippable: the server
 * cannot start before this has finished. (When the container from `e2e/run-local-stack.sh` is
 * already serving 8012, `reuseExistingServer` means the whole command — this included — never
 * runs, which is correct: that path seeds its own copy.)
 *
 * Three things happen, all idempotent.
 *
 * 1. A DISPOSABLE corpus copy. The operator plane writes into whatever corpus it is given:
 *    `GET /api/operator-config` creates `viewer_operator.yaml` when absent, and the jobs API
 *    creates `.viewer/jobs.jsonl.lock`. `.gitignore` force-includes
 *    `tests/fixtures/app-validation-corpus/**`, so serving the fixture directly leaves a dirty
 *    tracked tree — and the next run starts from a corpus the last one mutated, so "fresh corpus"
 *    assertions quietly stop being fresh.
 *
 * 2. The copy imported into the database (`db upgrade --plane player`, `db import-corpus`): the
 *    catalog reads the corpus rows, and so does the index build below.
 *
 * 3. The two-tier search index, built from those rows. The corpus is committed; `search/lance_index/` is not (binary,
 *    coupled to a lance format version). Ten specs reach `/api/search`, and routes branch on
 *    `has_index` — so an absent index does not fail loudly, it changes which claim the page
 *    surfaces. Needs the `[search]` extras and a cached MiniLM: `index-two-tier` runs with
 *    `allow_download=False`. CI provides both before invoking Playwright (see
 *    `.github/workflows/python-app.yml`, job `viewer-e2e`).
 */
import { execFileSync } from "node:child_process"
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  rmSync,
} from "node:fs"
import { join } from "node:path"
import { appRoot as viewerRoot, platformRoot } from "../platform-root.mjs"

const repoRoot = platformRoot()
const source = join(repoRoot, "tests", "fixtures", "app-validation-corpus", "v3")
const workdir = process.env.E2E_CORPUS_WORKDIR || join(viewerRoot, ".e2e-corpus")
const corpus = join(workdir, "v3")

if (!existsSync(source)) {
  console.error(`[prepare-corpus] missing fixture corpus: ${source}`)
  process.exit(1)
}

rmSync(workdir, { recursive: true, force: true })
mkdirSync(workdir, { recursive: true })
// The search index under `search/` is gitignored and BUILT, never committed. A copy left in the
// fixture by an earlier local build used to ride along here, and the setup that builds the index
// "if it is absent" then kept it: measured 2026-10-06, an index from before the p10–p14 feeds
// existed, so the Spanish show was unsearchable and only local runs failed. Never copy it.
const STALE_INDEX = new Set(
  ["lance_index", "metadata.json", "episode_fingerprints.json"].map((f) => join(source, "search", f)),
)
cpSync(source, corpus, { recursive: true, filter: (src) => !STALE_INDEX.has(src) })
console.log(`[prepare-corpus] seeded a disposable corpus copy at ${corpus}`)

// 3. (was: re-date the query log.) GONE, with the committed log it existed to rescue.
//    The fixture used to ship `search/query_log.jsonl` so the dashboard chart had data, which
//    made a TRACKED file the app writes into and put absolute timestamps behind a rolling
//    30-day window — it aged out and reddened every branch on 2026-09-03. The log is runtime
//    state, like users/*/listen.jsonl and .viewer/jobs.jsonl beside it, and neither of those
//    was ever committed. dashboard.spec.ts now performs its own searches, so the events it
//    asserts on are created during the run and cannot age out of any window.

const venvPython = join(repoRoot, ".venv", "bin", "python")
const interpreter = existsSync(venvPython) ? venvPython : "python3"
const cli = (...args) =>
  execFileSync(interpreter, ["-m", "podcast_scraper.cli", ...args], {
    cwd: repoRoot,
    stdio: "inherit",
    env: {
      ...process.env,
      PYTHONPATH: join(repoRoot, "src"),
      // db import-corpus connects as pipeline_rw (plan row 22 H4); the test database has one role.
      PODCAST_DATABASE_PIPELINE_RW_URL:
        process.env.PODCAST_DATABASE_PIPELINE_RW_URL || process.env.PODCAST_DATABASE_URL || "",
    },
  })

// The catalog and the search index both read the corpus rows, so the copy is imported before the
// index is built from them (the index build has no file path since nf-w-public-search).
cli("db", "upgrade", "--plane", "player")
// The fixture's shows are public: a new source is in review unless a spec says so (RFC-138), and a
// listener-facing spec reads as the public.
cli("db", "import-corpus", "--root", corpus, "--unlisted", "public")

const lanceDir = join(corpus, "search", "lance_index")
if (existsSync(lanceDir) && readdirSync(lanceDir).length > 0) {
  console.log("[prepare-corpus] search index already present in the copy; not rebuilding")
  process.exit(0)
}

console.log("[prepare-corpus] building the two-tier search index…")
execFileSync(interpreter, ["-m", "podcast_scraper.cli", "index-two-tier", "--output-dir", corpus], {
  cwd: repoRoot,
  stdio: "inherit",
  env: {
    ...process.env,
    PYTHONPATH: join(repoRoot, "src"),
    // The build writes its fingerprints and vectors as pipeline_rw; the test database has one role.
    PODCAST_DATABASE_PIPELINE_RW_URL:
      process.env.PODCAST_DATABASE_PIPELINE_RW_URL || process.env.PODCAST_DATABASE_URL || "",
    // index_corpus runs allow_download=False, so the model must already be in the HF cache.
    HF_HUB_OFFLINE: "1",
    TRANSFORMERS_OFFLINE: "1",
    // Exact vector search: an unseeded ANN index orders near-ties differently per build.
    PODCAST_SEARCH_EXACT_VECTORS: "1",
  },
})
