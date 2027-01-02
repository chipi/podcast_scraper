import { expect, test } from "@playwright/test"

const STACK_TEST_CORPUS_PATH = "/app/output"

test.describe("Stack smoke test", () => {
  // Stub the Umami analytics script.
  //
  // The published viewer image bakes it in at build time (stack-test.yml passes
  // --build-arg VITE_UMAMI_SRC). That is the SAME image prod deploys and VITE_*
  // are compile-time, so it cannot be stripped for the drill without disabling
  // analytics in production too.
  //
  // A <script> in <head> holds the window `load` event open until its fetch
  // settles, and page.goto() waits for `load`. A GitHub runner has no tailnet
  // route to the homelab analytics host, so the request never settles: on the
  // 2026-09-07 DR drill it consumed 92,504 ms of a 120,000 ms budget (trace:
  // time=-1 status=-1, every other resource under 2 s) and the graph-canvas
  // assertion died with ~21 s left. The canvas was healthy — it mounted 3.7 s
  // in. "Nginx serves SPA shell" paid the same 90 s.
  //
  // This suite asserts the restored stack, not whether a runner can reach the
  // analytics host. Fulfilled empty rather than aborted: an abort logs a script
  // load failure, and the graph test asserts on console errors. `window.umami`
  // stays undefined, which `track()` already treats as a no-op. No-op locally —
  // docker-compose.stack-test.yml sets no UMAMI vars, so nothing is requested.
  test.beforeEach(async ({ page }) => {
    await page.route(/umami/i, (route) =>
      route.fulfill({ status: 200, contentType: "application/javascript", body: "" }),
    )
  })

  test("Nginx serves SPA shell", async ({ page }) => {
    await page.goto("/")
    await expect(page.locator("body")).toBeVisible()
  })

  test("API health via Nginx proxy", async ({ request }) => {
    const res = await request.get("/api/health")
    expect(res.ok()).toBeTruthy()
    const body = await res.json()
    expect(body).toHaveProperty("status")
  })

  test("graph canvas mounts after navigating to Graph tab + auto-loading the corpus", async ({
    page,
    request,
  }) => {
    // The config's 120 s per-test budget is shorter than the canvas wait below.
    test.setTimeout(240_000)
    // Pre-seed the corpus path so the viewer's auto-graph-sync flow can
    // resolve a non-empty selection; skip the first-run gesture overlay
    // so it doesn't cover the canvas once it mounts (parity with the
    // viewer e2e helpers).
    await page.addInitScript((corpus) => {
      try {
        window.localStorage.setItem("ps_corpus_path", corpus)
        window.localStorage.setItem("ps_graph_hints_seen", "1")
      } catch {
        /* private mode / quota — ignore */
      }
    }, STACK_TEST_CORPUS_PATH)

    // Sanity: the API actually has a KG at this corpus path. If
    // this fails the canvas test below cannot pass — surface that
    // upstream diagnosis cleanly instead of waiting 60s for the canvas.
    //
    // The KGs come from the feed ``make stack-test-seed`` imports
    // (``tests/fixtures/viewer-validation-corpus/v3/feeds/p01``, Topic nodes): the rows list a KG
    // only when it has an entity node, and the job's airgapped_thin KGs have none.
    const artifactsRes = await request.get(
      `/api/artifacts?path=${encodeURIComponent(STACK_TEST_CORPUS_PATH)}`,
    )
    expect(artifactsRes.status(), "GET /api/artifacts must succeed").toBe(200)
    const artifactsBody = (await artifactsRes.json()) as { artifacts?: { kind?: string }[] }
    expect(
      (artifactsBody.artifacts ?? []).filter((a) => a.kind === "kg").length,
      "API must list at least one KG (the seeded feed's)",
    ).toBeGreaterThan(0)

    // Capture console errors so a silent JS failure during auto-load
    // surfaces in the test output instead of just a timeout.
    const consoleErrors: string[] = []
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text())
    })
    page.on("pageerror", (err) => consoleErrors.push(err.message))

    await page.goto("/")
    // Default tab is Digest; click the Main views nav to switch to
    // Graph. The handler calls ``activateGraphTab()`` → triggers
    // ``syncMergedGraphFromCorpusApi`` → fetches artifacts → loads
    // selected → displayArtifact populates → GraphCanvas mounts.
    await page
      .getByRole("navigation", { name: "Main views" })
      .getByRole("button", { name: "Graph" })
      .click()

    // The Graph tab panel itself renders unconditionally; failing to
    // see it would mean the click didn't fire / the route is wrong.
    await expect(page.getByTestId("graph-tab-panel")).toBeVisible({ timeout: 10_000 })

    // The graph lens defaults to "all time" in stack-test builds
    // (compose-test overlay sets ``VITE_DEFAULT_GRAPH_LENS_DAYS=0``)
    // so static fixture dates aren't filtered out. The auto-load
    // chain triggered by activateGraphTab picks all artifacts and
    // mounts the canvas without further interaction.

    // Then wait for the canvas itself, which only mounts once
    // ``artifacts.displayArtifact`` is non-null.
    //
    // 150 s, not 60: on the DR drill's restored prod corpus (22 episodes, 1.9k nodes) the data
    // arrives in ~16 s and Firefox then spends 45+ s merging and laying out the graph. It passed
    // at 56.7 s on 2026-09-30 and timed out on 10-07 and 10-14 (visible at 60-87 s). Raised by
    // operator decision 2026-10-14; the slow graph load itself is still open (docs/wip handover).
    await expect(page.locator(".graph-canvas")).toBeVisible({
      timeout: 150_000,
    })

    if (consoleErrors.length) {
      // Allow noisy warnings but flag explicit JS errors so a future
      // regression in the load chain doesn't pass silently.
      const fatal = consoleErrors.filter(
        (e) =>
          !/HMR|deprecated|Vite|dmn_chk.*invalid domain|rejected for invalid domain/i.test(e) &&
          !/"notify",\s*\w+ is null/i.test(e),
      )
      expect(fatal, `console errors during canvas mount:\n${fatal.join("\n")}`).toEqual([])
    }
  })

  test("corpus runs summary lists the produced run with non-zero artifacts", async ({
    request,
  }) => {
    // ``/api/corpus/runs/summary`` always returns the list of ``run.json``
    // documents under the corpus tree (single-feed AND multi-feed). The
    // older ``/api/corpus/documents/run-summary`` only fires for multi-
    // feed batches and was returning 404 on this single-feed stack-test.
    // Wait for a COMPLETE run rather than trusting whichever is newest.
    //
    // `runs/summary` sorts by mtime descending (corpus_metrics.py), so `runs[0]` is the run being
    // written right now if a pipeline job is in flight — episodes scraped, GI and KG not yet. This
    // test produced none of that data itself: it relies on `stack-jobs-flow` having finished the
    // job first, which is spec execution ORDER, not a dependency anything enforces.
    //
    // On 2026-09-16 that assumption broke on a slow runner: jobs-flow's budget expired with the job
    // still running, its retry started a SECOND job, and this test then read that second job's
    // half-written run.json — failing on `gi_artifacts_generated` in 182ms while
    // `episodes_scraped_total` passed, which is the signature of reading mid-flight.
    //
    // Scanning for a finished run costs nothing when one is already there and removes the race.
    let run: Record<string, unknown> | undefined
    const deadline = Date.now() + 240_000
    let lastSeen = "none"
    for (;;) {
      const res = await request.get(
        `/api/corpus/runs/summary?path=${encodeURIComponent(STACK_TEST_CORPUS_PATH)}`,
      )
      const text = await res.text()
      if (res.status() !== 200) {
        throw new Error(`runs/summary ${res.status()}: ${text.slice(0, 500)}`)
      }
      const body = JSON.parse(text) as { runs?: unknown[] }
      expect(Array.isArray(body.runs)).toBe(true)
      const runs = (body.runs ?? []) as Record<string, unknown>[]
      run = runs.find(
        (r) =>
          Number(r.episodes_scraped_total) > 0 &&
          Number(r.kg_artifacts_generated) > 0,
      )
      if (run) break
      lastSeen = runs.length
        ? runs
            .map(
              (r) =>
                `eps=${r.episodes_scraped_total} gi=${r.gi_artifacts_generated} kg=${r.kg_artifacts_generated}`,
            )
            .join(" | ")
        : "no runs"
      if (Date.now() > deadline) {
        throw new Error(`no completed run within 240s — newest first: ${lastSeen}`)
      }
      await new Promise((r) => setTimeout(r, 3_000))
    }

    expect(run.episodes_scraped_total).toBeGreaterThan(0)
    // GI is the stages extension's (E04): a public-only stack writes none, one with it does.
    if (process.env.STACK_HAS_STAGES === "1") {
      expect(run.gi_artifacts_generated).toBeGreaterThan(0)
    } else {
      expect(Number(run.gi_artifacts_generated ?? 0)).toBe(0)
    }
    expect(run.kg_artifacts_generated).toBeGreaterThan(0)
    expect(run.errors_total).toBe(0)
  })

  test("airgapped_thin v3.0 capability set lands in pipeline-emitted artifacts", async ({
    request,
  }) => {
    // This is a PIPELINE-EMISSION contract: it asserts a fresh airgapped_thin run
    // emits v3.0 artifacts. It does NOT apply to a RESTORED corpus — the DR drill
    // reuses this spec against a restore-as-is corpus (whatever schema the backup
    // held), so skip there. stack-test.yml (fresh pipeline) sets no flag and still
    // runs it. (restore is faithful; migrations are decoupled — the restore
    // tooling is not in this repository.)
    test.skip(
      process.env.STACK_CORPUS_RESTORED === "1",
      "pipeline-emission contract — N/A against a restored corpus (DR drill)",
    )
    test.skip(
      process.env.STACK_HAS_STAGES !== "1",
      "GI and speaker detection are an installed extension's; public's stack runs public "
        + "images, which write neither (E04 gate 3). Set STACK_HAS_STAGES=1 where it is installed.",
    )
    // RFC-097 v3.0 phase-3 Tier-3 verification. This stack-test runs the
    // pipeline in airgapped_thin mode (transformers BART summarization,
    // spaCy NER, NO cloud LLM, NO Ollama). The profile's **capability
    // set** is a strict subset of the full v3.0 vocabulary — see the
    // capability block in ``config/profiles/airgapped_thin.yaml``.
    //
    // What airgapped_thin DOES produce (asserted strictly here):
    //   - schema_version: "4.0" on every GI artifact
    //   - Insight nodes with text from BART summary bullets
    //   - Insight.insight_type ≠ "unknown" via the rule-based classifier
    //   - Insight.position_hint numeric via waterfall step 1 (RSS duration)
    //   - KG Person nodes from speaker detection (hosts + guests)
    //   - KG Source node + HAS_ITEM edges from feed metadata (KG 3.0)
    //   - Migration safety: ZERO legacy MENTIONS edges pointing at typed
    //     KG nodes (the typed-MENTIONS post-pass rewrites them all)
    //
    // What airgapped_thin does NOT produce (asserted elsewhere):
    //   - KG Organization nodes — requires LLM entity extraction. Lives
    //     in cloud_thin / cloud_balanced / local_dgx_* profiles. The
    //     Organization contract is asserted in the Python integration
    //     surface (tests/integration/server/test_cil_queries.py::
    //     test_v3_vocabulary_full_loop_*) against a hand-crafted fixture.
    //   - MENTIONS_ORG edges — depend on Organization nodes.
    //
    // This split keeps Tier-3 assertions strict on what the profile
    // genuinely produces, with no faked data and no soft assertions.
    // Profiles with richer capability sets get their own Tier-3 specs.

    interface Artifact { relative_path: string; kind: string }
    interface ArtifactsResponse { artifacts?: Artifact[] }
    interface GiNode {
      id?: string
      type?: string
      properties?: Record<string, unknown>
    }
    interface GiEdge { from?: string; to?: string; type?: string }
    interface GiArtifact {
      schema_version?: string
      nodes?: GiNode[]
      edges?: GiEdge[]
    }
    interface KgNode { id?: string; type?: string }
    interface KgArtifact { nodes?: KgNode[]; edges?: GiEdge[] }

    const listRes = await request.get(
      `/api/artifacts?path=${encodeURIComponent(STACK_TEST_CORPUS_PATH)}`,
    )
    expect(listRes.status()).toBe(200)
    const list = (await listRes.json()) as ArtifactsResponse
    const giArtifacts = (list.artifacts ?? []).filter((a) => a.kind === "gi")
    const kgArtifacts = (list.artifacts ?? []).filter((a) => a.kind === "kg")
    expect(giArtifacts.length, "expected at least one gi.json").toBeGreaterThan(0)
    expect(kgArtifacts.length, "expected at least one kg.json").toBeGreaterThan(0)

    // -- Schema versions across all GI artifacts must be 3.1 (v2.4: #1191 route-and-tag) --
    const giContents: GiArtifact[] = []
    for (const a of giArtifacts) {
      const r = await request.get(
        `/api/artifacts/${encodeURIComponent(a.relative_path)}?path=${encodeURIComponent(
          STACK_TEST_CORPUS_PATH,
        )}`,
      )
      expect(r.status()).toBe(200)
      const body = (await r.json()) as GiArtifact
      giContents.push(body)
      expect(body.schema_version, `${a.relative_path} schema_version`).toBe("4.0")
    }
    const kgContents: KgArtifact[] = []
    for (const a of kgArtifacts) {
      const r = await request.get(
        `/api/artifacts/${encodeURIComponent(a.relative_path)}?path=${encodeURIComponent(
          STACK_TEST_CORPUS_PATH,
        )}`,
      )
      expect(r.status()).toBe(200)
      kgContents.push((await r.json()) as KgArtifact)
    }

    // -- insight_type classifier (3.2): every Insight node must carry a
    //    VALID insight_type from the enum (durable, all-profile contract).
    //    airgapped_thin has GI generation disabled (BART/SummLlama is
    //    summary-only, NO cloud LLM/Ollama; the lossy ``summary_bullets``
    //    GI route was removed in #1033/#1034).
    //
    //    UPDATED 2026-08-18 (#1661 "empty means empty"): this profile now
    //    produces ZERO Insight nodes. It used to emit one stub Insight
    //    ("Summary insight (stub).") typed ``unknown`` per episode, and
    //    this block asserted totalInsights > 0 — an assertion satisfied
    //    ENTIRELY by that fabricated node. #1661 deleted it, because an
    //    artifact that reports insights it never derived is the exact
    //    defect the corpus-integrity epic existed to remove.
    //
    //    So the contract inverts: on a GI-disabled profile zero insights is
    //    CORRECT, and the load-bearing assertion is that the stub has NOT
    //    come back. The richer classifier assertions still fire with full
    //    teeth on profiles that run a real GI provider (cloud_thin /
    //    cloud_balanced / local_dgx_*). This matches this file's "assert
    //    what the profile DOES produce" split (see header). --
    const STUB_INSIGHT_TEXT = "Summary insight (stub)."
    const allowedInsightTypes = new Set([
      "claim",
      "recommendation",
      "observation",
      "question",
      "unknown",
    ])
    let totalInsights = 0
    let stubInsights = 0
    let nonUnknownInsights = 0
    const insightTypesSeen = new Set<string>()
    for (const gi of giContents) {
      for (const n of gi.nodes ?? []) {
        if (n.type !== "Insight") continue
        totalInsights += 1
        const props = n.properties as Record<string, unknown> | undefined
        const it = props?.["insight_type"] as string | undefined
        const text = String(props?.["text"] ?? "")
        // Durable contract — every insight carries a valid enum type.
        expect(it, `Insight ${n.id} insight_type`).toBeDefined()
        expect(allowedInsightTypes.has(String(it))).toBe(true)
        if (text === STUB_INSIGHT_TEXT) {
          stubInsights += 1
          // GI-disabled contract: the stub insight MUST be typed unknown.
          expect(
            String(it),
            `stub Insight ${n.id} must be typed "unknown" (GI disabled on this profile)`,
          ).toBe("unknown")
        } else if (it !== "unknown") {
          nonUnknownInsights += 1
          insightTypesSeen.add(String(it))
        }
      }
    }
    // THE regression guard, and the one that must never be relaxed: the deleted
    // placeholder must not reappear. Asserted unconditionally — on every profile,
    // whether or not a real GI provider ran.
    expect(
      stubInsights,
      `the pre-#1661 placeholder insight ("${STUB_INSIGHT_TEXT}") is back — ` +
        "an artifact claiming insights it never derived",
    ).toBe(0)

    const realInsights = totalInsights - stubInsights
    if (realInsights > 0) {
      // A real GI provider ran — the classifier must produce ≥1 non-unknown
      // type, and (with ≥3) ≥2 distinct buckets (catches the classifier
      // collapsing to a single default). Below 3 we don't assert diversity —
      // too few datapoints for a meaningful claim.
      expect(
        nonUnknownInsights,
        "insight_type classifier must produce ≥1 non-unknown type when real insights exist",
      ).toBeGreaterThan(0)
      if (nonUnknownInsights >= 3) {
        expect(
          insightTypesSeen.size,
          `classifier collapse: ${nonUnknownInsights} non-unknown insights ` +
            `but only ${insightTypesSeen.size} distinct buckets seen: ` +
            `${[...insightTypesSeen].join(", ")}. Classifier may have ` +
            "defaulted everything to one type.",
        ).toBeGreaterThanOrEqual(2)
      }
    } else {
      // GI-disabled profile (airgapped_thin): zero insights is the CORRECT
      // outcome post-#1661 — no provider ran, so nothing was derived, so
      // nothing is claimed. Previously this branch required the stub to be
      // present, which is why deleting the stub broke this test.
      //
      // NOT COVERED HERE, and a real gap rather than one to paper over: this
      // profile cannot detect a GI break, because it produces nothing to
      // check either way. That coverage belongs to the profiles that DO run
      // a provider (cloud_thin / cloud_balanced / local_dgx_*), which is
      // where the realInsights branch above has teeth.
      expect(
        totalInsights,
        "GI-disabled profile must emit NO insights (empty means empty, #1661)",
      ).toBe(0)
    }

    // -- position_hint waterfall (3.3): with RSS itunes:duration set
    //    (60s in the fixture), step 1 of the waterfall fires for every
    //    insight that has a supporting Quote with a timestamp. Assert
    //    that AT LEAST one insight in the corpus has a numeric
    //    position_hint within [0, 1]. --
    let numericPositionHints = 0
    for (const gi of giContents) {
      for (const n of gi.nodes ?? []) {
        if (n.type !== "Insight") continue
        const ph = (n.properties as Record<string, unknown> | undefined)?.[
          "position_hint"
        ]
        if (typeof ph === "number") {
          expect(ph).toBeGreaterThanOrEqual(0)
          expect(ph).toBeLessThanOrEqual(1)
          numericPositionHints += 1
        }
      }
    }
    // Guarded on insights existing: this waterfall reads Insight nodes, so on a
    // GI-disabled profile there is nothing to hint at. It too was satisfied by the
    // #1661 stub, which carried a position_hint — the same way the Python stub
    // carried char_start to satisfy the offset invariant. Full teeth wherever a real
    // provider runs; vacuous, and honestly so, where none does.
    if (totalInsights > 0) {
      expect(
        numericPositionHints,
        "position_hint waterfall must produce ≥1 numeric value (step 1 from RSS itunes:duration)",
      ).toBeGreaterThan(0)
    }

    // -- Typed MENTIONS family (3.1): when a GI MENTIONS edge points at a
    //    Person/Organization KG node, the typed-MENTIONS post-pass MUST
    //    have rewritten its type to MENTIONS_PERSON / MENTIONS_ORG. A
    //    legacy generic "MENTIONS" pointing at a typed node would mean
    //    the post-pass didn't fire — a precise migration regression. --
    // KG capability assertions (airgapped_thin's subset):
    // - Person nodes from speaker detection — strictly required.
    // - Organization nodes — out of scope (no LLM). Asserted in the
    //   Python integration surface (test_cil_queries.py).
    // - Source node + HAS_ITEM edge (KG 3.0) — required (feed metadata path).
    const kgPersonIds = new Set<string>()
    let sourceNodeCount = 0
    let hasItemEdgeCount = 0
    for (const kg of kgContents) {
      for (const n of kg.nodes ?? []) {
        if (n.type === "Person") {
          if (typeof n.id === "string") kgPersonIds.add(n.id)
        }
        if (n.type === "Source") sourceNodeCount += 1
      }
      for (const e of kg.edges ?? []) {
        if (e.type === "HAS_ITEM") hasItemEdgeCount += 1
      }
    }
    expect(
      kgPersonIds.size,
      "airgapped_thin: KG must emit at least one Person node from speaker detection",
    ).toBeGreaterThan(0)
    expect(
      sourceNodeCount,
      "airgapped_thin: KG must emit at least one Source node from feed metadata",
    ).toBeGreaterThan(0)
    expect(
      hasItemEdgeCount,
      "airgapped_thin: KG must emit at least one HAS_ITEM edge",
    ).toBeGreaterThan(0)

    // Migration safety: any GI MENTIONS family edge targeting a typed KG
    // node must be the typed variant — the post-pass rewrites legacy
    // MENTIONS → MENTIONS_PERSON. A legacy MENTIONS pointing at a Person
    // KG node would mean the post-pass didn't fire. Vacuously true if no
    // legacy edges exist; meaningful as a regression guard.
    let legacyMentionsToTypedNode = 0
    for (const gi of giContents) {
      for (const e of gi.edges ?? []) {
        const to = typeof e.to === "string" ? e.to : ""
        if (!kgPersonIds.has(to)) continue
        if (e.type === "MENTIONS") legacyMentionsToTypedNode += 1
      }
    }
    expect(
      legacyMentionsToTypedNode,
      "typed-MENTIONS post-pass must have rewritten legacy MENTIONS → MENTIONS_PERSON " +
        "(any legacy MENTIONS pointing at a Person KG node indicates the post-pass did not fire)",
    ).toBe(0)
  })
})
