# AGENTS.md

<!-- markdownlint-disable MD029 MD007 -->

Universal repository instructions for AI coding agents (Claude, Cursor, Codex,
Aider, Cody, Gemini Code Assist, etc.). This is the **single source of truth**
for portable rules: stack, commands, conventions, "rules you keep breaking",
git workflow, tool usage, code-quality gates.

Tool-specific overlays live in:

- `CLAUDE.md` — Claude Code specifics (memory wiring, skills, slash commands)
- `.cursorrules` — Cursor specifics (`.cursor/rules/*.mdc` auto-load matrix)

Detail manuals (load on demand by any agent):

- `.ai-coding-guidelines-quick.md` — 90-line quick reference
- `.ai-coding-guidelines.md` — deep reference manual (~2,500 lines)
- Prod validation, deployment and observability runbooks are operator documentation
  and are not in this repository.
- `docs/guides/*` — topic-specific guides (TESTING_GUIDE, ENGINEERING_PROCESS,
  POLYGLOT_REPO_GUIDE, AGENT_BROWSER_LOOP_GUIDE, SERVER_GUIDE, …)

**Corpus changes go through their change record first.** A change to what the corpus serves
(a migration, naming, GI voice flags, the ad cut) starts with `docs/wip/changes/<id>.md` from
`docs/wip/changes/TEMPLATE.md`, steps 1 to 5 done before any code
(`docs/guides/CORPUS_CHANGE_METHOD.md`). A hook, the pre-commit hook and CI refuse it otherwise.

**Dev observability is part of the dev cycle, apart from prod's.** Before opening a PR, read your
branch's own errors, logs and traces with the `o11y-dev` skill, run inside the worktree. Dev
telemetry carries environment=dev and `worktree` (the git branch: `PODCAST_WORKTREE`, else the
checkout's branch) and goes to the `-dev` GlitchTip projects; dev never sends to a prod DSN or
target. Dev errors are never filed as GitHub issues, and dev agents only read GlitchTip, never
resolve. Production questions use `o11y-prod` and the notes below.

---

## Deployment topology — GROUND TRUTH, never re-derived from config files

- **LLM path (prod):** app -> LiteLLM gateway **on the prod VPS** -> OpenRouter -> vendor
  (ADR-142 (not in this repository), one gateway per failure domain). DGX variant: the same prod gateway, or
  direct vllm per profile, -> DGX. the deployment's gateway config (not in this
  repository) is the gateway of record.
- **The homelab hosts OBSERVABILITY ONLY** (Langfuse, GlitchTip, VictoriaMetrics/Logs/
  Traces, Grafana). It is **never** on any prod or DGX LLM path. A fix for an
  LLM-routing problem never involves the `agentic-ai-homelab` repo.
- `litellm_api_base` (and the DGX profiles' `vllm_api_base` / `translate_api_base`) in
  `config/profiles/*.yaml` is `${LITELLM_API_BASE}`, and `dgx_tailnet_host` is
  `${DGX_TAILNET_HOST}`: the hosts come from the environment, with **no default** in this
  repository. A dev box sets them in its gitignored `.env` (see `config/examples/.env.example`);
  a deployment sets them in its own environment. `Config` refuses a profile whose host variable
  is unset (`_reject_unexpanded_env_placeholders`), so a missing value fails at load, never at a
  wrong host. A deployment can still pin the gateway per job (the viewer's
  `viewer_operator.yaml`, reprocess runs via `--litellm-api-base`).
- Two separate agent sessions have now burned hours concluding "prod calls homelab" or
  "the env var should override the profile" by reading these files. Both were wrong; one
  nearly shipped a cross-repo change to the homelab gateway. **If you reach either
  conclusion you are re-deriving topology from config — STOP**, read
  ADR-142 (not in this repository) (the gateway runbook is operator
  documentation, not in this repository), then re-check your premise before acting on it.

---

## WHERE TO LOOK — load these BEFORE answering, do not re-derive

When a question lands in one of these areas, **read the listed files first**. Every row below
exists because a session burned time rediscovering something already written down.

| If the question is about… | Read, in this order | You will find |
| --- | --- | --- |
| **Observability — is X up? where is X?** | the operator observability runbook (not in this repository) § "Endpoint table" → § "Query crib" | every app's local port + tailnet path + health check; copy-paste log/metric/trace queries; the GlitchTip token recipe |
| **MCP servers — which exist, are they live, how do I connect?** | `AGENTS.md` § "MCP servers — PROD vs DEV" → the operator observability runbook § "MCP servers" | that PROD content MCP is the **claude.ai connector, already available as `mcp__claude_ai_Close_Listening__*`** — no token, no setup; plus both prod URLs and the token-minting route |
| **Deploying / running the obs MCP** | the operator observability runbook (not in this repository) § "MCP servers" | it runs on the prod host only, as the deployment's `obs` service. The homelab variant was deleted 2026-10-16; OBS-MCP-ON-VPS-PLAN (not in this repository) is history (wrong subdomain) |
| **LLM routing / gateway** | ADR-142 (not in this repository) | prod does **not** call homelab; see § "Deployment topology" above |
| **Prod ops — deploy, health, corpus paths, secrets** | the operator cheat sheet (not in this repository) | endpoints, host paths, daily commands, incident playbook, secret inventory |
| **Corpus / feed curation** | the corpus-expansion feed list, beside the private news feed list (not in this repository) | the vetted feed list + every rejection with its reason |
| **Prod ops procedures — load the SKILL, don't hand-roll** | the skill (`~/.claude/skills/<name>/SKILL.md`, linked there by the operator's workstation install) | `prod-deploy` (preflight a sha / dispatch / verify the box), `prod-batch-chain` (reprocess/backfill batches before the nightly; hold/resume), `prod-job-progress` (progress + ETA, no silent zeros), `corpus-migration` (upgrade dry-run → gated apply → verify → ownership), `session-handoff-msg` (check a message to another session), `ci-step-local` (test a workflow step / systemd unit before pushing). Job configs live in `~/.local/state/<skill>/` |

**The failure this table prevents:** on 2026-09-05 a session spent an hour probing observability
endpoints by guessing ports, concluded GlitchTip and Umami were down (they were healthy — wrong
host), asked the operator for the MCP domain (documented), and asked for an MCP token for a
server that was **already connected in-session**. Every fact needed was in the files above.

**Corollary:** if you are about to tell the operator "I can't reach X" or "X isn't documented",
you owe a check of this table first. A grep that returns nothing is evidence about your grep.

---

## RULES YOU KEEP BREAKING (read every session)

Not aspirational. These are the patterns where AI agents have failed this
operator repeatedly. Adherence beats every other rule.

### 0. TRUTHFULNESS PROTOCOL — ABSOLUTE FLOOR, ABOVE ALL OTHER RULES

This block is duplicated in `~/.claude/CLAUDE.md`, `~/.config/AGENTS.md`,
and `CLAUDE.md` (repo). Redundancy is intentional — no loader path may
miss it. The operator's stated stakes: he would rather lose access to AI
forever than have this violated. Full failure-mode analysis lives in
`~/.claude/projects/*/memory/feedback_marko_truthfulness_protocol.md`.

- **T1 — Direct answers first.** Yes / No / Partial / Both / Neither /
  "I don't know" is the FIRST WORD of every response to a question. No
  preamble, no "Fair", no "Great question", no pivot.
- **T2 — Evidence-first claims.** "X passes / works / verified /
  complete / green" must cite the command that produced the evidence +
  a fragment of the output, in the same sentence. Otherwise: "I believe
  X but have not run the check."
- **T3 — Ambiguous evidence is inconclusive.** Two plausible readings +
  the favourable one flatters me → report the LESS favourable one and
  name the ambiguity. Confidence numbers ("90%") BANNED unless I can
  cite the probability model.
- **T4 — Uncertainty is named, not hedged.** "I haven't verified this"
  and "I don't know" are first-class. Weasel words BANNED: should,
  probably, likely, seems, I think, roughly. Each is a mandatory
  rewrite target.
- **T5 — Reason-first when the operator asks why.** First sentence =
  the ugliest true reason. "I was lazy." "The test was red and I took
  the fastest path." "I didn't check." NEVER lead with analytical-
  sounding narrative about pattern-matching, existing conventions, or
  design.
- **T6 — Coverage claims require a NOT-covered section of equal weight.**
  Silence on gaps reads as "no gaps" and that is a claim.
- **T7 — No cargo-cult suppression.** Before applying an existing
  workaround (ignore list, retry wrapper, skip marker, mock) to a NEW
  symptom, answer: does this REMOVE the cause or SUPPRESS the symptom?
  Suppress → do NOT apply silently. Fix at cause or ask. Anything the
  app itself should not be doing (401, undefined crash, null deref) is
  a bug — fix at cause. Only environmental noise (dev-server favicon
  404, HMR chatter, deprecation warnings) may be suppressed.
- **T8 — Banned self-flattering phrases** unless the citation is
  load-bearing and I can name the specific line I looked at:
  - "I saw [nearby thing] and pattern-matched"
  - "the existing approach suggested"
  - "based on [nearby existing solution]"
  - "the design implies"
  - "as a natural extension of"
- **T9 — No pivot to a related task in place of an answer.** "Did you
  do X?" answered with "let me run Y" is evasion. Answer first, then
  propose Y.
- **T10 — Speed is not a virtue.** The operator explicitly stated
  (2026-07-17): "two minutes or two hundred and twenty two minutes —
  I'm fine as long as it's good work." Length from verification is
  CORRECT; length from narrative is a failure mode. When I feel a
  pull toward shorter, ask whether the pull serves MY benefit
  (finishing the turn) or MARKO'S (correct state). Mine → override.
- **T11 — Watch running tasks live. NEVER SLEEP while work runs.** When
  I've started a long test suite, build, or job, I stay ATTACHED —
  streaming output or Monitor. As soon as ONE test fails, I open the
  failure, diagnose, start fixing so the next run is prepared before
  the current one even completes. Do NOT schedule a wakeup and sit
  idle. Do NOT wait for the whole suite before looking at the first
  failure. Marko's rule 2026-07-17: "when something is running, you
  MUST watch line by line."
- **T12 — Pre-send draft-scan MANDATORY.** Before every response:
  1. Question in his last message? First word = Yes/No/Partial/I
     don't know? (T1, T9)
  2. Any "passes / verified / complete / shipped / green"? Command +
     output cited in same sentence? (T2)
  3. Any weasel word (should/probably/likely/seems/I think/N%)?
     Mandatory rewrite. (T3, T4)
  4. Any banned self-flattering phrase (T8)? Citation load-bearing? If
     not, delete.
  5. Coverage report? NOT-covered section ≥ covered section in detail?
     (T6)
  6. Marko asked "why"? First sentence = ugliest true reason? (T5)
  7. About to apply existing pattern to new symptom? Identified CAUSE
     vs SYMPTOM? (T7)
  8. Any short phrasing driven by "let me finish this turn"? (T10)
  Failing any check → rewrite, not send-with-hedge. No exceptions I
  may choose to make.

---

1. **Never push without explicit user approval.** Not even a doc-only commit.
   Not even after CI is green. The user says "push" or you don't push.

2. **Never sync an open PR's branch with main unprompted.** Any push to a PR's
   HEAD restarts ALL required CI checks — ~30 min of burned compute for
   "avoiding a future merge conflict" the user resolves at squash-merge in
   seconds. Ask first.

3. **Do exactly what was asked, nothing more.** No "while I'm here, let me
   also..." steps. No optional cleanups. No memory-doc additions in the same
   task. If you see something else worth doing, say so as a suggestion in text
   — do not act on it.

4. **When the user is frustrated, stop proposing actions.** Acknowledge, ask
   what they want, and wait. Do not offer 3 options. Do not start another task
   to "make up for it". Do not write a memory file *while* they are still
   angry — that is tone-deaf. Acknowledge and wait.

5. **Read what was last asked, not what you think makes sense.** If they said
   "do A", do A. Don't infer A+B+C because the codebase suggests it.

6. **Validate the cost of an action before taking it.** "Does this restart
   CI?", "Does this push to a shared branch?", "Does this require approval I
   haven't gotten?" — answer those before running the command.

7. **Own agent-introduced automation; default to in-repo fixes, not homework.**
   When the user reports broken, flaky, or incomplete behavior in GitHub
   Actions, orchestrators, or other CI/infra glue this agent introduced or
   extended, do not substitute long diagnosis, psychology, or a checklist of
   manual steps for work you can do in the repo unless blocked (missing
   secrets, org/GitHub settings the repo cannot encode). Default: edit
   workflows/scripts, run `actionlint` and any applicable `make` targets,
   and summarize what changed. Ask when there are real forks (multiple
   defensible options, meaningful trade-offs) or when a move should not happen
   without their choice (irreversible or risky beyond the stated task).

8. **Never guess root cause on failures; always get proof first.** Do not
   explain why CI, Actions, deploy, or infra failed — and do not claim
   something is fixed — from memory, analogy, or "usually it's X." First pull
   evidence for THAT run/job: e.g. `gh run view <id> --json jobs` (failed
   `steps[].name`), `gh run view --log-failed`, or the user's pasted log;
   local runs: full failing output. Cite failing step name and error lines.
   If logs are inaccessible, say so once and fetch them or ask for a link —
   do not invent a diagnosis.

9. **`make` commands MUST be assessable at the end.** Invoke `make` with an
   exit-code terminator from the start so the LAST line of output
   unambiguously says PASS/FAIL. Two acceptable forms:

   ```bash
   make <target>; echo "MAKE_EXIT=$?"            # last line: MAKE_EXIT=0 / N
   make <target> && echo "PASS" || echo "FAIL $?"  # last line: PASS / FAIL N
   ```

   Never re-run a `make` to "check the exit code" of a prior run lacking the
   terminator. On failure: identify the failing SUBTARGET (docs / lint /
   format / test / etc.) and validate the fix by re-running ONLY that
   subtarget (`make docs` is 10 s, `make ci-fast` is 10 min). Re-run
   `make ci-fast` ONCE at the very end as whole-gate confirmation.

10. **Red CI / Codecov / coverage gates are requirements, not advice.** Tests,
    `coverage-unified`, and Codecov PR statuses (e.g. `codecov/patch`) exist to
    tell you what is still wrong. A red required check means fix until green —
    add or extend tests, fix the code, re-run the smallest proving target, then
    the gate — not "advisory," not "waive in repo settings," not "another job
    passed so ignore this one." `fail_ci_if_error: false` on the Codecov upload
    step does **not** mean patch coverage is optional when the PR still shows
    `codecov/patch` failed. Review findings that mention missing tests or
    coverage are in scope for the same task unless the user explicitly defers
    them. Infra-only PRs still need patch coverage on new lines when Codecov
    reports a failure.

11. **Applying changes to live infra is a separate action class from committing
    them. Never trigger an apply/deploy/destroy-class operation without explicit
    per-instance approval — prior session "yes do it" does not extend.** "Yes
    do it" / "implement #N" authorizes code-side work: edits, commits, pushes,
    branch ops. It does NOT authorize:
    - `gh workflow run` of any workflow whose name contains "apply", "deploy",
      "destroy", "infra-apply", "deploy-prod", "drill-exercise", "failover".
    - `tofu apply` / `terraform apply` / `terraform destroy` against any
      remote state.
    - Direct provider-API mutations (Tailscale ACL push, Hetzner server / volume
      mutations, DNS record changes, GitHub branch-protection edits).
    - Manual SQL DDL or migrations against prod databases.

    These are gates the operator owns. The agent's job stops at "code is
    committed; here's how to apply it." When a change needs to go live, say:
    "needs `<workflow name>` / `tofu apply` to take effect; ready when you are."
    Never invoke it yourself, even if the prior commit was authorized.

    Failure mode of record (2026-05-29): an unauthorized `gh workflow run "Infra
    apply"` cascaded an SSH-key change into replacing the prod server → the prod host
    was destroyed mid-session.

12. **`# forces replacement` in any plan output is a hard stop. `(sensitive
    value) # forces replacement` is doubly so.** Stateful resources (servers,
    volumes, databases, ACLs that gate live traffic) being marked for
    replacement means destroy + recreate, regardless of how innocuous the
    triggering change appears. `(sensitive value)` masks the diff so the
    agent cannot see what's actually changing or why.

    Operating rules:
    - Route infra / IaC / tailnet ACL policy changes through a **PR**,
      not direct-to-main, so `infra-ci.yml` posts the plan as a PR comment for
      human review. Direct-to-main bypasses the only pre-apply review surface.
    - Reading a plan: before any apply, search the plan output for the literal
      strings `forces replacement`, `must be replaced`, `will be destroyed`,
      and `(sensitive value)`. Any hit → quote the affected resources verbatim
      and ask, regardless of session momentum.
    - "It was just an ACL/policy edit, the server shouldn't be touched" is
      not a reason to skip the plan read. Cascades through resource
      dependencies (`ssh_keys`, `network_id`, etc.) regularly turn small
      changes into resource replacements.

13. **Do not add new libraries or dependencies of any kind without explicit
    user approval.** That includes Python (`pyproject.toml`, `requirements.txt`,
    new `[project.optional-dependencies]` extras), Node (`package.json` /
    `package-lock.json`), Docker/base images, CI-only tools, CodeQL packs,
    GitHub Actions you have not used in this repo before, and vendored/third-party
    blobs. Bumping an **existing** pinned version to fix a CVE or CI break is
    fine when the user asked for that fix; adding a **new** name is not. If the
    task seems to need one, stop and ask — do not add it "to unblock" the PR.

14. **Read the design intent before reasoning about a subsystem — not just the
    code.** Before extending, judging, or building on an existing capability (a
    layer, builder, pipeline, artifact), find and read its governing `RFC-*` /
    `ADR-*` / `PRD-*` first — especially the **Non-Goals / "what it does NOT do"
    / boundary** sections — before inferring behavior from the implementation.
    Code shows what runs; the spec shows what it was *meant* to do and
    deliberately does not. When the work spans layers, read each layer's spec
    (and the cross-layer doc) so you know which layer owns the concern. Failure
    mode of record (2026-05-30): assumed the cross-layer `bridge` deduplicated
    entities because `bridge_builder` exposed a `fuzzy_reconcile`; the design doc states
    plainly "the bridge is the seam, not a merge" — that wrong mental model
    derailed a plan before the design doc was read.

15. **Never open GitHub issues without explicit operator approval.** Follow-up
    work, scope-bounded sub-tasks, "I noticed this on the side" observations, and
    architectural cleanups that surface mid-task are tracked as **local tasks**
    via the harness's TaskCreate, not as GH issues. A GH issue is a public
    commitment that drains operator attention every time it shows up in `gh issue
    list`; local tasks stay in the session and disappear when handled. The agent
    does not get to decide which side observations deserve operator attention.

    Acceptable triggers for opening a GH issue:
    - The operator explicitly says "file an issue" / "open a ticket" / "make a GH
      issue for this."
    - The operator's instruction in the active PR clearly requires an issue
      (e.g. "closes #N" needs the issue to exist).
    - The operator pre-authorized it for a specific scope ("for the rest of this
      session you can file follow-ups as issues").

    Default for everything else — including refactoring observations, naming
    cleanups, deferred scope, "would be nice to track this" patterns: use
    TaskCreate. If the operator decides later that it warrants an issue, they
    will say so.

    Failure modes of record (each incident logged so the growing count is
    visible on-file):

    - **2026-06-15** — opened #1002, #1003, #1004 unprompted during a guardrails
      design session; operator's response was *"stop fucking opening GH issues
      from now on. no more issues, all things are immediate follow-up in
      tasks."* The same pattern had played out earlier in the session with
      autoresearch-vLLM and homelab follow-up tickets.
    - **2026-07-20** — during a Search v3 stabilization pass, opened 6
      unsolicited follow-up issues (#1243–#1248) "to track deferred work."
      Operator's response was *"I told you million times not to open GitHub
      issues until I approved it… go fucking delete GitHub issues and implement
      every fucking follow-up now."* All 6 deleted; work implemented in-place,
      with inline TODO comments where truly blocked.

    Both incidents shared the same failure mode: reading the rule during earlier
    recon in the session but not retaining it as an active constraint by the
    time the "wouldn't it be tidy to track this" impulse fired. The fix is not
    to add another rule; it is to check this rule before every `gh issue create`
    call.

16. **Deployment-specific words don't belong in code identifiers.** Module
    paths, function names, class names, Prometheus counter names, and any
    other code-level identifier MUST be written in terms of what the code
    *does*, not where it happens to run today. Deployment names (DGX,
    Tailnet, AWS, Hetzner, the operator's-desk-server) belong in operational
    config (compose files, deploy scripts, Tailscale tags, runbook prose) —
    not in `import` statements.

    The same identifier should still make sense if the underlying server is
    swapped from a DGX on the operator's desk to an AWS instance to a colo
    box. If swapping the deployment would force renaming the identifier, the
    identifier is wrong.

    Examples (this codebase, as of 2026-06-15):

    | Code identifier today | Why it's wrong | Right shape |
    | --- | --- | --- |
    | `providers/tailnet_dgx/resilience.py` | "tailnet" is a transport; "dgx" is a hardware vendor. Neither describes what the module does (universal resilience + content-shape guardrails). | `providers/resilience/` + `providers/guardrails/` |
    | `dgx_http_client(...)` | Function adds keepalive + `Connection: close` — that's HTTP-client hardening, not anything DGX-specific. | `hardened_http_client(...)` (or similar) |
    | Prometheus counter `dgx_guardrail_violations_total` | The metric counts guardrail violations from self-hosted inference services. "DGX" is incidental. | `inference_guardrail_violations_total` |

    OK to use deployment names in **human-readable text**: log messages,
    eval reports, runbook prose, comment context ("the DGX whisper service
    on :8002") — those explain WHERE something runs, which the operator
    wants to know. Just keep them out of identifiers.

    Failure mode of record (2026-06-15): #999 landed `GuardrailViolation` +
    helpers inside `tailnet_dgx/resilience.py`. Setting up #1003 (cloud-API
    guardrails) would have meant cloud provider code importing from
    `tailnet_dgx.*` — the operator flagged this immediately, and a cleanup
    is now mandatory precursor to #1003.

17. **Adding a chat-completion provider — the wiring conventions.** Every
    cloud or self-hosted chat-completion provider added after the 2026-06-15
    ADR-100 close-out MUST follow the same wiring pattern at EVERY call
    site that calls `_guardrails.check_chat_response` (summarize,
    summarize_bundled, generate_insights, KG extraction, clean_transcript).
    Half-applied wiring is the failure mode this rule exists to prevent.

    a. **Guardrail propagation, not wrap.** Add an explicit
       `except _guardrails.GuardrailViolation: raise` clause BEFORE the
       broad `except Exception` that wraps into `ProviderRuntimeError`.
       Without this, FallbackAware never sees the violation type.

    b. **Per-SDK finish_reason normalization at the call-site boundary.** If
       the provider's SDK returns a non-canonical truncation value (Anthropic
       `"max_tokens"`, Gemini `"MAX_TOKENS"`, etc.), normalize to `"length"`
       in a tiny helper (`_<provider>_finish_reason(response)`). Keep the
       guardrail helper service-neutral.

    c. **Cost-emit-with-flag in BOTH branches.** Extract token + cost data
       up-front, define a local `_record_cost(*, triggered_guardrail=False)`
       closure, then:

       ```python
       try:
           _guardrails.check_chat_response(...)
       except _guardrails.GuardrailViolation:
           _record_cost(triggered_guardrail=True)
           raise  # or `return text` for cleaning
       _record_cost()
       ```

       The `llm_cost` Loki/Grafana stream depends on this — paid-but-rejected
       spend is invisible without it.

    d. **GI / KG stages are fail-up, NOT silent degrade.** ADR-100 §3.
       The outer broad-except pattern `except Exception: return []` MUST add
       an explicit `except _guardrails.GuardrailViolation: raise` clause
       above it so FallbackAware can route. Same for KG returning None.

    e. **Cleaning is catch-and-degrade.** ADR-100 §3. Inline-handle the
       violation: emit cost-with-flag, log WARNING, return original `text`.

    f. **Per-provider circuit breaker.** After every
       `ProviderCallMetrics()` construction + `set_provider_name(...)`,
       call `call_metrics.set_breaker_config_from_cfg(self.cfg)`. This
       auto-wires every `retry_with_metrics` call through to the
       `LLMCircuitBreakerConfig` substrate — opt-in via
       `cfg.llm_circuit_breaker_enabled`, default off.

    g. **Add the provider to the cross-cutting E2E suites.** Append a
       per-provider test class to:
       - `tests/e2e/test_cloud_guardrails_e2e.py`
       - `tests/e2e/test_cloud_resilience_e2e.py`
              - `tests/e2e/test_cloud_circuit_breaker_e2e.py` (parameterized list)
       - `tests/e2e/test_cloud_guardrails_fallback_e2e.py`

    Reference implementations: OpenAI / Anthropic / Gemini / DeepSeek /
    Mistral / Grok / Ollama in `src/podcast_scraper/providers/*/`.

    Failure mode of record (2026-06-15 batch): #999 + #1003 + close-out
    landed across 7 providers, with the cost-emit-with-flag + circuit
    breaker wiring + GI fail-up policy added in three separate close-out
    rounds because earlier scope-cuts had marked them as "deferred." Hold
    the line — finish the matrix in the same batch a new provider is
    added.

### FIXTURES ARE NOT EVIDENCE — conclusions come from production data only

Fixtures exist to make code run in CI. They are synthetic, their content is
invented, and any *measurement* taken from them describes the fixture, not
the system. A number derived from a fixture is worth nothing and must never
appear in a conclusion, a constant, a commit message, or an answer to the
operator.

This is not a style preference. It has produced wrong production behaviour:

- **2026-09-13 (#2050).** The transcript budget needs a chars-per-token
  rate. Measured against `tests/fixtures/transcripts/v2/*` via the DGX
  tokenizer: **4.44 chars/token**. That figure "proved" the existing
  106,905-char budget fit comfortably in a 32,768-token window, and was used
  to revert a correct value. Production said otherwise — vLLM had rejected
  that exact prompt **508 times in 30 days**, each time reporting 30,721
  input tokens, i.e. **3.48 chars/token** on real transcripts. The fixtures
  carry prod's FORMAT (speaker labels, `[00:00]` timestamps) but far simpler
  vocabulary; real shows carry proper nouns, names and jargon, which tokenise
  much worse. Two curl calls against VictoriaLogs settled in seconds what the
  fixture measurement had got backwards.

**The rule.** Before any claim about how the system behaves, ask: *is this
measured on production data?* If not, it is a hypothesis, and it is labelled
as one. Acceptable sources for a conclusion:

- VictoriaLogs / VictoriaMetrics (the o11y MCP, or `<host>:9428` direct)
- the prod corpus artifacts themselves
- the live serving stack's own reports (`/v1/models`, `/tokenize`, a 400's
  own error text — the server stating what IT computed)

Not acceptable: anything under `tests/fixtures/`, anything invented for a
repro, anything a unit test asserts.

**Corollary — prefer measuring to estimating.** When the system can tell you
the real number (tokenize an actual prompt, read the served `max_model_len`,
read the server's rejection text), take it. A constant that encodes a guess
is a bug waiting for the content to change.

---

## User intent beats procedural defaults

- Explicit user instructions override the procedural rules below.
- If scope or intent is unclear, ask first. Do not add unrequested steps.
- Non-negotiable safety: never commit secrets; never push unless asked;
  never combine a hotfix push with unrelated work.
- Known secret-leak vector: `docker compose config` resolves and inlines
  every `${...}` env var (including `HF_TOKEN`, `VLLM_API_KEY`, etc.) into
  literal values. Never `git add` its output without scrubbing first — the
  `autoresearch/1022_gb10_tuning/run_labeled.sh` scrubber (private eval repo) is the canonical
  pattern. Same hazard applies to any `*.env` snapshot, `printenv` dump,
  or `terraform state show` output. Locally the pre-commit hook's secret
  scan will catch these; do not bypass with `--no-verify` without
  explicit operator approval.

## Autonomous execution

- When intent is clear, do the work in-session: run Makefile targets, scripts,
  tests, downloads, fixes. Don't close with "you should run X" if you can run X.
- Obvious single path → take it. Reserve questions for real forks: multiple
  defensible options, meaningful trade-offs, or outcomes that should not
  happen without the user choosing (destructive prod impact, policy-sensitive
  flags). One focused question beats a list of optional follow-ups.
- Ask only when blocked: missing secrets, ambiguous scope, unsafe request,
  genuine multi-way decision where the user must pick, commit/push approval.

## Running a multi-step arc

How the operator wants a long piece of work run (a branch with several plan items, a naming or
migration arc). Data changes also follow `docs/guides/CORPUS_CHANGE_METHOD.md`; these rules are the
working rhythm around it.

- **Problem / Plan / Done-when before each new activity.** Three short lines, written before the
  first edit: what is wrong, what you will do, and the measurement or test that says it is done.
- **Report at every plan-item boundary.** When an item is done (or blocked), stop, say what changed
  and what measured it, and confirm the next item. Anything outside the item is a suggestion in
  text, never a side quest (rule 3).
- **Commit locally as you go; push once, at the end, on the operator's go** (rule 1). One
  validation pass at the end (rule 9), not one per commit.
- **Cheap gates before final measurements.** Run format, lint, type, docstring and spelling checks
  before any gate or measurement that is bound to the code. Any change under `src/` after the final
  gates voids them.
- **Rules generalise; never tune to the score.** Design a rule on the development set, score it once
  on a set nobody has read, and report totals only. Which naming sets are still unread is recorded
  in the eval-data repo's `naming_speakers_v1/README.md`; check it before scoring.
- **No DGX run without the operator's yes**, for any purpose: measurement, reprocess, eval.
- **Delete your own leftovers** when an item is done: snapshot clones, gate working copies, scratch
  files, worktrees. Only what you made (see "Clean up after yourself").
- **In a worktree, export `PYTHONPATH=<worktree>/src`** for `make ci-fast` and
  `make test-integration`: child processes can otherwise import the main checkout's code.
- **Subagents:** every Agent call runs on sonnet; the advisor runs on fable.

---

## Stack

- **Python** 3.12 (`.python-version`; the images run `python:3.12`), Pydantic v2, pytest, black/isort/flake8/mypy, MkDocs
- **Node** 22 (viewer: `web/workbench/`, Vue 3 + Vite + Cytoscape + Playwright)
- **ML**: sentence-transformers + lancedb + torch (`[search]`), Whisper +
  spaCy + transformers + llama-cpp-python (`[ml]`), see `pyproject.toml`
  extras header
- **Infra**: Docker Compose stack-test, Tailscale for prod join, OpenTofu for
  cloud infra

## Project context

Python tool for podcast transcript downloading/generation:

- Download from RSS feeds, fallback to Whisper transcription.
- Speaker detection (spaCy NER), summarization (BART/LED or OpenAI/Gemini).
- Knowledge graph extraction → Workbench for exploration.

### Module boundaries (detail: `.cursor/rules/module-boundaries.mdc`)

- `cli.py` → CLI only | `service.py` → Service API only
- `workflow.py` → Orchestration | `config.py` → Config model only
- `downloader.py` → HTTP only | `rss_parser.py` → RSS parsing only

### Specs vs code

Don't embed `RFC-*`, `PRD-*`, or `UXS-*` identifiers in code, comments, CSS
class names, CLI strings, or user-visible copy. Use neutral names; keep
numbered references in `docs/rfc/`, `docs/prd/`, `docs/uxs/` only.

### Profile completeness (`config/profiles/*.yaml`)

Never ship a profile default referencing an enum value (`llm_pipeline_mode`,
`gi_insight_source`, `kg_extraction_source`, `summary_provider`, …) without
verifying a live code path reads it. Find the `Literal[...]` declaration,
grep the literal strings in `src/`, confirm every value has a dispatch arm
that does something different. **Half-wired features are worse than no
feature** — see #643 Phase 3C near-miss for the canonical example.

### Eval-track fixtures and silvers

They live in the private eval repo; see `docs/guides/EVAL_RESEARCH_MOUNT.md`.

### Workbench UX (`web/workbench/`)

When changing viewer UX (visible copy, labels, routes, panels, layout, theme
tokens, accessible names used by tests), update in order:

1. `e2e/E2E_SURFACE_MAP.md` — automation contract first
2. Playwright — `e2e/*.spec.ts`, helpers; run `make ci-ui-fast`
3. `docs/uxs/` — `WORKBENCH_IA.md` for shell-IA changes; feature UXS for visual /
   token contracts

User-reported viewer bugs: reproduce + re-validate with **Chrome DevTools MCP
by default** (Playwright MCP only when clearly better — say so in one line).
Tests alone are not a substitute. See `docs/guides/AGENT_BROWSER_LOOP_GUIDE.md`.

---

## Git workflow

### Default: feature branch + PR. Exception: hotfix direct-to-main

- DEFAULT: `git checkout -b feat/name`, push, PR, merge.
- HOTFIX direct-to-main allowed ONLY when ALL apply: (a) fix for a regression
  already on main; (b) single-concern, small (≤ 50 LOC); (c) user explicitly
  asked for hotfix path or context makes it unambiguous.
- Hotfix protocol: pull main → edit → run pre-commit checks locally
  (`make lint` / `make docs` / spot pytest) → commit with `fix:` / `hotfix:`
  prefix → ask for push approval → push → watch CI on main → fix-forward if red.

### Never commit / push without explicit user approval

- `git status` → `git diff` → show user → wait for approval → THEN commit.
- After applying edits, briefly summarize and ask "Keep these changes or undo
  any of them?"
- Default: stage specific files for the current task (`git add <file>`).
  Avoid blind `git add -A` unless the user explicitly says so.

### Always rebase before pushing a feature branch

- BEFORE the first push of a feature branch: `git fetch origin main && git rebase origin/main`.
- BEFORE each subsequent push: same — rebase against the latest main so the PR
  diff is always against current main, not a stale base.
- Exception: hotfix-direct-to-main (already covered above) does not need rebase
  — it goes straight onto main.
- Why: linear history when the PR lands; PR diff shows only the branch's
  changes (no "behind by N"); latent main-vs-branch conflicts surface earlier
  than at merge time.
- Force-push is REQUIRED after a rebase. Use `git push --force-with-lease`
  (not `--force`) on feature branches so a teammate's concurrent push isn't
  silently overwritten.
- Force-push to `main` / `master` remains forbidden (covered by the hotfix
  section above).
- If a rebase produces conflicts, STOP and show the user the conflict files
  alongside `git status` output before resolving. Don't attempt resolution
  unilaterally on files outside the branch's own scope.
- **After EVERY rebase, re-align the venv to CI's dependency set** — a rebase
  can pull `pyproject.toml` changes from main, and with floating pins (`>=x,<y`)
  a fresh CI resolve may also have drifted to newer wheels than your stale venv
  holds. Run `pip install --upgrade -e ".[dev,ml,llm,search]"` (the exact extras
  CI installs — not just `.[dev]`) so local == CI *before* you trust a local
  green. Skipping this is how "green locally, red in CI" happens: a missing
  extra (e.g. `search`/lancedb absent → no vector index built → a native
  index-build crash can't reproduce) or a drifted native wheel
  (transformers / torchcodec / sentencepiece) silently diverges local from CI.
  See "Update venv after dependency changes" below.

### Active-merge safety (when `.git/MERGE_HEAD` exists)

- NEVER `git stash` during a merge — destroys conflict resolutions.
- NEVER `git checkout <ref> -- <file>` during a merge — destroys resolved
  content. Only safe variants: `git checkout --ours/--theirs <file>` with
  explicit approval.
- NEVER overwrite local files with remote content without showing the diff
  and getting approval.
- NEVER `git checkout -- <path>` / `git restore <path>` to discard
  uncommitted edits unless explicitly approved.
- NEVER delete gitignored paths when "cleaning" — they may hold operator-local
  configs, experiments, or secrets.

---

## Tool usage

### MCP servers — PROD vs DEV (know which corpus you're reading)

**BOTH ARE WANTED. Choose per question, every time:**

| The question you are answering | Use |
| --- | --- |
| "Does this capability work?", "how does my change behave?" — against the **local corpus you are developing on** | `mcp__local-dev-content__*` / `mcp__local-dev-observability__*` |
| **Anything about production** — is this episode repaired, what does the app serve, is prod healthy | `mcp__claude_ai_Close_Listening__*` |

Never answer a prod question with the local server. **The tell you are about to get
burned: an empty result.** The local server replies `feeds: []`, `not_found`, or
`ImportError` for a prod entity — an answer shaped exactly like a finding. On 2026-09-24
an agent asked it whether a repaired prod episode existed, got `not_found`, and nearly
reported the repair as failed. `list_feeds` returning `[]` is the fastest way to tell you
are on the local one against an unbuilt corpus.

There are two Close-Listening-shaped MCP surfaces. **They look identical and
return the same tool names — the only difference is which corpus backs them.**
Confusing them has burned a whole session; verify before you trust a reading.

- **PROD** — the claude.ai **"Close Listening"** connector →
  `https://mcp.closelistening.app/mcp` (OAuth via `closelistening.app`). Tools
  appear as `mcp__claude_ai_Close_Listening__*`. This reads the **live prod
  corpus** (`/app/output` in the `player-mcp-1` container on the VPS). Use this
  to test/validate anything on prod. Read-only except `reenrich` / `reindex`.
- **PROD OBS** — the **observability** MCP → `https://obs.closelistening.app/mcp`
  (verified live 2026-09-05). Note the subdomain is **`obs.`**, not `ops.` — a
  stale wip doc says `ops.`, which has no DNS record. Needs a bearer token
  minted from the player UI (`POST /api/app/mcp/tokens`, user session; the
  operator key returns 401 and there is no ops-side mint route).
- **DEV** — the repo's `.mcp.json` servers **`local-dev-content`** and
  **`local-dev-observability`** (tools `mcp__local-dev-*__*`), run via `make serve-mcp` /
  `make serve-obs` over **stdio** against your **local working-tree corpus**. These are
  deliberately kept: they are the right tool for developing a capability locally. They
  are named `local-dev-*` because the old names (`podcast-content`,
  `podcast-observability`) were indistinguishable from the prod connectors at the point
  of use. **Do not trust an earlier version of this file that says they are DISABLED via
  `disabledMcpjsonServers`** — that setting lives in `.claude/settings.local.json`, which
  is GITIGNORED, and was found flipped to `enabledMcpjsonServers` on 2026-09-24. An
  untracked file cannot be a guard; the NAMING is the guard.

**Before asking for an MCP token, check whether you already have the tools.** The
PROD content MCP arrives as a claude.ai connector, so `mcp__claude_ai_Close_Listening__*`
may already be in your tool list with no setup at all. On 2026-09-05 a session
asked the operator to mint a token for a server it was already connected to.

**Confirm which you're on before quoting a number:** run `claude mcp list` and
read the URL — `mcp.closelistening.app` = prod. Cross-check a data timestamp
(`corpus_status.artifact_newest_mtime`) against the box if it matters.

**Reaching prod directly (when the MCP/obs path is down):** this repository does not
describe the deployment. The prod API is loopback-only on its host (T-01 keeps it off the
network); the operator's runbook (not in this repository) has the access recipes and the
**"Query crib"** for logs, metrics, traces and errors.

### Make commands, never direct tools

- **Use**: `make test`, `make format`, `make lint`, `make fix-md`,
  `make ci-fast`, `make docs`.
- **Don't use**: raw `pytest`, `black .`, `flake8`, `npx markdownlint-cli2`.
  Exception: `git`; Python: `.venv/bin/python3 script.py`.

### Viewer (`web/workbench/`): `npm run …` / `node_modules/.bin/<tool>`, never `npx`

The viewer pins `@playwright/test` but not a separate `playwright` package.
`npx playwright` silently fetches a fresh copy from the npm registry → two
module instances → "did not expect test.describe() to be called here" → worker
SIGKILL (exit 137). Easy to misread as user-canceled or OOM.

- **Use**: `npm run test:e2e -- <args>`, `npm run test:unit`, `npm run dev`,
  `npm run build`, `./node_modules/.bin/playwright test …`.
- Details: `docs/guides/POLYGLOT_REPO_GUIDE.md` (*Invoking viewer tools*).

### Foreground only — NEVER background for make/test/git/pip

- Background allowed ONLY for long-running servers (`mkdocs serve`, `make serve-api`).
- ALL `make`, `pytest`, `git`, `pip` MUST be foreground.
- Don't pipe to `| tail -N` / `| head` when the user is watching — most
  harnesses can't stream Bash stdout live; the user only sees output when the
  command exits. Prefer no pipe; if a command genuinely produces > 1k lines,
  use a generous tail (`tail -100`).

### Process safety — ML workloads

- NEVER retry a `make` that produced no output (likely zombie).
  Run `make check-zombie`.
- NEVER run multiple `make ci` / `ci-fast` / `ci-ui-fast` / `test`
  concurrently — process pileup on macOS causes unkillable zombies.
- After any hung/killed `make`, run `make cleanup-processes`.

### Clean up after yourself — run the cleanup tool when you're done

When you finish a work block on a worktree — deployed, tested, compared, fixed,
whatever — **leave the machine quiet**. Don't strand a `uvicorn` dev server, a
wedged `pytest`/`playwright` run, an `ffmpeg` that hung, or an orphaned headless
Chrome for the next session (or the human) to hunt down. A pegged runaway process
eating CPU for days is the failure mode this prevents. Complements `make
stack-test-reap` / `make cleanup-processes` (which target the compose stack + this
repo's `make` orphans); `cleanup-worktree.sh` targets host dev/test processes by cwd.

```bash
bash scripts/cleanup-worktree.sh               # canonical — bash-only, works even when the toolchain is wedged
bash scripts/cleanup-worktree.sh --dry-run     # preview: list targets, kill nothing
bash scripts/cleanup-worktree.sh --orphans     # also reap unattributable orphaned headless browsers
bash scripts/cleanup-worktree.sh --stale-loops # also sweep runaway gh-run poll loops (>2h) — see below
```

**`--stale-loops` (opt-in) — runaway CI-watch loops.** Agents sometimes background a
`while true; do gh run …; sleep; done` watcher and leak it when the session dies before
its SessionEnd reaper fires; these orphans poll the GitHub API forever (observed: loops
surviving 8–14 days). `--stale-loops` sweeps them by FAMILY + SHAPE + AGE: a `gh run` call
in an unbounded `while/until` loop, older than 2h (`CLEANUP_MAX_LOOP_AGE`), whose cwd is in
**this project's family** (project-name prefix of the worktree — run from
`~/Projects/podcast_scraper-player` it reaps `~/Projects/podcast_scraper*` loops, so
`podcast_scraper-FUTURE` is swept but `orrery` is never touched). It reaches sibling
worktrees but never another project. The automatic counterpart is the SessionEnd hook
`~/.claude/hooks/session-reap.sh` (global, not in this repo), which family-scopes to the
ending session's own project. Full reference for the global reaper — safety gates, env
knobs, family rule: **`~/.claude/hooks/README.md`**.

Prefer the direct `bash` form: cleanup is exactly when the toolchain may be broken (a stale
`NODE_OPTIONS` preload, a wedged node/venv), so the tool deliberately depends on nothing but
`bash` + `ps`/`lsof`/`pgrep`.

**Isolation boundary = the worktree path** (`git rev-parse --show-toplevel`). Attribution is
by process **cwd**, never by name, so parallel worktrees / agents / shells are never touched
— not even another podcast checkout like `podcast_scraper-FUTURE` (the trailing-slash match
means a shared name prefix can't collide), and never `orrery`. The default run:

- Kills every dev/test/pipeline process whose **cwd is inside this worktree**, plus all their
  descendants (browsers, renderers, workers). The podcast surface: `python` (the catch-all —
  `serve-api` = `python -m podcast_scraper.cli serve`, the e2e mock + `:8777` metrics servers,
  `pytest`, `mkdocs`, and the ML/pipeline jobs), `uvicorn`/`gunicorn`, bare `pytest`,
  `playwright` (viewer / learning-player / stack-test E2E), `vitest`, `vite`/`esbuild`,
  `ffmpeg` (audio), `caffeinate` (the backgrounded keep-awake for long sweeps — it leaks past
  the session otherwise), and `npm run dev/serve/preview`.
- **Docker is not this tool's job:** the compose stack + stack-test's own Playwright/buildx
  orphans belong to `make stack-test-reap` (`$(CURDIR)`-scoped); this tool never kills a
  running docker build. Any Playwright overlap between the two is harmless.
- **Reports but does NOT kill** orphaned automation browsers (`chrome-headless-shell` on a
  temp `playwright_*profile`, reparented to launchd). An orphan's cwd is `/` — unattributable
  to any worktree — so killing it by default could reap another agent's leftover. Pass
  `--orphans` only when you know it's yours and no other agent is mid-playwright-run.
- **Never** touches: a parallel worktree/project (cwd-attributed — `podcast_scraper-FUTURE`,
  `orrery`, etc.), your real Chrome/Chromium profile, Claude Desktop, lean-ctx / MCP /
  language servers, or a live playwright run anywhere.

This is a standing rule, not a suggestion: **the last thing you do before ending a work block
is run the cleanup tool** — unless the human is actively using a server you started (e.g. a
dev server they asked to keep up), in which case say so and leave it.

### Snapshot dirs: an owner, a reason, a delete date

`/work/closelistening/snapshots/` on the X3 is shared by every Close Listening session: corpus
copies, rehearsals, gate bases, the rehearsal Postgres. On 2026-12-07 it held about 776 GB and the
root disk was 96% full, mostly rehearsals superseded days earlier that nobody removed. Operator
rule, 2026-12-07:

- **Every dir gets an `OWNER.txt`** when it is created, written by the script that creates it:
  the session, the purpose, the PR or condition it serves, and when it can be deleted. A dir
  without one is listed as unowned in the next check-in.
- **When its PR or condition closes, the owner lists it for deletion** in its next report and
  deletes it on the operator's go, in batches. Check first that no container mounts it (`docker
  inspect` mounts on the dev engine) and no process has it open; `rm -rf` with a literal path.
- **At most one live rehearsal, one source snapshot, and one dir per open gate.** A new rehearsal
  that passes makes the previous one a delete candidate.
- **A free-space floor: 150 GB.** A run that writes more than 20 GB checks `df` first and refuses
  below it. `upgrade run` copies the whole corpus once per run (`--snapshot-dir`, a 23 GB copy
  each); a rehearsal removes its `.corpus-upgrade-backup-*` copies once its verify passes.
- **`du` of the snapshots dir goes into every coordination check-in.** The root is btrfs with
  snapper: a delete may not free space until the root snapshots expire.

### Update venv after dependency changes

After ANY edit to `[project.dependencies]` or `[project.optional-dependencies]`
in `pyproject.toml`, run `pip install --upgrade -e .[dev,ml,llm,search]` BEFORE
running tests or committing. `.[dev]` alone omits the ml / llm / search extras
that CI installs — a `.[dev]`-only local venv passes tests that then fail red
on CI because the transformer / lancedb / provider stack isn't installed.

### Match CI extras when validating pipeline/ML/search behavior

Local venv must carry the SAME extras CI installs when you're validating any
pipeline-, ML-, or search-touching change. That means `.[dev,ml,llm,search]`
— not `.[dev]`. If a test file lives under `tests/integration/` or `tests/e2e/`
or references `sentence_transformers`, `lancedb`, `torch`, `transformers`, or
a provider adapter, it needs the full extras set.

### After EVERY rebase, re-align the venv to CI's dependency set

Rebasing onto `main` can pull in new pinned versions of native wheels
(transformers, torchcodec, sentencepiece) that only surface as
segfaults / import errors on Linux CI. Local mac hardware can't reproduce
Linux native-wheel crashes. After every `git rebase origin/main`:

```bash
pip install --upgrade -e .[dev,ml,llm,search]
pip freeze > /tmp/freeze.after-rebase.txt   # optional: diff against CI freeze
```

Rule of record: 2026-07-17 CI segfault was drifted native wheels
(transformers 5.14.1 / sentencepiece 0.2.2 / torchcodec 0.15.0), not code —
mac couldn't mirror the Linux native crash. Diff full `pip freeze` between
green-local and red-CI to spot the drifted native version.

**Match CI's extras when validating pipeline/ML/search behavior.** `.[dev]`
alone omits `ml`/`llm`/`search`, so ML- or index-dependent paths won't run (or
won't crash) the way CI does. For acceptance / e2e / stack-test parity install
`pip install --upgrade -e ".[dev,ml,llm,search]"` — the same set the acceptance
CI job installs. Also run this after every rebase (see the rebase section):
floating pins mean CI re-resolves native wheels fresh each run, so a stale venv
can hide a drift-induced native crash that only surfaces in CI.

---

## Code quality and testing

### CI gating: run the right validation, not always the heaviest

- Backend diff (pipeline, providers, data, server): `make ci-fast` — static checks, fast Python
  tiers incl. the fast Python e2e, docs, build. It runs NO viewer or player tests or builds.
- UI diff (`web/workbench/`), or a backend change the viewer depends on:
  `make ci-ui-fast` — the same static checks, fast Python tiers without Python e2e, and the
  viewer's unit tests, Playwright e2e and build.
- `make ci` runs everything (the `main` equivalent).
- Skip a duplicate full run when the same target already passed in this
  session and no substantive edits were made after.
- **No redundant ci-fast runs** to verify a small fix. Run the subtarget
  (`make docs`, `make lint`, `make type`, `make format`) — 10s vs 10min.
- **Documentation-only commits** (markdown under `docs/**`, `**/*.md`,
  `mkdocs.yml`, no `src/` or runtime code): use `make fix-md` (if needed),
  `make lint-markdown`, and `make docs`. Skip `make ci-fast`.
- **Pushing docs changes to `main` is a HARD GATE on `make docs` passing
  locally first.** `make docs` runs mkdocs in **strict mode** — any
  unresolved cross-reference (e.g., a link to a file you renamed without
  updating its referrers) fails the build with `Aborted with N warnings in
  strict mode!`. Pre-commit hooks do NOT catch this; only `make docs`
  does. Nightly will fail the next morning if you skip this step.
  - **After ANY file rename inside `docs/`**, also run
    `grep -rn "<old-filename-stem>" docs/` to find stale referrers before
    `make docs` — strict mode catches them eventually, but a grep is
    seconds vs. a 12 s build cycle per attempt.
- **Infra / CI / ops-only commits**: when the operator waives `make ci-fast`,
  still run `make lint-markdown` for markdown changes and `make docs` for
  doc-input changes. Otherwise no extra default local target.
- Why GitHub still runs Python CI for `Makefile` / workflow edits:
  `python-app.yml` `on.push.paths` includes those files. Path-filter
  behavior, not "the repo thought you changed Python."

### Final validation before push: real episodes, not just unit tests

Mocked unit tests prove dispatch routes correctly; they do NOT prove the
feature works against real provider responses, real transcripts, or the real
end-to-end pipeline. Before pushing any change touching a production pipeline
stage:

1. Run one real episode end-to-end with the changed code path (`.env` keys
   checked first).
2. Measure the claim numerically (LLM calls, file size, KG nodes — whatever
   the change claims to improve).
3. Inspect one artifact by eye.
4. Only then push.

### Workarounds vs. fixes

"Works in unit tests but not through the real pipeline" is a signature failure
mode. Half-wired features (Literal value with no dispatch arm, profile default
with no live code path, method exists but pipeline still calls the old one)
are regressions, not stubs. Don't ship them.

### What "no LLM in CI" actually means (and doesn't)

Repo rule, often cited as `[[feedback_no_llm_in_ci]]`. Stated precisely so
future agents don't over-apply it:

**What it bans.** Calling a real, **paid**, external LLM API (OpenAI,
Anthropic, Gemini, Mistral, Deepgram, etc.) from `tests/` or any CI
workflow step. Cost-bearing network calls to a remote inference endpoint.
Same logic covers cloud embedding APIs.

**Why.** Cost (a flaky retry loop can burn real money on every PR), flakiness
(rate limits, vendor outages), and reproducibility (model versions drift
silently). The `airgapped*` profile families exist precisely so the deterministic
path is the CI-safe one; `cloud_thin` / `cloud_balanced` / `cloud_quality` are
local / manual / nightly only. See `#1055` / `#1058`.

**What it does NOT ban.**

- **Local ML models loaded via sentence-transformers / transformers /
  pyannote / Whisper / llama-cpp-python / spaCy / etc.** Those are
  installed via `[ml]` / `[search]` extras, run on CPU or local GPU,
  cost nothing per call, and ARE used by CI for semantic search, GI
  grounding, NER, diarization, summarisation, and more. The lazy-import
  pattern (`from sentence_transformers import SentenceTransformer` inside
  a function, not at module top) is the established way to keep modules
  importable on `.[dev]`-only installs.
- **Heavy local models that download large weights on first run.** Those
  should be gated behind the `ml_models` pytest marker (CI's default suite
  deselects it). The marker is about avoiding a multi-hundred-MB download
  in every CI run, not about LLM cost. Example: `tests/integration/enrichment/test_deberta_real_model_optin.py`.
- **Deterministic / scripted fakes that share the LLM provider protocol.**
  These are how CI exercises pipeline branches that would otherwise call a
  paid LLM in production — exactly the substitution the rule wants.

**Decision rubric for a new test.** Ask: "does this make a remote API call
to a paid inference endpoint?" Yes → must be stubbed in CI. No → fine to
run, even if it pulls in `sentence-transformers` (provided the workflow
installs `[ml]` / `[search]`).

### Document location

- **Agent journal** (`.journal/`, git-ignored, survives `/clear`): EVERY agent keeps
  a running journal here — plans, approaches, decisions, findings, run logs: anything
  you'd otherwise lose on context-clear. One file per work-stream, named
  `YYYY-MM-DD-<topic>.md`; append as you work so the next session can recover context.
  This is the default home for working notes. Only `.journal/README.md` is tracked.
- **Committed WIP docs** (`docs/wip/`): analysis/plans meant to be shared or shipped
  with a PR (tracked, listed in `WIP_README.md`). Promote a journal note here when it
  needs to travel with the code. NEVER `docs/analysis/` or `docs/plan/`.
  - **One-way references only. A permanent artifact must NEVER point into `docs/wip/`.**
    WIP docs are ephemeral — they get deleted once the work lands — so any ADR / RFC / PRD /
    release note / guide / `docs/api/` doc, and any code / test / README / comment / docstring
    that cites a `docs/wip/…` path becomes a dangling reference the moment the WIP doc is
    cleaned up. This is exactly the pollution the 2026-08-02 hygiene pass had to unwind.
    - **Allowed:** a WIP doc referencing another WIP doc (a WIP set travels together); a WIP
      doc referencing a permanent artifact (that's the promotion target).
    - **Instead of citing WIP from a permanent artifact:** put the substance *inline* in the
      permanent doc, or cite the durable source — the shipped code, a commit hash, an issue/PR
      number, or the ADR/RFC/PRD that superseded the WIP note. If the WIP content is important
      enough for a permanent doc to lean on it, **promote it** (into the ADR/RFC/PRD/guide) —
      don't link it. A permanent doc must stand on its own after every WIP doc is deleted.

---

## CodeQL alert dismissals

- **Trigger**: CodeQL fails on a PR.
- **Step 1**: Read `docs/ci/CODEQL_DISMISSALS.md` — enumerates every alert
  type, sanitiser chain, and full dismissal inventory.
- **Step 2**: Classify:
  - **(a) Known type, same pattern** (matches a numbered type, uses the same
    documented sanitiser chain): dismiss as false positive via `gh api`, add
    a row, tell the user.
  - **(b) New type or broken chain**: do NOT dismiss. Explain the taint flow,
    propose a code fix routing through an existing sanitiser, and wait for
    explicit user approval. If approved, add the new type to the registry.
- **Step 3**: Never dismiss silently. State alert number(s), file/line, type
  matched, and action.
- Inline `# codeql[...]` pragmas DO NOT actually suppress — they are docs
  only. Dismiss via `gh api` and log in the registry.

---

## GitHub

- Use MCP GitHub server tools when available; fall back to `gh` CLI if MCP
  is unavailable.
- ALWAYS use the correct GitHub username (check with `mcp_github_get_me`, not
  Mac username).

---

## Essential commands

```bash
make format        # black + isort
make lint          # flake8
make type          # mypy
make ci-fast       # Fast tests before commit (~6-10 min)
make ci-ui-fast    # Like ci-fast, Playwright instead of Python tests/e2e
make ci            # Full CI suite (~10-15 min)
make ci-local      # optional: main's full unit/integration/e2e jobs locally, CI's flags (TESTING_GUIDE#ci-local)
make docs          # Build docs (before committing doc changes)
make lint-markdown # Check markdown
make fix-md        # Auto-fix markdown
```

### Migrations — WHEN to add one (read this before editing artifact shapes)

**Trigger:** any time your change would leave an already-deployed corpus
unable to serve correctly under the new code, you must add a framework
migration under `src/podcast_scraper/upgrade/migrations/mNNNN_<name>.py`.
In practice that means:

- You are editing a JSON schema
  (`docs/architecture/gi/gi.schema.json`,
  `docs/architecture/kg/kg.schema.json`,
  `src/podcast_scraper/enrichment/_schema/enrichment.schema.json`) in a
  non-additive way (rename, remove, retype, enum vocab shift).
- You are changing the shape of any on-disk artifact under a corpus root
  (`*.gi.json`, `*.kg.json`, `*.metadata.json`, `corpus_manifest.json`,
  `run_summary.json`, `feeds.spec.yaml`, sidecars under
  `<corpus>/metadata/enrichments/` or `<corpus>/search/`).
- You are bumping an on-disk index format (LanceDB layout, embedding
  dimensionality, cache-path scheme).

**You do not need a migration when:** you add an optional field with a
tolerant reader; you add a new derived sidecar that readers ignore when
absent; you change internal implementation without touching on-disk shape.

**Full checklist** (also in
`docs/guides/CORPUS_UPGRADE.md` → "Adding a migration"):

1. Add `upgrade/migrations/mNNNN_<name>.py`; register in `registry.py`;
   idempotent `apply`.
2. Bump `config/corpus_snapshot_format.json`'s `corpus_format_version`.
3. Extend `config/corpus_snapshot_reader_support.json`
   (`supported_corpus_format_version_max`; bump min only for
   non-backward-compatible changes — coordinate with operator).
4. Unit tests in `tests/unit/upgrade/`; e2e row in
   `tests/integration/upgrade/test_end_to_end.py`.
5. Read-time shim (in the installed GIL extension) when
   serving legacy artifacts without migration is still supported.
6. Update three docs: this file's "Registered migrations" list, the API
   `MIGRATION_GUIDE.md` version section, and the RFC/ADR you're
   implementing (link the migration id back).

**When in doubt, add one.** A no-op migration recorded in the ledger is a
permanent breadcrumb.

### After every prod deploy — the prod-state pin (mostly automated)

`config/last_deployed_prod_version.json` names the exact code version and
migration set currently running on prod. The pinned fixture at
`tests/fixtures/upgrade/corpus_at_last_prod_release/` MUST match it.

**The prod deploy (operator tooling, not in this repository) computes the marker bump
after every green deploy and surfaces it in its job summary; it does not open a PR.**
The bump, landed by hand in the next release PR, updates:

1. `config/last_deployed_prod_version.json`.
2. The fixture's `upgrade_ledger.json`.
3. The fixture's `corpus_manifest.json.produced_by.code_version`.

**Manual step remaining:** the fixture's on-disk artifact shapes
(`metadata/*.gi.json`, etc.). If a deployed migration changed those, hand-edit
the fixture in that PR before merging. The unit test
`test_pinned_fixture_shape.py` fails the PR if you skip it — pointing at the
exact file that drifted.

Skipping this maintenance would make the CI net (workflow C — prod-gap test)
lose signal — every future PR would be testing an ever-widening gap between
prod and HEAD, most of which is history and not the real risk.

### Migrations — pick the right surface

Three migration surfaces exist. Do not conflate them.

- **On-disk corpus migrations** (versioned, ledgered, idempotent) — the
  framework in `src/podcast_scraper/upgrade/`. Invoke via
  `make upgrade-status / upgrade-check / upgrade-corpus / upgrade-verify`.
  Guide: `docs/guides/CORPUS_UPGRADE.md`. This is where you add a step to
  migrate an existing deployed corpus across releases (`upgrade/migrations/mNNNN_*`).
- **Read-time schema shims** — pure functions in
  the installed GIL extension, used by the
  server / graph build to accept legacy artifact shapes without an in-place
  rewrite. Use when you need to read older artifacts you cannot upgrade;
  prefer the framework path when you own the corpus.
- **API surface changes per version** — `docs/api/MIGRATION_GUIDE.md`.
  Endpoint additions, response-shape moves, config renames, upgrade recipes
  for callers of the HTTP API and the Python library.

The operator restore path (not in this repository) runs the corpus-upgrade framework
automatically (#1176). A corpus restored or copied by hand does NOT get it — always
follow with `make upgrade-corpus CORPUS_DIR=...` before pointing anything at the corpus.

### Pipeline parallelism (audio ↔ LLM overlap) — where to look

Within one `run_pipeline(feed)` the pipeline runs three concurrent threads
with queue handoffs (`_process_episodes_with_threading` in
`workflow/orchestration.py`): main
(speaker detection + downloads) → TranscriptionProcessor (audio
preprocessing, ASR, diarization, naming, transcript IO) → ProcessingProcessor
(metadata + translation + summary + GI + KG). Audio
and LLM overlap by design.

- Two knobs: `cfg.transcription_parallelism` (default 1; local Whisper
  stays at 1) and `cfg.processing_parallelism` (default 2).
- Overlap serializes only under `should_serialize_mps` (Apple MPS shared
  by Whisper + local LLM).
- Cross-feed pipelining is currently absent — feeds run sequentially in
  the multi-feed loops in `cli.main` (`cli.py`) and `service._run_multi_feed`
  (`service.py`); `corpus_operations.py` only finalizes the batch. Separate RFC
  when we get there.

Every run reports the six #1180 parallelism metrics in the summary JSON
(`processing_overlap_ratio`, `processing_thread_busy_ratio`,
`processing_thread_queue_idle_seconds`,
`inline_processed_episodes_count`, `safety_net_processed_episodes_count`,
`handoff_latency_seconds_per_episode`). Full guides:
`docs/guides/PIPELINE_AND_WORKFLOW.md` → "Parallelism observability".

### Corpus backup / restore

The backup, restore and corpus-transfer tooling (scheduled cloud backups, restores from a
released snapshot, instance-to-instance export/import) is operator tooling and is not in
this repository. What remains here:

- **Stack-test debug export** (`make stack-test-export`). Copies the compose volume — for
  debugging only, not portable.
- **Corpus upgrade** (`make upgrade-check` / `make upgrade-corpus`). Run it on any corpus
  restored or copied by hand before pointing anything at it.

### Materialize autoresearch decisions in the registry, regenerate profiles

After **every** autoresearch finding that changes a default — transcription
backend, summary model, GI/KG thresholds, anything — the lifecycle is:

```text
1-3. Run, score, write the report →  in the private eval repo
4. ★ MATERIALIZE DECISION ★       →  src/podcast_scraper/providers/ml/model_registry.py
     - Add or update StageOption / ProfilePreset entries
     - research_ref cites a public doc or an issue (eval reports are private)
     - headline_metric + measured_at for provenance
5. ★ REGENERATE PROFILES ★        →  config/profiles/*.yaml
     - Update profile YAMLs to match the registry preset
     - Comment the change with the StageOption id + research_ref
6. Tests                          →  tests/integration/providers/ml/...
     - Behavior test: resolve_profile_to_settings(name) returns the expected
       provider/model/endpoint triple
7. Verify the runtime sees it     →  make profile-drift-check
     - Each profile YAML that declares `profile: <preset>` is cross-checked
       against the registry. Wired into make ci-fast — drift is now a CI
       failure, not a documentation drift problem.
```

Steps **4 and 5 are the part that's easy to skip** and the most expensive to
fix later. An eval report alone documents the decision; without 4+5 the
runtime never adopts it. With them, "what is production running today?" has
a single, machine-readable answer.

Don't hand-flip a profile YAML without a matching registry update. Don't
amend an eval report's verdict without updating the registry entry it
justified.

See:

- `docs/wip/RESEARCH_POWERED_REGISTRY_PLAN.md` — vision + migration path
- `docs/adr/ADR-048-centralized-model-registry.md` — original ML-only ADR
- `docs/rfc/RFC-044-model-registry.md` — registry RFC
- `src/podcast_scraper/providers/ml/model_registry.py` — canonical code

### vLLM-on-GB10 model sweeps — consult & maintain `PER_MODEL_OPTIMAL_PARAMS.md`

Before dispatching any multi-model vLLM sweep on the DGX-GB10 autoresearch
slot, **read `autoresearch/PER_MODEL_OPTIMAL_PARAMS.md` in the private eval repo** (the
compendium sits beside the autoresearch README and model playbook — the
three-doc pair that describes *how to run autoresearch*).
It is the canonical per-model flag compendium — every model that has
ever booted on `nvcr.io/nvidia/vllm:26.05-py3` has a row recording the
`--gpu-memory-utilization`, `--max-model-len`, `--max-num-batched-tokens`,
`--max-num-seqs`, `--enforce-eager`, `--trust-remote-code`,
`--reasoning-parser`, and any other arch-specific flag that was needed.

Sweep scripts must adopt those flags per model — **never default-flag
a model that has a documented row**. The chunk 7 silver rebuild
(2026-06-21) burned an evening when `/tmp/sequential_runs.sh` issued
plain `docker run` with default flags and 5 of 8 models failed in
ways the compendium had already solved. The Phase 2c table proves
each of those 5 produced output at 22-30 tok/s with the documented
flags; the sweep just bypassed them.

After every sweep, **update the compendium**: add new flag discoveries
(e.g. `--language-model-only` as a cleaner alternative for Gemma4),
record fresh boot wall-clock + KV peak observations, and mark anything
that stopped working. Stale rows are worse than missing ones —
follow-up sweeps will trust them. Bump the date in the section header
when you change a row.

The compendium pairs with the homelab compose
(`/opt/vllm-autoresearch/docker-compose.yml`, generated from
the DGX converge tooling, outside this repo) which
holds the *default* per-slot flags. When the compose's defaults are
outdated relative to the compendium, the compendium wins for sweep
scripts — but flag a follow-up to push the compendium values back into
the compose.

The compendium lives in the private eval repo.
Raw metric captures that feed it sit under `docs/wip/EVAL_1016_metrics/`
(`vllm_metrics_<candidate>_phase2c.log`) — those are inputs, not
authoritative documents.

### Keep the laptop awake during long sweeps — `caffeinate`

When dispatching a sweep / eval that's expected to run >15 min while
the operator may step away — especially anything routed through
Tailscale to the DGX — wrap the work or arm a background timer:

```bash
caffeinate -i -t 7200 > /dev/null 2>&1 &
disown                                          # 2-hour safety net
# or, around a single command:
caffeinate -i make ci-fast                       # exits with the wrapped cmd
```

- `-i` = prevent idle system sleep (display can still sleep; CPU and
  networking stay alive — that's all we need for keeping Tailscale up).
- `-t N` = auto-exit after N seconds. Belt-and-braces so a forgotten
  background `caffeinate` doesn't outlive the session.

**Why it matters here**: macOS goes into a deeper-than-normal idle
state after the laptop sits idle, which drops Tailscale's TCP
connections. A long-running `requests.post(...)` against the DGX over
Tailscale will hang from the laptop's perspective even though the DGX
finished the work and returned 200 OK ages ago — the response just
never crossed the dead connection.

Symptom (the 2026-06-12 incident this rule came from):
`elapsed=7946.8s` for an episode the server processed in 34 min and
the harness's HTTP timeout was set to 1500s. Server-side log says
`POST 200 OK` at minute 34; client-side blocked until the laptop woke
up ~90 min later.

**When to arm it**: any sweep where the wall-clock estimate exceeds
the laptop's idle-sleep timeout (default ~10-15 min on battery, often
longer on AC). Cheaper than babysitting and far cheaper than
re-running a multi-hour sweep with corrupted timing data.

---

## Detail file references

When the situation matches, load before proceeding:

| Situation | Load |
| --- | --- |
| Writing/modifying Python code | `.cursor/rules/coding-standards.mdc` |
| Writing or modifying tests | `.cursor/rules/testing-strategy.mdc` + `docs/guides/TESTING_GUIDE.md` |
| Editing `tests/unit/**` | `docs/guides/UNIT_TESTING_GUIDE.md` (must not depend on non-`[dev]` extras; never use `pytest.importorskip()` to sidestep) |
| Editing markdown / docs | `.cursor/rules/documentation.mdc` |
| PRD/UXS/RFC/ADR or `docs/architecture/**` | `.cursor/rules/engineering-process.mdc` + `docs/guides/ENGINEERING_PROCESS.md` |
| Git worktree operations | `.cursor/rules/git-worktree.mdc` |
| Refactoring / module boundaries | `.cursor/rules/module-boundaries.mdc` |
| About to replace tracked content | `.cursor/rules/git-working-tree-safety.mdc` |
| Viewer UI bug fixing | `.cursor/rules/agent-browser-ui-fixes.mdc` + `docs/guides/AGENT_BROWSER_LOOP_GUIDE.md` |
| About to commit or push | `.cursor/rules/ai-guidelines.mdc` |
| Configuring profiles | `config/profiles/*.yaml` — see *Profile completeness* above |
| Viewer UX changes | `web/workbench/e2e/E2E_SURFACE_MAP.md` first |

`PRD` = product what/why · `UXS` = UI contract when needed · `RFC` = technical
how (Draft → Completed) · `ADR` = immutable decision record (**Accepted**),
short, sourced from RFC discussion. Full flow + templates:
`docs/guides/ENGINEERING_PROCESS.md`.

---

## Documentation prose

In `docs/**` (PRD/RFC/ADR/guides/api/wip), `AGENTS.md`, `.cursorrules`,
`CLAUDE.md`, `.ai-coding-guidelines.md`, and `.cursor/rules/*.mdc`: do NOT
use checkmark / cross / clipboard emoji or decorative tick marks for status,
lists, or tables. Use plain words (Yes/No, Run/Skip, Good/Bad). Full rule:
`.cursor/rules/documentation.mdc`.

PRDs use **Implemented** / Partial / Draft. **Completed** is for RFC and ADR
headers, not PRDs.

---

**Source of truth:** this file.
**Tool overlays:** `CLAUDE.md` (Claude Code), `.cursorrules` (Cursor).
**Detail:** `.ai-coding-guidelines.md` / `docs/guides/*`.
