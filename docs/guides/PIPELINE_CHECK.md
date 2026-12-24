# Pipeline check — runbook

`make pipeline-check` runs the pipeline under a set of **variants** (a locale today; a profile or
any config override through the same mechanism), records **every decision** the pipeline makes,
and compares runs. It is the standard check before merging a change to the pipeline's
language-, naming-, ad-, transcript- or search-routing code.

It answers two questions with one machinery:

| Question | How | Example |
| --- | --- | --- |
| Did this change alter the pipeline's behaviour? | **code vs code** — the same variants on `BASE` and on the candidate | `BASE=main` |
| How does the pipeline treat these variants differently? | **variant vs variant** — several variants on the same code | `LOCALES="pt-BR pt-PT"` |

## Quick start

```bash
make pipeline-check                    # this checkout, every check in expectations.yaml
git fetch origin                        # BASE resolves through git: use origin/main, not a stale local main
make pipeline-check BASE=origin/main   # this checkout vs main, every check
make pipeline-check CHECK=english BASE=origin/main
make pipeline-check CHECK=english LOCALES="en en-US en_GB"   # ad hoc variant list
make pipeline-check CANDIDATE=feat/x BASE=origin/main CORPUS=$PWD/tests/fixtures/app-validation-corpus/v3
make pipeline-check EXTENSIONS=/path/to/extension-checkout   # host, naming and ad stages (below)
```

The last line prints `PIPELINE_CHECK_EXIT=0` (every check passed) or `1`. The one-page report
is `.test_outputs/pipeline-check/report.md`; the raw data (every decision, per side) sits next to
it as `<check>.candidate.json` / `<check>.base.json`, with `findings.json`.

Fixture mode needs no GPU host and no network, and takes about a minute per check.

## Parameters

All optional.

| Variable | Meaning | Default |
| --- | --- | --- |
| `CHECK` | which checks from `expectations.yaml` (space-separated) | all |
| `BASE` | git ref to compare against (use `origin/main` after a fetch — a local `main` may be stale; the report prints the SHA each ref resolved to); checked out into its own worktree under `.test_outputs/pipeline-check/worktrees/` | none: single-ref check |
| `CANDIDATE` | git ref to check | this working tree |
| `LOCALES` | replace a check's locale list; `-` means "the feed declares nothing", `override:en` means "declares nothing, the config's `language_override` says `en`" | the check's own |
| `FEEDS` | replace a check's fixture feeds (`p01,p02`) | the check's own |
| `PROFILE`, `OVERRIDES` | further variant dimensions (`OVERRIDES='{"key": value}'`) | none |
| `CORPUS` | the fixture corpus both sides run on; passed only when you set it | `defaults.corpus` in `expectations.yaml`: `tests/fixtures/app-validation-corpus/v3` of this checkout |
| `EXTENSIONS` | space-separated checkouts of extension repositories that both sides run with (see [Extensions](#extensions)) | none |
| `REAL`, `FEED`, `MAX_EPISODES` | real-episode mode (below) | off |

**Both sides always read the same input.** The corpus comes from one place (`CORPUS`, else the
checkout the tool runs from), never from each ref's own tree. When the candidate adds fixture
episodes the base does not have (as a multilingual branch does), pass `CORPUS` pointing at the
candidate's corpus.

## What it does

1. **Recorder** (`scripts/validate/pipeline_check/recorder.py`) runs inside the pipeline's
   process and *discovers* the decision points — nothing is listed by hand, so a map added next
   month is traced without editing the tool:
    - every module-level dict keyed by language codes is replaced by an identical dict that logs
      each lookup (the key asked for, and whether the row was there);
    - every function with a `language` / `lang` / `feed_language` / `source_language` / `tag`
      parameter is wrapped to log what arrived and what it returned.
2. **Drivers** (`drivers.py`) run the deterministic stages over the fixture episodes, once per
   variant, calling the real pipeline functions of the checkout under test: language resolution,
   the refusal gate, host detection, speaker naming, ad removal, transcript selection, the
   translation/analysis gate, search routing. LLM calls are not made: what is checked is what the
   pipeline **chooses**, not what a model answers.
3. **Comparator** (`compare.py`) applies one check from `expectations.yaml`.
4. **Report** (`report.py`) writes one page.

A base ref without some stage (`main` before the multilingual work has no language gate) records
it as absent; the comparator never treats "absent" as "identical".

Three stages are provided by an extension, not by this repository: host detection, speaker
naming and ad removal. Their drivers reach them through the pipeline's stage hooks
(`podcast_scraper.stage_hooks`), and a stage counts as present only when some installed extension
sets that hook. Without one the stage is recorded as `absent`.

## Extensions

Pass the extension to run with as `EXTENSIONS=<checkout>` (several, separated by spaces, are
allowed). A checkout qualifies when it has a `pyproject.toml` with a
`[project.entry-points."podcast_scraper.extensions"]` table and a `src/` directory; anything else
is refused with an error before any worker starts.

```bash
make pipeline-check CHECK=english EXTENSIONS=/path/to/extension-checkout
make pipeline-check BASE=origin/main EXTENSIONS="/path/to/ext-a /path/to/ext-b"
```

The tool puts each checkout's `src/` on the worker's path and writes a small metadata directory
that declares the checkout's entry points, so the pipeline finds the extension without installing
it. Both sides of a comparison get the same extensions, and the report header lists each one with
its git commit.

Which stages need an extension:

| Stage | Hook | Without an extension |
| --- | --- | --- |
| Host detection (`hosts`) | `stated_show_hosts` | `absent` |
| Speaker naming (`naming`) | `native_roster` | `absent` |
| Ad removal (`ad_regions`) | `excise_ads` | `absent` |

A stage that is `absent`, or fails with an error, on every episode **fails the check** under
"Checked nothing", with the hint `EXTENSIONS=<extension checkout>`; it is never treated as a match.

The host stage records the hosts the feed states (the names `stated_show_hosts` returns, less any
the feed statement refused), not the roster's later anchor. A base ref from before the stages moved
out of this repository runs its own `detect_hosts_from_feed`, which records the same field but also
merges two spellings of one person, so a difference on `hosts` against such a base can be that
merge rather than a change.

## Reading the report

The verdict line comes first. Then one section per check:

| Column | Meaning |
| --- | --- |
| Decisions | keyed choices the stage made, across every episode and variant |
| Holes | choices that did not resolve as the check requires |
| Outputs | the stage's records against the base (`identical to base (N)`) or against pinned values (`pinned values hold (N)`) |

Below the table, **only the problems** are listed, each with the file and line of the pipeline
code that made the choice. Passing items are counted, not listed.

**Coverage** says how many of the discovered decision points the run exercised. The ones never
hit are named in `findings.json`; a hole cannot hide in a point that was never exercised, so a
change to such a point needs its own test. **Import-time copies** are values copied out of a map
when the module loaded (`_X = _X_BY_LANGUAGE["en"]`) — chosen before the recorder existed, so
checked statically by a test, not traced.

### What a hole looks like

Run against a checkout from before the `en_US` host fix, the `english` check reports:

```text
Host detection — `…hosts._HOST_PHRASES_BY_LANGUAGE (called from …/hosts.py:851)`: looked up 'en_gb' under 'en_GB'
```

The host-statement map was asked for `en_gb`, a key it does not hold, so an English feed tagged
`en_GB` got no host patterns. The *output* comparison for that stage still said "identical to
base" — the fixture feeds happen not to need those patterns — which is why decisions are traced
rather than only outputs compared.

## Expectations (`scripts/validate/pipeline_check/expectations.yaml`)

One named check per question:

| Field | Meaning |
| --- | --- |
| `feeds`, `locales` | the input episodes and the variants to run |
| `decisions_resolve_to` | every keyed lookup asks for exactly this key and finds it; every language argument normalises to it (or is unset) |
| `variants_identical` (+ `variants_identical_ignore`) | every variant must produce the same stage records and the same decisions |
| `base_identical_stages` | these stages must equal `BASE` exactly, episode by episode |
| `expect_values` | pinned `<stage>.<field>` values, for stages the base may not have |
| `report_only` | nothing is expected; the differences between variants are the answer |

**An intended behaviour change is an edit to this file**, and the edit is what review sees. Do
not edit it to make a red check green without saying why in the commit.

Shipped checks:

- `english` — 40 English fixture episodes under `en`, `en-US`, `en_GB`, `English`, `eng` and
  `override:en`: every choice resolves to `en`, all six behave identically, and hosts / naming /
  ad removal / transcript selection equal the base (the hosts, naming and ad-removal stages need an
  extension, see [Extensions](#extensions)).
- `no-language` — a feed that declares nothing is refused before download.
- `portuguese-variants` — `pt`, `pt-BR`, `pt-PT` on the Portuguese fixture feed, report only.

## Real-episode mode (GPU host)

Fixture mode proves the choices. Real mode runs the **full pipeline** on real episodes — [ASR](GLOSSARY.md#asr),
diarization, naming, summaries, insights, KG — so the same decisions are traced on a real run and
the LLM's variation can be measured:

```bash
export VLLM_API_KEY=EMPTY   # the GPU host's vLLM endpoints' key
make pipeline-check REAL=1 BASE=origin/main FEED=<rss url> PROFILE=prod_dgx_full MAX_EPISODES=1
```

The runs, in order (each in `.test_outputs/pipeline-check/real/<run>/`, log in `pipeline.log`):

1. **`warmup`** (base code) — the only run that transcribes and diarizes; it fills a transcript
   cache shared by every run. **Never compared**: a cache miss and a cache hit take different code
   paths and record different stages, so mixing them would make the base differ from itself.
2. **`warmup-candidate`** — the cache KEY includes the transcription provider's name (with its
   model, the preprocessing settings and the speaker stage), and two refs may spell the name
   differently (an older ref keyed the cache on a failover wrapper's name, a newer one on the
   provider that transcribed). The
   candidate warms up under its own key, then every entry for the same audio is given the base's
   transcript, so both sides read byte-identical text.
3. **`base-1`, `base-2`, `candidate`** — all cache hits on that one transcript. The two base runs
   define the noise; the candidate is compared against them.

What is compared:

- **Decisions** — the candidate's, against `real.decisions_resolve_to` in `expectations.yaml`.
  The cache-hit runs skip ASR, diarization and naming, so those decisions come from
  `warmup-candidate` (its `worker.json`); its speaker record can be compared with `warmup`'s.
- **Deterministic artifacts** — file set, `metadata.json` (minus the LLM's own fields), processing
  manifest — must equal `base-1` apart from `allowed_artifact_differences`, **and apart from
  observed noise**: any field on which `base-1` and `base-2` already disagree (an LLM count, the
  run's own path) cannot tell the candidate apart, so it is excluded — and listed in the report
  under "Excluded as noise". Read that list: a field you expected to be deterministic showing up
  there is a finding about the base, not a pass.
- **LLM output** — insights, grounded share, quotes, summary bullets, and word/name overlap of the
  summary and KG — against a band: `max(base-vs-base spread, 10% of the value, floor)`; overlaps
  must be within 0.1 of the base's own overlap. Outside the band is flagged `LOOK AT THIS`, not
  failed: two base runs are a rough estimate of the noise. Follow a flag up by checking that the
  stage's INPUT was identical (e.g. `transcripts/*.adfree.txt` hashes) — then it is the model.

Safety: real mode forces `audio_storage_backend: local` (a profile may point at prod's audio
archive; a check must never upload) and `vector_search: false`.

`REUSE=1` re-runs only the comparison on the saved `worker.json` files — use it after changing
the tool or the expectations, instead of spending the GPU host again. Delete a run's directory to
re-run just that run.

**Only run real mode when the GPU host is quiet.** It may share the GPU with other workloads, and a
busy GPU makes every episode wait in the Whisper queue. Check the GPU's utilisation in your own
monitoring first.

Cost: ASR twice per episode (the two warm-ups), plus five LLM passes.

## Limits

- **LLM output quality** is not judged; only its variation is measured, and only in real mode.
- **Search quality on an existing corpus** is not covered (needs the ML stack or a prod snapshot).
- **Decision points the driven stages never reach** are counted and named, not checked.
- **Two spellings of one language are compared on the same audio.** `pt-BR` vs `pt-PT` on
  fixtures shows whether the pipeline treats the tags differently; comparing two real accents
  needs real episodes of each (real mode).

## Extending it

- **A new stage:** add a driver to `drivers.py` (`STAGES` and `run_stages`) that calls the real
  pipeline function and returns a JSON-able record; tolerate its absence on older refs.
- **A new dimension** (profile, override): pass it through `PROFILE` / `OVERRIDES` today; for a new
  kind of keyed decision, add its parameter names to `recorder.LOCALE_PARAMS`' sibling list and a
  discovery rule in `recorder._is_keyed_map`.
- **A new question:** add a check to `expectations.yaml`.

Tests: `tests/unit/scripts/validate/test_pipeline_check.py` and
`test_pipeline_check_artifacts.py` build each failure the tool must catch and assert it does.
