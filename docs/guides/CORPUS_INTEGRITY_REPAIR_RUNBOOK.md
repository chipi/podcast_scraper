# Corpus integrity repair runbook

This runbook is the ordered procedure for repairing a corpus damaged by a set of known pipeline
defects: which detector finds each kind of damage, which repair fixes it, and which repairs fix
nothing. It is for whoever runs the corpus. The obvious approach, "reprocess the whole corpus",
does not fix the worst of the damage; the steps below say what does.

For choosing a reprocess mode in general (`relabel_only`, `rediarize_only`, `enrich_only`), see
[Corpus reprocessing](CORPUS_REPROCESSING.md).

Before any reprocess, try the fix ladder in the [Corpus change
method](CORPUS_CHANGE_METHOD.md#2-principles): a read-time fix in the query or view, then a
deterministic migration over stored evidence, then targeted search-index updates, then
deterministic re-runs for the affected items. The steps below are the last rung, and the decision
to take them is the operator's.

Some of the damage sits in layers an installed extension owns (grounded insights and person
identity). That extension's own repair runbook, which is not part of this repository, covers
those steps. Without such an extension a corpus has no GI, and those steps do not apply.

## What "reprocess the corpus" does not fix

`make reprocess-corpus-from-transcripts` runs with `transcribe=off` and `diarization=none` by
design. It re-runs speaker naming, summary, GI and KG. So:

| Damage | Layer | Fixed by a reprocess? |
| --- | --- | --- |
| Placeholder GI artifacts (an episode written with an empty GI file) | GI | **No:** the episode is skipped; the extension's runbook repairs it (steps 1 and 3) |
| Near-duplicate insights kept because the dedupe threshold was too high | GI | Yes, on any GI re-derivation |
| Composite host names (two hosts joined into one name) | naming | Yes |
| Missing stage-ledger and provenance records | recorded on any run | Yes |
| **A transcript made from unpreprocessed audio** (preprocessing failed and the full-size file went to the speech-to-text provider) | **transcript** | **No: only re-transcription fixes it** |
| Diarization turn boundaries | diarization | No (`diarization=none`) |
| Enrichment, relational edges, search index | corpus-level | No: separate passes, step 7 |
| **An episode written with no summary** | summary | **Only through the work list** (below) |
| **A bare person name minted as a global id** | KG and GI | Yes: a corpus migration (`upgrade run`) the extension ships; see its runbook |

### An episode with no summary has to be named explicitly

Summarisation may fail without losing the episode: the episode keeps its transcript, GI and KG,
and is written with `summary: null`. That is deliberate. Such episodes look healthy, so three
things make them findable:

1. **The stage ledger records it.** Every path that ends with no summary writes
   `summarization: {outcome: "failed", reason: "<slug>"}`, where the slug names the failure
   (`tokenizer_threading`, `provider_content_rejected`, `schema_invalid_after_reroll`,
   `prompt_examples_leaked`, `unspecified`). A summary that was late but real is recorded as
   `deadline_exceeded_but_completed`.
2. **A transient cause is retried once**, in-process, before the episode is written.
3. **A summary that is lost is reported to the error tracker at error level**, not as a warning.

```bash
# Which episodes are served without a summary? Exits non-zero if any are.
make corpus-summary-audit CORPUS_DIR=/path/to/corpus

# The work list to pass to --reprocess-episode-ids.
# Writes <corpus>/summary_repair_worklist.txt and a .terminal sidecar.
make corpus-summary-worklist CORPUS_DIR=/path/to/corpus
```

- **Retryable or terminal.** An episode that failed on one run is retryable. One that failed on
  two or more has had its requeue and did not recover: it goes to the `.terminal` sidecar and
  needs a person, not another dispatch. Terminal is durable (the sidecar is read back on the next
  pass) but not permanent: an episode that later gains a summary leaves both lists.
- **The loop guard.** An episode that was dispatched and whose attempt count did not rise is
  escalated to terminal as `no-progress`. This covers a requeue that dies before writing
  anything, which an automated dispatcher would otherwise retry forever at provider expense. A
  hand-edited work list that has lost its `# attempts=N` comments escalates for the same reason:
  an unprovable count is treated as no progress.
- **Use the explicit list.** Whether a plain `make reprocess-corpus-from-transcripts` (without
  `--reprocess-episode-ids`) also picks these episodes up has not been checked.
  `generate_summaries=true` bypasses the transcript and metadata skip checks in the code, so it
  may, but it would re-summarise the whole corpus at provider expense.

### Transcript damage survives every other repair

A GI repair rebuilds insights **from** the transcript, and `reprocess-corpus-from-transcripts`
reuses transcripts by design. So an episode whose transcript came from unpreprocessed audio keeps
that transcript and everything derived from it. Only re-transcription fixes it, and transcription
is the most expensive stage of a run. Steps 4 to 6 make that a costed decision instead of an
invisible gap.

## The sequence

Run in order. Steps 1 and 2 are baselines; do not skip them, because steps 8 and 9 compare
against them.

### 1. Baseline: GI integrity (the extension's runbook)

Only with an extension that owns grounded insights installed: run its GI integrity check and
record the numbers. Its runbook gives the command and what the numbers mean.

### 2. Baseline: unpreprocessed-audio damage

```bash
make corpus-preprocessing-audit CORPUS_DIR=<corpus>
```

It flags runs where `preprocessing_attempts >= 1` and `preprocessing_count == 0`: preprocessing
was asked for and produced nothing, so the original full-size file went to the speech-to-text
provider. An `avg_preprocessing_wall_ms` sitting at the old flat 300-second budget corroborates
it. Record the count.

### 3. Repair the placeholders (the extension's runbook)

Only with that extension installed: its GI repair rewrites each placeholder artifact in place from
the episode's own transcript and summary. Its runbook gives the command and the gate it must leave
green.

### 4. Produce the re-transcription work list

```bash
make corpus-preprocessing-worklist CORPUS_DIR=<corpus>
# writes <corpus>/preprocessing_repair_worklist.txt
```

Episodes from **ambiguous** runs (several episodes, one run-level metric) are included on
purpose: the run transcribed from raw audio and the metric cannot say which episode, and
under-repairing leaves the corpus wrong with nothing downstream to reveal it.

### 5. Decide: re-transcribe or accept

**The operator decides; nothing automates this.** Re-transcription re-runs speech-to-text and
cascades through diarization, GI and KG, and speech-to-text dominates pipeline cost.

The inputs are the step-2 count, the work list's length and current transcription pricing.
Accepting the damage is a legitimate choice; make it explicitly and record it (step 9).

### 6. Re-transcribe the listed episodes (only if step 5 said yes)

```bash
python -m podcast_scraper.cli --config <profile> --feeds-spec <corpus>/feeds.spec.yaml \
  --output-dir <corpus> --skip-existing --single-feed-uses-corpus-layout \
  --no-transcript-cache \
  --reprocess-episode-ids <corpus>/preprocessing_repair_worklist.txt
```

- **`--no-transcript-cache` is required.** The transcript cache is keyed on the hash of the
  original media plus `preprocessing_fingerprint(cfg)`, and that fingerprint comes from the
  **config**, so it reads `pp=on` whether preprocessing succeeded or fell back to raw audio.
  Neither part of the key differs between the damaged run and the repair run. Without the flag
  the run hits the cache and serves back the transcript it was meant to replace, and every gate
  in step 8 goes green on unrepaired data.
- The profiles `reprocess_dgx_no_llm`, `reprocess_dgx_turbo` and `reprocess_v23_turbo` already set
  `transcript_cache_enabled: false`. Pass the flag anyway, so the command is correct whatever
  profile you pick; `config/profiles/*.yaml` are generated (ADR-112), so a profile's value is not
  yours to change.
- A run that asks for preprocessing and falls back to raw audio no longer writes a cache entry,
  because its key would misdescribe the audio. The flag covers the entries written before that
  change, which are the ones behind this damage.
- **`--reprocess-episode-ids`, not `--reprocess-source`.** Damaged and healthy episodes can share
  a transcript source, so selecting by source re-transcribes healthy episodes too. Matching is on
  both `episode_id` and the RSS `guid`, since detectors emit whichever the artifact carries.
- `--single-feed-uses-corpus-layout` is required for a single-feed corpus, or cross-run
  resolution does not fire and every episode reports "no transcript".
- **Scope is limited for you.** `--reprocess-episode-ids` implies `--reprocess-existing-only`, so
  the run considers only episodes already on disk; without that, it would walk the feed and treat
  every item not on disk as new work. Pass `--max-episodes` as well for a hard ceiling on a first
  cautious run.

### 7. Corpus-level passes (not part of any reprocess)

```bash
python -m podcast_scraper.cli enrich-edges --output-dir <corpus>   # a stage-owned subcommand
make index-two-tier CORPUS_DIR=<corpus>
make topic-clusters CORPUS_DIR=<corpus>                            # the extension's Makefile
make enrich CORPUS=<corpus>
```

- `index-two-tier` reads the corpus database rows and needs `PODCAST_DATABASE_PIPELINE_RW_URL`
  (without it: `NoCorpusDatabase`).
- A corpus held only as files is imported first, connecting as `pipeline_rw` (the same URL):
  `python -m podcast_scraper.cli db import-corpus --root <corpus> --feeds-spec
  <corpus>/feeds.spec.yaml`. The spec gives each show its audience; a show it does not name
  refuses the import, and nothing is written, unless `--unlisted public|review` names one.
- Skipping these passes leaves the agent tools and the viewer serving stale or empty relational
  and search results, which `make corpus-completeness-check` catches. On a corpus held as files
  the check looks for missing edges and enrichments; on a corpus served from rows it runs the SQL
  invariants of `db check-corpus` and checks the search index for staleness.

### 8. Re-run the gates: they must be green

With the GI extension installed, its GI gate runs here too (its runbook, step 8).

```bash
make corpus-preprocessing-audit CORPUS_DIR=<corpus>   # 0 damaged, if step 6 ran
make corpus-completeness-check  CORPUS_DIR=<corpus>
python -m podcast_scraper.cli db check-corpus [--only NAME,NAME] [--list]   # rows: exit 0 only when every check passes
```

Compare with the step-1 and step-2 baselines. A count that did not move means the repair did not
run.

**A green preprocessing audit is not enough after step 6.** The audit's damage rule is
`preprocessing_count < preprocessing_attempts`, and it returns "not damaged" when `attempts` is
0, correctly, since a run that never attempted preprocessing damaged nothing. But a step-6 run
that served every episode from the transcript cache also records `attempts: 0`, because
preprocessing lives inside the transcription path it skipped. To this gate that run looks
healthy while it repaired nothing.

So assert that work happened, against the run directories step 6 created:

```bash
# every new run directory must show preprocessing attempted and completed
find <corpus> -name metrics.json -newermt '-1 hour' -exec sh -c '
  echo "$1: $(jq -c "{attempts: .preprocessing_attempts, completed: .preprocessing_count,
                       transcribed: .transcribe_count}" "$1")"' _ {} \;
```

A real repair shows `attempts >= 1`, `completed == attempts` and `transcribed >= 1`. All zeros
means the cache served it: go back to step 6 and check that `--no-transcript-cache` is present.

### 9. Record what was decided

Note the before and after numbers and, if step 5 declined re-transcription, **which episodes
remain knowingly damaged**. Undocumented accepted damage is indistinguishable from an oversight
the next time someone audits.

## Prerequisites and gotchas

- **`DEEPSEEK_API_KEY`.** Every configured failover ladder points at the `deepseek` tier. Without
  the key the ladder detects failures and recovers nothing; a startup check warns
  (`FAILOVER LADDER BROKEN`) at every run until it is set. Compose already forwards the variable;
  only the value is missing.
- **The profile's alias must match the gateway.** `litellm_verify_served_model: true` refuses to
  run when the profile pins an alias the gateway does not advertise. Fix the alias; do not disable
  the check. Never hand-edit `config/profiles/*.yaml`: they are a generated view of the model
  registry (ADR-112); use `make profiles-materialize`.
- **Private hostnames inside containers.** `litellm_api_base` may be a private hostname a
  container cannot resolve even though the IP is reachable. Pass `--add-host <name>:<ip>`.
- **Container output can be lost** through a relayed Docker socket. If a container run prints
  nothing, do not conclude it crashed: write results to a file inside it and `docker cp` them out.
- **`make redo-diarization`** (in the extension's Makefile) once did nothing on corpus-layout
  corpora: its force predicate resolved metadata against the current run directory and never
  fired. If you rely on an old run of it, grep its logs for `forcing`; if the line is absent,
  that run changed nothing.

## Known limits

- `metrics.json` is **run-level**. A one-episode run attributes exactly; a multi-episode run can
  only say "this run has damage". Per-episode attribution needs the `audio_preprocessing`
  stage-ledger row, which exists only on runs made after it was added, never on the damaged ones.
- How much of a production corpus the step-2 audit flags is not known until you run it there.
- `--reprocess-episode-ids` has its selection tested, in unit tests and in integration tests over
  a temporary corpus (`tests/integration/workflow/test_selection_gate_end_to_end.py`). This guide
  records no full repair run with it against a real corpus.
