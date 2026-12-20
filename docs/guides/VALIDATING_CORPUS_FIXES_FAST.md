# Validating corpus fixes fast

This guide is the iteration loop for a change whose correctness is a property of the corpus
rather than of a function: speaker attribution, entity resolution, enrichment. It is for whoever
builds such a change. At the end you can pick the cheapest check that answers your question and
know what each check cannot see.

> **Scope.** This is how you iterate on a change, not how you ship one. Shipping goes through the
> [Corpus change method](CORPUS_CHANGE_METHOD.md): a dated prediction, a gate report measured on
> the rows, and the migration outcome hook. The tiers below sit inside its measure step (step 7).
> The loop reads stored artifacts as files, so it applies to a file snapshot or clone; on a corpus
> served from rows, the same decision functions read the stored rows instead.

## The problem this guide exists for

A bug here is rarely "this function returns the wrong value". It is **"the corpus says something
untrue about an episode"**: a guest's name on the host's voice, an organisation published as a
person, a name nobody in the recording ever says.

That shape makes the obvious validation loop unusable:

- **The unit test can pass while the corpus is wrong.** Every function behaves as written; the
  defect lives in how ten of them compose over real audio.
- **The pipeline is long.** Reaching a naming decision means ingest, ASR, diarization, detection,
  resolution, record building, cleaning, ad removal, GI, KG and summary. A naming change touches
  two of those stages and pays for all eleven.
- **The corpus is big.** Thousands of episodes across dozens of feeds. Evidence at that scale is
  what makes a conclusion trustworthy; it is also why a naive loop costs a day.
- **There is no answer key.** Nobody has hand-labelled who speaks in every episode, and the
  corpus's own labels are the thing under repair (see [Never score against the
  roster](#pitfalls)).

A full pipeline pass over a few hundred episodes takes hours. The same question, *did this change
make the corpus more truthful?*, can be answered in seconds.

## The principle

> Run the decision, not the pipeline. Ask the smallest population that can answer the
> question. Spend the expensive run on acceptance, never on iteration.

## Four tiers, cheapest first

Pick the cheapest tier that can answer your question, and move up only when the answer demands
it.

| Tier | What it runs | Population | Cost | Answers |
| --- | --- | --- | --- | --- |
| 1. Golden set | the decision functions, in-process | about ten chosen episodes | seconds | did I fix the case, and break a known-good one? |
| 2. Full replay | the decision functions, in-process | every stored episode | minutes | what else moved, anywhere in the corpus? |
| 3. Targeted pipeline | the real CLI, one stage | one or two episodes | minutes | does it hold end to end, through the LLM and the artifacts? |
| 4. Harness | the real CLI, every stage | a few hundred episodes | hours | acceptance, for the pull request |

### Tier 1: the golden set (seconds)

Load each episode's **stored artifacts** (segments, diagnostics, metadata) from a read-only
snapshot and call the decision function directly: no CLI startup, no cleaning, no GI or KG, no
GPU.

It works because stored artifacts are a complete input record. The diarization is already on
disk, so a naming change can be evaluated against it without re-deriving it.

The speaker-attribution golden set is a research script kept outside this repository, run against
the installed package:

```bash
python <speaker-golden-set script> --snapshot /path/to/corpus
```

Each case pins one claim in the language of the transcript, not of the code (the names here are
synthetic):

```python
dict(id="interview-authored-asr-name", ep="Maria Okafor _ Maps and the fut",
     kind="absent", name="Marina Okapor",
     why='host says "chatting with Marina Okapor", the ASR mangling of Maria Okafor')
```

When a case fails it prints *why it matters*, so the next reader can check the claim by reading
the episode rather than the rule.

- **Composition matters more than size.** A useful golden set is about half defects and half
  known-good cases that a plausible fix would break. The known-good half catches an over-broad
  rule, and it is the half people forget.
- **A case that cannot run must say so.** A case whose episode is absent from the snapshot proves
  nothing. Report it as its own verdict (`n/a`), separate from pass and fail, and treat a rising
  `n/a` count as the suite rotting.

### Tier 2: the full replay (minutes)

The same in-process call over every stored episode, writing `{voice: (name, role, named,
source)}` per episode. Diff two runs to get every voice whose name changed, then **read the
changes against the transcripts**. This is the tier that answers "what else did I move?", which
no targeted test can.

**Know what the replay cannot see.** It calls one entry point, so anything the real pipeline does
before or after that call is invisible, and anything the pipeline *filters* before the call is
present in your inputs and absent in production. The speaker replay calls
`resolve_speaker_roster` and so never reaches `resolve_voices_and_roles`, where the LLM answer is
parsed and guarded; its `llm=True` switch injects names *after* resolution. Test a defect in the
guarding logic where it lives, with a stub `complete`, not through this harness, and write that
limit into the harness itself.

### Tier 3: targeted pipeline (one or two episodes)

Some things are invisible to tiers 1 and 2 by construction: anything the LLM decides, anything
about the written artifacts or stage routing, and anything upstream of the artifacts the replay
reads. Run the real CLI on the episode that shows the defect, not a convenient one.

A single-episode `relabel_only` run on a copy of a corpus that already has the transcript takes
minutes:

```bash
cp -R <baseline>/corpus <work>/corpus          # never relabel your baseline in place
printf '<episode-guid>\n' > <work>/ids.txt
.venv/bin/python -m podcast_scraper.cli <feed-url> \
  --profile <profile> --pipeline-stage relabel_only \
  --output-dir <work>/corpus --single-feed-uses-corpus-layout \
  --reprocess-existing-only --reprocess-episode-ids <work>/ids.txt --no-kg
```

Then point tier 1 at the result (`--snapshot <work>/corpus`) so the same pinned cases grade the
real run.

- `--no-generate-metadata` is rejected while summaries are on, and you need the metadata written
  anyway to inspect the record.
- The record is written before the evidence stage, so a run that stalls there still leaves the
  artifact: stop it and read the files.

### Tier 4: the harness (hours)

The acceptance gate, not a feedback loop. Run it once, at the end, on the code you intend to
ship. The relabel harness is a research script kept outside this repository.

- **Copy every corpus first.** Relabel rewrites in place, so the run destroys the only "before"
  you have.
- **Give it a progress-based watchdog.** One stalled feed otherwise blocks the whole run. File
  freshness does not work: a stalled loop that logs a diagnostic every minute looks alive. Count
  work done (episodes whose record was rewritten).
- **Key the watchdog on the stall's own log line.** A blind timeout is paid on every feed, not
  only the stalled ones, and over dozens of feeds it adds hours.
- **Score by what happened to each person, and audit every change.** A headline such as "N names
  removed" says nothing until each removal is classified (organisation or show name, placeholder,
  ASR mangling replaced by the right spelling, a name never spoken in its episode, duplicate, real
  speaker). Classify all of them with one script; a sample misses the alarming-looking cases that
  turn out benign, such as a "match" that is only a substring of another word.

## Worked example A: a name the episode never says

**The defect.** On an interview episode titled after its guest, the published transcript
credited many turns to a name the episode never says: the ASR's mangling of the guest's name,
bound to the answering voice by the introduction rule, while the correct name sat unbound in the
metadata. (Synthetic names: guest `Maria Okafor`, mangled to `Marina Okapor`.) The closed-list
rule forbids exactly this: a heuristic may identify a voice, never author a name.

**Why the slow loop would have been wrong anyway.** A classifier that compares the *set* of names
per episode before and after files this as "replaced by another name", because the episode also
gained the host's name, and the authored name never surfaces. Aligning **voice by voice** (pair
transcript lines by identical text and compare the label on each) shows every line where a voice
changed from one name to a different one.

> **Never bucket a corpus regression by episode.** An episode-level set comparison hides the case
> you care about: the same voice, a different person.

**The fast loop.** One golden case pins the defect and a second pins the person who should be
there instead:

```text
FAIL interview-authored-asr-name  Marina Okapor     published on ['SPEAKER_01']
ok   interview-correct-guest      Maria Okafor
```

Seconds, no GPU. Any candidate fix is measurable before it is committed, and the known-good cases
beside it (a company name that must not become a person, a show name that must not become its
host) fail at once if the fix over-reaches.

## Worked example B: a stated guest erased from the record

**The defect.** On a show with two feed-stated hosts, the speaker-name cap
(`hosts[:cap] + guests[:cap - len(hosts)]`) leaves an empty guest slice. Both pipeline lists
derive from that one capped value, so the guest reaches neither `detected_guests` nor
`metadata_named`, and the record builder reads only those. The person vanishes from the record.

The diagnostics record the consequence exactly (synthetic names):

```text
tried.known_hosts     : ['Alex Rivera', 'Sam Lindqvist']
tried.detected_guests : []
tried.metadata_named  : []
SPEAKER_05: 1071.6s (17.9 min)  UNNAMED
```

and the run log says what was lost:

```text
speaker resolution proposed 1 name(s) the metadata never stated (Dana Whitfield) — DISCARDED.
```

The model identified the guest from their own voice, and the closed-list guard threw the answer
away because the list it checks against had been emptied by a seat count.

> **Cite the field, not an impression.** "She appears in no record file" is false if an older
> projection of the record still lists her. The defensible statement names the field
> (`tried.metadata_named == []`) and the observable consequence (an 18-minute unnamed voice).

**Why a targeted population beat the corpus.** An earlier attempt removed the cap outright and
was reverted: uncapping pushed wrong names through the "one spare name, one spare voice" path.
The decisive population was the few dozen multi-host episodes that broke that attempt, with the
real uncapped detector output stored on disk. Replaying only those separated the policies in
seconds:

| Policy | Changes | Forced names |
| --- | --- | --- |
| full uncap (the reverted one) | 13 | **6 wrong** |
| seat-cap the arithmetic list only, keep the full stated list | **7** | **zero** |

> **When a previous attempt failed, the episodes that failed it are the regression suite.** Keep
> their inputs on disk; they are worth more than a larger sample.

**A measured policy still has to survive the code.** The second row is the policy chosen, and it
is not what shipped: re-imposing the bound at the obvious seam deletes the corroborated guest,
because on a two-host show the bound is zero and the list it bounds also feeds an evidence-based
binder. An existing test said so at once. What bounds the risk in the end is the corroboration
gate the reverted attempt had bypassed, and the forced-path effect is left explicitly unmeasured,
because no offline tier can see it. Record the gap; do not let a table of measured policies imply
that the measured one is the one in the tree.

**A tier that cannot see your change must never be reported as having cleared it.** This fix is
upstream of everything the stored artifacts record: detection runs at ingest, so
`detected_guests` is frozen in the diagnostics as the capped list it was. Replay those artifacts
and the golden case fails identically before and after, because the input predates the fix.

**"The cheap tiers cannot answer" is not "I cannot answer today".** Before concluding a run needs
a different machine, check which implementation the profile selects and what it needs. A
profile's detector may be an OpenAI-compatible client pointed at a GPU host over HTTP, which any
machine can call; the provider name in the profile file and one `curl` answer the question.

## Pitfalls

- **Never score against the roster.** The corpus's own labels are the thing under repair. Score
  against evidence a person can check: a voice stating its own name, a host naming a guest, who
  reads the outro, who is addressed by name.
- **A wrong measurement is worse than none.** It produces confident wrong conclusions faster.
  Budget for verifying the instrument, not only the fix.
- **Measure how often a rule fires before arguing whether it is right.** The firing rate usually
  settles the design, and it is far cheaper than a correctness judgement. For "a voice greeted by
  name is not that person", a start-of-voice greeting (`"Hey, Jordan."`) can fire on a handful of
  records while a mid-sentence shape (`", Jordan."`) fires on a large share of self-introduced
  voices, because that shape is diarization bleed, not people being addressed. Same rule, orders
  of magnitude apart, and no reasoning about the rule tells you which.
- **A harness that skips a filter manufactures a defect, and you will fix it.** A rule gated on
  an episode having exactly two voices looks broken when the replay counts a short "Yeah." cluster
  as a third participant; the real pipeline passes voices already filtered by `classify_voices`
  (`cameo_max_talk_s`). Before fixing a defect only your harness can see, find the caller in the
  real pipeline and read what it passes. Leave a comment at the gate saying why the count is
  already correct.
- **Verify the instrument before trusting its verdict.** Compare the harness with the code path it
  claims to imitate (for example, which values it recomputes and which it reuses), not only its
  results.
- **Compare like with like.** Re-running a repair over an already-repaired corpus measures a
  repair of a repair. Always take a fresh copy from the read-only snapshot.
- **Replaying a model's stored answers tests guards, not prompts.** Stored diagnostics record the
  verdicts that survived the guards. Injecting them answers "would my new guard refuse this?",
  not whether a fix that changes what the model is asked works.
- **A diagnostic can defeat its own watchdog.** A stall detector keyed on log freshness stops
  working once the stalled loop logs why it is stuck. Detect progress, never liveness.
- **Check which provider the profile runs.** The same decision often exists on several provider
  paths, and fixing the one you are reading does not fix the others. Production profiles may run
  `vllm` through `OpenAICompatibleProvider`, which several providers inherit. Grep the decision,
  not the module, and read the profile before believing a provider-level fix.
- **Separate "not caused by this change" from "not a problem".** Both deserve writing down; only
  one blocks a merge. Establish which by running the old code on the same inputs, not by
  comparing with production data produced by a different code path.

## Adding to the golden set

Add a case whenever you read an episode and form a judgement about it: the reading is the
expensive part, and a case makes it permanent. Also add one for every bug found in production and
every regression caught in review.

A good case names the episode, the claim and the transcript evidence for it. If you cannot write
the `why` from the transcript, you do not yet understand the case well enough to pin it.

## Related

- [Corpus change method](CORPUS_CHANGE_METHOD.md): how a change is predicted, measured and shipped
- [Corpus reprocessing](CORPUS_REPROCESSING.md): the reprocess stages these loops exercise
- [Agent-pipeline feedback loop guide](AGENT_PIPELINE_LOOP_GUIDE.md): structured run artifacts
- [Critical path testing guide](CRITICAL_PATH_TESTING_GUIDE.md): where these tiers sit beside
  the test suite
