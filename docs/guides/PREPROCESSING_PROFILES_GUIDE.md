# Preprocessing Profiles Guide

This guide explains **preprocessing profiles**: named, deterministic text-cleaning recipes for
transcripts, and how a pipeline run chooses its cleaning. It is for operators who tune summary
quality and for developers who add a profile. By the end you know which profile a run uses, how to
change it, and how to register a new one. Audio preprocessing (mono, 16 kHz, MP3) is a different
step; see the [Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md).

---

## What Are Preprocessing Profiles?

A **preprocessing profile** is a registered function that takes transcript text and returns
cleaned text: removing timestamps, normalizing speaker labels, stripping headers, credits and
website boilerplate, and so on. Each profile has an id such as `cleaning_v3`
(`src/podcast_scraper/preprocessing/profiles.py`). The registry is the design of
[ADR-017](../adr/ADR-017-registered-preprocessing-profiles.md).

### Why profiles matter

Transcript cleaning changes summary quality as much as the model does. Without named profiles,
the cleaning logic hides inside functions, regex changes go untracked, and you cannot tell whether
a quality change came from the model or from the cleaning. With profiles, every cleaning step is
explicit and versioned by id, so you can change the model with the profile fixed, or the profile
with the model fixed, and reproduce either.

> **Preprocessing changes are as impactful as model changes, so they must be tracked and versioned just like models.**

---

## How a run chooses its cleaning

Two separate settings clean the text. They apply at different points.

| Setting | Applies to | Default | Effect |
| ------- | ---------- | ------- | ------ |
| `transcript_cleaning_strategy` | Every summarization provider | `hybrid` (`config.py`) | `pattern`, `llm` or `hybrid`: how the transcript is cleaned before summarization |
| `ml_preprocessing_profile` | Local ML summarizers only (`transformers`) | unset | A profile id applied inside the summarizer, after the strategy above |

**Transcript cleaning strategy.** The pipeline asks the `transcript_cleaner` stage hook for a
cleaner. Without an extension the hook returns the pattern-based cleaner
(`cleaning/pattern_based.py`, `PatternBasedCleaner`) for every strategy, so `llm` and `hybrid` clean
by patterns too. An installed extension can supply an LLM cleaner for `llm` and `hybrid`. When the
OpenAI-compatible cleaner's call is cut off at its reply budget, it asks once more at temperature
0.4 before it keeps the raw text for that chunk; the Prometheus counter `cleaning_length_cut_retries_total{outcome}`
counts the outcomes (`retried_ok`, `retried_cut`, `fell_back`, `errored`).

**ML profile.** The local ML summarizer (`MLProvider.summarize`, which calls `summarize_long_text`
in `providers/ml/summarizer.py`) applies one profile to its input. It takes the first of these that
is set:

1. the `preprocessing_profile` parameter of the call;
2. `ml_preprocessing_profile` from the config;
3. the profile of the registered summary mode (the shipped ML modes register `cleaning_v4`,
   `providers/ml/model_registry.py`);
4. `cleaning_v3`.

Cloud and local LLM providers (OpenAI, Gemini, Ollama and the others) ignore
`ml_preprocessing_profile`; they receive the transcript the cleaning strategy produced. The hybrid
MAP-REDUCE summarizer that earlier versions of this guide described is retired
([ADR-154](../adr/ADR-154-hybrid-map-reduce-retirement.md)).

Set the profile in a config file; there is no CLI flag for it:

```yaml
summary_provider: transformers
ml_preprocessing_profile: cleaning_v4
```

The summarizer logs `[PREPROCESSING] Profile: <id>` with the lines and characters removed, and a
second `[PREPROCESSING] Steps:` line with the lines each step removed when the profile reports them.

---

## Available Profiles

`list_profiles()` returns the registered ids: `cleaning_hybrid_after_pattern`, `cleaning_none`,
`cleaning_v1`, `cleaning_v2`, `cleaning_v3`, `cleaning_v4`, `cleaning_v5`.

### `cleaning_v1` - Basic cleaning

Minimal cleaning that keeps most of the original structure.

- Remove timestamps
- Normalize generic speaker labels (`Host:`, `Guest:` → `Speaker 1:`, `Speaker 2:`)
- Collapse blank lines
- Fillers, sponsor blocks and outro blocks stay

### `cleaning_v2` - Basic cleaning + sponsor and outro removal

- All `cleaning_v1` steps
- Remove sponsor blocks
- Remove outro blocks

### `cleaning_v3` - Full cleaning (default)

Comprehensive cleaning for production use. This is the fallback profile (`DEFAULT_PROFILE`).

- Strip credits first
- Remove garbage lines (website boilerplate and navigation text)
- The `cleaning_v1` steps (timestamps, speaker labels, blank lines)
- Remove sponsor blocks and outro blocks
- Remove summarization artifacts (tokens that BART and LED copy into summaries)

### `cleaning_v4` - Full clean with speaker anonymization

The `cleaning_v3` steps plus episode-header stripping, junk-line filtering, speaker anonymization
(`Maya:` → `A:`), and `artifact_scrub_v1` (bullet corruption, divider noise, render tokens).
Anonymizing speakers keeps names out of summaries: the models otherwise copy `Maya:` into the
text. This is the profile the shipped ML summary modes register.

### `cleaning_v5` - `cleaning_v4` with the speaker names kept

The same steps as `cleaning_v4` without `anonymize_speakers`. Use it for work that needs to know who
spoke, such as insight extraction and speaker attribution: an insight cannot name its speaker from
a transcript that has had the speakers stripped.

### `cleaning_hybrid_after_pattern` - The part of `cleaning_v4` the pattern cleaner lacks

Applies only the `cleaning_v4` steps that `PatternBasedCleaner` does not already cover (header
strip, junk-line filter, anonymization, `clean_transcript`, `artifact_scrub_v1`), avoiding a second
sponsor and outro pass. It stays registered for experiments; no shipped code path selects it,
because the summarizer that used it is retired.

### `cleaning_none` - No cleaning

Returns the text unchanged. Use it to see what a model does with a raw transcript (rare; mainly
for debugging). The summary use-case paths use it because their input is not a transcript.

---

## When to Use Different Profiles

| Use | When |
| --- | ---- |
| `cleaning_v3` | You are not sure; you compare models and want the cleaning to stay constant |
| `cleaning_v1`, `cleaning_v2` | You want to keep more of the original structure, or to measure what the later steps contribute |
| `cleaning_v4` | You summarize with a local ML model and want speaker names out of the summary |
| `cleaning_v5` | The text is for attribution or insight work and must keep the speakers |
| `cleaning_none` | You debug cleaning or want to see exactly what the model receives |

Do not change a profile once results depend on it. Register a new id (`cleaning_v6`) instead, so a
past result still names the recipe that made it.

---

## Creating New Profiles

### Step 1: Implement the cleaning function

Create a function that takes raw text and returns cleaned text. Compose the functions in
`preprocessing/core.py`:

```python
# In src/podcast_scraper/preprocessing/profiles.py

def _cleaning_custom_v1(text: str) -> str:
    """Strip credits and garbage lines, then apply the standard clean."""
    cleaned = preprocessing.strip_credits(text)
    cleaned = preprocessing.strip_garbage_lines(cleaned)
    cleaned = preprocessing.clean_transcript(
        cleaned,
        remove_timestamps=True,
        normalize_speakers=True,
        collapse_blank_lines=True,
        remove_fillers=False,
    )
    return cleaned.strip()
```

### Step 2: Register the profile

```python
register_profile("cleaning_custom_v1", _cleaning_custom_v1)
```

### Step 3: Track per-step statistics (optional)

`apply_profile_with_stats` returns the cleaned text and a dict of how many lines each step removed.
Per-step counts exist for `cleaning_v2`, `cleaning_v4` and `cleaning_v5`; every other profile,
including `cleaning_v3` and yours, reports only `initial_lines`, `final_lines` and `lines_removed`.
Add a branch to the function if you want per-step counts for a new profile.

### Step 4: Test it

Add a case to `tests/unit/podcast_scraper/preprocessing/test_profiles.py`, then select the
profile with `ml_preprocessing_profile` on a run and read the `[PREPROCESSING]` log line.

---

## Technical Details

### Profile registry

```python
from podcast_scraper.preprocessing.profiles import (
    apply_profile,
    list_profiles,
    get_profile,
)

# Apply a profile
cleaned = apply_profile(text, "cleaning_v3")

# List available profiles
profiles = list_profiles()

# Get profile function (for inspection)
profile_func = get_profile("cleaning_v3")  # raises ValueError for an unknown id
```

### Profile functions

Profile functions must:

- Take a single `str` argument (raw text)
- Return a single `str` (cleaned text)
- Be deterministic (same input → same output)
- Be idempotent (applying twice should be safe)

---

## Common Questions

### Can I use different profiles for different episodes?

No. `ml_preprocessing_profile` is one setting for the run, so every episode the local ML summarizer
handles in that run uses the same profile. This keeps results comparable.

### What if I need custom preprocessing for a specific use case?

Create a new profile (for example `cleaning_custom_v1`), register it, and select it with
`ml_preprocessing_profile`.

### Do profiles affect all providers?

No. Only the local ML summarizer applies them. LLM providers receive the transcript that
`transcript_cleaning_strategy` produced.

### Can I change a profile after results depend on it?

Technically yes, but do not. Create a new profile id so a result can still name the recipe that
made it.

---

## Related Documentation

- **[ADR-017: Registered Preprocessing Profiles](../adr/ADR-017-registered-preprocessing-profiles.md)** - Design decision rationale
- **[RFC-045: ML Model Optimization Guide](../rfc/RFC-045-ml-model-optimization-guide.md)** - How profiles figure in quality tuning
- **[API: Configuration](../api/CONFIGURATION.md)** - Technical API reference
- **[Audio Pipeline Guide](AUDIO_PIPELINE_GUIDE.md)** - Audio preprocessing, sponsor removal by the extension, and transcript sources
