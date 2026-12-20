# Audio Pipeline Guide

Operator and developer reference for **transcription**, **speaker attribution**, **API audio
chunking**, **commercial/sponsor cleaning**, and related provider paths.

For strategic architecture see [Architecture](../architecture/ARCHITECTURE.md). For every config
field see [CONFIGURATION.md](../api/CONFIGURATION.md). For CLI flags see [CLI.md](../api/CLI.md).

---

## What this repository ships, and what it does not

This repository registers **no built-in pipeline stages**
(`src/podcast_scraper/builtin_stage_hooks.py`). Speaker detection and neural diarization, ad
cleaning (sponsor/commercial cleaning and the ad-free transcript) and audio sync are provided by an
installed extension through `Extension.pipeline_hooks` (ADR-176,
[Extension seams](../adr/ADR-176-extension-seams-for-the-split.md)). Without one, each hook in
`podcast_scraper.stage_hooks` answers its plain default.

| Part | Ships here | Needs an installed extension |
| ---- | ---------- | ---------------------------- |
| Transcription providers (`whisper`, `tailnet_dgx_whisper`, `openai`, `gemini`, `mistral`, `groq`, `deepgram`, `moss`) and the fallback chain | yes | |
| Audio preprocessing (`preprocessing/audio`, ffmpeg) and API audio chunking (`AudioChunker`) | yes | |
| Provider-native speaker labels (Deepgram, Moss) and gap-based screenplay (`screenplay: true`) | yes | |
| Pattern-based transcript cleaning before summarization (`cleaning/pattern_based.py`) | yes | |
| Neural diarization (pyannote), speaker, host and guest naming | | yes |
| Sponsor/commercial removal and the ad-free transcript (`.adfree.*`) | | yes |

A public-only install therefore transcribes episodes and can render a gap-based or
provider-labelled screenplay. It does not run pyannote, detect or name speakers, or remove ads:
`remove_commercials` and `excise_ads` return the text unchanged and `adfree_base` writes nothing.
The `diarize`, `diarization_*` and `hf_token` settings below are accepted and validated by the
public config, but the pass they control runs in the extension. The pyannote stack
(`pyannote.audio`, `torchaudio`, `torchcodec`) is in neither the `[ml]` nor the `[dev]` extra
(`pyproject.toml`); the package that installs the diarization stage depends on it.

The sections on diarization, speaker resolution and commercial cleaning describe the behaviour of
that extension, so you know what to expect when one is installed. An *extension* is an installed
Python package that registers *stage hooks* (functions the pipeline calls at fixed points, such as
"name the speakers" or "cut the ads"); [ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)
defines the seam. This repository does not say which package to install: use the one your
deployment provides.

---

## Transcription providers

| Provider | Config value | When to use |
| -------- | ------------- | ----------- |
| Local Whisper | `whisper` | Default local path; supports gap-based screenplay, and neural diarization when the extension is installed |
| Self-hosted GPU Whisper (private network) | `tailnet_dgx_whisper` | Self-hosted GPU primary with a required non-DGX fallback (`transcription_fallback_provider(s)`); same diarize/screenplay rules as local Whisper |
| OpenAI | `openai` | Cloud STT (`whisper-1`) |
| Gemini | `gemini` | Cloud STT; plain text output |
| Mistral | `mistral` | Cloud STT; plain text output |
| Groq | `groq` | Cloud STT (Whisper models) |
| Deepgram | `deepgram` | Nova-3 with built-in utterance diarization in API response; requires `DEEPGRAM_API_KEY` / `[llm]` extra |
| Moss | `moss` | Cloud STT that returns the transcript and speaker labels in one pass |

`transcription_fallback_provider(s)` adds a fallback chain behind the primary provider.

**Diarization eligibility** (config validation, `config.py`): `whisper`, `tailnet_dgx_whisper`,
`openai`, `groq`, `deepgram` and `moss`. `diarize` defaults on for `whisper` and
`tailnet_dgx_whisper` and off for the other eligible providers unless set. `gemini` and `mistral`
cannot diarize: an explicit `diarize: true` with them raises a config error
(`PODCAST_SCRAPER_DIARIZE_LAX=1` restores the deprecated silent coercion). The diarizer is chosen
with `diarization_provider`: `local` (pyannote, the default), `tailnet_dgx`, `gemini`, `deepgram` or
`moss`. The pass itself is run by the extension (see above).

**Native screenplay:** `deepgram` and `moss` return speaker labels in the transcription call, so
their screenplay is built without a separate diarization pass, even with `diarize: false`.

---

## Publisher transcripts and the transcript cache

**Publisher transcripts.** When a feed offers a transcript, the pipeline downloads it instead of
transcribing the audio (`use_publisher_transcripts`, default on; off sends every episode to
transcription). A publisher transcript skips the repairs below, so its quality is the publisher's.
Three kinds are refused. A refused transcript is not a failed download: the
episode is transcribed from its audio instead
(`workflow/episode_processor.py`, `_REFUSED_TRANSCRIPT_REASONS`).

| Refusal | `transcript_source` | Why |
| ------- | ------------------- | --- |
| The file is HTML or JSON | `rejected_unusable_format` | The pipeline cannot turn the container into text |
| The transcript has no speaker turns | `rejected_no_speaker_turns` | Speaker attribution needs turns; transcription and diarization provide them |
| The transcript has no punctuation or capitals | `rejected_unpunctuated` | It has no sentence ends, which breaks everything that needs sentences |

**Transcript cache.** With `transcript_cache_enabled` (default on), a finished transcript is stored
under `.cache/transcripts` (or `transcript_cache_dir`) and replayed for the same audio. The cache
key is a hash of the start of the original audio file plus a fingerprint of four inputs: the
transcription provider that produced the text, its model, the preprocessing settings, and the
speaker stage that follows transcription (`dz=off` when nothing diarizes, else `dz=<diarization_provider>`;
`_speaker_stage_fingerprint` in `workflow/episode_processor.py`). A cache hit skips the speaker
stage, so a transcript stored by a run without that stage is not replayed to a run that has it.
The first run after you turn diarization on, or install the extension that provides it, misses the
cache once.

**Repairs after transcription.** The pipeline checks the Whisper result and records what it did in
the `.asr.json` sidecar next to the transcript (`workflow/episode_processor.py`):

| `.asr.json` key | What happened | Code |
| --------------- | ------------- | ---- |
| `digital_silence_trimmed` | Digital silence (true zeros) at either end of the audio was cut before transcription, because Whisper fills it with an invented line. The result is shifted back to episode time. | `transcription/digital_silence.py` |
| `invented_lines_removed` | Segments whose whole text is a subtitle credit or video sign-off that nobody said were dropped | `transcription/invented_lines.py` |
| `punctuation`, `unpunctuated_windows`, `punctuation_repair` | A transcript with no sentence punctuation was detected, and windows were transcribed again with a punctuated prompt | `transcription/punctuation.py`, `punctuation_repair.py` |
| `untranscribed_speech`, `speech_recovery` | Speech the diarizer heard but the transcript has no words for was cut out, transcribed alone and spliced in as segments tagged `recovered` | `transcription/gap_recovery.py` |
| `silent_gap_recovery`, `stretched_word_recovery`, `stretched_words` | Transcript gaps with no diarized voice, and words timed far longer than speech takes, were checked or transcribed again | `transcription/gap_recovery.py` |

The last two rows depend on the diarization pass, so they appear only when the extension ran it.
The setting `transcription_recover_silent_gaps` (default on) belongs to the extension, not to this
repository's config.

**Silence removal.** `preprocessing_silence_removal` is off by default. Removing interior silence
shortens the audio the transcriber sees, so every timestamp after a removed pause lands early. The
setting exists for audio whose timestamps you do not use.

---

## Persisted episode audio

With `persist_episode_media` (default on) the episode audio is kept under the corpus `media/`
directory, and `GET /api/corpus/media` serves it from a local `serve` process
(`server/routes/corpus_media.py`).

---

## Speaker detection and neural diarization (extension)

Speaker name detection (NER and heuristics over feed, title and description) and the neural
diarization pass are provided by an installed extension, not by this repository. The settings
below are the ones the public config defines for it.

Detected host/guest names are mapped onto screenplay speaker labels (gap-based or diarized).

### Gap-based screenplay (ships here)

With `screenplay: true`, and when no diarized labels exist, the transcription provider's
`format_screenplay_from_segments()` rotates speakers on silence gaps (`screenplay_gap`, default
1.25 s). This is **not** voice identity: the same speaker can be split across labels in rapid
exchanges.

### Neural diarization (extension)

After Whisper transcription, a **pyannote.audio** second pass assigns speaker IDs from voice
embeddings, aligned to Whisper segments by maximum overlap.

| Setting | Default | Notes |
| ------- | ------- | ----- |
| `diarize` | `true` for `whisper` and `tailnet_dgx_whisper`; `false` for `openai`, `groq`, `deepgram`, `moss` unless set | An explicit `diarize: true` with `gemini` or `mistral` raises a config error (unless `PODCAST_SCRAPER_DIARIZE_LAX=1`, deprecated) |
| `screenplay` | auto-enabled when `diarize=true` on Whisper paths | Explicit `screenplay: false` still respected |
| `hf_token` | from `HF_TOKEN` env or `~/.huggingface/token` | Required for gated pyannote models |
| `diarization_num_speakers` | auto | Set when speaker count is known |
| `diarization_min_speakers` | `2` | Auto-detect floor |
| `diarization_max_speakers` | `20` | Auto-detect ceiling |
| `diarization_device` | `auto` | `cpu`, `cuda`, or `mps` |
| `diarization_model` | `pyannote/speaker-diarization-community-1` | HuggingFace pipeline id (v4, gated: needs `HF_TOKEN`; 3.1 fallback) |
| `diarization_min_segment_ms` | `None` | Squelch: drop any speaker whose longest segment < this (ms); kills phantom micro-clusters, keeps real cameos. Per-feed overridable |

**Install:** the pyannote stack is not in this repository's extras. It comes with the package that
installs the diarization stage.

**CLI:** `--diarize`, `--no-diarize`, `--hf-token`, `--diarization-num-speakers`, etc. (the flags
are defined in `cli.py`; the pass they enable is the extension's).

When the pass fails (missing token, import error, runtime error), the extension logs the failure
and the episode keeps the gap-based screenplay.

---

## Host/guest resolution (extension)

The model, as implemented by the extension: **WHO comes from metadata; WHICH-VOICE comes from the
conversation; the roster is the one place the two fuse**. Transcription runs *before* diarization,
and diarization runs *before* the roster. Metadata detection (feed, title, description) happens
first and is carried in as constraints; it never reads the audio.

1. **Metadata (who).** Feed metadata states the hosts (the host count caps the roster); NER over
   title and description yields guests and everyone the episode names. The feed's `itunes:author`
   names travel with every episode and reach each naming call as roster input.
2. **Transcription (words).** Audio becomes a transcript and time-coded segments, raw, with ads
   still in and no labels. This step is in this repository.
3. **Diarization (which voice).** Anonymous `SPEAKER_00`, `SPEAKER_01`, ... clusters with
   per-voice segments. Ad regions are detected here and used to type which voices are ads.
4. **Roster resolution (the fusion).** Spoken self-introductions and on-air introductions
   ("my guest is X") name voices, snapping ASR spelling to the stated name; conversational acts
   ("welcome to the show" is a host act, "thanks for having me" a guest act) assign roles; an LLM
   names only the voices still unresolved, from a closed list.
5. **Durable output.** The ad-free transcript is written after labelling, the cleaned transcript
   used for summarization after that, and the speakers land in `.metadata.json` and
   `.manifest.json`.

Every voice, named or unnamed, carries a `role` of `host`, `guest`, or `unknown` in the
diagnostics sidecar; `role=unknown` is the explicit "cannot tell host vs guest" bucket.

The extension chooses its naming rules through a versioned labeling profile (its `labeling_profile`
setting, default `naming-4`), and records the profile in the per-episode sidecar.

---

## API audio chunking

Cloud transcription providers enforce upload size limits. **`AudioChunker`**
(`preprocessing/audio/chunker.py`) splits oversized files with ffmpeg stream-copy, transcribes each
chunk, and merges text with overlap deduplication.

Triggered from `workflow/episode_processor.py` when post-preprocess audio exceeds the provider cap
(`openai`, `groq`, `gemini`, `mistral`, `deepgram` and `moss`; `_API_CHUNKING_PROVIDERS`). The caps
are per-provider functions in `utils/audio_payload_limits.py`, not settings:

| Cap | Where it applies |
| --- | ---------------- |
| Bytes per request (`transcription_max_bytes`) | 25 MiB for `openai`, `groq` and any provider without its own value; 64 MiB for `gemini`; 500 MiB for `mistral`; 2 GiB for `deepgram` and `moss` |
| Duration per request (`transcription_max_chunk_duration_seconds`) | 1,400 s for OpenAI `gpt-4o-transcribe` and `gpt-4o-mini-transcribe`; 1,500 s for Mistral chat-style models (a model name with "transcribe" in it has no cap) and for `moss`; none for the other providers and models |

Local Whisper is not chunked by this mechanism.

---

## Commercial / sponsor cleaning (extension)

Sponsor removal runs through the `remove_commercials` stage hook. `preprocessing/core.py`
(`remove_sponsor_blocks`) delegates to it; without an owner the text comes back unchanged. The
extension's cleaner scores **text patterns** and **positional heuristics** (intro / mid-roll /
outro clusters) on transcript text, so it benefits all transcription providers. When diarization
segments are available, they adjust confidence (host monologue boost, guest disqualify,
duration/topic hints).

**What the ad cut removes.** The extension's ad cut produces the ad-free transcript
(`<base>.adfree.txt`) that grounded insights and quotes read:

- It runs an English and a German pattern set over every transcript, whatever language the feed
  declares, because German ad breaks occur inside feeds tagged English. Other languages have no
  pattern set.
- A sponsor read is cut with its opener and its body. A later sentence that names the sponsor in
  its capitalised form is cut too, when the same read gives an address or a code. Ordinary and
  lower-case words stay.
- Offsets that analysis stores (a quote's `char_start` and `char_end`) are positions in the served
  ad-free text, not in the raw transcript. When the corpus stores a served ad-free document, an
  ad-free file on disk is used only if its SHA-256 matches that document, and the document
  replaces it otherwise.

Without the extension none of this runs and the ad-free file is not written.

What ships here is the pattern-based cleaner used before summarization
(`cleaning/pattern_based.py`, `PatternBasedCleaner`), which the `transcript_cleaner` hook returns
for every strategy when no extension overrides it. See
[Preprocessing profiles](PREPROCESSING_PROFILES_GUIDE.md).

---

## Deepgram

```bash
export DEEPGRAM_API_KEY=your-key
python -m podcast_scraper.cli https://example.com/feed.xml \
  --transcription-provider deepgram \
  --deepgram-model nova-3
```

Config: `transcription_provider: deepgram`, `deepgram_api_key`, `deepgram_model` (default `nova-3`).
SDK ships in **`[llm]`** extra (`deepgram-sdk`).

Deepgram returns utterance-level speaker labels in the API response, separate from a local pyannote
diarization pass.

---

## Self-hosted GPU profile

[`cloud_with_dgx_primary.yaml`](https://github.com/chipi/podcast_scraper/blob/main/config/profiles/cloud_with_dgx_primary.yaml)
sets `transcription.primary: tailnet_dgx_whisper` with Deepgram as the fallback, plus
`screenplay: true`, `diarize: true` and `diarization_provider: tailnet_dgx`. With the default
`diarization_provider: local`, diarization would instead run on the pipeline host after
transcription, not on the remote GPU service.

`diarization_provider: tailnet_dgx` sends diarization to the GPU host (a diarize service on
`dgx_diarize_port`, model `dgx_diarize_model`). The
[`prod_dgx_full.yaml`](https://github.com/chipi/podcast_scraper/blob/main/config/profiles/prod_dgx_full.yaml)
profile uses it together with `tailnet_dgx_whisper` transcription. As above, the diarization pass
itself is the extension's.

---

## Deployment profiles (diarize / screenplay)

Local and DGX deployment profiles under `config/profiles/` set **`screenplay: true`** and
**`diarize: true`** by default. `cloud_quality` and `cloud_thin` transcribe with OpenAI and diarize
with a separate pass (`diarize: true`, `diarization_provider: deepgram`). `cloud_balanced`
transcribes with Deepgram, which labels speakers in the transcription call itself, so it sets
`diarize: false` and keeps the native screenplay.

Details: [Profiles README](https://github.com/chipi/podcast_scraper/blob/main/config/profiles/README.md) in the repository.

---

## Progress indicator

During local Whisper runs the batch-level transcription bar in the processing stage is the only
progress indicator; there is no per-episode bar.

---

## Troubleshooting quick reference

| Symptom | Likely cause | Action |
| ------- | ------------- | ------ |
| `diarize: true` but no speaker labels, no diarization sidecars | No extension installed that provides the diarization stage | Install it; this repository does not run pyannote |
| Diarization skipped with warning (extension installed) | No usable `HF_TOKEN`: both the default `community-1` and the `3.1` fallback are gated | Export `HF_TOKEN` for an account that accepted the model's terms; a fine-grained token also needs "public gated repositories" |
| Config error `diarize=true requires a transcription_provider…` | `diarize: true` with `gemini` or `mistral` | Use an eligible provider (`whisper`, `tailnet_dgx_whisper`, `openai`, `groq`, `deepgram`, `moss`) or drop `diarize` |
| An episode with a publisher transcript was transcribed anyway | The publisher transcript is HTML or JSON, has no speaker turns, or has no punctuation; the pipeline refuses it and transcribes the audio | Expected; see [Publisher transcripts and the transcript cache](#publisher-transcripts-and-the-transcript-cache) |
| No speaker labels after you turned `diarize` on, or after you installed the extension | A transcript cached by a run without the speaker stage; the key now includes that stage, so the first run after the change misses the cache | Expected once; a stale entry is not replayed. If labels are still missing, check that the extension is installed |
| Deepgram validation error | Missing API key | Set `DEEPGRAM_API_KEY` |
| Oversize API upload still fails | File exceeds chunk merge limits | Check ffmpeg; see chunker logs; lower preprocessing bitrate |

Full guide: [Troubleshooting](TROUBLESHOOTING.md).

---

## Overlap with the LLM stage

Audio work (Whisper, and diarization and screenplay formatting when present) does NOT block LLM
work (metadata, summary, KG) at the pipeline level. The orchestration
starts a dedicated **ProcessingProcessor** thread that consumes a
`processing_jobs` queue populated by the transcription thread the moment a
transcript is saved. So `transcript(ep1) → LLM(ep1)` runs concurrently with
`transcript(ep2)`.

- **Knob:** `transcription_parallelism` (default 1) drives how many episodes
  are transcribed simultaneously. **Whisper local is safest at 1** (GPU/CPU
  contention). **API providers** (OpenAI, Deepgram, self-hosted GPU) can safely go higher.
- **Knob:** `processing_parallelism` (default 2) drives how many episodes are
  in LLM work simultaneously. Rate-limit-bounded for API summarizers.

**MPS exclusive mode** is the one place we deliberately serialize. When both
Whisper AND local summarization run on Apple MPS (single GPU), the pipeline
holds LLM work until all transcription is done (`should_serialize_mps`, computed in
`workflow/orchestration.py` and honoured in `workflow/stages/processing.py`). On dedicated hardware
(Whisper on GPU + LLM via API/GPU host) the two overlap in full.

**How to check whether overlap is actually happening** — every run's summary
JSON reports `processing_overlap_ratio`, `processing_thread_busy_ratio`,
`processing_thread_queue_idle_seconds`, `inline_processed_episodes_count`,
`safety_net_processed_episodes_count`, and
`handoff_latency_seconds_per_episode`. Cross-referenced in
[Pipeline and workflow](PIPELINE_AND_WORKFLOW.md#parallelism-observability-1180).

## Related documents

- [DEPENDENCIES_GUIDE.md](DEPENDENCIES_GUIDE.md) — extras and what they install
- [PREPROCESSING_PROFILES_GUIDE.md](PREPROCESSING_PROFILES_GUIDE.md) — text cleaning profiles (includes sponsor step)
