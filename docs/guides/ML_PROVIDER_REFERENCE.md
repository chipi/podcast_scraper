# ML Provider Reference

This page is a technical reference for the unified local ML provider (`MLProvider`): its internal
pipelines, its key concepts and the architectural decisions behind transcript processing and
summarization. It does not teach a task; for configuration, see the
[Provider Configuration Quick Reference](PROVIDER_CONFIGURATION_QUICK_REFERENCE.md).

---

## Architectural Overview

The `MLProvider` is a unified implementation that handles three core capabilities using local machine learning models:

1. **Transcription**: Using **Whisper** (OpenAI's open-source model).
2. **Speaker detection** (spaCy NER). Added by an installed [extension](GLOSSARY.md#extension). The speaker stage attaches through `providers/extensible.py`. Without it, this repository detects no speakers.
3. **Summarization**: Using **Hugging Face Transformers** (BART, LED, PEGASUS).

### Overall ML Pipeline

```mermaid
flowchart TD
    subgraph MLProvider [MLProvider Unified Pipeline]
        direction TB
        Audio([Raw Audio]) --> Transcribe["Transcription Pipeline<br/>(Whisper)"]
        Metadata([Episode Metadata]) --> Detect["Speaker Detection Pipeline<br/>(spaCy)"]

        Transcribe --> Screenplay["Screenplay Formatting<br/>(Integration)"]
        Detect --> Screenplay

        Screenplay --> Preprocess["Preprocessing Pipeline<br/>(Sanitation)"]
        Preprocess --> Summarize["Summarization Pipeline<br/>(MAP-REDUCE)"]

        Summarize --> Results([Final Transcript + Summary])
    end

    style Transcribe fill:#d1ecf1
    style Detect fill:#d1ecf1
    style Preprocess fill:#fff3cd
    style Summarize fill:#ffd4a3
    style Results fill:#d4edda
```

### Key Concepts

* **Unified Implementation**: Matches the pattern of cloud providers (like OpenAI), where a single provider class orchestrates multiple tasks using shared underlying libraries.
* **Optimized Lazy Loading**: Models are loaded into memory only when first requested **and** only if the corresponding provider is configured to use local ML (e.g., Transformers won't load if `summary_provider="openai"`). This saves significant memory during hybrid cloud/local runs.
* **Device Awareness**: Automatic detection and utilization of the best available hardware accelerator:
  * **[MPS](GLOSSARY.md#mps)** (Apple Silicon GPU)
  * **CUDA** (NVIDIA GPU)
  * **CPU** (Fallback)
* **Thread Safety**: Explicitly marked as requiring separate instances per worker (`_requires_separate_instances = True`) because most Hugging Face and Whisper models are not natively thread-safe.

---

## Transcription Pipeline

The transcription pipeline converts raw audio into structured text with timing information.

### Workflow

```mermaid
flowchart LR
    Audio([Audio File]) --> Load[Audio Loading]
    Load --> Whisper[Whisper Invocation]
    Whisper --> Segments[Segment Generation]
    Segments --> Screenplay[Screenplay Formatting]
    Screenplay --> FinalTranscript([Structured Transcript])

    style Audio fill:#e1f5ff
    style FinalTranscript fill:#d4edda
```

1. **Audio Loading**: Loads MP3/WAV files.
2. **Whisper Invocation**: Transcribes using the configured model (e.g., `base.en`, `small.en`).
3. **Segment Generation**: Captures start/end timestamps for every sentence or phrase.
4. **Screenplay Formatting**: rotates through `num_speakers` speakers on silence gaps (`screenplay_gap`) to produce a "script-style" transcript (`format_screenplay_from_segments`). Speaker names come from an installed speaker stage; without one the labels are numbered.

### Whisper Device Detection

Whisper performance varies wildly based on hardware. The system prefers:

1. **MPS** for near-real-time transcription on Mac laptops.
2. **CUDA** for high-throughput processing on servers.
3. **CPU** using **FP32** (as **FP16** is unavailable on most CPUs).

---

## Speaker Detection Pipeline

> **Extension-provided.** This section describes the speaker stage an installed
> [extension](GLOSSARY.md#extension) adds (`providers/extensible.py`). This repository without an
> extension runs no speaker detection.

The system uses Named Entity Recognition (NER) to identify potential hosts and guests from episode metadata.

### Multi-stage analysis

```mermaid
flowchart TD
    Metadata([Feed & Episode Metadata]) --> Feed["Feed-Level Detection<br/>(RSS Title/Desc)"]
    Metadata --> Episode["Episode-Level Detection<br/>(Title/Desc)"]

    Feed --> NER["spaCy NER<br/>(PERSON Entities)"]
    Episode --> NER

    NER --> Heuristics["Pattern Heuristics<br/>(with, featuring)"]
    Heuristics --> Speakers([Detected Hosts & Guests])

    style Metadata fill:#e1f5ff
    style Speakers fill:#d4edda
```

1. **Feed-Level Detection**: Analyzes the podcast title and description to identify recurring hosts.
2. **Episode-Level Detection**: Analyzes specific episode titles (e.g., "Guest: John Doe") and descriptions.
3. **Pattern Heuristics**: Uses `spaCy` to identify `PERSON` entities and applies heuristics (e.g., "with", "featuring", "interviewing") to differentiate between hosts and guests.
4. **Cross-Episode Analysis**: (Optional) Analyzes patterns across multiple episodes to solidify host identification.

### Detection models

The system supports standard `spaCy` models:

* `en_core_web_sm`: Fastest, suitable for basic testing.
* `en_core_web_md`: Good balance of accuracy and speed.
* `en_core_web_lg`: Best accuracy for identifying names in noisy descriptions.
* `en_core_web_trf`: Transformer-based, higher quality; the default `ner_model`.

---

## Preprocessing Pipeline (Sanitation)

Before any text reaches a summarization model, it undergoes a multi-stage "hard cleaning" process. Hard cleaning prevents model hallucinations and "scaffolding echo" (a model repeating the prompt's own instructions); it is the single most important factor for both.

### Processing order

```mermaid
flowchart LR
    Raw[Raw Transcript] --> Credits[Credit Stripping]
    Credits --> Boilerplate[Boilerplate Removal]
    Boilerplate --> Timestamps[Timestamp Removal]
    Timestamps --> Norm[Speaker Normalization]
    Norm --> Artifacts[Artifact Removal]
    Artifacts --> Clean([Cleaned Transcript])

    style Raw fill:#e1f5ff
    style Clean fill:#d4edda
```

1. **Credit Stripping**: Removes grammatically perfect "credit blocks" (e.g., "Produced by...", "Music by..."). Models often latch onto these as high-confidence summary targets.
2. **Boilerplate Removal**: Strips website chrome like "Read more," "Back to top," and "Article continues below."
3. **Timestamp Removal**: Strips `[00:12:34]` markers to normalize the text for the encoder.
4. **Speaker Normalization**: Replaces generic labels (e.g., `SPEAKER 1:`) with actual names (if detected) or removes them to prevent "Speaker 1 said Speaker 1 said" loops.
5. **Artifact Removal**: Strips ML-specific artifacts like `TextColor`, `MUSIC`, and `[INAUDIBLE]` that BART/LED tend to copy verbatim.

---

## Summarization Pipeline (BART/LED Implementation)

The summarization system uses a **MAP-REDUCE** architecture designed to handle transcripts ranging from 5 minutes to 2 hours.

### Summarization flow

```mermaid
flowchart TD
    Start([Transcript Available]) --> CleanTranscript[Clean Transcript]
    CleanTranscript --> CheckSize{Text Size Check}
    CheckSize -->|Fits in Context| DirectSummarize[Direct Summarization]
    CheckSize -->|Too Long| StartMapReduce[Begin MAP-REDUCE]

    StartMapReduce --> ChunkText[Chunk Text]
    ChunkText --> MapPhase[MAP PHASE - Summarize Chunks]
    MapPhase --> ChunkSummaries[Chunk Summaries Generated]
    ChunkSummaries --> CombineSummaries[Combine Summaries]
    CombineSummaries --> CheckCombinedSize{Combined Size?}

    CheckCombinedSize -->|Small| SinglePass[Single-Pass Reduce]
    CheckCombinedSize -->|Medium| MiniMapReduce[Hierarchical Reduce]
    CheckCombinedSize -->|Large| Extractive[Extractive Approach]

    MiniMapReduce --> FinalAbstractive[Final Abstractive Reduce]
    Extractive --> FinalSummary
    SinglePass --> FinalAbstractive
    FinalAbstractive --> FinalSummary[Final Summary Generated]
    DirectSummarize --> FinalSummary

    FinalSummary --> ValidateSummary[Validate Summary]
    ValidateSummary --> StoreInMetadata[Store in Episode Metadata]
    StoreInMetadata --> Complete([Summarization Complete])

    style CleanTranscript fill:#fff3cd
    style MapPhase fill:#ffd4a3
    style MiniMapReduce fill:#d4a3ff
    style Extractive fill:#ffa3d4
    style SinglePass fill:#a3ffd4
    style FinalSummary fill:#d4edda
    style Complete fill:#d4edda
```

### MAP phase (compression)

Individual transcript chunks are summarized in parallel (on CPU) or sequentially (on GPU).

* **Chunking**: Token-based with 10% overlap. Encoder-decoder models (BART) are limited to 600 tokens per chunk.
* **Parallelism**: CPU uses `ThreadPoolExecutor` (up to 4 workers). GPU/MPS is sequential to avoid OOM.
* **Output**: Each chunk produces 80-160 tokens of bullet-style notes.

### REDUCE phase (synthesis)

The system dynamically selects a synthesis strategy based on the total token count of the combined chunk summaries:

| Strategy | Token Range | Logic |
| :--- | :--- | :--- |
| **Single-Pass Abstractive** | < 800 | Direct summarization of all combined notes. |
| **Hierarchical Reduce** | 800 - 3,500 (BART)<br>800 - 5,500 (LED) | Recursive chunking and summarizing until input is small enough for final pass. |
| **Transition Zone** | 3,500 - 4,500 (BART)<br>5,500 - 6,500 (LED) | Smoothly switches to extractive to avoid quality degradation. |
| **Extractive Fallback** | > 4,500 (BART)<br>> 6,500 (LED) | Selects representative chunks (start, middle, 25/50/75%, end) to form final summary. |

### Model selection

`summary_model` and `summary_reduce_model` take an alias, or the full Hugging Face ID of a model on the allowlist (`ALLOWED_HUGGINGFACE_MODELS` in `config_constants.py`). Any other model raises `ValueError`.

* **MAP models**:
  * `bart-small`: `facebook/bart-base` (~500MB). The MAP model of the default mode `ml_bart_led_autoresearch_v1`.
  * `bart-large`: `facebook/bart-large-cnn` (best BART quality, ~2GB)
  * `pegasus-cnn`: `google/pegasus-cnn_dailymail` (~2.5GB). The MAP model of the `ml_prod_authority_v1` mode, and the fallback when neither a mode nor `summary_model` is set.
* **REDUCE models**:
  * `long-fast`: `allenai/led-base-16384` (16k context, ~1GB). The REDUCE model of both modes above, and the fallback when neither a mode nor `summary_reduce_model` is set.
  * `long`: `allenai/led-large-16384` (16k context, ~2.5GB)

The default `summary_mode_id` is `ml_bart_led_autoresearch_v1`. The default mode never overrides a model you set: with `summary_model` or `summary_reduce_model` set and both `summary_mode_id` and `summary_mode_precedence` left unset, your model wins and the mode fills only what you leave unset. A mode you set yourself beside a model that it would replace stops the run with a config error naming both settings; set `summary_mode_precedence` to `mode` or `config` to say which wins. A mode and a model that name the same model agree.

---

## Performance and quality

### Performance characteristics

* **Direct Summarization**: <5s for transcripts ≤1024 tokens.
* **MAP-REDUCE**: ~3s per chunk (varies by hardware).
* **Memory**: High-quality models require 2-3GB of VRAM/RAM.

### Quality validation

The system applies several "safety gates" to the final summary:

1. **Repetition Detection**: Deduplicates repeated sentences or circular loops.
2. **Scaffolding Cleanup**: Strips instruction leaks (e.g., "Summarize the following:").
3. **Length Validation**: Flags if the summary is suspiciously close to the input length.

---

## Current state and frozen baseline

The BART/LED implementation is **stable and frozen**: it receives bug fixes, not behaviour changes.

### Known model-level limitations

The following issues are architectural limits of BART/LED, not bugs:

1. **Narrative Recap Bias**: Chronological retelling rather than insight synthesis.
2. **Weak Abstraction**: Struggles with "why this matters" conclusions.
3. **Quote Repetition**: Often repeats hedging language found in investigative reporting.

---

## Hybrid MAP-REDUCE (retired)

`summary_provider: hybrid_ml` (RFC-042) is retired: [ADR-154](../adr/ADR-154-hybrid-map-reduce-retirement.md)
found that the BART MAP preprocessing hurt a capable REDUCE model. The provider, its `hybrid_*`
config keys and the `llama-cpp-python` dependency are gone; `summary_provider` no longer accepts
`hybrid_ml`. For local summarization use `transformers` (BART/LED, above) or `summllama`.

## SummLlama (summary_provider: summllama)

Single-pass summarization with a causal LM (`DISLab/SummLlama3.2-3B` by default, `summllama_model`)
running in process: no daemon, no MAP/REDUCE (`providers/ml/summllama_provider.py`). For a local
model served over HTTP instead, use `ollama` ([Ollama Provider Guide](OLLAMA_PROVIDER_GUIDE.md)) or
`vllm` ([Provider Deep Dives](PROVIDER_DEEP_DIVES.md#10-vllm-qwen-and-the-litellm-gateway)).

---

## Other summarization and extraction options

The BART/LED implementation serves as the **Classic Summarizer Baseline**. Also available:

* **SummLlama** (`summllama`): single-pass local causal-LM summarization (above). Hybrid MAP-REDUCE (RFC-042) was retired by [ADR-154](../adr/ADR-154-hybrid-map-reduce-retirement.md).
* **Grounded Insights (GI)**: provided by an installed extension; this repository ships the model loaders it uses (embedding, `extractive_qa`, `nli_loader` under `providers/ml/`).
* **Knowledge Graph (KG)**: Implemented — entity and relationship extraction from transcripts via LLM-based pipelines.

---

## Hardware acceleration and scaling

The performance and feasibility of local ML models depend heavily on your hardware configuration.

### Device preferences

The system automatically detects and utilizes hardware accelerators:

1. **Apple Silicon ([MPS](GLOSSARY.md#mps))**: Highly efficient for both transcription and summarization. Unified memory allows running larger models (7B-14B) than typical consumer GPUs.
2. **NVIDIA (CUDA)**: The gold standard for high-throughput server processing.
3. **CPU**: Fallback mode. Uses FP32 for stability. Parallelism is achieved via `ThreadPoolExecutor` for map-phase chunks.

### MPS exclusive mode (Apple Silicon)

When both Whisper transcription and summarization use MPS, the pipeline serializes GPU work so the
two models do not compete for one GPU memory pool: all transcription finishes before summarization
starts, while downloads, RSS parsing and file I/O stay parallel. The setting is on by default.

| Where | Setting |
| :--- | :--- |
| Config file | `mps_exclusive: true` or `false` |
| CLI | `--mps-exclusive` (default) or `--no-mps-exclusive` |
| Environment | `MPS_EXCLUSIVE=1` or `MPS_EXCLUSIVE=0` |

When to turn it off, and how it interacts with `transcription_device` and `summarization_device`,
is under `MPS_EXCLUSIVE` in the [Configuration reference](../api/CONFIGURATION.md). MPS stability
problems are covered in the [Segfault Mitigation Guide](SEGFAULT_MITIGATION.md).

### Long content (30k-40k tokens)

A single context window of 40,000 tokens is not used, even on large-memory hardware: attention cost
grows quadratically and quality degrades in the middle of long inputs. The pipeline instead:

* Sends any content that exceeds the model's native context window (typically 600-1024 tokens for BART) through **MAP-REDUCE**.
* Spends extra RAM/VRAM on a larger model (`bart-large` instead of `bart-small`) and more parallel chunks, not on a longer context window.
* Consolidates extremely long transcripts with hierarchical reduction.

### Evidence stack and Grounded Insights (GIL)

The **evidence stack** provides embedding, extractive QA, and [NLI](GLOSSARY.md#nli) models used by the Grounded Insight Layer (GIL) when enabled. These load **lazily** (on first use when GIL or a dependent feature runs):

* **Embedding**: `embedding_loader` — sentence embeddings (e.g. MiniLM, mpnet); used for similarity and retrieval.
* **Extractive QA**: `extractive_qa` — question-answering over context; returns answer spans with character offsets and scores; used for quote extraction ("What evidence supports this insight?").
* **NLI**: `nli_loader` — premise/hypothesis entailment scoring; used to validate that a quote supports an insight.

Config keys: `embedding_model`, `extractive_qa_model`, `extractive_qa_device`, `nli_model`, `nli_device`. Model IDs can be aliases (e.g. `minilm-l6`, `roberta-squad2`, `nli-deberta-base`) or full HuggingFace IDs.

### Summarization strategies compared

| Strategy | Model Class | Context Handling |
| :--- | :--- | :--- |
| Classic Map-Reduce (`transformers`, stable) | Encoder-Decoder (BART/LED) | Fixed chunking (600 tokens) |
| Single-pass causal LM (`summllama`, or an LLM provider) | SummLlama 3.2-3B, or the provider's model | Whole transcript in one pass |
