"""The translation stage's one seam in the pipeline (RFC-124 / S2.2).

WHY ONE INSERTION POINT. Translation has to happen after the source transcript and its naming
exist and before anything reads English — which is every path that ends in
``generate_episode_metadata``: ASR, a transcript-cache hit, a direct download, a
publisher-supplied transcript, and every ``relabel_only`` / ``rediarize_only`` /
``retranscript`` cascade. They all converge there, so there is exactly one place to put this. Two
insertion points would mean two places for the decision to drift, and the drift would be silent:
an episode translated on one path and not the other looks identical on disk until an English
stage reads Spanish.

WHAT THIS STAGE DOES. The decision, the translation, the manifest block and the deadline
accounting. A non-English episode that needs translating is ``pending`` after the decision;
``_translate_episode`` then translates it through the configured provider and writes the
artifacts, ending ``translated`` or ``failed``. An episode stays ``pending`` only when the
translation cannot run here (no output directory or transcript path to work from).

EVERY EPISODE GETS A LEDGER ENTRY. THERE IS ONE PIPELINE, NOT A PER-LANGUAGE ONE.

ASR -> diarization -> naming -> translation -> summary -> GI -> KG runs for every episode in
every language. Translation is a stage in that graph; on an English episode it runs and finds
nothing to do, which is a RESULT, not an absence. So the block is written for every outcome,
``already_english`` included.

THIS REVERSES WHAT THIS MODULE DID FIRST, AND THE REVERSAL IS THE CORRECTION. The first version
withheld the block for English episodes to keep ``pipeline_composition_version`` from moving on
the 678 English episodes already on disk. Two things were wrong with that:

1. The hash exists to say WHICH PIPELINE SHAPE produced an episode. The pipeline gained a
   stage, so the hash moving is the hash working. Suppressing the record to hold a provenance
   value still is falsifying the description to avoid an operational inconvenience — and the
   inconvenience is real but one-time: a "reprocess below version X" query gets reissued once.

2. Worse, withholding it made the hash a function of the EPISODE'S LANGUAGE rather than of the
   code. Two episodes off the same commit produced different stage-graph hashes because one was
   Spanish. That is not a stable hash, it is a broken one, and it would split exactly the
   queries the hash exists to serve.

``ran`` distinguishes the two facts that remain: ``ran=False`` means the stage ran and produced
nothing (nothing to translate, flag off), ``ran=True`` means it attempted a translation. The
stage's PRESENCE says it was part of the pipeline; ``ran`` says what it did. Absence would have
said neither — which is the same measured-vs-defaulted confusion ``language_source`` exists to
prevent, one slice after Phase 0 built the machinery to prevent it.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from podcast_scraper.workflow.run_key import run_key_of

from ..languages import primary_language, resolve_config_language
from ..translation.factory import is_translation_configured
from ..utils.timeout import excluded_from_deadline

logger = logging.getLogger(__name__)

#: Nothing to translate, or the pipeline was not asked to.
STATUS_SKIPPED = "skipped"
#: A translation is owed and has not been produced. Not a failure — an unpaid debt.
STATUS_PENDING = "pending"
#: The English artifacts exist and are current. Written by S2.4, never by this slice.
STATUS_TRANSLATED = "translated"
#: A translation was attempted and did not produce a usable English artifact set.
STATUS_FAILED = "failed"

#: The decision said "translate this" and the work has not been attempted yet in THIS call.
#: `decide_translation` is pure, so it reports readiness; `run_translation_stage` does the work.
REASON_TRANSLATOR_READY = "ready"

#: Why a translation was skipped. A closed vocabulary so the corpus ledger can GROUP BY it.
REASON_ALREADY_TARGET_LANGUAGE = "already_english"
#: No translator endpoint is deployed, so there is nothing to call. A DEFECT when a non-English
#: language is enabled, not a decision — which is why it is distinct from every other reason
#: here. It replaced `flag_off`, and the difference matters: `flag_off` said "we chose not to
#: translate this", which turned out to be a choice nobody could coherently make (see the module
#: docstring).
REASON_NO_TRANSLATOR = "translator_not_configured"
REASON_NO_LANGUAGE = "no_language"
REASON_NO_TRANSCRIPT = "no_transcript"
REASON_NOT_IMPLEMENTED = "translator_not_wired"


@dataclass
class TranslationOutcome:
    """What the stage decided, in the shape the manifest and the caller both need."""

    status: str
    source_language: Optional[str] = None
    language_source: Optional[str] = None
    reason: Optional[str] = None
    duration_s: float = 0.0
    #: Units the episode packed to. ``0`` for every skip — translation did not run.
    units: int = 0
    units_failed: int = 0
    #: True only when the complete English artifact set is on disk. THE gate condition.
    english_ready: bool = False
    metrics: Dict[str, Any] = field(default_factory=dict)
    #: What happened to the episode's title and description (``TEXT_*``, #2776); empty when none
    #: was sent (an English episode, no translator). A field, so the block has one shape in every
    #: language.
    metadata_texts: Dict[str, str] = field(default_factory=dict)

    @property
    def ran(self) -> bool:
        """Whether the stage did work, as opposed to deciding it had none.

        ``pending`` counts as NOT having run: it means the stage looked, found work it cannot
        yet do, and said so. Reporting ``ran=True`` for it would put a stage that produced
        nothing in the same bucket as one that produced a translation.
        """
        return self.status in (STATUS_TRANSLATED, STATUS_FAILED)

    def to_metrics(self) -> Dict[str, Any]:
        """The translation stage's run-summary row.

        `language_source` travels beside `source_language` because the pair is the claim: `es`
        from the feed's own tag and `es` from a profile default are the same value with very
        different standing, and only the first makes the corpus a measured one.
        """
        out: Dict[str, Any] = {
            "status": self.status,
            "source_language": self.source_language,
            "language_source": self.language_source,
            "reason": self.reason,
            "metadata_texts": dict(self.metadata_texts),
        }
        out.update(self.metrics)
        return out


def decide_translation(
    cfg: Any,
    *,
    feed_language: Optional[str] = None,
    transcript_relpath: Optional[str] = None,
) -> TranslationOutcome:
    """The decision, with no side effects — so it can be reasoned about and tested alone.

    Order matters here. The language is resolved BEFORE the flag is consulted, so that an
    episode's recorded ``source_language`` is the same value whether the flag is on or off. If
    the flag short-circuited first, every episode processed with translation disabled would
    record a null language, and the corpus could not later be queried for "which episodes would
    need translating" — which is the question the flag's rollout depends on.
    """
    _raw, language, language_source = resolve_config_language(cfg, feed_language=feed_language)

    if not language:
        # An honest unknown. S0.7's guard refuses to transcribe in this state, so reaching here
        # means the transcript came from somewhere else (a publisher file, a cache hit).
        return TranslationOutcome(
            status=STATUS_SKIPPED,
            source_language=None,
            language_source=language_source,
            reason=REASON_NO_LANGUAGE,
        )

    if language == "en":
        return TranslationOutcome(
            status=STATUS_SKIPPED,
            source_language=language,
            language_source=language_source,
            reason=REASON_ALREADY_TARGET_LANGUAGE,
        )

    if not is_translation_configured(cfg):
        # Reaching here means the episode is non-English AND its language is `enabled: true`, so
        # an operator has already approved ingesting it. Having no translator deployed at that
        # point is a misconfiguration, not a policy: the episode will get a transcript and then
        # be blocked out of summary/GI/KG by the §5.3 completeness gate. Recorded so the ledger
        # can GROUP BY it and an operator sees a cause rather than a silent gap.
        return TranslationOutcome(
            status=STATUS_SKIPPED,
            source_language=language,
            language_source=language_source,
            reason=REASON_NO_TRANSLATOR,
        )

    if not transcript_relpath:
        return TranslationOutcome(
            status=STATUS_SKIPPED,
            source_language=language,
            language_source=language_source,
            reason=REASON_NO_TRANSCRIPT,
        )

    return TranslationOutcome(
        status=STATUS_PENDING,
        source_language=language,
        language_source=language_source,
        reason=REASON_TRANSLATOR_READY,
    )


def run_translation_stage(
    cfg: Any,
    *,
    feed_language: Optional[str] = None,
    transcript_relpath: Optional[str] = None,
    effective_output_dir: Optional[str] = None,
    episode_id: Optional[str] = None,
    feed_id: Optional[str] = None,
    run_id: Optional[str] = None,
    episode_title: Optional[str] = None,
    episode_description: Optional[str] = None,
    feed_title: Optional[str] = None,
) -> TranslationOutcome:
    """Decide, translate, and record. Never raises into metadata generation.

    THE DEADLINE CREDIT (#2230). The seam sits inside the block ``processing.py`` observes under
    the ``summarization_timeout`` key, so translation's wall time is excluded from it as it runs
    (``utils.timeout.excluded_from_deadline``) and an overrun alert keeps meaning "summary + GI +
    KG were slow". Until 2026-10-09 the credit was designed but never built, and a 41-minute
    Spanish episode with summary, GI and KG all off logged DEADLINE EXCEEDED on translation alone;
    the first credit landed only when translation ended, too late for one longer than the deadline.
    """
    # Excluded WHILE it runs, not credited afterwards: a credit that lands after the alarm
    # changes nothing, and a 70-minute Italian session's translation outlasts the 1200 s
    # deadline on its own (2026-10-12).
    with excluded_from_deadline():
        started = time.monotonic()
        try:
            outcome = decide_translation(
                cfg,
                feed_language=feed_language,
                transcript_relpath=transcript_relpath,
            )
        except Exception:  # noqa: BLE001 - a stage that produces nothing must not lose the episode
            logger.warning("translation: decision failed for %s", transcript_relpath, exc_info=True)
            outcome = TranslationOutcome(status=STATUS_SKIPPED, reason=REASON_NO_LANGUAGE)

        # THE WORK HAPPENS BEFORE THE CLOCK IS READ. An earlier version measured `duration_s` and
        # credited the deadline HERE, above the translation call — so it credited the decision's
        # microseconds, the manifest recorded ~0 for an episode that took minutes, and the whole
        # translation was charged to the `summarization_timeout` block it was supposed to be
        # excluded from. Every long translated episode would have logged "METADATA GENERATION
        # OVERRAN", bumped `summarization_deadline_overruns` and filed an incident — precisely the
        # misattribution this seam exists to prevent, reintroduced by measuring in the wrong order.
        if outcome.status == STATUS_PENDING and effective_output_dir and transcript_relpath:
            try:
                outcome = _translate_episode(
                    cfg,
                    outcome,
                    transcript_relpath=transcript_relpath,
                    effective_output_dir=effective_output_dir,
                    episode_title=episode_title,
                    episode_description=episode_description,
                    feed_title=feed_title,
                )
            except Exception as exc:  # noqa: BLE001 - see the docstring: never raise into metadata
                # "Never raises into metadata generation" was false: `create_translation_provider`
                # raises on an unknown provider id and `initialize()` raises on a served-model
                # mismatch, both of which escaped into processing.py's generic handler — episode
                # counted as an error, NO `metadata.json` written, backlog invisible. A translation
                # that cannot run is a recorded outcome, not a lost episode.
                # exc_info: without it a code bug (AttributeError, TypeError) becomes a one-line
                # `stage_error:AttributeError` in the manifest with no stack to debug from.
                logger.error(
                    "translation: the stage failed for %s (%s): %s",
                    transcript_relpath,
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
                outcome.status = STATUS_FAILED
                outcome.reason = f"stage_error:{type(exc).__name__}"

        if (
            outcome.status == STATUS_SKIPPED
            and outcome.reason in _METADATA_ONLY_REASONS
            and effective_output_dir
            and transcript_relpath
        ):
            # The transcript was not translated; the title and description still are (#2776).
            try:
                _translate_metadata_only(
                    cfg,
                    outcome,
                    transcript_relpath=transcript_relpath,
                    effective_output_dir=effective_output_dir,
                    episode_title=episode_title,
                    episode_description=episode_description,
                )
            except Exception:  # noqa: BLE001 - best effort: the source texts are served
                logger.warning(
                    "translation: the title and description of %s were not translated",
                    transcript_relpath,
                    exc_info=True,
                )

        outcome.duration_s = time.monotonic() - started

    if effective_output_dir and transcript_relpath:
        _record(
            outcome,
            effective_output_dir=effective_output_dir,
            transcript_relpath=transcript_relpath,
            episode_id=episode_id,
            feed_id=feed_id,
            run_id=run_id,
            run_key=run_key_of(cfg),
        )
    return outcome


def analysis_blocked_reason(
    cfg: Any,
    *,
    transcript_relpath: Optional[str],
    effective_output_dir: Optional[str],
    feed_language: Optional[str] = None,
) -> Optional[str]:
    """Why summary/GI/KG must NOT run for this episode, or ``None`` to proceed (RFC-124 §5.3).

    THE GATE, AS THE CONSUMERS SEE IT. The producer side withholds `.en.*` when a translation is
    incomplete; this is the half that stops the English stages reading the source anyway. Both
    halves are needed: without the check, a pending or failed translation falls straight through
    the resolver's precedence to `.adfree.txt` or `.txt` and runs English prompts over Spanish
    text — which §5.2 measured as confidently wrong rather than blind.

    ENGLISH EPISODES ARE NEVER BLOCKED, and the ordering here says so first: the check resolves
    the language before anything else, so the 678 English episodes in the corpus take one
    comparison and return. A gate that could stall the English pipeline in exchange for
    protecting the Spanish one would not be worth having.

    Returns a human-readable sentence, so the log line, the manifest and the metric all carry
    the same words — the same rule ``_unsupported_language_skip_reason`` follows.
    """
    from ..translation.artifacts import load_translation_json, translation_swap_happened

    _raw, language, _source = resolve_config_language(cfg, feed_language=feed_language)
    if not language or language == "en":
        return None
    if not transcript_relpath or not effective_output_dir:
        return None
    doc = load_translation_json(transcript_relpath, effective_output_dir)

    # TWO CONDITIONS: the swap happened AND the ledger does not say the set is unusable.
    #
    # The swap alone is not enough, and the gap was reachable. `write_analysis_base` returns None
    # only when the English body or its segments are unreadable, empty, or not a list — NOT when
    # there are simply no ads to cut, which yields an identity base. So a None there means the
    # render is broken, the stage records `failed`, and the gate — asking only "did the swap
    # happen?" — said PROCEED anyway. Summary, GI and KG then ran over the English body with its
    # ads still in it while the ledger and `translation_status` both reported failure.
    #
    # THE LEDGER, NOT THE AD-FREE FILE. An earlier attempt made this require `<base>.adfree.txt`
    # to exist and was reverted: a NATIVE ENGLISH episode with `save_adfree_transcript` off has no
    # such file either and is perfectly healthy, so requiring it would refuse a translated episode
    # in a state an English one runs in — the language branch D-39 forbids. Reading the ledger adds
    # no branch: this function already returns for English before reaching here, and an English
    # episode has no `translation.json` at all, so it can never be caught by this.
    #
    # (`english_withdrawn` is a legacy key name from when the response was to delete the `.en.*`
    # files. Nothing is deleted now; it means "every unit translated but the set is not
    # consumable". It keeps its name because it is already persisted in every ledger on disk.)
    if translation_swap_happened(transcript_relpath, effective_output_dir, language):
        if doc is None or not doc.english_withdrawn:
            return None
        return (
            f"episode language is {language!r} and the translation completed, but the ledger "
            "records the English set as NOT CONSUMABLE (the ANALYSIS body could not be built from "
            "it, which means the render or its segments are unreadable). Summary, GI and KG were "
            "SKIPPED rather than run over a body whose ad-free coordinate space does not exist "
            "(RFC-124 §5.3). Repair the translation and reprocess; the source transcript and every "
            "successful unit are on disk."
        )

    if doc is None:
        detail = "no translation was attempted"
    elif not doc.units and doc.skip_reason:
        # Only the title and description were translated (#2776).
        detail = f"the transcript was not translated ({doc.skip_reason})"
    elif doc.failed_units:
        detail = f"{len(doc.failed_units)} of {len(doc.units)} units failed to translate"
    else:
        detail = "the swap did not happen, so the canonical body is still the source language"
    return (
        f"episode language is {language!r} and there is no complete English artifact set "
        f"({detail}), so summary, GI and KG were SKIPPED rather than run over "
        f"{language!r} text with English prompts (RFC-124 §5.3). Repair the translation and "
        "reprocess; the source transcript and every successful unit are on disk."
    )


def _load_source_transcript(
    effective_output_dir: str, transcript_relpath: str, language: Optional[str] = None
) -> tuple[str, list]:
    """The SOURCE body and its own sidecar, by exact path. No precedence, by design.

    Paired deliberately: the sidecar is derived from the body's own base rather than resolved
    separately, which is the same rule :func:`transcript_resolution.load_transcript` follows —
    mixing a body with another variant's segments is the displacement bug this arc keeps meeting.

    IT FOLLOWS THE SWAP (D-44). Once translation has completed, the canonical ``<base>.txt`` holds
    the TRANSLATION and the source lives at ``<base>.<lang>.txt`` — so reading the canonical path on
    a second run would feed the model its own output. The integration test named
    ``TestTranslationReadsTheSourceNotItsOwnOutput`` caught exactly that: every unit missed the
    ledger's content-keyed cache (the text had changed from Spanish to English), so a resume
    re-translated all four units and the ledger's provenance would have recorded English as the
    source of its own translation.

    So: prefer the tagged source when it exists, else the canonical path. Both are exact lookups —
    this never searches a precedence list, because "which body was I spoken in" has one answer.
    """
    base, _ = os.path.splitext(transcript_relpath)
    rel = transcript_relpath
    normalized = primary_language(language)
    if normalized and normalized != "en":
        from ..translation.artifacts import source_text_relpath

        tagged = source_text_relpath(transcript_relpath, normalized)
        if os.path.isfile(os.path.join(effective_output_dir, tagged)):
            rel = tagged
            base, _ = os.path.splitext(tagged)
    text_path = os.path.join(effective_output_dir, rel)
    seg_path = os.path.join(effective_output_dir, base + ".segments.json")
    try:
        with open(text_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return "", []
    try:
        with open(seg_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return text, []
    return text, raw if isinstance(raw, list) else []


#: How many of the episode's opening sentences ride along as context for the title.
#: Two is enough to establish the subject and keeps the unit small — a title unit is sent per
#: episode and must stay cheap.
_TITLE_CONTEXT_SENTENCES = 2


def _translate_title(
    cfg: Any,
    provider: Any,
    episode_title: Optional[str],
    source_language: str,
    context_sentences: Optional[list] = None,
    *,
    what: str = "the episode title",
) -> Optional[str]:
    """A short text (*what*: the episode title, the show name, a category) in English, or ``None``.

    §5.4 C-6 needs the episode title in English because the roster reads it for host/guest context
    and NER candidate discovery. The show name and category go through here too since the operator
    amended D-42 (2026-12-10, ``run_show_translation``): the app is English. The show name inside
    the transcript body stays as spoken (``translation_protect_names``).

    BEST EFFORT, ALWAYS. A title is one short unit and it is not part of the completeness gate:
    a failure costs the roster some context and the naming stage falls back to the source title.
    It must never cost the episode its translation, which is why every exception is swallowed
    here rather than propagated into the unit loop's accounting.

    THE TITLE TRAVELS WITH CONTEXT (2026-10-01). It used to be sent as a unit holding ONE
    sentence, which is this module's own contract read backwards: "the unit is the translation
    CONTEXT; the sentence is the alignment atom". A one-sentence unit has no context by
    construction, and a title is the shortest, most ambiguous string in the episode.

    Measured: the German fixture's `Wege Bauen, Die Bleiben` came back as "Building bridges,
    creating connections that last" — both nouns invented — while the same conversation in es,
    it, fr and pt all produced the correct "Building Trails That Last." `Wege bauen` in isolation
    is genuinely ambiguous between literal path-building and the English idiom; the body never
    had the problem because its units carry neighbouring sentences.

    So the episode's opening sentences ride along in the same unit and only the FIRST translated
    sentence is taken. No extra request, no new provider API — the mechanism was already there
    and the title simply was not using it.
    """
    title = (episode_title or "").strip()
    if not title:
        return None
    try:
        from ..translation.units import TranslationUnit, UnitSentence

        # The title FIRST, so `sentences[0]` is the answer; the context after it, purely to tell
        # the model what the episode is about. Only the first result is read — the rest are
        # translated and discarded, which is the cost of the fix and is one short unit's worth.
        sents = [UnitSentence(sent_id="title.s01", text=title, char_start=0, char_end=0)]
        for i, ctx in enumerate(context_sentences or [], start=2):
            ctx_text = str(ctx or "").strip()
            if ctx_text:
                sents.append(
                    UnitSentence(sent_id=f"title.s{i:02d}", text=ctx_text, char_start=0, char_end=0)
                )
        unit = TranslationUnit(
            unit_id="title",
            turn_id="title",
            speaker_label="",
            # char_start/char_end are 0 because a title has no span in the screenplay — it is
            # not part of the transcript body at all. Nothing resolves a span against this unit:
            # it never enters `doc.units`, so `resolve_units_for_span` cannot see it and no
            # claim can be provenanced to it.
            sentences=sents,
        )
        result = provider.translate_unit(unit, source_language=source_language)
        sentences = result.get("sentences") or []
        if result.get("alignment") in ("sentence", "unit") and sentences:
            out = str(sentences[0].get("en_text") or "").strip()
            if out:
                logger.info("    translated %s: %r -> %r", what, title, out)
                return out
        logger.info("    %s did not translate; the source is read", what)
    except Exception:  # noqa: BLE001 - see the docstring
        logger.warning("    translating %s failed; the source is read", what, exc_info=True)
    return None


def _translate_units(
    provider: Any, units: List[Any], language: str, max_concurrency: int
) -> Dict[str, Dict[str, Any]]:
    """``{unit_id: translate_unit result}`` for *units*, up to *max_concurrency* in flight.

    Units are independent — each request carries only its own unit — and the caller assembles the
    ledger in unit order regardless. The server's wording is not reproducible run to run: measured
    on the DGX, 4 in flight matched a sequential run byte-for-byte on 65 of 84 units, the rest
    differing in wording only. Sent
    one at a time, a 41-minute Spanish episode took over 20 minutes against a vLLM server that
    batches concurrent requests (a Spanish show, 2026-10-09). The FIRST unit always goes alone: the
    provider resolves and caches its served-model and context checks on first use.
    """
    out: Dict[str, Dict[str, Any]] = {}
    if not units:
        return out
    first, rest = units[0], units[1:]
    out[first.unit_id] = provider.translate_unit(first, source_language=language)
    if max_concurrency <= 1:
        for unit in rest:
            out[unit.unit_id] = provider.translate_unit(unit, source_language=language)
        return out
    with ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="translate") as pool:
        futures = {
            unit.unit_id: pool.submit(provider.translate_unit, unit, source_language=language)
            for unit in rest
        }
        for unit_id, future in futures.items():
            out[unit_id] = future.result()
    return out


#: Why the transcript was not translated, for which the episode's title and description still are
#: (#2776: metadata translation does not wait on the transcript).
_METADATA_ONLY_REASONS = (REASON_NO_TRANSCRIPT, "not_a_diarized_screenplay", "nothing_to_translate")


def _pseudo_turn(cfg: Any, text: Optional[str], turn_id: str) -> Optional[tuple[str, list]]:
    """*text* as one turn of its own, split into sentences by the transcript's splitter (the
    ``speaker_turns`` hook): ``(text, turn dicts)``, or None when there is no text or no splitter.
    """
    from .. import stage_hooks

    body = (text or "").strip()
    if not body:
        return None
    segment = {
        "speaker_label": turn_id,
        "text": body,
        "start": 0.0,
        "end": 0.0,
        "char_start": 0,
        "char_end": len(body),
    }
    turns = stage_hooks.speaker_turns(
        [segment],
        screenplay_text=body,
        max_sentence_words=int(getattr(cfg, "translation_max_sentence_words", 0) or 0),
    )
    if turns is None:
        return None
    return body, [t.to_dict() for t in turns.turns]


def _opening_sentences(cfg: Any, text: Optional[str]) -> list[str]:
    """The first sentences of *text* that can tell the model what it is about: the title's
    context when there are no translation units to take it from."""
    turned = _pseudo_turn(cfg, (text or "")[:4000], "context")
    if turned is None:
        return []
    body, turn_dicts = turned
    out: list[str] = []
    for turn in turn_dicts:
        for sentence in turn.get("sentences") or []:
            found = body[int(sentence["char_start"]) : int(sentence["char_end"])].strip()
            if len(found) >= 20:
                out.append(found)
            if len(out) >= _TITLE_CONTEXT_SENTENCES:
                return out
    return out


def _translate_text(
    cfg: Any, provider: Any, text: Optional[str], language: str, turn_id: str
) -> Optional[str]:
    """*text* in English as the transcript is translated: one pseudo-turn, packed with the
    transcript's unit caps, the units' English joined in order. All or nothing: a failed unit
    is no English at all, never a half-translated text."""
    from ..translation.units import pack_units

    turned = _pseudo_turn(cfg, text, turn_id)
    if turned is None:
        return None
    body, turn_dicts = turned
    units = pack_units(
        turn_dicts,
        screenplay_text=body,
        source_language=language,
        max_input_tokens=int(getattr(provider, "MODEL_INPUT_TOKEN_LIMIT", 2048) or 2048),
        count_tokens=getattr(provider, "count_tokens", None),
        max_words=int(getattr(cfg, "translation_max_unit_words", 0) or 0),
    )
    if not units:
        return None
    results = _translate_units(
        provider, units, language, int(getattr(cfg, "translation_max_concurrency", 1) or 1)
    )
    parts: list[str] = []
    for unit in units:
        result = results.get(unit.unit_id) or {}
        sentences = result.get("sentences") or []
        if result.get("alignment") not in ("sentence", "unit") or not sentences:
            return None
        parts.extend(str(s.get("en_text") or "").strip() for s in sentences)
    return " ".join(p for p in parts if p) or None


#: What happened to one metadata text (the stage's metrics, ``metadata_texts``; the show's log
#: line). A closed vocabulary so a run summary can GROUP BY it.
TEXT_TRANSLATED = "translated"
#: Its source is unchanged since the last run, so its English was kept and nothing was sent.
TEXT_REUSED = "reused"
TEXT_FAILED = "failed"
#: Translated, but a link, address or handle of the source did not survive: not kept.
TEXT_LOST_LINK = "lost_link"
TEXT_NO_SOURCE = "no_source"


def _translate_description(
    cfg: Any, provider: Any, text: Optional[str], language: str, what: str
) -> tuple[Optional[str], str]:
    """A description in English and what happened (``TEXT_*``). No English when it failed, or a
    link, address or handle of the source did not survive (the source is served then). Best
    effort, as the title."""
    from ..translation.english import keeps_verbatim

    source = (text or "").strip()
    if not source:
        return None, TEXT_NO_SOURCE
    try:
        english = _translate_text(cfg, provider, source, language, what.replace(" ", "_"))
    except Exception:  # noqa: BLE001 - best effort: the source is served
        logger.warning("    translating %s failed; the source is served", what, exc_info=True)
        return None, TEXT_FAILED
    if english is None:
        logger.info("    %s did not translate; the source is served", what)
        return None, TEXT_FAILED
    if not keeps_verbatim(source, english):
        logger.info(
            "    %s lost a link, address or handle in translation; the source is served", what
        )
        return None, TEXT_LOST_LINK
    return english, TEXT_TRANSLATED


def _translate_metadata(
    cfg: Any,
    provider: Any,
    doc: Any,
    previous: Any,
    *,
    language: str,
    episode_title: Optional[str],
    episode_description: Optional[str],
    context_sentences: list[str],
) -> Dict[str, str]:
    """The episode's English title and description onto *doc*, each with its source's sha256,
    and what happened to each (``TEXT_*``, the stage's ``metadata_texts`` metric). A text whose
    source is unchanged since *previous* keeps its English and is not sent again."""
    from ..translation.english import english_title
    from ..translation.show_texts import source_sha256

    texts: Dict[str, str] = {}
    title_sha = source_sha256(episode_title)
    if title_sha is None:
        doc.title_en, texts["title"] = None, TEXT_NO_SOURCE
    elif previous is not None and previous.title_en and previous.title_source_sha256 == title_sha:
        doc.title_en, texts["title"] = previous.title_en, TEXT_REUSED
    else:
        raw = _translate_title(cfg, provider, episode_title, language, context_sentences)
        doc.title_en = english_title(str(episode_title).strip(), raw)
        texts["title"] = TEXT_TRANSLATED if doc.title_en else TEXT_FAILED
    doc.title_source_sha256 = title_sha

    description_sha = source_sha256(episode_description)
    if (
        description_sha is not None
        and previous is not None
        and previous.description_en
        and previous.description_source_sha256 == description_sha
    ):
        doc.description_en, texts["description"] = previous.description_en, TEXT_REUSED
    else:
        doc.description_en, texts["description"] = _translate_description(
            cfg, provider, episode_description, language, "the episode description"
        )
    doc.description_source_sha256 = description_sha
    return texts


def _translate_metadata_only(
    cfg: Any,
    outcome: TranslationOutcome,
    *,
    transcript_relpath: str,
    effective_output_dir: str,
    episode_title: Optional[str],
    episode_description: Optional[str],
) -> None:
    """The title and description of an episode whose transcript was not translated, into its
    ``translation.json`` (#2776): the app is English whatever happened to the transcript. A ledger
    that already holds units keeps them; a new one records why the transcript was skipped."""
    from ..translation.artifacts import (
        load_translation_json,
        TranslationDocument,
        write_translation_json,
    )
    from ..translation.factory import create_translation_provider

    language = outcome.source_language or ""
    previous = load_translation_json(transcript_relpath, effective_output_dir)
    if previous is not None and previous.units:
        doc = previous
    else:
        base, _ = os.path.splitext(transcript_relpath)
        doc = TranslationDocument(
            episode_slug=os.path.basename(base),
            source_language=language,
            model=getattr(cfg, "translate_model", None),
            source={"transcript_ref": transcript_relpath},
            skip_reason=outcome.reason,
        )
    source_text, _segments = _load_source_transcript(
        effective_output_dir, transcript_relpath, language
    )
    outcome.metadata_texts = _translate_metadata(
        cfg,
        create_translation_provider(cfg),
        doc,
        previous,
        language=language,
        episode_title=episode_title,
        episode_description=episode_description,
        context_sentences=_opening_sentences(cfg, source_text),
    )
    write_translation_json(doc, transcript_relpath, effective_output_dir)


def run_show_translation(
    cfg: Any,
    *,
    feed_dir: Any,
    feed_language: Optional[str],
    title: Optional[str],
    description: Optional[str],
    category: Optional[str],
) -> Optional[Dict[str, Any]]:
    """The show's English name, description and category into ``feeds/<feed>/show.translation.json``
    (``translation.show_texts``), once per feed per run, before the episodes. Returns the document,
    or None for an English show, no translator, a dry run, or a failure. Never raises into the run.

    A text is reused only when its source is unchanged and its English exists: a text that failed
    last time (English null, hash set) is sent again, as an episode's is.

    The show NAME is translated since the operator amended D-42 (2026-12-10): the app is English,
    and identity is the feed id, not the name (ENGLISH-ON-EVERY-SURFACE.md §5). The transcript
    still keeps the name as spoken (``translation_protect_names``)."""
    from datetime import datetime, timezone

    from ..translation.english import english_title
    from ..translation.factory import create_translation_provider
    from ..translation.show_texts import (
        apple_category,
        CATEGORY_APPLE,
        CATEGORY_TRANSLATED,
        load_show_translation,
        SHOW_FIELDS,
        show_translation_path,
        SHOW_TRANSLATION_VERSION,
        source_sha256,
    )
    from ..utils.atomic_io import write_json_atomic

    if getattr(cfg, "dry_run", False):
        return None
    with excluded_from_deadline():
        try:
            _raw, language, _source = resolve_config_language(cfg, feed_language=feed_language)
            if not language or language == "en" or not is_translation_configured(cfg):
                return None
            sources = {"title": title, "description": description, "category": category}
            shas = {f: source_sha256(sources[f]) for f in SHOW_FIELDS}
            previous = load_show_translation(feed_dir) or {}
            if previous.get("source_language") != language:
                previous = {}

            def reusable(field: str) -> bool:
                return (
                    shas[field] is not None
                    and previous.get(f"{field}_source_sha256") == shas[field]
                    and bool(previous.get(f"{field}_en"))
                )

            if previous and all(
                reusable(f) or (shas[f] is None and previous.get(f"{f}_source_sha256") is None)
                for f in SHOW_FIELDS
            ):
                return previous
            provider: Any = None
            fresh = False
            texts: Dict[str, str] = {}
            doc: Dict[str, Any] = {"version": SHOW_TRANSLATION_VERSION, "source_language": language}
            for f in SHOW_FIELDS:
                doc[f"{f}_source_sha256"] = shas[f]
                if reusable(f):
                    doc[f"{f}_en"] = previous.get(f"{f}_en")
                    if f == "category":
                        doc["category_how"] = previous.get("category_how")
                    texts[f] = TEXT_REUSED
                    continue
                doc[f"{f}_en"] = None
                if f == "category":
                    doc["category_how"] = None
                if shas[f] is None:
                    texts[f] = TEXT_NO_SOURCE
                    continue
                source = str(sources[f]).strip()
                if f == "category" and apple_category(source):
                    doc["category_en"], doc["category_how"] = apple_category(source), CATEGORY_APPLE
                    texts[f] = CATEGORY_APPLE
                    continue
                if provider is None:
                    provider = create_translation_provider(cfg)
                fresh = True
                if f == "description":
                    doc["description_en"], texts[f] = _translate_description(
                        cfg, provider, source, language, "the show description"
                    )
                    continue
                if f == "title":
                    raw = _translate_title(
                        cfg,
                        provider,
                        source,
                        language,
                        _opening_sentences(cfg, description),
                        what="the show name",
                    )
                    doc["title_en"] = english_title(source, raw)
                    texts[f] = TEXT_TRANSLATED if doc["title_en"] else TEXT_FAILED
                else:
                    english = english_title(
                        source,
                        _translate_title(cfg, provider, source, language, what="the category"),
                    )
                    mapped = apple_category(english)
                    doc["category_en"] = mapped or english
                    if mapped:
                        doc["category_how"] = CATEGORY_APPLE
                    elif english:
                        doc["category_how"] = CATEGORY_TRANSLATED
                    texts[f] = TEXT_TRANSLATED if english else TEXT_FAILED
            doc["model"] = (
                getattr(cfg, "translate_model", None)
                if fresh or not previous
                else previous.get("model")
            )
            doc["written_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            write_json_atomic(show_translation_path(feed_dir), doc)
            # The show step's metrics: one line per run with each text's outcome (``TEXT_*``, or
            # "apple" for a category kept as Apple's without a call).
            logger.log(
                logging.WARNING if TEXT_FAILED in texts.values() else logging.INFO,
                "    show texts in English: %s; name %r, category %r",
                texts,
                doc.get("title_en"),
                doc.get("category_en"),
            )
            return doc
        except Exception:  # noqa: BLE001 - best effort: the show is served in its source texts
            logger.warning("translation: the show texts were not translated", exc_info=True)
            return None


def _translate_episode(
    cfg: Any,
    outcome: TranslationOutcome,
    *,
    transcript_relpath: str,
    effective_output_dir: str,
    episode_title: Optional[str] = None,
    episode_description: Optional[str] = None,
    feed_title: Optional[str] = None,
) -> TranslationOutcome:
    """Pack, translate, write the ledger, and write the English render only when complete.

    THE GATE IS THE ABSENCE OF `.en.txt`, not a flag anyone has to remember to check. RFC-124
    §5.3: an episode without a complete English set skips summary, GI and KG. Because the
    resolver keys on file presence, not writing the render IS the gate — a partial render would
    be consumed as though it were whole by every stage and by the listener (D-36/D-38).
    """
    from .. import stage_hooks
    from ..translation.artifacts import (
        load_translation_json,
        translation_metrics,
        TranslationDocument,
        UNIT_FAILED,
        UNIT_OK,
        UnitRecord,
        unresolved_units,
        write_analysis_base,
        write_translated_artifacts,
        write_translation_json,
    )
    from ..translation.factory import create_translation_provider
    from ..translation.protected_terms import candidate_terms
    from ..translation.units import attach_context, attach_protected_terms, pack_units

    language = outcome.source_language or ""
    if not is_translation_configured(cfg):
        # Belt and braces: `decide_translation` already returns SKIPPED for this, so reaching
        # here means a caller drove the work directly. The CONSTANT, not the bare literal that
        # used to sit here — the reason vocabulary is documented as closed, and a literal
        # outside it is how a ledger ends up with two spellings of one state.
        outcome.status = STATUS_SKIPPED
        outcome.reason = REASON_NO_TRANSLATOR
        return outcome

    # TRANSLATION'S INPUT IS DEFINED, NOT RESOLVED. It reads the SOURCE body at the exact path
    # it was given, never through a purpose precedence.
    #
    # This was a bug first, and a dangerous one. `TranscriptPurpose.TIMELINE` prefers `.en.txt`
    # by D-38, so once an episode had been translated a second run resolved the ENGLISH body,
    # packed units from it, found no matching content keys (English text hashes differently
    # from Spanish), and re-translated English into English — overwriting the ledger with
    # garbage and calling the model for every unit. The resolver is for CONSUMERS choosing which
    # rendering to read; the producer of a rendering must never ask it what to read.
    source_text, source_segments = _load_source_transcript(
        effective_output_dir, transcript_relpath, language
    )
    if not source_text or not source_segments:
        outcome.status = STATUS_SKIPPED
        outcome.reason = REASON_NO_TRANSCRIPT
        return outcome

    # Turns are rebuilt rather than read from `turns.json`: the artifact stores no sentence text,
    # and rebuilding from the segments we just resolved guarantees the offsets index the body
    # we hold rather than a body written at some other time.
    # Without a speaker stage there is no screenplay to translate turn by turn (operator,
    # 2026-11-08: public alone does not translate).
    rendered = stage_hooks.screenplay(list(source_segments))
    if rendered is None or rendered[0] != source_text:
        outcome.status = STATUS_SKIPPED
        outcome.reason = "not_a_diarized_screenplay"
        return outcome
    rebuilt, offset_segments = rendered
    turns = stage_hooks.speaker_turns(
        offset_segments,
        screenplay_text=rebuilt,
        max_sentence_words=int(getattr(cfg, "translation_max_sentence_words", 0) or 0),
    )
    turn_dicts = [t.to_dict() for t in turns.turns]

    provider = create_translation_provider(cfg)
    units = pack_units(
        turn_dicts,
        screenplay_text=rebuilt,
        source_language=language,
        max_input_tokens=(
            getattr(provider, "MODEL_INPUT_TOKEN_LIMIT", 2048)
            if hasattr(provider, "MODEL_INPUT_TOKEN_LIMIT")
            else 2048
        ),
        count_tokens=getattr(provider, "count_tokens", None),
        max_words=int(getattr(cfg, "translation_max_unit_words", 0) or 0),
    )
    if bool(getattr(cfg, "translation_protect_names", False)):
        # The show's own title only. Measured 2026-10-10 (a Spanish show): protecting the
        # capitalised spans of the episode metadata too was a net loss -- places with an English
        # name ("América Latina") came back untranslated, and a placeholder lost the grammar around
        # it.
        attach_protected_terms(
            units,
            candidate_terms(show_title=feed_title, language=language),
            source_language=language,
        )
    context_sentences = int(getattr(cfg, "translation_context_sentences", 0) or 0)
    if context_sentences > 0:
        attach_context(
            units,
            context_sentences,
            source_language=language,
            max_input_tokens=int(getattr(provider, "MODEL_INPUT_TOKEN_LIMIT", 2048) or 2048),
            count_tokens=getattr(provider, "count_tokens", None),
        )
    if not units:
        outcome.status = STATUS_SKIPPED
        outcome.reason = "nothing_to_translate"
        return outcome

    previous = load_translation_json(transcript_relpath, effective_output_dir)
    todo = unresolved_units(units, previous)
    reused = {r.content_key: r for r in (previous.units if previous else []) if r.ok}
    if previous and len(todo) < len(units):
        logger.info(
            "    translation: reusing %d of %d units from the existing ledger (content-keyed)",
            len(units) - len(todo),
            len(units),
        )

    base, _ = os.path.splitext(transcript_relpath)
    doc = TranslationDocument(
        episode_slug=os.path.basename(base),
        source_language=language,
        model=getattr(cfg, "translate_model", None),
        source={"transcript_ref": transcript_relpath, "turns": len(turn_dicts)},
    )
    # CARRY THE PREVIOUS LEDGER'S PROVENANCE FORWARD. On the D-33 path this design advertises —
    # a relabel where every unit hits the content-keyed memory — NO unit is fresh, so nothing
    # would set `doc.prompt` and the ledger was rewritten with `prompt: null`. Worse, the model
    # was taken from the CURRENT config, re-attributing cached units to a model that never saw
    # them; every claim decorated afterwards then carried a null prompt hash and a wrong model.
    # The units did not change, so neither may their provenance.
    if previous is not None and todo:
        doc.prompt = previous.prompt or doc.prompt
    elif previous is not None:
        # Nothing was re-translated at all: the ledger describes exactly the previous run's work.
        doc.prompt = previous.prompt
        doc.model = previous.model or doc.model

    todo_ids = {u.unit_id for u in todo}
    fresh = _translate_units(
        provider,
        [u for u in units if u.unit_id in todo_ids or reused.get(u.content_key) is None],
        language,
        int(getattr(cfg, "translation_max_concurrency", 1) or 1),
    )
    for unit in units:
        if unit.unit_id not in todo_ids:
            cached = reused.get(unit.content_key)
            if cached is not None:
                doc.units.append(
                    UnitRecord(
                        unit_id=unit.unit_id,
                        turn_id=unit.turn_id,
                        content_key=unit.content_key,
                        status=UNIT_OK,
                        alignment=cached.alignment,
                        # Re-key the cached sentences onto THIS packing's sent_ids: the text is
                        # identical by content key, but the ids are turn-ordinal and may have
                        # been renumbered by a relabel.
                        sentences=[
                            {"sent_id": s.sent_id, "en_text": e.get("en_text", "")}
                            for s, e in zip(unit.sentences, cached.sentences)
                        ],
                        attempts=0,
                        # The CACHED unit keeps the model and prompt that produced its text.
                        # Falling back to the previous document's values covers a ledger written
                        # before these fields existed.
                        model=cached.model or (previous.model if previous else None),
                        prompt_sha256=cached.prompt_sha256
                        or ((previous.prompt or {}).get("sha256") if previous else None),
                        prompt_tokens=cached.prompt_tokens,
                        completion_tokens=cached.completion_tokens,
                        max_tokens_capped_from=cached.max_tokens_capped_from,
                        refusals=list(cached.refusals),
                        protected_terms=list(cached.protected_terms),
                    )
                )
                continue
        result = fresh[unit.unit_id]
        meta = result.get("metadata") or {}
        # A freshly translated unit's prompt wins: it is the one that actually produced text in
        # THIS run, and it is what a mixed ledger should be attributed to.
        if meta.get("prompt"):
            doc.prompt = meta["prompt"]
        ok = result.get("alignment") in ("sentence", "unit") and result.get("sentences")
        doc.units.append(
            UnitRecord(
                unit_id=unit.unit_id,
                turn_id=unit.turn_id,
                content_key=unit.content_key,
                status=UNIT_OK if ok else UNIT_FAILED,
                alignment=str(result.get("alignment") or "failed"),
                sentences=list(result.get("sentences") or []),
                error=meta.get("error"),
                attempts=int(meta.get("attempts") or 0),
                # A FRESH unit is attributed to this run's model and prompt.
                model=meta.get("model") or getattr(cfg, "translate_model", None),
                prompt_sha256=(meta.get("prompt") or {}).get("sha256"),
                prompt_tokens=meta.get("prompt_tokens"),
                completion_tokens=meta.get("completion_tokens"),
                max_tokens_capped_from=meta.get("max_tokens_capped_from"),
                refusals=[str(r) for r in (meta.get("refusals") or []) if r],
                protected_terms=[str(t) for t in (meta.get("protected_terms") or []) if t],
            )
        )

    # The EPISODE title and description (#2776; the show's texts are translated once per feed,
    # `run_show_translation`). §5.4 C-6 needs the title in English, because the roster reads it
    # for host/guest context and for NER candidate discovery: a Spanish title to an English NER
    # points the §5.2 hazard (recall 2/2, precision 67% -> 18%) at the one input naming trusts most.
    #
    # Best-effort by design: a failed title costs the roster some context, and the naming stage
    # falls back to the source title. It must never cost the episode its translation.
    # The episode's opening sentences go with the title — see `_translate_title`. Taken from the
    # SOURCE units (the model translates source -> English in one pass), and from the first unit
    # that carries any, so a leading backchannel ("Sí.") does not become the whole context.
    _title_context: list[str] = []
    for _u in units:
        for _s in getattr(_u, "sentences", []) or []:
            _text = str(getattr(_s, "text", "") or "").strip()
            if len(_text) >= 20:
                _title_context.append(_text)
            if len(_title_context) >= _TITLE_CONTEXT_SENTENCES:
                break
        if len(_title_context) >= _TITLE_CONTEXT_SENTENCES:
            break
    metadata_texts = _translate_metadata(
        cfg,
        provider,
        doc,
        previous,
        language=language,
        episode_title=episode_title,
        episode_description=episode_description,
        context_sentences=_title_context,
    )

    write_translation_json(doc, transcript_relpath, effective_output_dir)
    en_rel = write_translated_artifacts(
        doc, turn_dicts, units, transcript_relpath, effective_output_dir
    )
    adfree_rel = None
    if en_rel:
        # THE ENGLISH AD-FREE BASE IS NOT GOVERNED BY `save_adfree_transcript`, and a review
        # found why that matters. `.en.adfree.txt` is the ONLY English body in the ANALYSIS
        # coordinate space — the space GI's and KG's `char_start` live in. With the flag off,
        # `.en.txt` + `.en.segments.json` existed, the gate passed, `translation_status` said
        # `translated`, and then ANALYSIS fell through the absent `.en.adfree.txt` and the
        # deliberately-absent source `.adfree.txt` (S2.7) to the SPANISH `.txt` — English
        # prompts over Spanish, with provenance resolved against English segments. The flag
        # governs whether the SOURCE gets an ad-free derivative; it has no business deciding
        # whether the analysis base for a translated episode exists at all.
        adfree_rel = write_analysis_base(
            transcript_relpath,
            effective_output_dir,
            extra_cue_patterns=getattr(cfg, "crosspromo_cue_patterns", None),
        )
        if adfree_rel is None:
            # NOTHING IS DELETED HERE, and that is the D-44 change. This used to call
            # `_withdraw_english_render` to remove the `.en.*` files so ANALYSIS readers would
            # fall back to the source. Under the atomic swap there is no partial set to withdraw:
            # the swap either happened (canonical body holds the translation, source kept at its
            # tagged name) or it did not. Deleting the canonical body now would leave the episode
            # with NO body at all, which is worse than the state it is in.
            #
            # THE RECORD IS WHAT CHANGES, AND THE GATE READS THE RECORD. The flag set below is
            # what `analysis_blocked_reason` consults, so summary/GI/KG are skipped for this
            # episode.
            #
            # THIS COMMENT HAS BEEN WRONG TWICE, in opposite directions, which is why the
            # mechanism is spelled out rather than summarised. It first claimed the gate "checks
            # for this exact file" — it never did. It was then corrected to "NOTHING GATES ON IT",
            # and that became false on 2026-10-03 when the gate was taught to read
            # `english_withdrawn`; it sat here asserting that summary/GI/KG still ran over the
            # ad-laden body while they no longer did.
            #
            # WHAT THE GATE DOES NOT DO, because the distinction is the whole reason this took two
            # tries: it does not look for `<base>.adfree.txt`. Requiring that file was tried and
            # reverted — a NATIVE ENGLISH episode with `save_adfree_transcript` off has no such
            # file either and is perfectly healthy, so requiring it would refuse a translated
            # episode in a state an English one runs in, which is the language branch D-39 forbids.
            # The gate reads the LEDGER, which records a decision this stage made, and an English
            # episode has no `translation.json` to be caught by.
            logger.warning(
                "translation: %s translated and swapped, but the ANALYSIS base could not be "
                "built — recording `failed` so the gate blocks summary/GI/KG rather than letting "
                "them index a body with no ad-free coordinate space",
                transcript_relpath,
            )
            en_rel = None
            # And say so IN the ledger. `TranslationDocument.status` is derived from unit
            # outcomes, so with zero failed units it reads `translated` — and the API's
            # `translation_status` reads exactly that field, so it would report `translated` for
            # an episode with no English at all. The flag is what stops the ledger contradicting
            # the disk.
            doc.english_withdrawn = True
            write_translation_json(doc, transcript_relpath, effective_output_dir)

    outcome.units = len(doc.units)
    outcome.units_failed = len(doc.failed_units)
    outcome.english_ready = en_rel is not None
    outcome.metrics = translation_metrics(
        doc,
        units,
        fresh_unit_ids=set(fresh),
        max_concurrency=int(getattr(cfg, "translation_max_concurrency", 1) or 1),
    )
    outcome.metadata_texts = metadata_texts
    outcome.status = STATUS_TRANSLATED if en_rel else STATUS_FAILED
    if en_rel:
        outcome.reason = None
    elif adfree_rel is None and not doc.failed_units:
        # Distinct from `incomplete_translation`: every unit translated, but the ANALYSIS body
        # could not be written, so the render was withdrawn. Calling that "incomplete
        # translation" would send an operator looking for failed units that do not exist.
        outcome.reason = "adfree_base_failed"
    else:
        outcome.reason = "incomplete_translation"
    return outcome


def _record(
    outcome: TranslationOutcome,  # noqa: D401
    *,
    effective_output_dir: str,
    transcript_relpath: str,
    episode_id: Optional[str],
    feed_id: Optional[str],
    run_id: Optional[str],
    run_key: Optional[str] = None,
) -> None:
    from . import processing_manifest as pm

    try:
        pm.update_stage(
            effective_output_dir,
            transcript_relpath,
            "translation",
            pm.stage_block(
                ran=outcome.ran,
                method_version=pm.METHOD_VERSIONS["translation"],
                duration_s=outcome.duration_s,
                # Local GPU, so a measured zero rather than an unmeasured None. The GPU time is
                # not costed (S2.10 would make this a real number).
                cost_usd=0.0,
                metrics=outcome.to_metrics(),
            ),
            episode_id=episode_id,
            feed_id=feed_id,
            run_id=run_id,
            run_key=run_key,
        )
    except Exception:  # noqa: BLE001 - the manifest never fails the episode
        logger.debug("translation: manifest write failed", exc_info=True)
