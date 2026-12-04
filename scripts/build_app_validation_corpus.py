#!/usr/bin/env python3
"""Build a committed, deterministic validation corpus for the CONSUMER app.

This is the consumer "Learning Player" analogue of
``scripts/build_synthetic_validation_corpus.py`` (the viewer's Tier-3 corpus
generator). It deterministically constructs a schema-shaped corpus from the
checked-in text fixtures — ``tests/fixtures/rss/*.xml`` +
``tests/fixtures/transcripts/<FIXTURES_VERSION>/*.txt`` — with **no pipeline and
no ML**. The output is committed under ``tests/fixtures/app-validation-corpus``
so the app's Playwright e2e runs against a stable, version-pinned corpus the
consumer API can serve directly (no generate-at-setup step).

It REUSES the viewer generator's proven construction helpers (``build_gi``,
``build_kg``, ``parse_diarized_segments``, ``format_screenplay_with_offsets``,
``read_transcript_excerpts``, ``slug``, ``stable_feed_id``,
``parse_rss_feed_metadata``) so the GI/KG artifacts can't drift from what the
backend readers expect — exactly the same artifact shapes the viewer corpus
uses (``gi_view`` / ``kg_view`` read them defensively).

It differs from the viewer corpus only in the *on-disk layout* and the *extra
fields the consumer readers require*, derived from studying the consumer readers:

* Run-dir layout
  ``feeds/<show>/run_<tag>/metadata/<ep>.{metadata,gi,kg,bridge}.json`` and
  ``feeds/<show>/run_<tag>/transcripts/<ep>.{txt,segments.json}`` — what
  ``corpus_catalog`` / ``corpus_scope.discover_metadata_files`` expect. The
  ``.bridge.json`` sidecar (topic identities mirroring the GI) is what
  ``iter_cil_episode_bundles`` pairs with the GI so the #1146 perspectives
  surface reads real speaker-attributed insights (see ``_bridge_from_gi``).
* ``metadata.content.transcript_file_path`` stored **run-relative**
  (``transcripts/<ep>.txt``) — ``content_source.transcript_corpus_relpath``
  joins it onto the run dir.
* RAW canonical ``<ep>.segments.json`` (NOT ``.adfree.segments.json``) — the
  consumer player streams the original audio, so ``segments_view`` prefers raw.
* ``metadata.content.media_url`` (+ ``media_type``) — ``app_audio_bridge`` /
  the audio-source route read these for direct playback.
* ``search/topic_clusters.json`` with multi-member clusters — the Profile
  interests picker (``top_themes_by_member_count``) and discover ranking read
  it.

Usage::

    python scripts/build_app_validation_corpus.py \\
        [--rss-dir tests/fixtures/rss] \\
        [--transcripts-dir tests/fixtures/transcripts/<version>] \\
        [--output tests/fixtures/app-validation-corpus] \\
        [--max-feeds 3] [--max-episodes-per-feed N]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Reuse the viewer generator's construction helpers verbatim (do NOT modify that
# script's output). Importing as a module keeps GI/KG artifact shapes identical to
# the viewer corpus, so the backend readers can't drift between the two.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

# normalize_language_tag is re-exported from the sibling rather than imported through a
# second sys.path dance. Both generators normalize exactly as the pipeline does, so a
# fixture cannot disagree with production about what a language tag means (#2185).
from build_synthetic_validation_corpus import (  # noqa: E402
    about_topic_ids,
    build_gi,
    build_kg,
    episode_topics_for,
    fixture_kg,
    format_screenplay_with_offsets,
    is_greeting_or_filler,
    normalize_language_tag,
    parse_diarized_segments,
    parse_rss_feed_metadata,
    slug,
    topic_id,
    topic_label_from_id,
    UNLABELLED_TOPIC_IDS,
)

# Three clearly-distinct consumer shows (canonical RSS per podcast). Chosen so the
# app surfaces (Home/What's-new, Player insights+entities, Profile interests, Queue)
# all have real data. Mirrors the show names the app e2e specs reference.
APP_SHOWS: list[tuple[str, str]] = [
    ("p05_investing", "p05"),  # Long Horizon Notes — investing
    ("p02_software", "p02"),  # Practical Systems — software/SRE
    ("p03_scuba", "p03"),  # Below the Surface — scuba diving
    # #1148: promoted into the wired set so the risk-management ↔ systems-thinking
    # overlap web spans all 9 shows (perspectives / clusters / discovery / recs).
    ("p04_photo", "p04"),  # Frame & Light — photography
    ("p01_mtb", "p01"),  # Singletrack Sessions — mountain biking
    ("p07_sustainability", "p07"),  # The Long View — sustainability
    # These three carry the detection-shape edge cases (low-grounding, NER-evading
    # host, cross-show recurring guests). Their RSS fixtures are themed for other
    # shows, so SHOW_META_OVERRIDE restores the v3 identity below.
    ("p06_edge_cases", "p06"),  # The Drift — low-grounding dialogue
    ("p08_solar", "p08"),  # Public Hour — NPR-shape / zero_host_ner
    ("p09_biohacking", "p09"),  # Cross-Show — recurring-guest web
    # The SPANISH counterpart of p01 (#2169). Same show, same Maya, same Liam Verbeek, same two
    # sponsor reads — only the language differs, which is what makes it a control: anything the
    # pipeline does differently here is attributable to language and not to content. Its feed
    # declares <language>es-ES</language> and `es` is enabled as of 2026-09-30, so this is a
    # show the pipeline processes rather than a metadata fixture.
    ("p10_spanish", "p10"),  # Sesiones de Sendero — Spanish
    # Four more, 2026-10-01, on the shape `es` proved. Parallel CONTENT (so a translation can be
    # compared against one known meaning across five languages) and their OWN people (so one host
    # does not end up spanning seven feeds and drowning the entity-identity signal).
    ("p11_italian", "p11"),  # Sentieri d'Autore — Italian
    ("p12_french", "p12"),  # Sessions Sentier — French
    ("p13_german", "p13"),  # Pfadgespräche — German
    ("p14_portuguese", "p14"),  # Sessões de Trilha — Portuguese
]

# p06/p08/p09 RSS fixtures are themed for other shows (edge_cases / solar /
# biohacking); override the display metadata to the v3 show identity when wiring
# them as consumer shows (#1148).
SHOW_META_OVERRIDE: dict[str, dict[str, str]] = {
    "p06": {
        "display_title": "The Drift",
        "description": "Dialogue-heavy, meandering long-form interviews.",
    },
    "p08": {
        "display_title": "Public Hour",
        "description": "NPR-shape public-radio conversations.",
    },
    "p09": {
        "display_title": "Cross-Show",
        "description": "Recurring guests from other shows revisit their positions.",
    },
}


def _legacy_publish_date(ordinal: int) -> str:
    """Fallback publish date for an episode with no authored ground truth.

    The old form was ``f"2026-01-{28 - ordinal:02d}"``, which is a day-of-month
    subtraction pretending to be date arithmetic. It holds only while the whole
    corpus fits in 27 episodes; past that it yields ``2026-01-00`` and then
    ``2026-01--1``, and the build dies inside ``datetime.fromisoformat`` several
    frames from the cause. The corpus passed 27 long ago — 8 of the 36 episodes
    already computed a non-positive day and were saved only by having authored
    dates. The first episode without one crashed the build.

    Real date arithmetic instead: same newest-first ordering, no ceiling.
    """
    return (date(2026, 1, 28) - timedelta(days=ordinal)).isoformat()


def _publish_date_for(ep_label: str, gt_dir: Path) -> str | None:
    """Publish date from the v3 ground truth (CORPUS_EPOCH + publish_offset_days).

    Returns the authored ``publish_date`` (``YYYY-MM-DD``) when the episode set
    ``publish_offset_days`` (#1148 time spread), else ``None`` so the caller
    falls back to the legacy single-month scheme. This is what gives
    ``temporal_velocity`` a real multi-month signal.
    """
    gt = gt_dir / f"{ep_label}.json"
    if not gt.is_file():
        return None
    try:
        pd = json.loads(gt.read_text(encoding="utf-8")).get("publish_date")
    except (OSError, ValueError):
        return None
    return pd if isinstance(pd, str) else None


#: Real pipeline summaries, captured as committed INPUTS.
CAPTURED_SUMMARY_DIR = Path("tests/fixtures/pipeline-summaries")


#: Real extracted topics, captured from a pipeline run — the KG counterpart of
#: CAPTURED_SUMMARY_DIR.
CAPTURED_KG_DIR = Path("tests/fixtures/pipeline-kg")


#: Real ENGLISH RENDERS captured from a pipeline run. Named `.en.*` before D-44; since the atomic
#: swap the English IS the canonical `<stem>.txt` and the source is the language-tagged file.
#:
#: The third leg of the same loop, and the one whose absence was invisible. Summaries and topics
#: were captured because they are expensive to regenerate; the English render was not, because it
#: looked like a derived file. It is not — RFC-124 makes the ABSENCE of `.en.txt` mean "no complete
#: translation exists", so a corpus without it does not read as half-built, it reads as five
#: untranslated episodes, and the indexer then correctly emits a single source-language layer.
#: RFC-124 §6.2's two-layer path got no corpus coverage at all while appearing to be covered.
CAPTURED_RENDER_DIR = Path("tests/fixtures/pipeline-renders")

#: The suffixes a captured render carries, and the ONLY ones `_replay_english_stack` writes back.
#:
#: An ALLOW-LIST, not "every canonical sibling", because a run produces more than the corpus
#: wants: `.anon.txt` (D-40's pre-naming view), `.turns.json` (a structural view no consumer
#: reads yet), `.manifest.json` (run bookkeeping) and `.speakers.diagnostics.json` (which the
#: builder writes itself from its own diarization replay). Replaying those would give the ten
#: `e02`/`e03` episodes files the five committed `e01` captures do not have, so the corpus would
#: be internally inconsistent in a way no test looks for. These seven are exactly the keys in
#: `pipeline-renders/v3/p10_e01.json`, which is the shape being matched.
#:
#: The SOURCE-language files (`<stem>.es.txt` and friends) are absent on purpose: the builder
#: writes the source body to the canonical names itself, and `_replay_english_stack` moves it
#: aside before laying this stack down. Capturing the source would make the replay write it twice.
CAPTURED_STACK_SUFFIXES: tuple[str, ...] = (
    "txt",
    "segments.json",
    "cleaned.txt",
    "adfree.txt",
    "adfree.segments.json",
    "adfree.admap.json",
    "translation.json",
)


def _captured_render_for(ep_label: str, version: str) -> dict[str, Any] | None:
    """The English render a REAL translation produced for this episode, replayed from disk."""
    path = CAPTURED_RENDER_DIR / version / f"{ep_label}.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    render = doc.get("render") if isinstance(doc, dict) else None
    if not isinstance(render, dict) or not str(render.get("text") or "").strip():
        return None
    return render


def _capture_english_renders(
    pipeline_outputs: dict[str, Any], version: str, run_root: Path
) -> tuple[int, list[str]]:
    """Write this run's `.en.*` artifacts back out as committed fixture INPUTS.

    Only episodes the run actually translated have one, so an English episode being skipped here
    is the correct outcome rather than a miss — which is why the skip list is returned and
    reported rather than warned about.

    Returns ``(written, skipped_episode_labels)``.
    """
    out_dir = CAPTURED_RENDER_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    written, skipped = 0, []
    for ep_label, payload in sorted(pipeline_outputs.items()):
        if not isinstance(payload, dict):
            continue
        text = str(payload.get("english_render") or "").strip()
        if not text:
            skipped.append(f"{ep_label} (no .en.txt in the run — not translated)")
            continue
        doc = {
            "episode_id": ep_label,
            "captured_from": str(run_root),
            "captured_at": stamp,
            "provenance": (
                "captured by build_app_validation_corpus.py --capture-summaries " f"from {run_root}"
            ),
            "render": {
                "text": text,
                "segments": payload.get("english_segments") or [],
                "stack": payload.get("english_stack") or {},
                "source_language": payload.get("source_language"),
                #: Replay needs this to move the source body aside before laying the stack down.
                "source_suffix": payload.get("source_suffix"),
                "translated_title": payload.get("translated_title"),
                "translation_status": payload.get("translation_status"),
            },
        }
        (out_dir / f"{ep_label}.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written += 1
    return written, skipped


def _captured_topics_for(ep_label: str, version: str) -> list[str]:
    """The topic ids of `_captured_topic_labels`, in its order."""
    return list(_captured_topic_labels(ep_label, version))


def _captured_topic_labels(ep_label: str, version: str) -> dict[str, str]:
    """Topic ids a REAL extraction produced for this episode, each to the label it recorded,
    replayed from disk.

    ADDED TO the authored topics, never substituted for them, and the distinction is the whole
    design. Measured over the 44 episodes of the 2026-10-01 run:

        321 distinct topics, 34 on more than one episode, ZERO on every episode
        the same conversation in six languages shared 2 of its 10 topic ids
        `topic:second-order-effects` (18 eps) and `topic:second-order-effect` (6 eps) are
            two topics, split by a trailing `s`

    So extraction has no canonicalisation: one concept becomes many ids, worse across languages
    but demonstrably not caused by them. That is a real property of the product and a fixture
    carrying real output SHOULD expose it.

    It does carry cross-show overlap. This note used to say real extraction "produces almost none"
    at this corpus size, which justified stamping umbrella topics on every episode; measured again
    on the 55-episode corpus (2026-10-12), extraction alone shares 48 topics across two or more
    shows, and with the ground-truth topics 57 — so the stamps are gone (see the note where they
    were defined).

    Labelled: the corpus's `ground_truth/extracted_topics.json` lists them per KG file.
    """
    path = CAPTURED_KG_DIR / version / f"{ep_label}.json"
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, str] = {}
    for entry in doc.get("topics") or []:
        old = str((entry or {}).get("id") or "").strip()
        if not old.startswith("topic:"):
            continue
        # The run recorded its label; the id is re-minted from it (CADR-003), as the pipeline
        # mints it now. The recording keeps the id that run wrote.
        label = str((entry or {}).get("label") or "").strip() or old.split(":", 1)[1].replace(
            "-", " "
        )
        # Two labels of one episode on one id are one topic, labelled by the first (as KG mints).
        out.setdefault(topic_id(label), label)
    return out


def _add_extracted_topics(
    kg: dict[str, Any], topic_ids: list[str], episode_id: str, labels: dict[str, str]
) -> int:
    """Add REAL extracted topics to the KG, marked `topic_source: "extracted"` while it is built.

    The authored ones carry no such marker. KG 3.0 has no such property, so the writer
    (`fixture_kg().write_kg`) takes it off the node and the build writes the split to the corpus's
    `ground_truth/extracted_topics.json`: the two stay tellable apart in the committed corpus.
    That matters more than it sounds: a reader who cannot tell which topics a model produced from
    which a human wrote cannot use this corpus to measure extraction at all, and
    the mix would quietly become "the fixture's topics" to everyone downstream.

    Returns how many were added.
    """
    have = {n.get("id") for n in kg.get("nodes", [])}
    ep_node = f"episode:{episode_id}"
    added = 0
    for tid in topic_ids:
        if tid in have:
            continue
        kg.setdefault("nodes", []).append(
            {
                "id": tid,
                "type": "Topic",
                "properties": {
                    "label": labels.get(tid) or topic_label_from_id(tid),
                    #: Marks model output until the KG is written (see the docstring).
                    "topic_source": "extracted",
                },
            }
        )
        kg.setdefault("edges", []).append({"source": ep_node, "target": tid, "type": "MENTIONS"})
        added += 1
    return added


def _captured_summary_for(ep_label: str, version: str) -> dict[str, Any] | None:
    """A real pipeline summary, replayed from disk instead of regenerated on a GPU.

    WHY THIS EXISTS. A summary produced by `--pipeline-run` used to live in exactly one place:
    the built `metadata.json`, which is an OUTPUT. So running the builder without that flag —
    the obvious thing to do after adding a show — silently replaced 38 real summaries with a
    transcript excerpt, and the only way back was another run of Deepgram plus an LLM gateway
    over the whole corpus. That happened during the multilingual arc and cost a `git checkout` of
    the entire corpus directory, which then also reverted an unrelated migration that had been
    applied to the same files.

    Capturing them as INPUTS makes a plain rebuild reproduce the corpus instead of degrading it.
    The real run is still the source — this is a recording of one, with its provenance stated in
    each file — and `--pipeline-run` still wins when a fresh run is supplied, so re-capturing is
    how the recording gets updated.

    Deliberately NOT stored in the ground truth beside the authored summaries. Ground truth is
    the reference we wrote; this is output we observed. Merging them would mean a later "does the
    pipeline still reproduce the reference?" check comparing a model against its own old answer.
    """
    path = CAPTURED_SUMMARY_DIR / version / f"{ep_label}.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    captured = doc.get("summary")
    if not isinstance(captured, dict) or not str(captured.get("raw_text") or "").strip():
        return None
    return captured


def _capture_kg_topics(
    pipeline_outputs: dict[str, Any], version: str, run_root: Path
) -> tuple[int, list[str]]:
    """Write this run's EXTRACTED topic ids back out as committed fixture inputs.

    THE THIRD LEG, and until 2026-10-03 the only one with a reader and no writer:
    `_captured_topics_for` has always replayed `tests/fixtures/pipeline-kg/<version>/<ep>.json`,
    but nothing produced those files. The five committed ones carry
    `captured_from: "fixture_validation_dgx run, 2026-10-01"` and were made by hand, so the ten
    new episodes had no route to one and the build failed the topic audit — "2/3 episodes carry
    only feed-wide topics … the corpus collapses to one theme cluster" — with no command to fix
    it. That is the same "the recording can never be refreshed" failure `_capture_summaries`
    warns about in its own docstring, one leg over.

    Returns ``(written, skipped_episode_labels)``.
    """
    out_dir = CAPTURED_KG_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    written, skipped = 0, []
    for ep_label, payload in sorted(pipeline_outputs.items()):
        if not isinstance(payload, dict):
            continue
        topics = payload.get("kg_topics") or []
        if not topics:
            skipped.append(f"{ep_label} (no Topic nodes in the run's kg.json)")
            continue
        doc = {
            "episode_id": ep_label,
            "captured_from": f"fixture_validation_dgx run, {run_root}",
            "provenance": (
                "captured by build_app_validation_corpus.py --capture-summaries from the run's "
                "<ep>.kg.json Topic nodes"
            ),
            "topics": topics,
        }
        (out_dir / f"{ep_label}.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written += 1
    return written, skipped


def _capture_summaries(
    pipeline_outputs: dict[str, Any], version: str, gt_dir: Path, run_root: Path
) -> tuple[int, list[str]]:
    """Write this run's summaries back out as committed fixture INPUTS. Closes the loop.

    The replay in :func:`_captured_summary_for` is only half of it: without a repeatable way to
    RE-capture, the recording can never be refreshed and the first real run after this one leaves
    its summaries stranded in a build output again — the exact situation this whole mechanism
    exists to end.

    Skips any episode with an authored ground-truth summary. That one wins at build time, so
    capturing beside it would write a file nothing reads, which then drifts from the thing that
    does. One source per episode.

    Returns ``(written, skipped_episode_labels)``.
    """
    out_dir = CAPTURED_SUMMARY_DIR / version
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    written, skipped = 0, []
    for ep_label, payload in sorted(pipeline_outputs.items()):
        if not isinstance(payload, dict) or not payload.get("has_summary"):
            skipped.append(f"{ep_label} (no summary in the run)")
            continue
        if _authored_summary_for(ep_label, gt_dir):
            skipped.append(f"{ep_label} (authored)")
            continue
        raw = str(payload.get("raw_text") or "").strip()
        if not raw:
            skipped.append(f"{ep_label} (empty)")
            continue
        doc = {
            "episode_id": ep_label,
            "captured_from": str(run_root),
            "captured_at": stamp,
            "provenance": (
                "captured by build_app_validation_corpus.py --capture-summaries " f"from {run_root}"
            ),
            "summary": {
                "title": payload.get("title"),
                "raw_text": raw,
                "bullets": list(payload.get("bullets") or []),
            },
        }
        (out_dir / f"{ep_label}.json").write_text(
            json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        written += 1
    return written, skipped


def _drop_untranslated_non_english(
    transcripts: list[Path], feed_meta: dict[str, Any], feed_id: str, version: str
) -> list[Path]:
    """Remove non-English episodes that have no captured translation to replay.

    Extracted rather than inlined for the reason :func:`_replay_english_stack` was — ``main`` sits
    at the flake8 complexity ceiling and this block pushed it to 26.

    SKIPPING IS THE ONLY CORRECT OPTION HERE, not the cautious one. D-44 makes the canonical
    ``<base>.txt`` the ANALYSIS language: a reader that opens it without naming a language is
    promised English. The translation is REPLAYED from a captured run and never synthesised,
    because a hand-written "English" body would make the two-layer index path look covered while
    testing nothing real. With no capture there is nothing to replay, so the episode would land
    with its SOURCE body at the canonical path — every generic reader then gets Spanish while
    believing it has English, and ``test_fixture_languages`` fails on the missing tagged source,
    correctly.

    So the episode waits for its capture. Produce one by running the translation stage over it and
    re-running this builder with the capture in place.
    """
    language = str(feed_meta.get("language") or "").split("-")[0].lower()
    if language in ("", "en"):
        return transcripts
    missing = [tr.stem for tr in transcripts if _captured_render_for(tr.stem, version) is None]
    if not missing:
        return transcripts
    print(
        f"  !! {feed_id}: SKIPPING {len(missing)} non-English episode(s) with no captured "
        f"translation: {', '.join(missing)}",
        file=sys.stderr,
    )
    print(
        "     They exist as transcripts/VTT/audio and ARE served by the mock server; they are "
        f"absent from THIS corpus until a translation run captures their English render into "
        f"{CAPTURED_RENDER_DIR / version}/.",
        file=sys.stderr,
    )
    return [tr for tr in transcripts if tr.stem not in missing]


def _is_ad_read(text: str) -> bool:
    """A sponsor read — kept out of insights AND quotes, as the pipeline's ad cut keeps it out."""
    low = text.lower()
    return "sponsor" in low or "use code pod" in low or "brought to you by" in low


def _translated_analysis(
    ep_label: str,
    version: str,
    source_segments: list[dict[str, Any]],
    source_turns: list[str],
) -> tuple[dict[str, Any] | None, list]:
    """(captured render, English ad-free segments) for a translated episode, else (None, []).

    The segments are on the SOURCE timeline (:func:`render_times`), as the replayed render is
    (:func:`retime_english_render`): with the captured run's own times, p10_e01's quotes sat at
    20.9 s and 214.4 s on a 294 s episode, and a short listen cut from the render played another
    line. Outside ``main`` because ``main`` is at the flake8 complexity ceiling.
    """
    captured = _captured_render_for(ep_label, version)
    if not captured:
        return None, []
    stack = captured.get("stack") or {}
    try:
        times = render_times(
            json.loads(stack.get("translation.json") or "{}"), source_segments, source_turns
        )
    except ValueError:
        times = {}
    segments = _english_analysis_segments(captured)
    for seg in segments:
        new = times.get(str(seg.get("sent_id") or ""))
        if new:
            seg["start"], seg["end"] = new
    return captured, _merge_sentences_into_turns(segments, stack.get("adfree.txt") or "")


def _english_analysis_segments(captured: dict[str, Any]) -> list[dict[str, Any]]:
    """The captured ENGLISH ad-free segments, each carrying its speaker's name. Empty when absent.

    D-44: a translated episode's GI runs on the English ad-free body, so its quotes are English and
    their offsets index `.en.adfree.txt`. Building them from the source screenplay instead put
    Spanish quotes, with offsets into the wrong text, where every reader is promised English.

    The ad-free segments label voices `SPEAKER_NN`; the full-timeline English segments carry the
    names. Both share `sent_id`, which is how the name is restored without guessing.
    """
    stack = captured.get("stack") or {}
    try:
        adfree = json.loads(stack.get("adfree.segments.json") or "[]")
        full = json.loads(stack.get("segments.json") or "[]")
    except ValueError:
        return []
    name_by_sent = {
        s.get("sent_id"): s.get("speaker_label")
        for s in full
        if isinstance(s, dict) and s.get("sent_id") and s.get("speaker_label")
    }
    out: list[dict[str, Any]] = []
    for seg in adfree:
        if not isinstance(seg, dict) or not str(seg.get("text") or "").strip():
            continue
        named = dict(seg)
        named["speaker_label"] = name_by_sent.get(seg.get("sent_id")) or seg.get("speaker_label")
        out.append(named)
    return out


#: Longest pause between two sentences that still makes them one stretch of speech.
_TURN_MERGE_MAX_GAP_S = 2.0


def _turn_of(seg: dict[str, Any]) -> str:
    return str(seg.get("sent_id") or seg.get("unit_id") or "").split(".")[0]


def _merge_sentences_into_turns(segments: list[dict[str, Any]], body: str) -> list[dict[str, Any]]:
    """Consecutive sentences of one turn, joined back into the turn.

    The captured segments are SENTENCES (one translation unit each), while the English fixtures'
    are whole turns. A one-sentence "insight" almost never carries a topic's words, so the builder's
    token-matched ABOUT edges came out at zero on all 15 translated episodes and none of them
    reached a topic page. The merged span is checked against the body: its offsets must still
    index exactly its text, or the sentences stay apart.

    Sentences must also be continuous in TIME. An ad cut removes the middle of a turn and leaves its
    two ends adjacent in the ad-free text: merged, p10_e01's opening ran 20.9 s -> 214.4 s, a quote
    whose audio plays straight through the ad it was cut from.
    """
    out: list[dict[str, Any]] = []
    for seg in segments:
        prev = out[-1] if out else None
        if (
            prev is not None
            and _turn_of(prev)
            and _turn_of(prev) == _turn_of(seg)
            and prev.get("speaker_label") == seg.get("speaker_label")
        ):
            start, end = prev.get("char_start"), seg.get("char_end")
            gap = float(seg.get("start") or 0.0) - float(prev.get("end") or 0.0)
            if isinstance(start, int) and isinstance(end, int) and gap <= _TURN_MERGE_MAX_GAP_S:
                text = body[start:end]
                if text == f"{prev['text']} {seg['text']}":
                    prev["text"], prev["char_end"], prev["end"] = text, end, seg.get("end")
                    continue
        out.append(dict(seg))
    return out


def _attach_captured_provenance(
    gi: dict[str, Any], captured: dict[str, Any] | None, en_segments: list[dict[str, Any]]
) -> int:
    """Decorate the GI's quotes with translation provenance, as the pipeline's GI writer does.

    A no-op for an episode with no captured translation.
    """
    from podcast_scraper.translation.artifacts import TranslationDocument
    from podcast_scraper.translation.provenance import attach_translation_provenance

    if not captured or not en_segments:
        return 0
    raw = (captured.get("stack") or {}).get("translation.json")
    if not raw:
        return 0
    doc = TranslationDocument.from_dict(json.loads(raw))
    # The SENTENCE segments, not the merged turns: each carries its own unit id, so a quote
    # spanning a turn resolves to every unit it was translated from.
    return attach_translation_provenance(gi, doc, _english_analysis_segments(captured))


def _segments_of(doc: Any) -> list[dict[str, Any]]:
    segs = doc.get("segments", doc) if isinstance(doc, dict) else doc
    return [x for x in segs if isinstance(x, dict)] if isinstance(segs, list) else []


def _dump_like(raw: str, doc: Any) -> str:
    """``doc`` serialised the way ``raw`` was, so a rewrite changes values, never the layout."""
    for indent in (2, 0, None):
        for ascii_only in (False, True):
            for tail in ("\n", ""):
                if (
                    json.dumps(json.loads(raw), indent=indent, ensure_ascii=ascii_only) + tail
                    == raw
                ):
                    return json.dumps(doc, indent=indent, ensure_ascii=ascii_only) + tail
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def english_render_times(run_tr_dir: Path, ep_label: str) -> dict[str, tuple[float, float]]:
    """``sent_id`` -> ``(start, end)`` for a translated episode's English render, on the SOURCE
    timeline; ``{}`` when there is no render or it cannot be aligned.

    The captured English renders carry the timings of the pipeline run they were captured from —
    a 1,710 s timeline with minutes-long gaps — while this corpus's source segments and its GI
    quotes run on the builder's own grid (p10_e01: 294 s). A short listen cuts its clip from the
    English render at the quote's time, so it played the wrong line: "Start at strava.com/podcast"
    for a point about drainage (operator 2026-10-12). The text is captured and stays verbatim;
    only its timing is put on the timeline everything else in the episode uses, as a pipeline run
    produces it.

    Alignment, all from files beside the render: each source segment lies inside one source TURN
    (a line of ``<ep>.<lang>.txt``), in order; ``translation.json``'s units are those turns, in the
    same order, and list each turn's English sentences. A sentence goes to the source segment at
    the same relative position in its turn (by characters), and each source segment's time is
    shared among its sentences by length.
    """
    tr_path = run_tr_dir / f"{ep_label}.translation.json"
    if not tr_path.is_file():
        return {}
    tr = json.loads(tr_path.read_text("utf-8"))
    lang = str(tr.get("source_language") or "")
    src_path = run_tr_dir / f"{ep_label}.{lang}.segments.json"
    turns_path = run_tr_dir / f"{ep_label}.{lang}.txt"
    if not (lang and src_path.is_file() and turns_path.is_file()):
        return {}
    return render_times(
        tr,
        _segments_of(json.loads(src_path.read_text("utf-8"))),
        turns_path.read_text("utf-8").splitlines(),
    )


def render_times(
    tr: dict[str, Any], source: list[dict[str, Any]], turns: list[str]
) -> dict[str, tuple[float, float]]:
    """:func:`english_render_times` on what it reads: ``translation.json``, the source segments and
    the source turns. The builder calls it before those files are written, so the GI's English
    quotes and the replayed render land on the same timeline."""
    units = tr.get("units") or []
    if len(turns) != len(units):
        return {}
    by_turn: list[list[dict[str, Any]]] = [[] for _ in turns]
    ti = 0
    for seg in source:
        text = str(seg.get("text") or "").strip()
        while ti < len(turns) and text not in turns[ti]:
            ti += 1
        if ti == len(turns):
            return {}
        by_turn[ti].append(seg)

    times: dict[str, tuple[float, float]] = {}
    for unit, segs in zip(units, by_turn):
        sentences = [x for x in unit.get("sentences") or [] if x.get("sent_id")]
        if not segs or not sentences:
            continue
        seg_chars = [max(len(str(x.get("text") or "")), 1) for x in segs]
        sent_chars = [max(len(str(x.get("en_text") or "")), 1) for x in sentences]
        total_seg, total_sent = sum(seg_chars), sum(sent_chars)
        owner: list[int] = []
        done = 0
        for n in sent_chars:
            pos = (done + n / 2) / total_sent * total_seg
            acc, k = 0, 0
            while k < len(segs) - 1 and acc + seg_chars[k] <= pos:
                acc += seg_chars[k]
                k += 1
            owner.append(k)
            done += n
        for k, seg in enumerate(segs):
            mine = [i for i, o in enumerate(owner) if o == k]
            if not mine:
                continue
            start, end = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
            share = sum(sent_chars[i] for i in mine)
            t = start
            for i in mine:
                t_end = t + (end - start) * sent_chars[i] / share
                # 3 places, as the source segments carry (they are measured from the audio's
                # RTTM since 2026-10-15): at 2, a sentence ending at 193.575 s and the next
                # starting at 193.574 s rounded to 193.58 / 193.57 and overlapped.
                times[str(sentences[i]["sent_id"])] = (round(t, 3), round(t_end, 3))
                t = t_end
    return times


def retime_english_render(run_tr_dir: Path, ep_label: str, *, apply: bool = True) -> int:
    """Put a translated episode's English render (``.segments.json`` and its ad-free sibling) on
    the source timeline (:func:`english_render_times`). Returns how many segments move; writes
    only with ``apply``. Idempotent."""
    times = english_render_times(run_tr_dir, ep_label)
    moved = 0
    for name in (f"{ep_label}.segments.json", f"{ep_label}.adfree.segments.json"):
        path = run_tr_dir / name
        if not times or not path.is_file():
            continue
        raw = path.read_text("utf-8")
        doc = json.loads(raw)
        changed = False
        for seg in _segments_of(doc):
            new = times.get(str(seg.get("sent_id") or ""))
            if new and (seg.get("start"), seg.get("end")) != new:
                seg["start"], seg["end"] = new
                changed = True
                moved += 1
        if changed and apply:
            path.write_text(_dump_like(raw, doc), "utf-8")
    return moved


def _replay_english_stack(run_tr_dir: Path, ep_label: str, version: str) -> int:
    """Write this episode's captured `.en.*` stack beside its source transcript. Returns a count.

    Lives outside ``main`` for the same reason :func:`_capture_or_remind` does — ``main`` is at the
    flake8 complexity ceiling and two more branches push it over.

    THE WHOLE STACK, VERBATIM. `.en.adfree.txt` is the ANALYSIS base every GI/KG/index reader
    resolves to, so replaying only `.en.txt` + `.en.segments.json` (the two files the completeness
    gate reads) recreates the state translation_stage.py warns about: the gate passes,
    `translation_status` says `translated`, and ANALYSIS falls through the absent ad-free body to
    the SOURCE text. Reconstructing an ad-free body here instead of replaying one would be
    inventing fixture content, which is the one thing a captured fixture must not do.

    Absent for English episodes, and that is correct rather than a miss: they have no render and
    must not be given one (D-38 serves their source body directly). Keyed on a captured render
    existing, never on the episode's language.
    """
    captured = _captured_render_for(ep_label, version)
    if not captured:
        return 0
    stack = captured.get("stack") or {}
    if not stack:
        return 0

    # THE SWAP, replayed (D-44). The builder has just written the SOURCE body to the canonical
    # names, so before the captured translation can take them the source has to move to its
    # language-tagged name — the same trade the translation stage performs, in the same order. A
    # side-by-side write would leave the source at the canonical path and the translation nowhere a
    # generic reader looks, which is the pre-D-44 layout this replaced.
    suffix = str(captured.get("source_suffix") or "").strip()
    if not suffix:
        lang = str(captured.get("source_language") or "").strip().lower().split(".")[0]
        lang = lang.split("-")[0]
        suffix = f"{lang}.txt" if lang and lang != "en" else ""
    if suffix:
        lang = suffix[: -len(".txt")] if suffix.endswith(".txt") else suffix
        for canon, tagged in (
            (f"{ep_label}.txt", f"{ep_label}.{lang}.txt"),
            (f"{ep_label}.segments.json", f"{ep_label}.{lang}.segments.json"),
        ):
            src = run_tr_dir / canon
            if src.is_file():
                src.replace(run_tr_dir / tagged)

    for stack_suffix, body in sorted(stack.items()):
        (run_tr_dir / f"{ep_label}.{stack_suffix}").write_text(body, encoding="utf-8")
    retime_english_render(run_tr_dir, ep_label)
    return len(stack)


def _capture_or_remind(
    *,
    capture: bool,
    pipeline_outputs: dict[str, Any],
    from_pipeline: list[str],
    version: str,
    gt_dir: Path,
    run_root: Path | None,
) -> None:
    """Close the loop, or say loudly that it was left open.

    Lives outside ``main`` because ``main`` is already at the complexity ceiling, and because the
    decision here — "does this run's output survive the build?" — is one thing worth naming.
    """
    if capture and pipeline_outputs and run_root is not None:
        written, skipped = _capture_summaries(pipeline_outputs, version, gt_dir, run_root)
        print(f"\n  CAPTURED {written} summaries -> {CAPTURED_SUMMARY_DIR / version}")
        print("    ^ commit these; later builds replay them with no --pipeline-run.")
        if skipped:
            print(f"    skipped {len(skipped)}: {', '.join(skipped[:8])}")
        # The English render rides the SAME gesture. A separate flag would be a second thing to
        # remember, and forgetting it is exactly how the corpus ended up with five non-English
        # episodes and no `.en.txt` while every gate stayed green.
        k_written, k_skipped = _capture_kg_topics(pipeline_outputs, version, run_root)
        print(f"  CAPTURED {k_written} topic set(s) -> {CAPTURED_KG_DIR / version}")
        if k_skipped:
            print(f"    skipped: {', '.join(k_skipped)}")
        r_written, r_skipped = _capture_english_renders(pipeline_outputs, version, run_root)
        print(f"  CAPTURED {r_written} English renders -> {CAPTURED_RENDER_DIR / version}")
        if r_skipped:
            print(f"    no render for {len(r_skipped)}: {', '.join(r_skipped[:4])}")
        return
    if pipeline_outputs and from_pipeline:
        # Not an error — but a real run is expensive, and its output is about to exist only in
        # this build's metadata.json, which is how 38 summaries were lost once already.
        print(
            f"\n  NOTE: {len(from_pipeline)} summaries came from this run and were NOT captured."
            "\n    Re-run with --capture-summaries to commit them as fixture inputs, or the next"
            "\n    plain build has nothing to replay for them."
        )


def _authored_summary_for(ep_label: str, gt_dir: Path) -> dict[str, Any] | None:
    """A hand-written summary from the v3 ground truth, for episodes a pipeline cannot help.

    The 38 generated episodes get real summaries from ``--pipeline-run``. The two
    hand-written ones (``p06_e05``, ``p06_e06``) are 44 and 46 words: their only
    sentence long enough to survive excerpt filtering IS the transcript's opening,
    so every synthesized summary for them is an echo by construction — and that is
    a true statement about the input, not a defect the builder can fix by picking
    a different sentence.

    A hand-made fixture gets a hand-made summary. Authored here rather than
    special-cased in code, so it lives with the episode it describes.
    """
    gt = gt_dir / f"{ep_label}.json"
    if not gt.is_file():
        return None
    try:
        doc = json.loads(gt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    authored = doc.get("summary")
    if not isinstance(authored, dict) or not str(authored.get("raw_text") or "").strip():
        return None
    return authored


def _measured_duration_for(ep_label: str, rss_dir: Path) -> int | None:
    """Duration in seconds, measured, from the generated corpus feed.

    ``--pipeline-run`` supplies real durations; without it every episode fell back
    to a hardcoded 1800, and the audit's own message names that correctly: "that is
    a default, not a measurement". But a duration is a property of the mp3, not of
    an LLM pipeline — and it has already been measured. ``build_corpus_feeds.py``
    reads it off ``audio/<ver>/`` with ffmpeg and writes ``<itunes:duration>`` into
    ``pNN_corpus.xml``, which is committed.

    So: prefer the pipeline's measurement, fall back to the feed's measurement, and
    only then to a constant. The 1800 default should be unreachable for any episode
    that has audio.
    """
    show = ep_label.split("_")[0]
    feed = rss_dir / f"{show}_corpus.xml"
    if not feed.is_file():
        return None
    try:
        xml = feed.read_text(encoding="utf-8")
    except OSError:
        return None
    for item in re.findall(r"<item>(.*?)</item>", xml, re.S):
        guid = re.search(r"<guid[^>]*>([^<]+)", item)
        if not guid or guid.group(1).strip() != ep_label:
            continue
        dur = re.search(r"<itunes:duration>([^<]+)", item)
        if not dur:
            return None
        parts = [int(x) for x in dur.group(1).strip().split(":") if x.isdigit()]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 1:
            return parts[0]
    return None


#: The read time stamped on the corpus's licence records (#2325): fixed, so the build stays
#: deterministic, and the date of the corpus's own run directories.
_LICENCE_READ_AT = "2026-01-01T00:00:00+00:00"


def _podcast_ns_records(rss_path: Path) -> tuple[dict | None, dict[str, dict]]:
    """The channel's Podcasting 2.0 block and each item's, keyed by guid (= episode label), read by
    the pipeline's own parser (``rss.podcast_ns``, RFC-136) so the corpus is what ingestion would
    store. p09_e04 carries a smaller audio alternate (Player PRD-049 "Audio versions")."""
    from defusedxml.ElementTree import fromstring

    from podcast_scraper.rss.podcast_ns import podcast_ns_block

    channel_el = fromstring(rss_path.read_bytes()).find("channel")
    if channel_el is None:
        return None, {}
    items = {
        (item.findtext("guid") or "").strip(): podcast_ns_block(item, level="episode")
        for item in channel_el.findall("item")
    }
    return podcast_ns_block(channel_el, level="show"), {k: v for k, v in items.items() if v}


def _licence_records(rss_path: Path, source_url: str) -> tuple[dict, dict[str, dict]]:
    """The show's licence record and each episode's own, keyed by guid (= episode label), read by
    the pipeline's own parser (``rss.licence``) so the corpus is what ingestion would store."""
    from defusedxml.ElementTree import parse as safe_parse

    from podcast_scraper.rss.licence import channel_licence, episode_licence

    root = safe_parse(rss_path).getroot()
    channel_el = root.find("channel")
    channel = channel_licence(channel_el, source_url, source_url, _LICENCE_READ_AT)
    episodes = {
        (item.findtext("guid") or "")
        .strip(): episode_licence(
            item,
            source_url,
            channel=channel,
            source_feed_url=source_url,
            retrieved_at=_LICENCE_READ_AT,
        )
        .model_dump()
        for item in channel_el.iter("item")
    }
    return channel.model_dump(), episodes


def _feed_description_for(ep_label: str, rss_dir: Path) -> str | None:
    """The episode's own description from the corpus feed, cleaned the way ingest cleans it.

    Production metadata carries ``episode.description`` (the publisher's blurb, HTML stripped by
    ``rss.parser.extract_episode_description``) and the app's episode cards show it (operator
    2026-10-05). This corpus never wrote it, so every e2e card had no prose. The feed items carry
    one each, keyed by ``<guid>`` = the episode label; the pipeline's own extractor reads it, so
    the fixture cannot drift from what ingest would store.
    """
    # defusedxml, as the pipeline's own RSS parser and the sibling fixture builders use (bandit
    # B314): the feeds are checked-in fixtures, but stdlib ElementTree is the unsafe parser.
    from defusedxml.ElementTree import parse as safe_parse

    from podcast_scraper.rss.parser import extract_episode_description

    feed = rss_dir / f"{ep_label.split('_')[0]}_corpus.xml"
    if not feed.is_file():
        return None
    for item in safe_parse(feed).getroot().iter("item"):
        if (item.findtext("guid") or "").strip() == ep_label:
            return extract_episode_description(item)
    return None


def _load_pipeline_outputs(run_root: Path) -> dict[str, dict[str, Any]]:
    """Episode guid -> the REAL pipeline's summary + measured duration, from a pipeline run tree.

    Why (2026-08-16): this corpus used to synthesize its own "summary" as
    ``excerpts["insights"][0]`` — the transcript's opening line — so every committed summary was
    the episode's greeting ("Welcome back to Singletrack Sessions…") rather than a summary, and the
    fixture exercised none of the summarization the product actually runs.

    The pipeline writes ``<root>/feeds/<feed>/run_<stamp>/metadata/*.metadata.json`` with
    ``episode.guid`` set to the corpus label (``p01_e04``), so its output keys straight onto this
    builder's episodes. When a run is supplied, its summaries are used verbatim — real LLM output,
    committed as data, so consumers stay offline and deterministic while regeneration needs a model.

    Only summaries and durations are taken. Grounded insights and the knowledge graph still come
    from ``build_gi`` / ``build_kg``, whose shapes the app's readers depend on; moving those onto
    pipeline output is separate work and is NOT done here.

    Missing episodes are simply absent from the map — the caller falls back and says so. That
    matters: the summarization guard drops summaries that copy the prompt's style examples, which
    genuinely fires on the mountain-biking show (the prompt's own style example is a sentence about
    braking), so a run can legitimately come back with fewer summaries than episodes.
    """
    out: dict[str, dict[str, Any]] = {}
    if not run_root.is_dir():
        return out
    for meta_path in sorted(run_root.rglob("*.metadata.json")):
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        episode = doc.get("episode") or {}
        guid = str(episode.get("guid") or episode.get("episode_id") or "").strip()
        if not guid:
            continue
        summary = doc.get("summary") or {}
        # staged mode populates short_summary and leaves raw_text null; the app's
        # _summary_body_text reads raw_text then falls back to short_summary, so mirror that
        # order here rather than committing a null body.
        body = summary.get("raw_text") or summary.get("short_summary")
        bullets = [str(b).strip() for b in (summary.get("bullets") or []) if str(b).strip()]
        # A REJECTED SUMMARY MUST NOT DISCARD THE MEASURED DURATION. This used to `continue`, so an
        # episode whose summary the quality guard dropped fell out of the map entirely — and the
        # duration the pipeline had measured perfectly well went with it, silently reverting that
        # episode to the 1800s default. p01_e02 in the committed fixture is exactly this: 1800s
        # recorded against 360.8s of real audio, the only episode in the corpus that disagrees with
        # its own file. Summary quality and duration measurement are independent facts.
        # RFC-124's English render, read from the run the same way the pipeline names it: the
        # suffix stack is only well-defined from the CANONICAL transcript path.
        en_text, en_segments = "", []
        en_title, translation_status = None, None
        en_stack: dict[str, str] = {}
        source_suffix: str | None = None
        kg_topics: list[dict[str, str]] = []
        kg_path = meta_path.with_name(meta_path.name[: -len(".metadata.json")] + ".kg.json")
        try:
            kg_doc = json.loads(kg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kg_doc = {}
        for node in (kg_doc.get("nodes") or []) if isinstance(kg_doc, dict) else []:
            if not isinstance(node, dict) or node.get("type") != "Topic":
                continue
            tid = str(node.get("id") or "").strip()
            label = str((node.get("properties") or {}).get("label") or "").strip()
            if tid.startswith("topic:") and not any(k["id"] == tid for k in kg_topics):
                kg_topics.append({"id": tid, "label": label})
        t_rel = (doc.get("content") or {}).get("transcript_file_path")
        if isinstance(t_rel, str) and t_rel.endswith(".txt"):
            src = (meta_path.parent.parent / t_rel).resolve()
            stem = src.name[: -len(".txt")]

            # `title_en` lives in the LEDGER, not the metadata: the run deliberately keeps
            # `episode.title` in the source language, so reading the title from there would
            # capture `Construyendo Senderos Que Duran` into a field named for the translation.
            # Read FIRST because `source_language` is what says where the English body IS.
            led_path = src.with_name(stem + ".translation.json")
            try:
                ledger = json.loads(led_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ledger = {}
            if not isinstance(ledger, dict):
                ledger = {}
            src_lang = str(ledger.get("source_language") or "").strip().lower().split("-")[0]

            # THE ENGLISH IS AT THE CANONICAL PATH. This block used to read `<stem>.en.txt` and
            # glob `<stem>.en.*`, which is the PRE-D-44 layout and has produced nothing since
            # 2026-10-02: the atomic swap puts the ANALYSIS language at `<stem>.txt` and moves the
            # source to `<stem>.<lang>.txt`, so there is no `.en.txt` in a run any more. The
            # symptom was silent — `en_text` came back "" and `_capture_english_renders` skipped
            # every episode as "no .en.txt in the run — not translated", so `--capture-summaries`
            # captured the summaries and NOTHING ELSE while reporting success. The five committed
            # `e01` captures predate D-44, which is why they exist and why nobody noticed.
            #
            # Two tells that this writer was half-migrated and should have been caught: the
            # ledger below was already being stored under the UN-prefixed key `translation.json`
            # while the glob produced `en.`-prefixed ones, and `_replay_english_stack` already
            # reads a `source_suffix` that nothing wrote.
            if src_lang and src_lang != "en" and src.is_file():
                source_suffix = f"{src_lang}.txt"
                try:
                    en_text = src.read_text(encoding="utf-8")
                except OSError:
                    en_text = ""
                try:
                    parsed = json.loads(
                        src.with_name(stem + ".segments.json").read_text(encoding="utf-8")
                    )
                    en_segments = parsed if isinstance(parsed, list) else []
                except (OSError, ValueError):
                    en_segments = []
                # THE WHOLE STACK, not just the two files the completeness gate reads. Capturing
                # only the body + segments recreates the state translation_stage.py warns about:
                # the gate passes, `translation_status` says `translated`, and then every ANALYSIS
                # reader falls through the ABSENT ad-free body to the source text. The corpus
                # would claim to be translated and behave as though it were not — strictly worse
                # than having no render at all. See CAPTURED_STACK_SUFFIXES for why it is an
                # allow-list rather than a glob.
                for suffix in CAPTURED_STACK_SUFFIXES:
                    try:
                        en_stack[suffix] = src.with_name(f"{stem}.{suffix}").read_text(
                            encoding="utf-8"
                        )
                    except OSError:
                        continue

            if ledger:
                en_title = str(ledger.get("title_en") or "").strip() or None
                translation_status = ledger.get("status")
        out[guid] = {
            "title": (summary.get("title") or "").strip() or None,
            "bullets": bullets,
            "raw_text": body,
            "duration_seconds": episode.get("duration_seconds"),
            #: RFC-124 artifacts. Empty for an English episode, which never has a render.
            "english_render": en_text,
            "english_segments": en_segments,
            #: The stack as ``{suffix: text}`` with CANONICAL (un-prefixed) keys — `txt`,
            #: `segments.json`, `cleaned.txt`, `adfree.txt`, `adfree.segments.json`,
            #: `adfree.admap.json`, `translation.json`. These are the names
            #: `_replay_english_stack` writes back, so the keys are the post-swap ones.
            "english_stack": en_stack,
            #: Where the SOURCE body goes when the render is replayed, e.g. `es.txt`.
            #: `_replay_english_stack` has always read this; nothing wrote it until 2026-10-03.
            "source_suffix": source_suffix,
            #: `{id, label}` per Topic node in the run's `<ep>.kg.json`, for the third capture
            #: leg. Shaped to match what `_captured_topics_for` reads back.
            "kg_topics": kg_topics,
            "source_language": (doc.get("episode") or {}).get("language")
            or (doc.get("feed") or {}).get("language"),
            "translated_title": en_title,
            "translation_status": translation_status,
            #: False when the guard dropped the summary. The caller falls back for the summary and
            #: counts it in the stand-in report, while still taking the duration.
            "has_summary": bool(body or bullets),
        }
    return out


def _canonicalize_persons_in(
    doc: dict[str, Any], name_variants: dict[str, str] | None = None
) -> None:
    """Rewrite one artifact's ``person:speaker-NN`` ids to name-based ids, in place.

    ``name_variants`` maps an ASR-garbled spelling to the guest's canonical name (built from the
    ground-truth manifest, which authors both). Applying it here is what stops one guest arriving
    in the app as several people: the fixtures deliberately mis-hear names — "Skanda Amarnath" also
    appears as "Skanda Amarnauth" and "Skanda Eminas" — so without it the KG carries a separate
    ``person:`` node per spelling and the show page lists the same guest three times.

    This is the corpus-build analogue of what diarization does for real audio: the roster resolves
    a voice to ONE person, and the knowledge graph records that person. It is deliberately NOT a
    similarity match — every mapping here is authored ground truth. Name canonicalization
    documents why the heuristic version is unsafe (#876: a wrong name is worse than a garble left
    alone), which is exactly why this reads the manifest instead of guessing.

    The garbled spellings stay in the transcript BODY. That is the real-world signal, and the
    review-candidate tooling exists to surface it; only the resolved ENTITY is canonical.
    """
    variants = name_variants or {}
    idmap: dict[str, str] = {}
    for n in doc.get("nodes", []):
        if n.get("type") != "Person":
            continue
        name = str((n.get("properties") or {}).get("name") or "").strip()
        if name:
            canonical = variants.get(name.casefold(), name)
            new_id = f"person:{slug(canonical)}"
            idmap[str(n.get("id"))] = new_id
            n["id"] = new_id
            # Carry the canonical spelling on the node too, so every consumer (cards, signals,
            # search facets) shows one name rather than whichever variant it happened to read.
            if canonical != name:
                n.setdefault("properties", {})["name"] = canonical
                if (n.get("properties") or {}).get("label"):
                    n["properties"]["label"] = canonical
    for e in doc.get("edges", []):
        if e.get("from") in idmap:
            e["from"] = idmap[e["from"]]
        if e.get("to") in idmap:
            e["to"] = idmap[e["to"]]
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for n in doc.get("nodes", []):
        if n.get("type") == "Person" and str(n.get("id")) in seen:
            continue
        if n.get("type") == "Person":
            seen.add(str(n.get("id")))
        kept.append(n)
    doc["nodes"] = kept


def _speaker_ids_follow_spoken_by(gi: dict[str, Any]) -> None:
    """A Quote's ``speaker_id`` is the Person its SPOKEN_BY edge points at, as in a real GI.

    ``build_gi`` writes the diarization label (``person:speaker-02``) as ``speaker_id`` and
    :func:`_canonicalize_persons_in` renames the Person nodes and edges but not that field, so it
    named a node the file does not have. Run after the canonicalization.
    """
    spoken_by = {e["from"]: e["to"] for e in gi.get("edges", []) if e.get("type") == "SPOKEN_BY"}
    for node in gi.get("nodes", []):
        if node.get("type") == "Quote" and node["id"] in spoken_by:
            node["properties"]["speaker_id"] = spoken_by[node["id"]]


def _stamp_publish_date(publish_iso: str, *docs: dict[str, Any]) -> None:
    """Set each artifact's Episode node ``properties.publish_date`` (#1148).

    temporal_velocity / trending read ``publish_date(kg)`` from the Episode node;
    the deterministic builder left it unset, so every topic fell outside the
    date window and the temporal signal was flat. Stamping the authored date
    (the #1148 varied 2024→now schedule) lights it up.
    """
    for doc in docs:
        for n in doc.get("nodes", []):
            if n.get("type") == "Episode":
                n.setdefault("properties", {})["publish_date"] = publish_iso


def _bridge_from_gi(gi: dict[str, Any], episode_id: str) -> dict[str, Any]:
    """Minimal CIL bridge asserting every Topic the GI has an insight about.

    ``topic_perspectives`` (the #1146 perspectives surface) walks sibling
    ``.bridge.json`` files via ``iter_cil_episode_bundles`` and only considers
    an episode when the bridge's identities intersect the target topic. The app
    corpus never wrote bridges, so perspectives read empty even though the GI
    carried the Insight→ABOUT→Topic chains. Identities mirror the GI's Topic
    nodes so the bridge can't drift from what the insights actually reference.
    """
    identities: list[dict[str, str]] = []
    seen: set[str] = set()
    for n in gi.get("nodes", []):
        if n.get("type") != "Topic":
            continue
        tid = str(n.get("id") or "")
        if not tid or tid in seen:
            continue
        seen.add(tid)
        props = n.get("properties") or {}
        name = str(props.get("name") or props.get("label") or props.get("title") or "").strip()
        if not name:
            name = tid.split(":", 1)[-1].replace("-", " ").title()
        identities.append({"id": tid, "display_name": name})
    return {"schema_version": "1", "episode_id": episode_id, "identities": identities}


def _load_pod_guests(manifest_path: Path) -> dict[str, dict[str, str]]:
    """Map ``pod_id -> {guest_key: canonical_name}`` from the v3 manifest.

    The authored claims reference guests by key (``"Daniel"``); the GI uses
    canonical ``person:<name-slug>`` ids. This bridges the two.
    """
    out: dict[str, dict[str, str]] = {}
    if not manifest_path.is_file():
        return out
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for pod in doc.get("podcasts", []):
        pid = str(pod.get("pod_id") or "")
        if pid:
            out[pid] = {
                str(g.get("key")): str(g.get("canonical_name") or "")
                for g in pod.get("guests", [])
                if g.get("key")
            }
    return out


def _authored_claim_route(grounded: bool) -> dict[str, Any]:
    """``tier`` / ``routing_tag`` / ``salience`` for an authored claim: CORE (tier 3).

    Authored claims are the corpus's designed central stances — the opposition and perspective
    storylines are built from them. They carried no ranking fields at all, so consumers sorting by
    salience put them LAST; they surfaced only while an ordinary insight with the same text happened
    to carry one. Same formula as ``_route_and_tag``: ``(tier/3)*0.7 + 0.2 grounded + 0.1``.
    """
    salience = round(min(1.0, 0.7 + (0.2 if grounded else 0.0) + 0.1), 4)
    return {"tier": 3, "routing_tag": "surface", "salience": salience}


def _norm_words(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def authored_quote_anchor(
    text: str, segments: list[dict[str, Any]], transcript: str, speaker: str | None = None
) -> dict[str, Any] | None:
    """Where an authored claim is SAID, as quote properties.

    - The one transcript segment containing the claim: its times, and the claim's character
      offsets when the exact text is in the transcript.
    - Otherwise the claim is a paraphrase. Its quote becomes the line it paraphrases: that
      speaker's segment sharing the most words with it (at least a third of the claim's words),
      verbatim, with its times and offsets. The insight keeps the paraphrase; the quote is what
      was said, as in real GI. "Shares" is measured against the CLAIM (a third of its words), since
      the claim is what paraphrases the line and lines run long.
    - ``None`` when neither exists: no time is invented.

    Authored quotes used to be stamped at 0 ms with offsets 0..len, and 7 of the 16 were not
    transcript text at all (2026-10-11 fixture review).
    """
    want = _norm_words(text)
    if not want:
        return None
    hits = [s for s in segments if want in _norm_words(str(s.get("text") or ""))]

    def times(seg: dict[str, Any]) -> dict[str, Any]:
        return {
            "timestamp_start_ms": int(round(float(seg.get("start") or 0.0) * 1000)),
            "timestamp_end_ms": int(round(float(seg.get("end") or 0.0) * 1000)),
        }

    if len(hits) == 1:
        anchor = times(hits[0])
        at = transcript.find(text)
        if at >= 0:
            anchor["char_start"], anchor["char_end"] = at, at + len(text)
            return anchor
        # Said, but with other casing or punctuation ("A portfolio ...; a handful" against
        # "a portfolio ... . A handful"). A quote is verbatim speech, so it becomes the
        # transcript's own substring, never the claim's wording over an offset that does not slice.
        said = re.search(
            r"\W+".join(re.escape(w) for w in re.findall(r"\w+", text)), transcript, re.IGNORECASE
        )
        if said:
            anchor["text"] = said.group(0)
            anchor["char_start"], anchor["char_end"] = said.start(), said.end()
        return anchor
    claim = {w for w in want.split() if len(w) > 3}
    best: tuple[int, dict[str, Any]] | None = None
    for seg in segments:
        if speaker and str(seg.get("speaker_label") or "") != speaker:
            continue
        line = {w for w in _norm_words(str(seg.get("text") or "")).split() if len(w) > 3}
        shared = len(claim & line)
        if claim and shared * 3 >= len(claim) and (best is None or shared > best[0]):
            best = (shared, seg)
    if best is None:
        return None
    seg = best[1]
    verbatim = str(seg.get("text") or "").strip()
    anchor = {**times(seg), "text": verbatim}
    at = transcript.find(verbatim)
    if at >= 0:
        anchor["char_start"], anchor["char_end"] = at, at + len(verbatim)
    return anchor


def anchor_quote_spans(gi: dict[str, Any], bodies: dict[str, str]) -> int:
    """Point every Quote's span at its text in the body its ``transcript_ref`` names; count moved.

    ``bodies`` maps a ref to that body's text. A span is what slices the declared body to the
    quote's text, so it is found there rather than carried from whichever text the quote was cut
    from. The occurrence nearest the old ``char_start`` wins. A quote whose text is nowhere in its
    body, or whose ref has no body, raises: the fixture is wrong and a silent offset would hide it.
    """
    moved = 0
    for node in gi.get("nodes", []):
        if node.get("type") != "Quote":
            continue
        props = node["properties"]
        text, start = str(props["text"]), int(props.get("char_start") or 0)
        body = bodies[str(props["transcript_ref"])]
        if body[start : start + len(text)] == text:
            continue
        at, found = [], body.find(text)
        while found != -1:
            at.append(found)
            found = body.find(text, found + 1)
        if not at:
            raise ValueError(f"{node['id']}: its text is not in the transcript: {text[:60]!r}")
        best = min(at, key=lambda o: abs(o - start))
        props["char_start"], props["char_end"] = best, best + len(text)
        moved += 1
    return moved


def _anchor_written_gi(gi_path: Path, run_dir: Path) -> None:
    """Re-anchor a written GI's quotes in the transcript files their refs name."""
    gi = json.loads(gi_path.read_text(encoding="utf-8"))
    refs = {n["properties"]["transcript_ref"] for n in gi["nodes"] if n["type"] == "Quote"}
    bodies = {r: (run_dir / r).read_text(encoding="utf-8") for r in refs}
    if anchor_quote_spans(gi, bodies):
        gi_path.write_text(json.dumps(gi, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _inject_authored_claims(
    gi: dict[str, Any],
    ep_label: str,
    gt_dir: Path,
    name_by_key: dict[str, str],
    segments: list[dict[str, Any]] | None = None,
    transcript: str = "",
) -> None:
    """Inject authored topic/contradiction claims into the GI as real Insights.

    The deterministic extractor takes ``sentences[:3]`` — the greetings — so the
    engineered claims (perspectives, the diversify-vs-concentrate opposition)
    never become Insights. This adds each authored claim as an Insight with the
    full chain the enrichers read: SUPPORTED_BY→Quote→SPOKEN_BY→Person and
    ABOUT→Topic. Makes multi-perspective (#1146) + nli/disagreement (#1144) work
    on the real corpus (#1148).
    """
    gt = gt_dir / f"{ep_label}.json"
    if not gt.is_file():
        return
    try:
        doc = json.loads(gt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    claims: list[tuple[str, str, str, bool]] = []
    for tc in doc.get("topic_claims", []):
        claims.append(
            (
                str(tc.get("speaker", "")),
                str(tc.get("topic_id", "")),
                str(tc.get("claim", "")),
                bool(tc.get("grounded", True)),
            )
        )
    for cc in doc.get("contradiction_claims", []):
        tid = str(cc.get("topic_id", ""))
        claims.append((str(cc.get("speaker_a", "")), tid, str(cc.get("claim_a", "")), True))
        claims.append((str(cc.get("speaker_b", "")), tid, str(cc.get("claim_b", "")), True))
    if not claims:
        return
    nodes = gi.setdefault("nodes", [])
    edges = gi.setdefault("edges", [])
    ids = {str(n.get("id")) for n in nodes}
    episode_id = str(gi.get("episode_id") or "")
    transcript_ref = f"transcripts/{ep_label}.txt"
    for i, (key, tid, text, grounded) in enumerate(claims):
        name = name_by_key.get(key)
        if not (name and tid and text):
            continue
        pid = f"person:{slug(name)}"
        if pid not in ids:
            nodes.append({"id": pid, "type": "Person", "properties": {"name": name}})
            ids.add(pid)
        # The ground truth keys a claim's topic by its label's slug: the label, then its id.
        label = tid.replace("topic:", "").replace("-", " ")
        tid = topic_id(label)
        if tid not in ids:
            # GI topic_node allows {label, aliases} — NOT slug (that is a KG-only field).
            nodes.append({"id": tid, "type": "Topic", "properties": {"label": label}})
            ids.add(tid)
        iid, qid = f"insight:authored-{ep_label}-{i}", f"quote:authored-{ep_label}-{i}"
        nodes.append(
            {
                "id": iid,
                "type": "Insight",
                "properties": {
                    "text": text,
                    "episode_id": episode_id,
                    "grounded": grounded,
                    "insight_type": "claim",
                    "position_hint": 0.5,
                    **_authored_claim_route(grounded),
                },
            }
        )
        # RFC-097 v3 quote_node: required episode_id + char offsets + timestamps + transcript_ref.
        nodes.append(
            {
                "id": qid,
                "type": "Quote",
                "properties": {
                    "text": text,
                    "episode_id": episode_id,
                    "speaker_id": pid,
                    "char_start": 0,
                    "char_end": len(text),
                    "timestamp_start_ms": 0,
                    "timestamp_end_ms": 0,
                    "transcript_ref": transcript_ref,
                },
            }
        )
        anchor = authored_quote_anchor(text, segments or [], transcript, speaker=name)
        if anchor:
            nodes[-1]["properties"].update(anchor)
        edges.append({"from": iid, "to": qid, "type": "SUPPORTED_BY"})
        edges.append({"from": qid, "to": pid, "type": "SPOKEN_BY"})
        edges.append({"from": iid, "to": tid, "type": "ABOUT"})
        edges.append({"from": iid, "to": pid, "type": "MENTIONS_PERSON"})


def has_failure_mode(ep_label: str, gt_dir: Path, mode: str) -> bool:
    """Whether the episode's ground truth tags it with ``mode`` (``low_grounding_dialogue``…)."""
    gt = gt_dir / f"{ep_label}.json"
    if not gt.is_file():
        return False
    try:
        modes = json.loads(gt.read_text(encoding="utf-8")).get("failure_modes", [])
    except (OSError, ValueError):
        return False
    return mode in modes


def _vary_grounding(gi: dict[str, Any], ep_label: str, gt_dir: Path) -> None:
    """Make low-grounding episodes actually ungrounded, so grounding_rate discriminates.

    The builder marks every Insight ``grounded: True`` → a flat corpus rate of
    1.0 with no signal. For episodes tagged ``low_grounding_dialogue`` (the p06
    "Drift" show), flip alternate Insights to ``grounded: False`` so the enricher
    sees real variation (#1148).
    """
    if not has_failure_mode(ep_label, gt_dir, "low_grounding_dialogue"):
        return
    insights = [n for n in gi.get("nodes", []) if n.get("type") == "Insight"]
    for i, node in enumerate(insights):
        if i % 2 == 1:  # alternate → ~half ungrounded
            node.setdefault("properties", {})["grounded"] = False


def _load_name_variants(manifest_path: Path) -> dict[str, str]:
    """``garbled spelling (casefolded) -> canonical name``, from the ground-truth manifest.

    The manifest authors both sides of every mis-hearing per guest: ``garble_variants`` (ordinary
    ASR wobble), ``severe_garble`` (the surname is unrecognisable), and ``nickname_variants``
    ("Rich Clarida" for "Richard Clarida"). All three name the SAME person, so all three collapse.

    ``alias_invention`` is deliberately EXCLUDED. That field is a different authored failure mode —
    the recogniser inventing a plausible but wrong name — and folding it away would erase the very
    case it exists to represent.

    A variant claimed by two different canonical names would make the mapping ambiguous; that never
    happens in the authored data, and this raises rather than silently picking one.
    """
    out: dict[str, str] = {}
    if not manifest_path.is_file():
        return out
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    for pod in doc.get("podcasts", []):
        for g in pod.get("guests", []) or []:
            canonical = str(g.get("canonical_name") or "").strip()
            if not canonical:
                continue
            variants = list(g.get("garble_variants") or [])
            variants.extend(g.get("nickname_variants") or [])
            if g.get("severe_garble"):
                variants.append(str(g["severe_garble"]))
            for v in variants:
                key = str(v or "").strip().casefold()
                if not key or key == canonical.casefold():
                    continue
                if out.get(key, canonical) != canonical:
                    raise ValueError(
                        f"variant {v!r} maps to both {out[key]!r} and {canonical!r} — "
                        "the manifest is ambiguous, refusing to guess"
                    )
                out[key] = canonical
    return out


def _canonicalize_persons(
    *docs: dict[str, Any], name_variants: dict[str, str] | None = None
) -> None:
    """Canonicalize Person ids across artifacts so cross-episode enrichers work.

    The deterministic builder assigns raw diarization ids (``person:speaker-02``)
    that differ per episode, so cross-episode enrichers (guest_coappearance,
    grounding_rate — which filter speaker-NN by design) see no signal. Mapping
    each Person to ``person:<name-slug>`` makes the same guest identical across
    episodes and canonical for the enrichers (#1148 corpus evolution).

    ``name_variants`` additionally folds a guest's mis-heard spellings onto their canonical name,
    so one guest is one person across the corpus rather than one per garble.
    """
    for doc in docs:
        _canonicalize_persons_in(doc, name_variants)


# Stable, sortable run tag per show (single run per feed — the catalog keeps only
# the lexicographically-greatest run_* per feed dir).
#: Run directory name. The separator between date and time is a DASH, because
#: ``corpus_scope._RUN_TS_RE`` is ``^run_(?:.*_)?(\d{8}-\d{6})`` and an underscore
#: never matched it — so run-recency silently fell back to file mtime, which differs
#: per clone (SPEC §15). Harmless with one run per feed and wrong the moment there
#: are two. Renaming this renames the committed run directory; it must land together
#: with a corpus regeneration, not on its own.
_RUN_TAG = "run_20260101-000000"

# ``content.media_url`` points at the mock podcast host, RELATIVE — the same convention the RSS
# fixtures use for their enclosure URLs (``url="/audio/p01_e01_fast.mp3"``), so the origin is
# supplied by whoever serves the feed and no host or port is baked into 36 committed files.
#
# Behind it is REAL fixture audio: ``tests/fixtures/audio/<FIXTURES_VERSION>/<episode_id>.mp3``,
# one file per episode in this corpus. Served by ``make serve-e2e-mock`` (loopback :18765, which
# resolves the fixture version itself) or the ``docker/mock-feeds`` nginx sidecar on the compose
# network; the browser suites reach it through the app's ``/audio`` proxy.
#
# This was previously a 146-byte data URI holding an ID3 header with NO audio frames — undecodable
# by any browser — and the consumer e2e suite substituted a synthetic WAV over the audio-source
# response to compensate. Both are gone (#1618). Do not reintroduce a placeholder here: the audio
# exists, and a fixture that cannot be played is a fixture that hides bugs.


def _media_url(episode_id: str) -> str:
    """Relative enclosure URL for an episode, served by the mock podcast host."""
    return f"/audio/{episode_id}.mp3"


# NO stamped topics (operator 2026-10-12). This corpus used to give every episode two "shared
# umbrella" topics (lifelong learning, expert interviews) and every show two "cross-cutting" ones
# (risk management on 12 of 14 shows), so test themes would have overlap. Nothing in an episode
# said them, and they made every count-ranked surface — Home's week, stats, "Also about", a show's
# topics, the interests picker — lead with topics on 100% of episodes, which real data never has
# (prod, read-only 2026-10-12: the most common topic is on 1.0% of 3,528 episodes).
#
# An episode carries what it says: its ground-truth topics and the topics a real pipeline run
# extracted from its transcript. That still leaves 57 topics shared by two or more shows (risk
# management on 56% of episodes, because the episodes discuss it), and the embedding-derived
# themes cluster them. The committed files were migrated by
# scripts/tools/drop_stamped_fixture_topics.py.


def _episode_subtitle(transcript_path: Path, fallback: str) -> str:
    """Human episode title from the transcript's ``## <subtitle>`` header line.

    The screenplay fixtures carry the real episode title on a ``## ...`` line
    (the ``# ...`` line is the show). Using it gives the catalog crisp,
    spec-referenceable episode titles instead of a generic "Show — Episode N".
    """
    try:
        for line in transcript_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("## "):
                return s[3:].strip() or fallback
    except OSError:
        pass
    return fallback


def _raw_canonical_segments(offset_segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Player ``segments.json`` rows from the diarized offset segments.

    ``segments_view.to_contract_segments`` reads ``{id, start, end, text, speaker_label}``.
    We emit the RAW canonical segments (consumer plays the original audio timeline).
    """
    out: list[dict[str, Any]] = []
    for i, seg in enumerate(offset_segs):
        out.append(
            {
                "id": i,
                "start": float(seg.get("start") or 0.0),
                "end": float(seg.get("end") or 0.0),
                "text": str(seg.get("text") or "").strip(),
                "speaker_label": str(seg.get("speaker_label") or "SPEAKER"),
            }
        )
    return out


def _stable_episode_id(show_dir: str, ep_label: str) -> str:
    """Deterministic episode id (stable across runs; no uuid clock dependence)."""
    return "ep-" + hashlib.sha256(f"{show_dir}:{ep_label}".encode()).hexdigest()[:16]


#: Openings and connective filler that read as content but say nothing about the episode.
#: Matched case-insensitively against the START of an utterance, except the filler lines, which
#: are matched anywhere because they arrive mid-sentence.
#: Ad copy the v3 generator writes (`build_v3_fixtures`: SPONSOR_TEMPLATES_OPENING / _CLOSING and
#: NATIVE_AD_TEMPLATES, the latter host-read on purpose to slip past ad detection), plus the
#: translated sponsor stems. None of it is a claim.
_AD_COPY = re.compile(
    r"sponsor|patrocin|brought to you by|use code|promo code|not an ad|backing the show"
    r"|thanks again to our friends at|thank you to our partners at|link's in the show notes"
    r"|special deal for our listeners|use the link in show notes"
    r"|for supporting the show|is supported by|see you next time|that's it for today's episode"
    # The break lead-in, in each language the corpus has: "We'll be right back after a short ad
    # break" was an insight in all five translated shows (operator 2026-10-12, short listens).
    r"|right back after|pausa publicitaria|pausa pubblicitaria|pause publicitaire|werbepause"
    r"|pausa publicit[áa]ria",
    re.I,
)


def is_ad_copy(text: str) -> bool:
    """A sponsor read, sign-off or native ad (see ``_AD_COPY``)."""
    return bool(_AD_COPY.search(text))


def speaker_balanced(
    candidates: list[tuple[str, str]],
    n: int,
    already: frozenset[str] = frozenset(),
    topical: list[bool] | None = None,
) -> list[int]:
    """Which of ``candidates`` (``(text, speaker)``, in transcript order) become insights, at most
    ``n``, returned in transcript order:

    1. each speaker not in ``already`` contributes one — their first claim about one of the
       episode's topics (``topical``), else their first claim;
    2. the remaining slots go to topical claims first, then the rest, in order.

    The first claims of an episode are often all one speaker's chatter, and an insight's quote
    carries its speaker — so a guest whose substance came later was never quoted, and the people
    and co-appearance surfaces had nothing to see (2026-10-11). Real extraction yields dozens of
    insights across the speakers, and favours what is said ABOUT the episode's subjects.
    """
    on = topical or [False] * len(candidates)
    picked: list[int] = []
    seen = set(already)
    for speaker in dict.fromkeys(s for _t, s in candidates if s):
        if len(picked) >= n or speaker in seen:
            continue
        mine = [i for i, (_t, s) in enumerate(candidates) if s == speaker]
        picked.append(next((i for i in mine if on[i]), mine[0]))
        seen.add(speaker)
    for i in sorted(range(len(candidates)), key=lambda k: (not on[k], k)):
        if len(picked) >= n:
            break
        if i not in picked:
            picked.append(i)
    return sorted(picked)


def _clean_insight_quote_excerpts(
    diar_segments: list[dict[str, Any]],
    topics: list[str],
) -> dict[str, list[str]]:
    """Build ``{topics, insights, quotes}`` from DIARIZED utterances, not the raw file.

    ``read_transcript_excerpts`` (viewer helper) reads the raw screenplay, so its first
    "insight" is the markdown header block (``# show … ## title … Host: …``) — ugly on the
    Player insights surface. The diarized segments already drop that header and the speaker
    prefixes, so picking clean utterance sentences from them yields readable, grounded
    insights/quotes. Topics are the episode's own (caller-supplied).

    GREETINGS AND FILLER ARE REJECTED. The length + sponsor filters were not enough: an episode's
    first substantive utterance is ALWAYS the host's welcome, so all 36 committed episodes shipped
    "Welcome back to …" as their lead Insight — the greeting-summary defect one layer down, and
    equally invisible because nothing asserted anything about fixture CONTENT. These are indexed
    (search reports 124 insight docs, exactly the GI total), so they surface everywhere insights do
    and a fixture built this way cannot exercise an insight surface with anything an insight
    surface is for.
    """
    sentences: list[str] = []
    speakers: list[str] = []
    for seg in diar_segments:
        txt = str(seg.get("text") or "").strip()
        # Skip ad-read / sponsor utterances and very short interjections; keep substantive
        # sentences so insights read as real takeaways.
        if not txt or len(txt) < 40:
            continue
        if is_greeting_or_filler(txt):
            continue
        low = txt.lower()
        if (
            _is_ad_read(txt)
            or is_ad_copy(txt)
            or "use code pod" in low
            or str(seg.get("speaker_label") or "").strip().lower() in _NON_PERSON_LABELS
        ):
            continue
        # A question is the host asking, not a takeaway: "Walk me through a concrete example?"
        # shipped as 31 of the corpus's insights (2026-10-11 fixture review).
        if txt.rstrip().endswith("?") or "? " in txt:
            continue
        line = txt if len(txt) <= 200 else txt[:197].rstrip() + "…"
        # A line said twice is one insight: its node id hashes the text, so p06_e02 and p08_e04
        # carried the same Insight node twice (2026-10-13), and the realign's every-second-one
        # grounding flipped on the second pass, when the duplicate had been dropped.
        if line in sentences:
            continue
        sentences.append(line)
        speakers.append(str(seg.get("speaker_label") or ""))
    topic_pairs = [(topic_id(t), t) for t in topics]
    chosen = speaker_balanced(
        list(zip(sentences, speakers)),
        3,
        topical=[bool(about_topic_ids(t, topic_pairs)) for t in sentences],
    )
    insights = [sentences[i] for i in chosen]
    quotes = [s for i, s in enumerate(sentences) if i not in chosen][:3] or insights
    return {"topics": topics, "insights": insights, "quotes": quotes}


# Sponsor-read pseudo-speakers (``Ad:`` lines etc.) are not people — excluded from the KG
# person surface and counted as ``commercial`` (unattributed) voices in speaker diagnostics.
_NON_PERSON_LABELS = {"ad", "ads", "sponsor", "announcer", "narrator", "promo"}


def _enrich_kg_with_people(kg: dict[str, Any], roster: list[dict[str, str]]) -> None:
    """Add Person nodes (+ episode→person edges) to a ``build_kg`` artifact in place.

    The viewer ``build_kg`` emits only Topic/Entity nodes, so the consumer entity-card
    *people* surface (``kg_view.entities_from_kg`` reads Person nodes from the KG)
    would be empty. The real people are in the diarized roster (host/guest), so we add a
    ``Person`` node per roster speaker and a ``MENTIONS`` edge from the episode node —
    keeping the artifact shape identical to a real reprocessed KG (which carries people).
    """
    nodes = kg.get("nodes")
    edges = kg.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        return
    ep_node_id = next(
        (n.get("id") for n in nodes if isinstance(n, dict) and n.get("type") == "Episode"),
        None,
    )
    existing = {n.get("id") for n in nodes if isinstance(n, dict)}
    for i, sp in enumerate(roster):
        name = str(sp.get("name") or "").strip()
        if not name or name.lower() in _NON_PERSON_LABELS:
            continue
        pid = f"person:{slug(name)}"
        if pid in existing:
            continue
        existing.add(pid)
        role = str(sp.get("role") or "").strip()
        props: dict[str, Any] = {"name": name}
        if role:
            props["role"] = role
        nodes.append({"id": pid, "type": "Person", "properties": props})
        if ep_node_id:
            edges.append({"type": "MENTIONS", "from": ep_node_id, "to": pid})


# A fixed timestamp keeps the synthesized corpus byte-stable across rebuilds.
#: Time-of-day appended to an episode's authored publish DATE, for every layer that
#: records an instant. It exists as a constant because it did not used to: metadata
#: wrote midnight and the KG/GI wrote midday for the same episode, so "newest first"
#: meant two different orders depending on which artifact a surface happened to read
#: (#62.7, SPEC §15). Midnight is the one that wins — ``published_date`` in metadata is
#: what the app displays and sorts on, so the graph layers move rather than the
#: user-visible field.
_PUBLISH_TIME_OF_DAY = "T00:00:00"

_ENRICH_COMPUTED_AT = "2026-01-01T00:00:00Z"


def _enrichment_envelope(
    enricher_id: str, data: dict[str, Any], version: str = "1.0"
) -> dict[str, Any]:
    """An RFC-088 enricher output envelope (the shape the consumer read surface parses)."""
    return {
        "computed_at": _ENRICH_COMPUTED_AT,
        "enricher_id": enricher_id,
        "enricher_version": version,
        "schema_version": "1.0",
        "status": "ok",
        "data": data,
        "error": None,
        "error_class": None,
        "retry_count": 0,
        "circuit_state": None,
        "duration_ms": 0,
        "records_written": len(next(iter(data.values()), [])) if data else 0,
    }


_VADER: Any = None


def _insight_sentiment_envelope(gi: dict[str, Any], episode_id: str) -> dict[str, Any]:
    """An ``insight_sentiment`` envelope: per-Insight VADER compound + neg/neu/pos label.

    Mirrors the real deterministic enricher exactly (same lexicon, same ±0.05 thresholds) so the CIL
    timeline join reads the fixture identically to a live run.
    """
    global _VADER
    if _VADER is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        _VADER = SentimentIntensityAnalyzer()
    gi_nodes = (gi.get("data") or gi).get("nodes", []) if isinstance(gi, dict) else []
    insights: list[dict[str, Any]] = []
    counts = {"negative": 0, "neutral": 0, "positive": 0}
    for n in gi_nodes:
        if not (isinstance(n, dict) and n.get("type") == "Insight" and n.get("id")):
            continue
        text = str((n.get("properties") or {}).get("text") or "").strip()
        if not text:
            continue
        c = round(float(_VADER.polarity_scores(text)["compound"]), 4)
        label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
        counts[label] += 1
        insights.append({"insight_id": str(n["id"]), "compound": c, "label": label})
    return _enrichment_envelope(
        "insight_sentiment",
        {
            "episode_id": episode_id,
            "counts": counts,
            "total_insights": len(insights),
            "insights": insights,
        },
    )


def _insight_density_envelope(
    gi: dict[str, Any], episode_id: str, duration_seconds: float = 1800.0
) -> dict[str, Any]:
    """An ``insight_density`` envelope: this episode's insights bucketed early/mid/late.

    Round-robins the GI's Insight nodes across the three thirds (no timing) so the
    consumer episode-enrichment read surface has a real episode-scope signal.
    """
    gi_nodes = (gi.get("data") or gi).get("nodes", []) if isinstance(gi, dict) else []
    insight_ids = [
        str(n.get("id"))
        for n in gi_nodes
        if isinstance(n, dict) and str(n.get("type")) == "Insight" and n.get("id")
    ]
    segs = ["early", "mid", "late"]
    insight_segments = [
        {"insight_id": iid, "segment": segs[i % 3]} for i, iid in enumerate(insight_ids)
    ]
    counts = {"early": 0, "mid": 0, "late": 0, "unknown": 0}
    for seg in insight_segments:
        counts[seg["segment"]] += 1
    return _enrichment_envelope(
        "insight_density",
        {
            "insight_segments": insight_segments,
            "episode_id": episode_id,
            # Was hardcoded 1800.0 — the third layer that kept the uniform-duration defect.
            "duration_seconds": float(duration_seconds),
            "has_timing": False,
            "counts": counts,
            "total_insights": len(insight_segments),
        },
    )


def _velocity_last_over_6mo(series: list[int]) -> float:
    """Mirror the real enricher: last-month count over the trailing 6-month mean (1.0 = flat)."""
    if not series:
        return 0.0
    six = series[-6:]
    avg = sum(six) / len(six)
    return round(series[-1] / avg, 4) if avg else 0.0


def _iso_week(publish: str) -> str:
    """``YYYY-MM-DD`` → ISO year-week ``YYYY-Www`` (for the content_series axis)."""
    iso = datetime.fromisoformat(publish[:10]).isocalendar()
    return f"{iso.year:04d}-W{iso.week:02d}"


def _tally_episode_content(
    kg: dict[str, Any],
    topic_ids: list[str],
    week: str,
    month: str,
    episode_id: str,
    *,
    counts: dict[str, int],
    months: dict[str, list[str]],
    episodes: dict[str, list[str]],
    weeks: dict[str, list[str]],
    person_weeks: dict[str, list[str]],
) -> None:
    """Fold one episode's Topic + Person mentions into the corpus-scope accumulators (in place)."""
    for tid in topic_ids:
        counts[tid] = counts.get(tid, 0) + 1
        months.setdefault(tid, []).append(month)
        episodes.setdefault(tid, []).append(episode_id)
        weeks.setdefault(tid, []).append(week)
    for node in kg.get("nodes", []):
        if isinstance(node, dict) and node.get("type") == "Person" and node.get("id"):
            person_weeks.setdefault(str(node["id"]), []).append(week)


def _content_series_data(
    topic_weeks: dict[str, list[str]], person_weeks: dict[str, list[str]]
) -> dict[str, Any]:
    """The now-free content_series (per-topic + per-person weekly counts).

    Matches the ``temporal_velocity`` enricher's ``content_series`` shape, authored
    deterministically from the corpus's own ISO weeks so the momentum layer works over the fixture.
    """
    all_weeks = sorted(
        {w for weeks in (*topic_weeks.values(), *person_weeks.values()) for w in weeks}
    )

    def _rows(by_id: dict[str, list[str]], id_key: str, lab_key: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for eid, weeks in sorted(by_id.items()):
            counts: dict[str, int] = {}
            for w in weeks:
                counts[w] = counts.get(w, 0) + 1
            rows.append(
                {
                    id_key: eid,
                    lab_key: (
                        topic_label_from_id(eid)
                        if eid.startswith("topic:")
                        else eid.split(":", 1)[-1].replace("-", " ")
                    ),
                    "weekly_counts": dict(sorted(counts.items())),
                    "total": len(weeks),
                }
            )
        rows.sort(key=lambda r: (-int(r["total"]), str(r[id_key])))
        return rows

    return {
        "window_weeks": all_weeks,
        "topics": _rows(topic_weeks, "topic_id", "topic_label"),
        "persons": _rows(person_weeks, "person_id", "person_label"),
    }


def _temporal_velocity_data(topic_months: dict[str, list[str]]) -> dict[str, Any]:
    """Author the canonical ``temporal_velocity`` payload from per-topic publish months.

    ``window_months`` is the corpus's own sorted month axis; per topic we bucket its episodes'
    publish months into ``monthly_counts`` and collapse the trend to ``velocity_last_over_6mo``
    (the shape the consumer Trending surface + the real enricher share). Corpus-anchored, so the
    signal is deterministic regardless of wall-clock ``now`` (the real enricher anchors its window
    to the current calendar month — unstable for a committed fixture).
    """
    window_months = sorted({m for months in topic_months.values() for m in months})
    topics: list[dict[str, Any]] = []
    for tid, months in sorted(topic_months.items()):
        counts = {m: months.count(m) for m in set(months)}
        series = [counts.get(m, 0) for m in window_months]
        topics.append(
            {
                "topic_id": tid,
                "topic_label": topic_label_from_id(tid),
                "monthly_counts": {m: counts.get(m, 0) for m in window_months},
                "velocity_last_over_6mo": _velocity_last_over_6mo(series),
                "total": sum(series),
            }
        )
    topics.sort(key=lambda r: (-r["velocity_last_over_6mo"], -r["total"], r["topic_id"]))
    return {"window_months": window_months, "topics": topics}


#: The corpus's storylines: ``(thc: id, label, [(topic, label, lift)])``, the anchor first.
#: DISJOINT, as the co-occurrence enricher's clusters are: the app maps a topic to ONE
#: storyline, so a shared member would silently drop from the others. Each has at least four
#: members (the surface's floor, see below). Three since 2026-10-11 (operator): with one,
#: "Continue the thread" could never take turns, hiding one storyline emptied it, and every
#: storyline reel / path / door test landed on the same subject. No member may be a homonym of
#: the storyline's sense: "frame" here once meant photo framing, and filled a decisions path with
#: lighting episodes (operator 2026-10-11). "Second-order effects" has
#: grounded clips (a reel and a path); "Building trails that last" has a two-clip reel from one
#: episode and no path, so the Learn door is proven to stay away while the reel door shows.
STORYLINES: list[tuple[str, str, list[tuple[str, str, float]]]] = [
    (
        "thc:managing-risk",
        "Managing risk across domains",
        [
            (topic_id("risk management"), "risk management", 2.6),
            (topic_id("systems thinking"), "systems thinking", 2.1),
            # Was safety practices + endurance sport: both were only ever STAMPED by the old
            # cross-cutting map, and the natural corpus (2026-10-12) has neither. These two are
            # what the episodes themselves say about risk, across finance and engineering shows.
            (topic_id("correlated bets"), "correlated bets", 1.7),
            (
                topic_id("decision making under uncertainty"),
                "decision making under uncertainty",
                1.5,
            ),
        ],
    ),
    (
        "thc:second-order-effects",
        "Second-order effects",
        [
            (topic_id("second-order effects"), "second-order effects", 2.4),
            (topic_id("reliability"), "reliability", 2.0),
            (topic_id("incident response"), "incident response", 1.6),
            (topic_id("iteration practice"), "iteration practice", 1.4),
        ],
    ),
    (
        "thc:building-trails",
        "Building trails that last",
        [
            (topic_id("trail building"), "trail building", 2.8),
            (topic_id("soil erosion"), "soil erosion", 2.5),
            (topic_id("drainage design"), "drainage design", 2.2),
            (topic_id("land stewardship"), "land stewardship", 1.9),
        ],
    ),
]


def _theme_clusters_data(topic_episodes: dict[str, list[str]]) -> dict[str, Any]:
    """Author the theme clusters ("storylines", ``STORYLINES``) for the consumer Storylines surface.

    The first, the cross-domain *managing risk* story: risk management, systems thinking,
    correlated bets and decision making under uncertainty co-occur across shows (the transcripts
    frame risk as "systems of correlated bets" in investing, software, racing, and diving). Members
    carry ``lift_to_cluster`` (anchor = highest) + their episode ids, matching the enricher output
    the consumer readers parse. Deterministic, like ``search/topic_clusters.json``.

    FOUR members, not three, and the count is load-bearing. ``storylines`` surfaces a
    storyline only at ``DEFAULT_MIN_THEME_MEMBERS`` (4) — "a 2-member theme is a single
    co-occurrence pair, not a destination". The floor was raised from 2 to 4 in #1936, which
    silently dropped this corpus's only storyline below it: the Home rail still rendered, with
    zero chips, and `home-rails.spec.ts` went red. The members must be topics the episodes carry
    (ground truth or extracted): a member no episode has is dropped below, and the storyline with
    it. If the floor moves again, this list has to grow with it.
    """
    clusters: list[dict[str, Any]] = []
    for cluster_id, canonical, members_spec in STORYLINES:
        members = [
            {
                "topic_id": tid,
                "label": label,
                "lift_to_cluster": lift,
                "episode_ids": sorted(set(topic_episodes.get(tid, []))),
            }
            for tid, label, lift in members_spec
            if topic_episodes.get(tid)  # only topics that actually appear in the corpus
        ]
        if len(members) >= 2:
            clusters.append(
                {
                    "cluster_type": "theme",
                    "canonical_label": canonical,
                    "graph_compound_parent_id": cluster_id,
                    "member_count": len(members),
                    "members": members,
                    # v1.1.0 super-theme rollup (tier 7-1a): with cluster_count ≤ _SUPER_THEME_MIN
                    # each cluster is its own super-theme (super_theme label = canonical_label).
                    "super_theme_id": f"sth:{slug(canonical)}",
                    "super_theme_label": canonical,
                }
            )
    n_members = sum(c["member_count"] for c in clusters)
    super_theme_count = len({c["super_theme_id"] for c in clusters if c.get("super_theme_id")})
    return {
        "schema_version": "1",
        "method": "cooccurrence_lift",
        "min_pair_episode_count": 2,
        "merge_threshold": 2.0,
        "episode_count": len({e for eps in topic_episodes.values() for e in eps}),
        "topic_count": len(topic_episodes),
        "cluster_count": len(clusters),
        "singletons": max(0, len(topic_episodes) - n_members),
        "clusters": clusters,
        # tier 7-1a super-theme summary (enricher v1.1.0+).
        "super_theme_method": "cross_cluster_lift_avg_linkage" if clusters else None,
        "super_theme_count": super_theme_count,
    }


def _accumulate_topic_persons(
    ep_persons: list[tuple[str, str]],
    topic_ids: list[str],
    *,
    topic_persons: dict[str, list[tuple[str, str]]],
    topic_person_insights: dict[tuple[str, str], list[str]] | None = None,
    topic_insights: dict[str, list[str]] | None = None,
) -> None:
    """Fold one episode's persons × topics into the topic_consensus per-Topic person set (in place).

    Within an episode every rostered person is associated with every episode topic (topics are
    episode-level in this fixture), which gives topic_consensus its cross-Person pairs per Topic.
    Each (topic, person) also takes, at first sight, one of this episode's GI insights ABOUT the
    topic, so a pair names real insights: search keeps only pairs whose insights the episode view
    shows, as the real enricher's GI ids are.
    """
    for tid in topic_ids:
        # The insights ABOUT the topic first, then the episode's others: in this fixture a person
        # and a topic meet at the episode level.
        ti = topic_insights or {}
        about = list(dict.fromkeys((ti.get(tid) or []) + ti.get("", [])))
        for i, (pid, name) in enumerate(ep_persons):
            topic_persons.setdefault(tid, []).append((pid, name))
            if topic_person_insights is not None and about:
                k = i % len(about)
                topic_person_insights.setdefault((tid, pid), about[k:] + about[:k])


def _topic_insights(gi: dict[str, Any]) -> dict[str, list[str]]:
    """``{topic id: [insight ids ABOUT it]}`` from one episode's GI, in edge order; key ``""``
    holds every insight of the episode, in node order."""
    out: dict[str, list[str]] = {
        "": [
            str(n["id"])
            for n in gi.get("nodes") or []
            if isinstance(n, dict) and n.get("type") == "Insight" and n.get("id")
        ]
    }
    for e in gi.get("edges") or []:
        if (
            isinstance(e, dict)
            and e.get("type") == "ABOUT"
            and str(e.get("from", "")).startswith("insight:")
        ):
            out.setdefault(str(e["to"]), []).append(str(e["from"]))
    return out


def _episode_persons(kg: dict[str, Any]) -> list[tuple[str, str]]:
    """``[(person_id, person_name)]`` from a KG's canonicalised Person nodes."""
    out: list[tuple[str, str]] = []
    for node in kg.get("nodes", []):
        if isinstance(node, dict) and node.get("type") == "Person" and node.get("id"):
            pid = str(node["id"])
            name = str((node.get("properties") or {}).get("name") or pid)
            out.append((pid, name))
    return out


def _topic_consensus_data(
    topic_persons: dict[str, list[tuple[str, str]]],
    *,
    topic_person_insights: dict[tuple[str, str], list[str]] | None = None,
    cos_threshold: float = 0.70,
    max_rows: int = 12,
) -> dict[str, Any]:
    """Author the ``topic_consensus`` payload (a composite) — cross-Person corroboration.

    Deterministic: for each topic with ≥2 distinct persons, emit one corroborating pair between the
    two earliest-seen persons. Claim texts are templated on the topic label (clean synthetic
    corroboration) so the viewer's Consensus surfaces read as genuine agreement. Mirrors the
    composite enricher's output: ``consensus_score`` = ``cosine`` (a stable per-pair hash in
    ``[cos_threshold, 0.95]``) plus a low ``contradiction``. Highest first, capped at ``max_rows``.
    """
    consensus: list[dict[str, Any]] = []
    for tid, entries in sorted(topic_persons.items()):
        by_person: dict[str, str] = {}  # person_id -> name, first-seen order preserved
        for pid, name in entries:
            by_person.setdefault(pid, name)
        persons = list(by_person.items())
        if len(persons) < 2:
            continue
        (pid_a, name_a), (pid_b, name_b) = persons[0], persons[1]
        label = topic_label_from_id(tid)
        txt_a = (
            f"With {label}, the durable wins come from managing the whole system, not one-off bets."
        )
        txt_b = (
            f"Agreed — {label} rewards a systems view; the edge is in the process, "
            "not any single call."
        )
        # Real GI insights (the person's first episode on the topic), two different ones.
        cands_a = (topic_person_insights or {}).get((tid, pid_a)) or []
        cands_b = (topic_person_insights or {}).get((tid, pid_b)) or []
        id_a = cands_a[0] if cands_a else f"insight:consensus:{slug(tid)}:{slug(pid_a)}"
        id_b = next(
            (c for c in cands_b if c != id_a), f"insight:consensus:{slug(tid)}:{slug(pid_b)}"
        )
        h = int(hashlib.sha256(f"{tid}|{pid_a}|{pid_b}".encode()).hexdigest(), 16)
        cosine = round(cos_threshold + (h % 1000) / 1000.0 * (0.95 - cos_threshold), 6)
        contradiction = round((h % 137) / 137.0 * 0.15, 6)  # low (< contra_threshold 0.5)
        consensus.append(
            {
                "person_count": len(persons),  # ordering only; stripped before the payload
                "topic_id": tid,
                "person_a_id": pid_a,
                "person_a_name": name_a,
                "person_b_id": pid_b,
                "person_b_name": name_b,
                "insight_a_id": id_a,
                "insight_a_text": txt_a,
                "insight_b_id": id_b,
                "insight_b_text": txt_b,
                "consensus_score": cosine,
                "cosine": cosine,
                "contradiction": contradiction,
                "model_id": "all-MiniLM-L6-v2+deberta-v3-small",
                "model_version": "v2",
            }
        )
    # Breadth first, THEN score. `consensus_score` is a stable hash, so ordering by it alone
    # made the cap an arbitrary lottery — fine while the corpus had ~10 topics and everything
    # fit, wrong the moment episodes carried their own topics and there were 50. The topics that
    # lost were the broad ones a person actually searches for: `topic:systems-thinking` has 22
    # distinct people across the corpus and no pair, while a single-episode topic kept one.
    #
    # Corroboration between many people on a shared topic is also the more interesting claim —
    # which is what the Consensus surface is for — so this ordering is truer to the feature, not
    # just convenient for the tests that caught it.
    consensus.sort(key=lambda r: (-int(r["person_count"]), -r["consensus_score"], r["topic_id"]))
    consensus = consensus[:max_rows]
    for row in consensus:
        row.pop("person_count", None)  # ordering input, not part of the enricher's shape
    return {
        "model_id": "all-MiniLM-L6-v2+deberta-v3-small",
        "model_version": "v2",
        "cos_threshold": cos_threshold,
        "contra_threshold": 0.5,
        "pairs_scored": len(consensus),
        "consensus": consensus,
    }


def _topic_similarity_data(
    topic_episodes: dict[str, list[str]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Author the ``topic_similarity`` payload (embedding-cosine neighbours) deterministically.

    The real enricher embeds topic labels + ranks by cosine (needs ML, so it runs separately
    ``--with-ml`` and is absent from the committed no-ML fixture). To give the surface real data we
    proxy similarity with a **shared-episode Jaccard** over the corpus's own topics — topics
    discussed in the same episodes are "similar". Emits the exact shape the viewer
    ``EnrichmentEdgesPanel`` + consumer "Similar topics" read: ``{topic_count, top_k,
    missing_topic_ids, topics[{topic_id, topic_label, top_k[{...similarity}]}]}``.
    """

    def _label(tid: str) -> str:
        return topic_label_from_id(tid)

    topics = sorted(topic_episodes)
    ep_sets = {t: set(topic_episodes.get(t, [])) for t in topics}
    out_topics: list[dict[str, Any]] = []
    missing: list[str] = []
    for t in topics:
        a = ep_sets[t]
        scored: list[tuple[str, float]] = []
        for u in topics:
            if u == t:
                continue
            union = a | ep_sets[u]
            if not union:
                continue
            jac = len(a & ep_sets[u]) / len(union)
            if jac > 0:
                scored.append((u, jac))
        scored.sort(key=lambda x: (-x[1], x[0]))
        nbrs = scored[:top_k]
        if not nbrs:
            missing.append(t)
            continue
        out_topics.append(
            {
                "topic_id": t,
                "topic_label": _label(t),
                # Map Jaccard [0,1] into a plausible cosine band [0.55, 0.95], deterministic.
                "top_k": [
                    {
                        "topic_id": u,
                        "topic_label": _label(u),
                        "similarity": round(0.55 + 0.40 * s, 6),
                    }
                    for u, s in nbrs
                ],
            }
        )
    # ``topics`` first so the fixture envelope's ``records_written`` (len of the first data value)
    # counts topics; ``sort_keys=True`` on write makes the on-disk key order canonical anyway.
    return {
        "topics": out_topics,
        "topic_count": len(out_topics),
        "top_k": top_k,
        "missing_topic_ids": missing,
    }


def _speaker_diagnostics(
    roster: list[dict[str, str]], diar_segments: list[dict[str, Any]]
) -> dict[str, Any]:
    """Author a ``.speakers.diagnostics.json`` from the deterministic roster + segments.

    Mirrors the real ``build_speaker_diagnostics`` shape: talk-share per voice,
    host/guest roles, the exposed roster, and the unattributed (sponsor/commercial) share —
    so the diarized-speaker read surfaces (MCP ``episode_speaker_roster``) see real fixture
    data. No ML: talk-share is summed from segment durations.
    """
    talk: dict[str, float] = {}
    for s in diar_segments:
        label = str(s.get("speaker_label") or "")
        talk[label] = talk.get(label, 0.0) + (float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
    total = sum(talk.values()) or 1.0
    named = 0
    unattributed_s = 0.0
    census: dict[str, dict[str, Any]] = {}
    exposed: list[dict[str, Any]] = []
    for sp in roster:
        name = str(sp.get("name") or "").strip()
        role = str(sp.get("role") or "").strip()
        is_person = name.lower() not in _NON_PERSON_LABELS
        voice_type = "named" if is_person else "commercial"
        c = census.setdefault(voice_type, {"count": 0, "talk_s": 0.0})
        c["count"] += 1
        c["talk_s"] += talk.get(name, 0.0)
        if is_person:
            named += 1
        else:
            unattributed_s += talk.get(name, 0.0)
        exposed.append(
            {
                "name": name if is_person else None,
                "voice_type": voice_type,
                "role": role,
                "talk_share": round(talk.get(name, 0.0) / total, 4),
                "named": is_person,
            }
        )
    for c in census.values():
        c["talk_share"] = round(c["talk_s"] / total, 4)
    return {
        "schema": "speakers.diagnostics/v1",
        "summary": {
            "num_speakers": len(roster),
            "named": named,
            "unresolved": len(roster) - named,
            "by_voice_type": {vt: c["count"] for vt, c in census.items()},
            "voice_census": census,
            "exposed": exposed,
            "unattributed_talk_share": round(unattributed_s / total, 4),
        },
    }


def _apply_cover_art(corpus: Path) -> str:
    """Generate the show covers and point the metadata at them (see the call site for why here).

    Loaded by path rather than imported: both files are top-level scripts, not a package, so there
    is no import path that works from an arbitrary CWD. Failure is reported and non-fatal — a
    corpus without pictures is still a usable corpus, and this must not turn a successful build
    into a failed one.
    """
    script = Path(__file__).resolve().parent / "build_corpus_artwork.py"
    if not script.is_file():
        return "skipped (build_corpus_artwork.py not found)"
    try:
        spec = importlib.util.spec_from_file_location("_corpus_artwork", script)
        if spec is None or spec.loader is None:
            return "skipped (could not load build_corpus_artwork.py)"
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        argv = sys.argv
        try:
            sys.argv = ["build_corpus_artwork.py", "--corpus", str(corpus)]
            rc = mod.main()
        finally:
            sys.argv = argv
        return "written + metadata patched" if rc == 0 else f"FAILED (exit {rc})"
    except Exception as exc:  # noqa: BLE001 - never fail the corpus build over artwork
        return f"FAILED ({exc})"


def _write_topic_clusters_scaffold(clusters_path: Path, clusters: list[dict[str, Any]]) -> None:
    """Write the synthetic topic_clusters.json — but NEVER over an embedding-derived one.

    The synthetic clusters are a SCAFFOLD: they exist so the interests picker has multi-member
    clusters to surface on a clean clone with no ML extras. They are not similarity groupings and
    must not be mistaken for them — `tc:show-themes` bundled one lead topic PER SHOW, so its members
    (risk management, endurance sport, public radio, visual craft...) have nothing in common, and
    the file declared ``threshold: 0.75`` while only 3 of its 28 member pairs appeared in the
    ``topic_similarity`` artifact beside it, all BELOW that threshold.

    The corpus now ships the real thing (2026-10-01) — 14 clusters over 50 topics from
    all-MiniLM-L6-v2 at threshold 0.35 (``make build-app-validation-index`` then ``cli
    topic-clusters``), which cohere: macroeconomics {labor markets, macro policy, monetary policy,
    personal finance}, reef conservation {marine biology, reef conservation}. Six capability-audit
    assertions and two relational-view ones encode that shape, so re-running this builder and
    silently overwriting it would revert them with no diff anybody reads — this file is one line of
    a 40-episode regeneration.

    ``model`` is the discriminator because it records WHAT produced the file, and the real
    clusterer stamps the embedding model it used.
    """
    existing_model = ""
    if clusters_path.is_file():
        try:
            existing = json.loads(clusters_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                existing_model = str(existing.get("model") or "")
        except (OSError, json.JSONDecodeError):
            existing_model = ""

    if existing_model and existing_model != "synthetic-app-validation-corpus":
        print(
            f"  search/topic_clusters.json: KEPT (model={existing_model!r}) — refusing to "
            "overwrite embedding-derived clusters with the synthetic scaffold. Delete the file "
            "first if you really want the scaffold back."
        )
        return

    clusters_path.write_text(
        json.dumps(
            {
                "schema_version": "2",
                "model": "synthetic-app-validation-corpus",
                "threshold": 0.75,
                "clusters": clusters,
                "singletons": 0,
                "topic_count": sum(len(c["members"]) for c in clusters),
                "cluster_count": len(clusters),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rss-dir", type=Path, default=Path("tests/fixtures/rss"))
    p.add_argument(
        "--allow-synthesized-summaries",
        action="store_true",
        help=(
            "Accept a --pipeline-run build in which some episodes fell back to the "
            "synthesized stand-in summary. Without this the build FAILS on a silent "
            "fallback (#62.9)."
        ),
    )
    default_version = Path("tests/fixtures/FIXTURES_VERSION").read_text(encoding="utf-8").strip()
    p.add_argument(
        "--transcripts-dir",
        type=Path,
        default=Path("tests/fixtures/transcripts") / default_version,
    )
    p.add_argument("--output", type=Path, default=Path("tests/fixtures/app-validation-corpus"))
    # Defaults to every show in APP_SHOWS. It was a literal 9 while APP_SHOWS held nine, so
    # adding `p10` silently excluded it — the corpus built 40 episodes from 41 on disk, the
    # exact shape the `--max-episodes-per-feed` comment below describes: "a cap you have to
    # ask for cannot do that to you". Derived from the list now, so a new show cannot be
    # dropped by a stale number.
    p.add_argument("--max-feeds", type=int, default=len(APP_SHOWS))
    # No default cap. It used to default to 4, which was a silent no-op while every
    # show had four episodes — and then silently started EXCLUDING when p02/p05 grew
    # to five and p06 to six. Four episodes with transcript, audio and ground truth
    # sat on disk in no build, including the corpus's only single-speaker episode and
    # its only code-switching one. A cap you have to ask for cannot do that to you.
    p.add_argument(
        "--max-episodes-per-feed",
        type=int,
        default=None,
        help="cap episodes taken per show (default: every episode)",
    )
    p.add_argument(
        "--pipeline-run",
        type=Path,
        default=None,
        help=(
            "Root of a real pipeline run (the --output-dir it was given). Its summaries and "
            "measured durations are used instead of the replayed ones, keyed on episode.guid. "
            "Without this the corpus replays the captured summaries committed under "
            "tests/fixtures/pipeline-summaries/."
        ),
    )
    p.add_argument(
        "--capture-summaries",
        action="store_true",
        help=(
            "Write this run's summaries back to tests/fixtures/pipeline-summaries/<version>/ so "
            "later builds can replay them without a GPU. Requires --pipeline-run. This is the "
            "step that turns a one-off run into a committed fixture input — commit what it "
            "writes."
        ),
    )
    args = p.parse_args()
    if args.capture_summaries and not args.pipeline_run:
        sys.exit("--capture-summaries needs --pipeline-run: there is nothing to capture without it")

    if not args.rss_dir.is_dir():
        sys.exit(f"--rss-dir does not exist: {args.rss_dir}")
    if not args.transcripts_dir.is_dir():
        sys.exit(f"--transcripts-dir does not exist: {args.transcripts_dir}")

    version = default_version
    out = (args.output / version).resolve()
    out.mkdir(parents=True, exist_ok=True)

    shows = APP_SHOWS[: args.max_feeds]
    # v3 ground-truth dir (sibling of the transcripts dir) — carries the authored
    # publish dates (#1148 varied 2024→now schedule).
    gt_dir = args.transcripts_dir.parent.parent / "ground-truth" / version / "ground_truth"
    pod_guests = _load_pod_guests(gt_dir.parent / "manifest.json")  # key→name for claim injection
    # garbled spelling → canonical name, so one guest is one Person across the corpus (#obs-9).
    name_variants = _load_name_variants(gt_dir.parent / "manifest.json")
    episode_index: list[dict[str, Any]] = []  # for the regenerate-summary print
    kg_writer = fixture_kg()
    #: Each KG file's model-extracted topic ids (``ground_truth/extracted_topics.json``).
    extracted_topics: dict[str, list[str]] = {}
    # Real pipeline summaries, keyed by episode label; empty when --pipeline-run is not given.
    pipeline_outputs = _load_pipeline_outputs(args.pipeline_run) if args.pipeline_run else {}
    allow_synthesized = bool(args.allow_synthesized_summaries)
    summaries_from_pipeline: list[str] = []
    summaries_synthesized: list[str] = []
    #: Real pipeline summaries REPLAYED from `tests/fixtures/pipeline-summaries/`. Counted
    #: apart from `summaries_from_pipeline` because the provenance differs — one is a run
    #: that happened just now, the other a recording of one that happened in #2147 — even
    #: though the bytes are equally real. Collapsing them would make the report unable to
    #: say whether a GPU was involved in THIS build.
    summaries_replayed: list[str] = []
    #: Hand-written in the ground truth. NOT a stand-in — a stand-in is the transcript's
    #: opening line, which is the v3 defect; an authored summary is the best available
    #: description of an episode no model can summarise (44 words, all of it boilerplate).
    #: Counting these as fallbacks made a correct build fail its own audit.
    summaries_authored: list[str] = []
    corpus_topic_counts: dict[str, int] = {}  # → corpus-scope temporal_velocity envelope
    # topic_id → publish months (YYYY-MM) of the episodes it appears in. The
    # temporal_velocity signal is authored from the corpus's OWN date axis (not
    # wall-clock now), so the fixture's trending signal is deterministic + stable.
    corpus_topic_months: dict[str, list[str]] = {}
    # topic_id → episode ids (for the co-occurrence theme-cluster members).
    corpus_topic_episodes: dict[str, list[str]] = {}
    # topic_id / person_id → ISO weeks (for the now-free content_series).
    corpus_topic_weeks: dict[str, list[str]] = {}
    corpus_person_weeks: dict[str, list[str]] = {}
    # topic_consensus: topic_id → [(person_id, name)], authored deterministically from the
    # episode's own persons × topics (like content_series).
    corpus_topic_persons: dict[str, list[tuple[str, str]]] = {}
    corpus_topic_person_insights: dict[tuple[str, str], list[str]] = {}

    for show_rss_stem, show_dir in shows:
        rss_path = args.rss_dir / f"{show_rss_stem}.xml"
        if not rss_path.is_file():
            print(f"  warn: missing RSS {rss_path}; skipping show {show_dir}")
            continue
        feed_meta = parse_rss_feed_metadata(rss_path)
        feed_meta.update(SHOW_META_OVERRIDE.get(show_dir, {}))
        # From the CORPUS feed, as the episode descriptions are (`_feed_description_for`): it is the
        # feed this corpus's episodes are served from, and where build_corpus_feeds declares them.
        show_licence, episode_licences = _licence_records(
            args.rss_dir / f"{show_dir}_corpus.xml", feed_meta["rss_url"]
        )
        show_podcast_ns, episode_podcast_ns = _podcast_ns_records(
            args.rss_dir / f"{show_dir}_corpus.xml"
        )
        # The app keys feeds by a readable feed id (the show dir), not the sha feed id,
        # so the on-disk feeds/<show_dir>/ path is human-readable in specs/debugging.
        feed_id = show_dir
        feed_title = feed_meta["display_title"]

        transcripts = sorted(args.transcripts_dir.glob(f"{show_dir}_e[0-9]*.txt"))
        transcripts = [t for t in transcripts if "_multi_" not in t.stem and "_fast" not in t.stem]
        transcripts = _drop_untranslated_non_english(transcripts, feed_meta, feed_id, version)
        if args.max_episodes_per_feed is not None:
            transcripts = transcripts[: args.max_episodes_per_feed]

        # Feed "last updated" ≈ the show's newest episode date (RSS carries no lastBuildDate here),
        # so it's a real, constant feed-level value across the show's episodes (#2043). Mirrors the
        # per-episode `publish` derivation below.
        _show_dates = [
            _publish_date_for(t.stem, gt_dir)
            or _legacy_publish_date(shows.index((show_rss_stem, show_dir)) * len(transcripts) + i)
            for i, t in enumerate(transcripts)
        ]
        show_last_updated = feed_meta.get("last_updated") or (
            (max(_show_dates) + _PUBLISH_TIME_OF_DAY) if _show_dates else None
        )

        run_meta_dir = out / "feeds" / show_dir / _RUN_TAG / "metadata"
        run_tr_dir = out / "feeds" / show_dir / _RUN_TAG / "transcripts"
        run_meta_dir.mkdir(parents=True, exist_ok=True)
        run_tr_dir.mkdir(parents=True, exist_ok=True)

        for ei, transcript_path in enumerate(transcripts):
            ep_label = transcript_path.stem  # e.g. p05_e01
            episode_id = _stable_episode_id(show_dir, ep_label)
            episode_title = _episode_subtitle(transcript_path, f"{feed_title} — Episode {ei + 1}")
            # Deterministic publish dates, newest-first by show then episode so the
            # app's "What's new" (recency) order is stable. Show 0 ep 0 is newest.
            # Prefer the authored v3 date (#1148 varied 2024→now schedule, unique
            # per episode); fall back to the legacy single-month scheme.
            ordinal = shows.index((show_rss_stem, show_dir)) * len(transcripts) + ei
            publish = _publish_date_for(ep_label, gt_dir) or _legacy_publish_date(ordinal)

            diar_segments, roster = parse_diarized_segments(transcript_path)
            raw_text, offset_segs = format_screenplay_with_offsets(diar_segments)

            # Topics: the episode's ground-truth topics — curated, clean labels (the viewer
            # helper's raw transcript-phrase extraction yields conversational junk like
            # "welcome back to" on these chatty fixtures) — and, below, what a real pipeline
            # run extracted. No stamped topics (2026-10-12).
            authored = episode_topics_for(ep_label, gt_dir)
            topics = list(authored)
            # Real extracted topics from the committed pipeline run, APPENDED. They carry the
            # product's actual extraction behaviour — including its lack of canonicalisation —
            # while the authored ones above keep the cross-show overlap the picker needs. See
            # `_captured_topics_for` for the measurements behind doing both.
            extracted_labels = _captured_topic_labels(ep_label, version)
            extracted = [t for t in extracted_labels if t not in topics]
            # Insights/quotes from CLEAN diarized utterances (not the raw header block). A
            # translated episode takes them from its captured ENGLISH ad-free body (D-44).
            captured, en_segments = _translated_analysis(
                ep_label, version, _raw_canonical_segments(offset_segs), raw_text.splitlines()
            )
            excerpts = _clean_insight_quote_excerpts(en_segments or diar_segments, topics)

            # ONE duration, resolved ONCE, before anything that carries it is built. It used to be
            # resolved after the GI and the density sidecar were already written, so those two kept
            # a hardcoded 1800 while metadata.json got the measured value — the fix landed in one
            # layer of three and the corpus reported itself fixed. Every writer below reads this.
            pipeline_row = pipeline_outputs.get(ep_label) or {}
            raw_duration = pipeline_row.get("duration_seconds")
            if not isinstance(raw_duration, (int, float)):
                raw_duration = _measured_duration_for(ep_label, args.rss_dir)
            duration_seconds = int(raw_duration) if isinstance(raw_duration, (int, float)) else 1800

            # Artifact relpaths (corpus-root-relative). The catalog derives gi/kg
            # as siblings of the metadata file; transcript_file_path is RUN-relative.
            base = f"feeds/{show_dir}/{_RUN_TAG}/metadata/{ep_label}"
            metadata_rel = f"{base}.metadata.json"
            transcript_run_rel = f"transcripts/{ep_label}.txt"

            gi = build_gi(
                episode_id,
                feed_id,
                episode_title,
                publish + _PUBLISH_TIME_OF_DAY,
                excerpts,
                # Every segment: build_gi grounds each insight in the one that says it (ADR-165),
                # and an insight's own filters already keep ads and non-person voices out.
                quote_segments=en_segments or offset_segs,
                roster=roster,
                # A translated episode's quotes are cut from the English ad-free body (D-44), so
                # that body is the ref: the quote's document variant is read from the file name.
                transcript_ref=(
                    f"transcripts/{ep_label}.adfree.txt" if en_segments else transcript_run_rel
                ),
                metadata_relative_path=metadata_rel,
                duration_seconds=duration_seconds,
            )
            kg = build_kg(
                episode_id,
                episode_title,
                excerpts,
                transcript_run_rel,
                publish + _PUBLISH_TIME_OF_DAY,
                feed_id,
                publish + _PUBLISH_TIME_OF_DAY,
                metadata_relative_path=metadata_rel,
            )
            # The viewer build_kg emits no Person nodes; add the diarized roster so the
            # consumer entity-card people surface has real data (host/guest).
            _add_extracted_topics(kg, extracted, episode_id, extracted_labels)
            _enrich_kg_with_people(kg, roster)
            # #1148: canonicalize Person ids (speaker-NN → name-slug) so the
            # cross-episode enrichers (guest_coappearance / grounding_rate) work,
            # and stamp the Episode publish_date so temporal_velocity sees it.
            _canonicalize_persons(gi, kg, name_variants=name_variants)
            _speaker_ids_follow_spoken_by(gi)
            _stamp_publish_date(publish + _PUBLISH_TIME_OF_DAY, gi, kg)
            _vary_grounding(gi, ep_label, gt_dir)  # #1148: real grounding variation
            # #1148: surface the authored claims (perspectives + opposition) the
            # naive sentences[:3] extractor drops.
            _inject_authored_claims(
                gi,
                ep_label,
                gt_dir,
                pod_guests.get(ep_label.split("_")[0], {}),
                segments=diar_segments,
                transcript=raw_text,
            )
            _attach_captured_provenance(gi, captured, en_segments)

            (run_meta_dir / f"{ep_label}.gi.json").write_text(
                json.dumps(gi, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            kg_file = run_meta_dir / f"{ep_label}.kg.json"
            extracted_topics[kg_file.relative_to(out).as_posix()[: -len(".kg.json")]] = (
                kg_writer.write_kg(kg_file, kg, normalize_language_tag(feed_meta.get("language")))
            )
            # CIL bridge — unblocks the #1146 perspectives surface (see
            # _bridge_from_gi). Sibling of the .gi.json so iter_cil_episode_bundles
            # pairs them; identities mirror the GI's (post-injection) topics.
            (run_meta_dir / f"{ep_label}.bridge.json").write_text(
                json.dumps(_bridge_from_gi(gi, episode_id), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

            # Episode-scope enrichment envelope (RFC-088) so the consumer enrichment read surface
            # (GET /api/app/episodes/{slug}/enrichment, P3 #1121) has real data in the e2e corpus.
            # insight_density (topic_cooccurrence was dropped — trivial at episode scope).
            # Every topic the episode's KG carries — ground truth AND extracted — feeds the corpus
            # enrichments below, as in production, where every topic an episode has is counted.
            # Counting the ground truth alone left the storylines' extracted members out (a rebuild
            # gave them 2 members, under the 4 a storyline needs) and the trend series without the
            # topics the app actually lists (2026-10-12).
            topic_ids = [str(n["id"]) for n in kg.get("nodes", []) if n.get("type") == "Topic"]
            enrich_dir = run_meta_dir / "enrichments"
            enrich_dir.mkdir(parents=True, exist_ok=True)
            (enrich_dir / f"{ep_label}.insight_density.json").write_text(
                json.dumps(
                    _insight_density_envelope(gi, episode_id, duration_seconds),
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            # Conversation-timeline colour: per-Insight VADER sentiment sidecar (the CIL
            # timeline/arc queries join it by insight_id).
            (enrich_dir / f"{ep_label}.insight_sentiment.json").write_text(
                json.dumps(_insight_sentiment_envelope(gi, episode_id), indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )
            _tally_episode_content(
                kg,
                topic_ids,
                _iso_week(publish),
                publish[:7],
                episode_id,
                counts=corpus_topic_counts,
                months=corpus_topic_months,
                episodes=corpus_topic_episodes,
                weeks=corpus_topic_weeks,
                person_weeks=corpus_person_weeks,
            )
            # Fold this episode's persons × topics into the topic_consensus accumulator.
            _accumulate_topic_persons(
                _episode_persons(kg),
                topic_ids,
                topic_persons=corpus_topic_persons,
                topic_person_insights=corpus_topic_person_insights,
                topic_insights=_topic_insights(gi),
            )

            # Transcript text + RAW canonical segments (player contract).
            #
            # BOTH ARE WRITTEN BEFORE THE REPLAY, and the order is load-bearing. The segments
            # write used to sit AFTER `_replay_english_stack`, which silently undid the swap for
            # every non-English episode: the replay moves `<ep>.segments.json` to the tagged name
            # and puts the ENGLISH segments at the canonical one, and the later write then
            # clobbered those English segments with the raw source ones. The move itself was also
            # a no-op, because the file it looked for did not exist yet.
            #
            # Found 2026-10-02 by rebuilding the corpus and diffing: the committed
            # `p10_e01.segments.json` carried the English segments with their `unit_id` /
            # `char_start` mapping, and a rebuild replaced them with raw Spanish — so the
            # committed artifacts were right and the builder could no longer reproduce them.
            (run_tr_dir / f"{ep_label}.txt").write_text(raw_text, encoding="utf-8")
            (run_tr_dir / f"{ep_label}.segments.json").write_text(
                json.dumps(_raw_canonical_segments(offset_segs), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            # RFC-124: a translated episode's ENGLISH RENDER travels with it. Replayed from the
            # captured run, never synthesised -- a hand-written "English" body would make the
            # two-layer index path look covered while testing nothing real. Absent for English
            # episodes, which is correct: they have no render and must not get one (D-38 serves
            # the source body directly), so this is keyed on a captured render existing, not on
            # the episode's language.
            _replay_english_stack(run_tr_dir, ep_label, version)
            _anchor_written_gi(run_meta_dir / f"{ep_label}.gi.json", run_tr_dir.parent)
            # Diarization diagnostics next to the transcript — what the diarized-speaker read
            # surfaces (MCP episode_speaker_roster) read (talk-share, roster, host/guest).
            (run_tr_dir / f"{ep_label}.speakers.diagnostics.json").write_text(
                json.dumps(_speaker_diagnostics(roster, diar_segments), indent=2, sort_keys=True)
                + "\n",
                encoding="utf-8",
            )

            # Consumer-shaped metadata (the nested schema corpus_catalog reads:
            # feed/episode/summary/content). Includes content.media_url for audio.
            # Real pipeline summary when a run was supplied; otherwise the legacy synthesized
            # stand-in. The stand-in is the transcript's opening line — a greeting, not a summary —
            # so its use is counted and reported at the end of the build rather than passing
            # silently for "we ran the pipeline".
            # AUTHORED BEATS GENERATED, and only for the episodes that have an authored
            # one. Same precedence as gold over silver references: a hand-written fixture's
            # hand-written summary is ground truth, and a model summarising a 44-word episode
            # can only echo it — p06_e05's real pipeline summary was the transcript's opening
            # line, because that line is the entire episode.
            pipeline_summary = pipeline_outputs.get(ep_label)
            authored_first = _authored_summary_for(ep_label, gt_dir)
            if authored_first:
                bullets = [str(b) for b in (authored_first.get("bullets") or [])] or [episode_title]
                summary_body = str(authored_first["raw_text"])
                summary_title = str(authored_first.get("title") or episode_title)
                summaries_authored.append(ep_label)
            elif pipeline_summary and pipeline_summary.get("has_summary"):
                bullets = pipeline_summary["bullets"] or [f"Key point {n + 1}" for n in range(3)]
                summary_body = pipeline_summary["raw_text"] or episode_title
                summary_title = pipeline_summary["title"] or episode_title
                summaries_from_pipeline.append(ep_label)
            elif captured_summary := _captured_summary_for(ep_label, version):
                # A real pipeline summary, replayed. Ranks BELOW a live `--pipeline-run` (a fresh
                # run supersedes a recording of an old one) and ABOVE the stand-in, which is the
                # whole point: without this, a build with no run degrades 38 episodes.
                bullets = [str(b) for b in (captured_summary.get("bullets") or [])] or [
                    episode_title
                ]
                summary_body = str(captured_summary["raw_text"])
                summary_title = str(captured_summary.get("title") or episode_title)
                summaries_replayed.append(ep_label)
            else:
                bullets = excerpts["insights"][:3] or [f"Key point {n + 1}" for n in range(3)]
                # Not insights[0] blindly: for most episodes greeting-filtering has already
                # moved the first insight past the transcript's opening, so the two never
                # collided and nobody noticed the stand-in was "the first line". Where they
                # DO collide, take the next insight — an echo of the opening is the defect
                # #58 is about.
                opening = _norm_text(
                    str((diar_segments[0] if diar_segments else {}).get("text") or "")
                )
                head = opening[:_ECHO_PREFIX_CHARS]
                non_echo = [
                    i
                    for i in excerpts["insights"]
                    if not (len(head) >= _ECHO_PREFIX_CHARS and head in _norm_text(i))
                ]
                summary_body = (non_echo or excerpts["insights"] or [episode_title])[0]
                summary_title = episode_title
                summaries_synthesized.append(ep_label)
            metadata_doc = {
                "schema_version": "1",
                "feed": {
                    "feed_id": feed_id,
                    "title": feed_title,
                    "url": feed_meta["rss_url"],
                    "description": feed_meta["description"],
                    # #2043: feed-level author/host names, language + last-updated, surfaced on the
                    # show page. Authors + language come from the RSS channel; last_updated is the
                    # show's newest episode date (see above).
                    "authors": list(feed_meta.get("authors") or []),
                    # #2185: this carried the raw tag ("en-us"), so the corpus disagreed with the
                    # pipeline about what the language IS. Normalized now, with the publisher's
                    # original kept beside it and the provenance recorded.
                    "language": normalize_language_tag(feed_meta.get("language")),
                    "language_raw": feed_meta.get("language") or None,
                    "language_source": "rss" if feed_meta.get("language") else None,
                    "last_updated": show_last_updated,
                    # #2325: what the feed declares about licence and copyright.
                    "licence": show_licence,
                    # RFC-136: every podcast: tag of the channel, as ingestion stores it.
                    "podcast_ns": show_podcast_ns,
                },
                "episode": {
                    "episode_id": episode_id,
                    "title": episode_title,
                    "published_date": publish + _PUBLISH_TIME_OF_DAY,
                    # Measured off the audio by the pipeline when available. The old hardcoded
                    # 1800 was wrong for every episode — the fixtures run from 82s to ~32min.
                    "duration_seconds": duration_seconds,
                    # Per-episode language (#2185), inherited from the feed: these fixtures have
                    # no per-feed override, and an episode differing from its show is a Phase 2
                    # shape. No episode-level language existed anywhere before #2172.
                    "language": normalize_language_tag(feed_meta.get("language")),
                    "language_source": "rss" if feed_meta.get("language") else None,
                    # The publisher's blurb, as ingest stores it — what the app's cards show.
                    "description": _feed_description_for(ep_label, args.rss_dir),
                    # #2325: the episode's OWN declarations (its item-level licence tag, notices).
                    "licence": episode_licences.get(ep_label),
                    # RFC-136: every podcast: tag of the item (alternates, transcripts, season...).
                    "podcast_ns": episode_podcast_ns.get(ep_label),
                },
                "summary": {
                    "title": summary_title,
                    "bullets": bullets,
                    "raw_text": summary_body,
                },
                "content": {
                    "transcript_file_path": transcript_run_rel,
                    "transcript_source": "synthetic-app-validation-corpus",
                    "speakers": roster,
                    "diarization_num_speakers": len(roster),
                    "media_url": _media_url(ep_label),
                    "media_type": "audio/mpeg",
                    "media_id": f"sha256:{slug(ep_label)}",
                },
            }
            (run_meta_dir / f"{ep_label}.metadata.json").write_text(
                json.dumps(metadata_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )

            episode_index.append(
                {
                    "show": show_dir,
                    "feed_title": feed_title,
                    "episode_id": episode_id,
                    "title": episode_title,
                    "publish_date": publish,
                    "first_line": (offset_segs[0]["text"] if offset_segs else ""),
                }
            )
            print(f"  {show_dir}/{ep_label}: {episode_title!r} ({len(offset_segs)} segs)")

    # --- search/topic_clusters.json -----------------------------------------
    # The themes are EMBEDDING-derived and committed (`make build-validation-topic-clusters`,
    # in the extension's Makefile);
    # `_write_topic_clusters_scaffold` never overwrites them. Without that file — a clean build with
    # no ML extras — the scaffold is empty: it used to bundle the stamped umbrellas into two
    # synthetic themes (tc:lifelong-learning, tc:show-themes), and there are no stamps any more.
    clusters: list[dict[str, Any]] = []

    search_dir = out / "search"
    search_dir.mkdir(parents=True, exist_ok=True)
    _write_topic_clusters_scaffold(search_dir / "topic_clusters.json", clusters)

    # --- corpus-scope enrichment envelopes (RFC-088) ------------------------
    corpus_enrich_dir = out / "enrichments"
    corpus_enrich_dir.mkdir(parents=True, exist_ok=True)
    # THIS DIRECTORY HAS TWO WRITERS. Everything below authors FOUR files — temporal_velocity,
    # topic_theme_clusters, topic_similarity, topic_consensus. The enrichment FRAMEWORK
    # (`cli enrich`) produces those four plus grounding_rate, guest_coappearance,
    # topic_cooccurrence_corpus and its own run.jsonl / run_summary.json, and the builder never
    # runs it.
    #
    # So: write INTO this directory, never replace it. Overwriting the four is fine and is what
    # happens on a normal rebuild; wiping the directory first silently drops the five the builder
    # cannot recreate, and nothing downstream errors on a missing enrichment — the surfaces just
    # render empty. tests/unit/scripts/test_app_corpus_enrichment_complete.py guards this.
    #
    # The four are authored rather than taken from the framework for two measured reasons, not
    # convenience: the real topic_theme_clusters enricher finds ZERO clusters in a corpus this
    # small (so Storylines would render empty), and the real temporal_velocity embeds a wall-clock
    # `now` and derives velocity from it (so the fixture would stop being deterministic). See
    # FIXTURES_SPEC.md "12. enrichments/ has two writers" — v4 has to settle this properly.

    # temporal_velocity — the consumer Trending surface (GET /api/app/corpus/enrichment)
    # reads ``data.topics[]`` with ``window_months`` + per-topic ``monthly_counts`` /
    # ``velocity_last_over_6mo`` / ``total`` (NOT the ``{trending}`` shape). We author it in
    # that canonical shape over the corpus's OWN month axis, and mirror the real enricher's
    # ``velocity_last_over_6mo`` = last-month count / trailing-6-month mean (1.0 = flat, >1
    # rising). Deterministic: derived from the authored per-episode publish dates (the #1148
    # offset schedule makes risk-management rise, per the corpus gold's ``heating_up``).
    tv = _temporal_velocity_data(corpus_topic_months)
    # The durable, now-free content_series the momentum layer + trending endpoints
    # read (per-topic + per-person weekly counts). Same shape the enricher emits in production.
    tv["content_series"] = _content_series_data(corpus_topic_weeks, corpus_person_weeks)
    (corpus_enrich_dir / "temporal_velocity.json").write_text(
        json.dumps(_enrichment_envelope("temporal_velocity", tv), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # topic_theme_clusters — the consumer Storylines surface (theme clusters = topics
    # discussed together). Authored deterministically (like search/topic_clusters.json) from the
    # cross-domain "managing risk" storyline the transcripts co-author (risk management framed as
    # "systems of correlated bets" across investing/software/racing/diving → risk-management +
    # systems-thinking + correlated-bets co-occur). Members carry the shape the consumer readers
    # expect (graph_compound_parent_id thc:… / canonical_label / member_count / members[{topic_id,
    # label, lift_to_cluster, episode_ids}]).
    theme = _theme_clusters_data(corpus_topic_episodes)
    (corpus_enrich_dir / "topic_theme_clusters.json").write_text(
        json.dumps(
            _enrichment_envelope("topic_theme_clusters", theme, version="1.1.0"),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    # topic_consensus — the reimagined NLI enricher. Authored deterministically from the
    # corpus's own persons × topics so the operator viewer's Consensus edges + Person "Consensus"
    # surfaces render + pivot on the fixture. (Per-person / per-topic stance over time is a
    # read-time CIL query — conversation-arc / position-arc — not an enricher artifact.)
    consensus = _topic_consensus_data(
        corpus_topic_persons, topic_person_insights=corpus_topic_person_insights
    )
    (corpus_enrich_dir / "topic_consensus.json").write_text(
        json.dumps(_enrichment_envelope("topic_consensus", consensus), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    # topic_similarity: the enricher still runs, so the fixture carries its output, but no surface
    # reads it (operator, 2026-11-30). The real enricher is embedding-cosine (ML, --with-ml); the
    # fixture authors a no-ML shared-episode-Jaccard proxy.
    similarity = _topic_similarity_data(corpus_topic_episodes)
    (corpus_enrich_dir / "topic_similarity.json").write_text(
        json.dumps(_enrichment_envelope("topic_similarity", similarity), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    # Cover art LAST, because it patches the metadata this builder just wrote.
    #
    # Without this the two steps silently fight: the artwork script sets each feed block's
    # `image_url` / `image_local_relpath`, and a later regeneration rewrites those files from
    # scratch and drops them. The covers stay on disk, nothing references them, and every artwork
    # surface in the app — catalog rows, Home rails, the show header, Your Week — falls back to a
    # blank tile. That is a silent failure: the corpus looks complete, and the apps look unfinished
    # for a reason that has nothing to do with the apps. It happened exactly once, in review.
    art_patched = _apply_cover_art(out)
    total_size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    kg_writer.write_extracted_topics(out, extracted_topics)
    print(f"\napp validation corpus written to {out}")
    print(f"  shows: {len(shows)}  episodes: {len(episode_index)}  clusters: {len(clusters)}")
    print(f"  cover art: {art_patched}")
    print(f"  total size: {total_size / 1024:.1f} KB")

    # State plainly where the summaries came from. A corpus built with --pipeline-run that
    # quietly fell back for half its episodes would still claim "we ran the pipeline", and the
    # synthesized stand-in is a greeting, not a summary — so the gap is reported, never implied.
    total_summaries = (
        len(summaries_from_pipeline)
        + len(summaries_synthesized)
        + len(summaries_authored)
        + len(summaries_replayed)
    )
    print(f"\n  summaries — real pipeline: {len(summaries_from_pipeline)}/{total_summaries}")
    if summaries_replayed:
        print(
            f"  summaries — REPLAYED from captured pipeline output: "
            f"{len(summaries_replayed)}/{total_summaries}"
        )
    if summaries_authored:
        print(
            f"  summaries — AUTHORED ground truth: {len(summaries_authored)}/{total_summaries}"
            f"  ({', '.join(summaries_authored)})"
        )
    if summaries_synthesized:
        print(
            f"  summaries — SYNTHESIZED STAND-IN (transcript opening line, NOT a summary): "
            f"{len(summaries_synthesized)}/{total_summaries}"
        )
        for ep_label in summaries_synthesized:
            print(f"      {ep_label}")
        if pipeline_outputs:
            print(
                "    ^ these episodes had no usable summary in the supplied pipeline run "
                "(dropped by a quality guard, or not processed)."
            )
        else:
            print("    ^ no --pipeline-run was supplied, so every summary is the stand-in.")

    _capture_or_remind(
        capture=bool(args.capture_summaries),
        pipeline_outputs=pipeline_outputs,
        from_pipeline=summaries_from_pipeline,
        version=version,
        gt_dir=gt_dir,
        run_root=args.pipeline_run,
    )

    problems = _audit_built_corpus(out)
    problems += _feed_parity_problems(out, args.rss_dir)
    # A --pipeline-run that quietly fell back is a FAILED build, not a caveat (#62.9). The report
    # above has always been clear, and the build still exited 0 — so "we ran the pipeline" stayed
    # true on paper while the stand-in (a transcript opening line) shipped as the summary. That is
    # precisely the v3 defect, arriving through the door marked "we already report this".
    # --allow-synthesized-summaries is the deliberate escape hatch; there is no accidental one.
    problems += _synthesized_fallback_problems(
        ran_pipeline=bool(pipeline_outputs),
        synthesized=summaries_synthesized,
        total=total_summaries,
        allowed=allow_synthesized,
    )
    if problems:
        print("\n  CORPUS AUDIT FAILED:")
        for line in problems:
            print(f"      {line}")
        print(
            "\n  Refusing to report success. Two defects shipped in v3 because the build\n"
            "  only ever\n"
            "  checked that files EXIST: 36/36 summaries were the transcript's opening greeting,\n"
            "  and every duration was the same 1800s default. Neither is visible to a file count.\n"
        )
        return 1
    if UNLABELLED_TOPIC_IDS:
        print(f"\n  topics labelled from their id ({len(UNLABELLED_TOPIC_IDS)}):")
        for tid in sorted(UNLABELLED_TOPIC_IDS):
            print(f"      {tid}")
    print("\n  corpus audit: OK")
    return 0


#: How much of the transcript's opening must appear in a summary before we call it an echo. Long
#: enough that a summary legitimately quoting the first line is not flagged for a stray phrase.
_ECHO_PREFIX_CHARS = 60


def _norm_text(value: str) -> str:
    """Lowercased, whitespace-collapsed — so punctuation-only edits cannot hide an echo."""
    return " ".join(value.lower().split())


def _first_segment_text(metadata_path: Path, stem: str) -> str:
    """The transcript's opening for an episode, or "" when there is no transcript.

    Consecutive segments are joined until the opening reaches ``_ECHO_PREFIX_CHARS``: a single
    sentence-level segment is often shorter than that, and the echo check skips a short opening,
    so those episodes went unjudged. ``capability_audit._transcript_opening`` reads the same way.
    """
    seg_path = metadata_path.parent.parent / "transcripts" / f"{stem}.segments.json"
    try:
        doc = json.loads(seg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    segments = doc.get("segments") if isinstance(doc, dict) else doc
    if not isinstance(segments, list) or not segments:
        return ""
    parts: list[str] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip() if isinstance(seg, dict) else ""
        if text:
            parts.append(text)
        if len(" ".join(parts)) >= _ECHO_PREFIX_CHARS:
            break
    return " ".join(parts)


def _summary_echo_problems(metas: list[Path], _load) -> list[str]:
    """Episodes whose summary repeats the transcript's opening (#58)."""
    found: list[str] = []
    # 5. No summary may be the transcript's OPENING, verbatim (#58).
    #
    #    Check 2 pattern-matches greeting PHRASES, which is a guess about what junk looks like.
    #    This asks the structural question instead: is the summary just the top of the transcript?
    #    That is the shape v3 actually shipped in 36/36 episodes, and it is what a client-side
    #    heuristic could never catch — by the time text reaches the player's reading dialog there
    #    is nothing left to compare it against. The gate belongs here, where both halves exist.
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        opening = _first_segment_text(path, stem)
        summary = str(((_load(path).get("summary") or {}).get("raw_text")) or "")
        if not opening or not summary:
            continue
        head = _norm_text(opening)[:_ECHO_PREFIX_CHARS]
        if len(head) >= _ECHO_PREFIX_CHARS and head in _norm_text(summary):
            found.append(f"{stem}: summary repeats the transcript's opening — {head[:60]!r}")
    return found


def _missing_kg_problems(metas: list[Path], _load) -> list[str]:
    """Episodes with no knowledge graph (#38)."""
    found: list[str] = []
    # 4. EVERY episode must carry a knowledge graph (#38).
    #
    #    The KG is not decoration — it is what a captured moment resolves TO. An episode without
    #    one makes `refs_for_highlight` return [], and every revisit surface then WITHHOLDS that
    #    capture: the user's own highlight disappears from the Revisit tab, from Your Week and from
    #    the digest email, silently, because our pipeline missed a step. That is a build defect,
    #    not a content variation, and it belongs here rather than surfacing later as an
    #    inexplicably empty Your Week that nobody can account for.
    kg_missing = []
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        kg = _load(path.with_name(f"{stem}.kg.json"))
        if not (kg.get("data") or kg).get("nodes"):
            kg_missing.append(stem)
    if kg_missing:
        shown = ", ".join(sorted(kg_missing)[:8])
        more = f" (+{len(kg_missing) - 8} more)" if len(kg_missing) > 8 else ""
        found.append(
            f"{len(kg_missing)}/{len(metas)} episodes have no knowledge graph: {shown}{more}. "
            "Captures on these are withheld from every revisit surface."
        )
    return found


def _run_tag_problems(out_root: Path) -> list[str]:
    """Run directories must match the recency regex the SEARCH layer parses (#62.8, #63).

    ``corpus_scope._RUN_TS_RE`` is ``^run_(\\d{8}-\\d{6})`` — a DASH before the time. The builder
    writes ``run_20260101_000000`` with an underscore, so nothing matches, and run-recency ordering
    silently falls back to file mtime: a property of the checkout, not of the corpus. That makes
    ordering differ between a fresh clone and a working copy, which is the worst kind of test
    fixture — one whose behaviour depends on how you obtained it.
    """
    from podcast_scraper.search.corpus_scope import _RUN_TS_RE

    bad = sorted({d.name for d in out_root.glob("feeds/*/run_*") if not _RUN_TS_RE.match(d.name)})
    if not bad:
        return []
    return [
        f"run directory {name!r} does not match the run-recency pattern "
        f"{_RUN_TS_RE.pattern!r} — ordering falls back to file mtime"
        for name in bad
    ]


def _publish_skew_problems(metas: list[Path], _load) -> list[str]:
    """One publish instant per episode, identical across every layer that records one (#62.7).

    v3 carried midnight in metadata and midday in the KG for the same episode. Nothing crashes on
    a 12-hour skew; it just makes "newest first" mean two different orders depending on which
    artifact a surface happens to read, and no single-layer test can see it.
    """
    found: list[str] = []
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        meta_ts = str((_load(path).get("episode") or {}).get("published_date") or "")
        if not meta_ts:
            continue
        for suffix, label in ((".kg.json", "kg"), (".gi.json", "gi")):
            for other in _publish_stamps(_load(path.with_name(f"{stem}{suffix}"))):
                if other != meta_ts:
                    found.append(
                        f"{stem}: {label} publish time {other!r} disagrees with metadata "
                        f"{meta_ts!r}"
                    )
                    break  # one report per layer is enough to fail the build
    return found


def _publish_stamps(doc: Any) -> list[str]:
    """Every publish-ish timestamp anywhere in an artifact, at any depth.

    Searched by SHAPE rather than by one known key, because the layers do not agree on the name:
    metadata says ``published_date``, the KG says ``publish_date``, and both are nested differently.
    The first version of this check looked for ``published_datetime`` at the top level, found it
    nowhere, and would have shipped as a permanently silent no-op — a check that cannot fail is
    worse than no check, because it reads as coverage.
    """
    out: list[str] = []
    stack: list[Any] = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and "publish" in str(key).lower() and value:
                    out.append(value)
                elif isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    return out


def _topic_variance_problems(metas: list[Path], _load) -> list[str]:
    """Every episode needs at least one topic that is NOT shared by its whole feed (#62.6).

    v3's topics are per-FEED constants, so every episode of a show carries the same labels. The
    corpus therefore collapses to a single theme cluster and Storylines degenerates to one blob —
    while every per-episode assertion passes, because each episode does have topics. The defect
    only exists in the RELATIONSHIP between episodes, which is why it needs a corpus-level check.
    """
    by_feed: dict[str, list[tuple[str, set[str]]]] = {}
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        kg = _load(path.with_name(f"{stem}.kg.json"))
        topics = {
            str(n.get("id"))
            for n in (kg.get("data") or kg).get("nodes", []) or []
            if isinstance(n, dict) and str(n.get("type", "")).lower() == "topic" and n.get("id")
        }
        by_feed.setdefault(stem.split("_")[0], []).append((stem, topics))

    found: list[str] = []
    for feed, episodes in sorted(by_feed.items()):
        if len(episodes) < 2:
            continue  # a one-episode feed has no shared-vs-specific distinction to make
        shared = set.intersection(*(t for _stem, t in episodes)) if episodes else set()
        flat = [stem for stem, topics in episodes if topics and not (topics - shared)]
        if flat:
            found.append(
                f"{feed}: {len(flat)}/{len(episodes)} episodes carry only feed-wide topics "
                f"({', '.join(sorted(flat)[:4])}) — the corpus collapses to one theme cluster"
            )
    return found


def _synthesized_fallback_problems(
    *, ran_pipeline: bool, synthesized: list[str], total: int, allowed: bool
) -> list[str]:
    """A --pipeline-run that quietly fell back is a FAILED build, not a caveat (#62.9).

    The report above has always been explicit, and the build still exited 0 — so "we ran the
    pipeline" stayed true on paper while the stand-in (a transcript opening line) shipped as the
    summary. That is the v3 defect exactly, arriving through the door marked "we already report
    this". Printing a problem is not the same as refusing to call the build a success.

    ``--allow-synthesized-summaries`` is the deliberate escape hatch; there is no accidental one.

    THE `ran_pipeline` EXEMPTION IS GONE (2026-10-01). It read: "without --pipeline-run there is
    nothing to fall back FROM, so the stand-in is the expected output rather than a defect".
    That was true while a real summary existed only inside the build output. It is false now
    that they are committed as inputs under `tests/fixtures/pipeline-summaries/`: a plain
    rebuild replays them, so a stand-in means an episode has NEITHER an authored summary NOR a
    captured one — a real gap, whatever flags were passed.

    That exemption is also exactly how 38 real summaries got overwritten during the
    multilingual arc: the obvious command after adding a show degraded the corpus and exited
    0, because the one guard that would have caught it had excused itself.
    """
    if not synthesized or allowed:
        return []
    whence = "under --pipeline-run" if ran_pipeline else "with no authored or captured summary"
    return [
        f"{len(synthesized)}/{total} summaries fell back to the synthesized stand-in "
        f"{whence} (pass --allow-synthesized-summaries to accept this deliberately): "
        f"{', '.join(synthesized[:8])}"
    ]


def _feed_parity_problems(out_root: Path, rss_dir: Path) -> list[str]:
    """Every feed item must have a built episode, and vice versa (#62.5, #61).

    v3's feeds advertise 40 items against 36 built episodes. Nothing errors: the extra four simply
    describe episodes that do not exist, so any surface reading the FEED sees a corpus four
    episodes larger than the one the app can open. It is invisible to both sides on their own,
    which is why it needs a check that holds them together.

    Lives outside ``_audit_built_corpus`` because it needs an input the corpus root does not
    contain — the feeds are a sibling fixture directory, passed in by the caller that knows it.
    """
    if not rss_dir.is_dir():
        return []
    built = {
        p.name[: -len(".metadata.json")]
        for p in out_root.glob("feeds/*/*/metadata/*.metadata.json")
    }
    if not built:
        return []
    found: list[str] = []
    for xml_path in sorted(rss_dir.glob("*_corpus.xml")):
        show = xml_path.name.split("_", 1)[0]
        try:
            items = re.findall(r"<guid[^>]*>([^<]+)</guid>", xml_path.read_text(encoding="utf-8"))
        except OSError:
            continue
        advertised = {g.strip().rsplit("/", 1)[-1] for g in items}
        show_built = {stem for stem in built if stem.startswith(f"{show}_")}
        if not advertised or not show_built:
            continue
        phantom = sorted(a for a in advertised if a not in show_built)
        if phantom:
            found.append(
                f"{show}: {len(phantom)} feed item(s) advertise episodes that were never built "
                f"({', '.join(phantom[:4])})"
            )
        unlisted = sorted(b for b in show_built if b not in advertised)
        if unlisted:
            found.append(
                f"{show}: {len(unlisted)} built episode(s) appear in no feed item "
                f"({', '.join(unlisted[:4])})"
            )
    return found


def _audit_built_corpus(out_root: Path) -> list[str]:
    """Check the corpus that was just written for the defect shapes v3 shipped with.

    Returns human-readable problems; empty means clean. Deliberately reads the WRITTEN ARTIFACTS
    back rather than checking in-memory values — the v3 duration fix was applied to one writer while
    two other layers kept the old constant, and only reading the output can catch that.
    """
    problems: list[str] = []

    metas = sorted(out_root.glob("feeds/*/*/metadata/*.metadata.json"))
    if not metas:
        return ["no metadata artifacts were written"]

    def _load(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    # 1. Durations must VARY, and must agree across every layer that carries one. A single distinct
    #    value across the corpus is the signature of a hardcoded default, not a measurement.
    durations: dict[str, float] = {}
    for path in metas:
        raw = (_load(path).get("episode") or {}).get("duration_seconds")
        if isinstance(raw, (int, float)):
            durations[path.name] = float(raw)
    distinct = len(set(durations.values()))
    if durations and distinct <= max(1, len(durations) // 12):
        problems.append(
            f"duration_seconds has {distinct} distinct value(s) across {len(durations)} episodes "
            "— that is a default, not a measurement"
        )
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        want = durations.get(path.name)
        if want is None:
            continue
        gi = _load(path.with_name(f"{stem}.gi.json"))
        for node in (gi.get("data") or gi).get("nodes", []) or []:
            if isinstance(node, dict) and node.get("type") == "Episode":
                got_ms = (node.get("properties") or {}).get("duration_ms")
                if isinstance(got_ms, (int, float)) and abs(float(got_ms) / 1000 - want) > 2:
                    problems.append(
                        f"{stem}: gi Episode duration_ms {float(got_ms) / 1000:.0f}s disagrees "
                        f"with metadata {want:.0f}s"
                    )

    # 2. No summary may be the transcript's opening greeting, or a restatement of the title.
    for path in metas:
        doc = _load(path)
        stem = path.name[: -len(".metadata.json")]
        title = str((doc.get("episode") or {}).get("title") or "").strip().lower()
        body = " ".join(str((doc.get("summary") or {}).get("raw_text") or "").split())
        if not body:
            continue
        if is_greeting_or_filler(body):
            problems.append(f"{stem}: summary is a greeting, not a summary — {body[:60]!r}")
        elif body.strip().lower() == title:
            problems.append(f"{stem}: summary merely restates the episode title")

    # 3. Nor may any Insight or Quote — the same defect one layer down, and the one that survived
    #    the v3 summary fix untouched in all 36 episodes.
    for path in metas:
        stem = path.name[: -len(".metadata.json")]
        gi = _load(path.with_name(f"{stem}.gi.json"))
        for node in (gi.get("data") or gi).get("nodes", []) or []:
            if not isinstance(node, dict) or node.get("type") not in {"Insight", "Quote"}:
                continue
            props = node.get("properties") or {}
            text = str(props.get("text") or props.get("claim") or props.get("quote") or "")
            if text and is_greeting_or_filler(text):
                problems.append(f"{stem}: {node.get('type')} is a greeting/filler — {text[:60]!r}")
                break  # one report per episode is enough to fail the build

    problems += _summary_echo_problems(metas, _load)
    problems += _publish_skew_problems(metas, _load)
    problems += _topic_variance_problems(metas, _load)
    problems += _run_tag_problems(out_root)
    problems += _missing_kg_problems(metas, _load)

    return problems


if __name__ == "__main__":
    sys.exit(main())
