#!/usr/bin/env python3
"""Build a synthetic Tier-3 validation corpus from the text fixtures.

GH #774 (RFC-086 Tier-3 CI automation). Generates a self-contained,
schema-valid corpus from ``tests/fixtures/rss/*.xml`` + matching
``tests/fixtures/transcripts/*.txt``. Output is checked into the repo
so CI / scheduled GHA can run Tier-3 validation against a stable,
version-pinned corpus without external dependencies or operator setup.

This corpus is **synthetic** but production-shaped: it carries diarized
two-artifact transcripts (raw screenplay + ad-free sidecars), GI Person
nodes + SPOKEN_BY/SUPPORTED_BY edges, and a metadata content block
(#876/#974), so a real LanceDB build indexes real transcript segments.
It catches:
  - Schema regressions (endpoints return wrong shape)
  - Empty-state bugs (digest/dashboard with sparse data)
  - Per-episode handoff contract (cold-start Library, Episode panel)
  - Real LanceDB indexing + hybrid search over transcript segments (V3),
    diarized speakers + SPOKEN_BY in the graph
It does NOT catch (text fixtures have low cross-episode intermingling):
  - Cross-episode topic-cluster supersession bugs (need richer mock data)
  - KG-second-wave timing at production scale

Usage:
    python scripts/build_synthetic_validation_corpus.py \\
        [--rss-dir tests/fixtures/rss] \\
        [--transcripts-dir tests/fixtures/transcripts] \\
        [--output tests/fixtures/viewer-validation-corpus] \\
        [--max-feeds 5] [--max-episodes-per-feed N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Use defusedxml to satisfy bandit B314 (untrusted-XML risk). Our input is
# the checked-in RSS test fixtures (low real-world risk), but defusedxml
# is the standards-compliant safe parser and is already a project dep.
import defusedxml.ElementTree as ET


def fixture_kg():
    """``scripts/tools/rewrite_fixture_kg_v3.py``, the one conversion from the KG these builders
    construct (2.x names, as the pipeline's builder does) to the writer's KG 3.0 file."""
    import importlib.util

    path = Path(__file__).resolve().parent / "tools" / "rewrite_fixture_kg_v3.py"
    spec = importlib.util.spec_from_file_location("rewrite_fixture_kg_v3", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def slug(text: str, max_len: int = 40) -> str:
    """Fixture slugifier — must agree with `podcast_scraper.identity.slugify` on any name.

    It did not. `[^a-z0-9]+` turns every non-ASCII character into a HYPHEN, so the corpus's first
    accented person, `Lucía Herrera`, became `person:luc-a-herrera` while production's slugifier
    (NFKD, then drop the combining marks) produces `person:lucia-herrera` for the same human. A
    fixture that disagrees with production about an entity id is worse than no fixture: every
    identity assertion built on it is testing the disagreement.

    NFKD decomposes `í` into `i` + a combining acute; dropping non-ASCII then leaves the `i`
    rather than a hole. Pure ASCII input is unaffected, so no existing id moves.
    """
    normalized = unicodedata.normalize("NFKD", text)
    normalized = normalized.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")
    return s[:max_len] or "x"


#: A topic id -> the label it was minted from (the first one, when two labels share an id).
_TOPIC_LABEL: dict[str, str] = {}
#: Ids the build asked a label for and never minted: their label is derived from the id.
UNLABELLED_TOPIC_IDS: set[str] = set()


def topic_id(label: str) -> str:
    """A topic label's id, from the pipeline's one mint (CADR-003): fixture and production agree."""
    tid = topic_node_id(label)
    _TOPIC_LABEL.setdefault(tid, label)
    return tid


def topic_label_from_id(tid: str) -> str:
    """The label ``tid`` was minted from. An id never minted here has only its slug to go on, and
    a word-sorted slug reads out of order, so those are recorded in ``UNLABELLED_TOPIC_IDS``."""
    if tid in _TOPIC_LABEL:
        return _TOPIC_LABEL[tid]
    UNLABELLED_TOPIC_IDS.add(tid)
    return tid.split(":", 1)[-1].replace("-", " ")


# Cross-cutting umbrella topics injected into each podcast's episodes so
# the synthetic corpus has enough topic overlap for V2 (Digest pill) +
# V4 (Dashboard cluster) validation. Maps ``p01 → [topic, ...]``.
# Designed so each umbrella spans 2+ podcasts:
#   technology     → p02, p04, p08, p09   (4 podcasts)
#   outdoor        → p01, p03             (2 podcasts)
#   gear           → p01, p03, p04        (3 podcasts)
#   environment    → p07, p08             (2 podcasts)
#   health         → p07, p09             (2 podcasts)
CROSS_CUTTING_TOPICS: dict[str, list[str]] = {
    "p01": ["outdoor activities", "gear"],
    "p02": ["technology"],
    "p03": ["outdoor activities", "gear"],
    "p04": ["technology", "gear"],
    "p05": [],  # standalone — "investing" is its own niche
    "p06": [],  # edge cases — no umbrella
    "p07": ["environment", "health"],
    "p08": ["environment", "technology"],
    "p09": ["technology", "health"],
}

# Digest endpoint defaults (``src/podcast_scraper/server/corpus_digest.py``
# DEFAULT_DIGEST_TOPICS). When a user clicks a digest topic pill the viewer
# builds a graph handoff envelope targeting ``topic:<slug>`` (e.g.
# ``topic:science-research``). For the FSM apply step to succeed, a kg_topic
# node with that exact id MUST exist somewhere in the loaded graph. Without
# these, V2 (digest pill) fails with "no cy node found for envelope target".
# Each label is added to one episode of every feed so the topics span the
# corpus (matching real digest hit distribution).
DIGEST_HEADLINE_TOPICS: list[str] = [
    "Science & research",
    "Technology",
    "Business & markets",
]


def stable_feed_id(rss_basename: str) -> str:
    return "sha256:" + hashlib.sha256(rss_basename.encode("utf-8")).hexdigest()


# Insight ids as the pipeline mints them (episode, index, text): a text-only hash gave a templated
# line one id in every episode that used it, and the rows import refuses an id two items share.
from podcast_scraper.graph_id_utils import gil_insight_node_id, topic_node_id  # noqa: E402

# The fixture generators normalize exactly as the pipeline does, so a fixture cannot
# disagree with production about what a tag means (#2185).
from podcast_scraper.languages import normalize_language_tag  # noqa: E402


def parse_rss_feed_metadata(rss_path: Path) -> dict[str, Any]:
    """Extract feed-level metadata from an RSS XML fixture."""
    _ITUNES = "{http://www.itunes.com/dtds/podcast-1.0.dtd}"
    authors: list[str] = []
    language = ""
    last_updated = ""
    try:
        tree = ET.parse(rss_path)
        root = tree.getroot()
        channel = root.find("channel") or root
        title = (channel.findtext("title") or rss_path.stem).strip()
        description = (channel.findtext("description") or "").strip()
        # RSS link can be in <link> or be the file URL itself.
        link = (channel.findtext("link") or "").strip()
        language = (channel.findtext("language") or "").strip()
        last_updated = (channel.findtext("lastBuildDate") or "").strip()
        # Feed-level host/author: <itunes:author> preferred, plain <author> as fallback (#2043).
        for tag in (f"{_ITUNES}author", "author"):
            val = (channel.findtext(tag) or "").strip()
            if val and val not in authors:
                authors.append(val)
    except Exception as exc:  # noqa: BLE001
        print(f"  warn: failed to parse {rss_path.name}: {exc}")
        title = rss_path.stem
        description = ""
        link = ""
    return {
        "feed_id": stable_feed_id(rss_path.name),
        "display_title": title,
        "description": description,
        "rss_url": link or f"https://example.invalid/{rss_path.stem}",
        "authors": authors,
        "language": language,
        "last_updated": last_updated,
    }


def _repo_relative(path: Path) -> Path:
    """``path`` relative to the current working directory when it sits under it.

    Falls back to the last three components, which for a corpus directory is still a
    recognisable label and still carries no username.
    """
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return Path(*path.parts[-3:]) if len(path.parts) >= 3 else path


def _digest_pill_topics(topics: list[str], umbrellas: list[str]) -> list[str]:
    """The two CIL digest pills: the episode's lead topic, then a cluster one.

    This was ``topics[:2]``, which only ever produced a clustered pill because the
    umbrellas happened to sort first in the topic list. Once the episode's own topics
    took the lead positions (#2147) that slice returned two unclustered labels and the
    V4 topic-cluster chip had nothing to render — a positional dependency that was
    never stated and broke silently when the order changed.

    So it now ASKS for what the surface needs: one discriminating topic and one
    cross-show one. A show with no umbrella (p05, p06) falls back to its second own
    topic, which is what it already effectively got.
    """
    lead = topics[:1]
    clustered = [t for t in umbrellas if t not in lead][:1]
    if clustered:
        return lead + clustered
    return lead + [t for t in topics[1:] if t not in lead][:1]


def episode_topics_for(ep_label: str, gt_dir: Path) -> list[str]:
    """The episode's OWN topics from the v3 ground truth (SPEC §14).

    SHARED by both validation corpora on purpose. The app and viewer are two UI surfaces
    over the same v3 transcripts, so "what is this episode about" has to mean the same
    thing in both. It did not: the viewer derived topics with a regex for capitalised
    phrases, which promoted "Welcome back to" to a topic and then to a topic CLUSTER
    (tc:welcome-back-to), while the app used curated labels and filtered greetings.
    One source, one answer.

    Every episode carried only ``CROSS_CUTTING_TOPICS[show] + SHARED_UMBRELLAS`` —
    feed-wide labels, identical for every episode of a show. So the whole corpus
    collapsed to one theme cluster and the super-theme rollup never fired. A fixture
    that cannot discriminate is not a small fixture; it is a fixture that answers yes
    to everything.

    Measured after the fix: 40 distinct topic sets across 40 episodes, 27 distinct lead
    topics, ``search/topic_clusters.json`` 4 clusters -> 16.

    This does NOT fix ``topic_consensus``, which an earlier draft of this docstring
    claimed. Measured before and after: ``pairs_scored: 0``, now with
    ``partial_reason: "no_scoreable_pairs"``. The cause is a different divergence — the
    viewer KGs emit ``Episode`` and ``Topic`` nodes and no ``Person`` at all (the app
    corpus emits 82), so ``topic_consensus`` and ``guest_coappearance`` have no people
    whose positions could agree or disagree. Tracked separately; not a topic problem.

    The discriminating data was already authored and simply never read:
    ``primary_topic`` + ``secondary_topics`` are 27 distinct values across the 40
    episodes, 3-5 per show. Episode-specific first, umbrellas after, so the lead
    topic is the episode's own while the cross-show overlap the interests picker
    needs survives.
    """
    gt = gt_dir / f"{ep_label}.json"
    if not gt.is_file():
        return []
    try:
        doc = json.loads(gt.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    # The ground truth stores IDS (``topic:trail-building``); everything downstream
    # takes human LABELS and slugifies them itself. Passing the id straight through
    # produced ``topic:topic-trail-building`` — a doubled prefix that reached the
    # storyline card as its visible blurb. Normalise to the label shape the existing
    # CROSS_CUTTING_TOPICS entries use ("trail building").
    out: list[str] = []
    for value in (doc.get("primary_topic"), *(doc.get("secondary_topics") or [])):
        if not isinstance(value, str) or not value:
            continue
        label = value.split(":", 1)[-1].replace("-", " ").replace("_", " ").strip()
        if label and label not in out:
            out.append(label)
    return out


def read_transcript_excerpts(
    transcript_path: Path, n_topics: int = 3, n_insights: int = 3, n_quotes: int = 3
) -> dict[str, list[str]]:
    """Pull rough excerpts from a transcript to seed synthetic GI/KG content.

    Returns ``{topics, insights, quotes}`` lists. Topics are short phrases
    (3-5 words); insights are full sentences; quotes are full sentences
    with speaker prefix stripped.
    """
    try:
        text = transcript_path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"  warn: failed to read {transcript_path.name}: {exc}")
        return {"topics": [], "insights": [], "quotes": []}

    # Strip stage directions and speaker labels for cleaner content.
    cleaned = re.sub(r"\*[^*]*\*", "", text)
    cleaned = re.sub(r"^\s*\[?\d{1,2}:\d{2}\]?\s*", "", cleaned, flags=re.MULTILINE)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if 30 <= len(s) <= 200]
    # Strip speaker prefixes like "Maya:" from each sentence start.
    sentences = [re.sub(r"^[A-Z][a-z]+:\s*", "", s) for s in sentences]

    # Topic phrases — pick capitalised noun-ish phrases.
    cap_phrases = re.findall(r"\b([A-Z][a-z]+(?:\s+[a-z]+){1,3})\b", cleaned)
    topic_phrases: list[str] = []
    seen: set[str] = set()
    for p in cap_phrases:
        p = p.strip().lower()
        if len(p) < 10 or p in seen:
            continue
        seen.add(p)
        topic_phrases.append(p)
        if len(topic_phrases) >= n_topics:
            break
    # Fallback: derive from first few sentences if not enough capitalised phrases.
    while len(topic_phrases) < n_topics and sentences:
        s = sentences[len(topic_phrases) % len(sentences)]
        words = s.split()[:4]
        candidate = " ".join(words).lower().rstrip(".!?:,")
        if candidate and candidate not in seen:
            seen.add(candidate)
            topic_phrases.append(candidate)
        else:
            break

    insights = sentences[:n_insights]
    quotes = sentences[n_insights : n_insights + n_quotes]
    return {
        "topics": topic_phrases[:n_topics],
        "insights": insights,
        "quotes": quotes,
    }


def short_hash(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


# --- Diarization / transcript synthesis (#876 / #974) -----------------------
# The validation corpus must resemble a real reprocessed corpus: diarized
# screenplay transcripts (raw + ad-free two-artifact), Person nodes, Quotes
# carrying ``speaker_id`` + char offsets + timestamps, and SPOKEN_BY edges.
# Without these the Tier-3 walk can't exercise the migration's graph/transcript
# elements (it would index 0 transcript segments and have no speakers).


def measured_line_times(
    transcript_path: Path, segments: list[dict[str, Any]]
) -> list[tuple[float, float]] | None:
    """Each line's ``(start, end)`` in seconds on the fixture audio, or None when unknown.

    The audio is ``tests/fixtures/scripts/transcripts_to_mp3.py`` output: consecutive lines by the
    same speaker are one ``say`` render, the renders are joined back to back, and the ``.rttm``
    beside the transcript records each render's exact start and duration. So a turn's span is
    exact; inside a turn of several lines the span is split by the lines' text length. None when
    there is no RTTM, or its turns do not line up with these lines (then nothing is guessed).
    """
    rttm = transcript_path.with_suffix(".rttm")
    if not rttm.is_file():
        return None
    rows: list[tuple[float, float]] = []
    for line in rttm.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == "SPEAKER":
            rows.append((float(parts[3]), float(parts[4])))
    turns: list[list[int]] = []
    for i, seg in enumerate(segments):
        if turns and segments[turns[-1][-1]]["speaker_label"] == seg["speaker_label"]:
            turns[-1].append(i)
        else:
            turns.append([i])
    if not segments or len(turns) != len(rows):
        return None
    out: list[tuple[float, float]] = [(0.0, 0.0)] * len(segments)
    for k, ((start, dur), members) in enumerate(zip(rows, turns)):
        # A turn ends where the next begins: the RTTM rounds start and duration separately, so
        # start + duration can land 1 ms past the next start, and that overlap pulled the next
        # speaker's line into a clip's text.
        turn_end = rows[k + 1][0] if k + 1 < len(rows) else start + dur
        weights = [max(1, len(str(segments[i]["text"]))) for i in members]
        total = float(sum(weights))
        at = start
        for j, (i, w) in enumerate(zip(members, weights)):
            end = turn_end if j == len(members) - 1 else at + (turn_end - start) * (w / total)
            out[i] = (round(at, 3), round(end, 3))
            at = end
    return out


def parse_diarized_segments(
    transcript_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Parse a diarized-screenplay fixture into (segments, speakers).

    The text fixtures are screenplays: a header (``# title``, ``Host: X``,
    ``Guest: Y``) followed by ``Name: utterance`` lines (optionally with
    ``[mm:ss]`` markers). Returns segments ``[{start, end, speaker_label, text}]``
    with synthetic monotonic timestamps, plus a speaker roster
    ``[{id, name, role}]`` (host/guest from the header).
    """
    try:
        raw = transcript_path.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"  warn: failed to read {transcript_path.name}: {exc}")
        return [], []

    host_name: str | None = None
    guest_names: list[str] = []
    segments: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        mh = re.match(r"^Host:\s*(.+)$", line)
        if mh:
            host_name = mh.group(1).strip()
            continue
        mg = re.match(r"^Guests?:\s*(.+)$", line)
        if mg:
            guest_names = [g.strip() for g in re.split(r"[,&]", mg.group(1)) if g.strip()]
            continue
        # Drop a leading [mm:ss] / mm:ss timestamp marker if present.
        line = re.sub(r"^\[?\d{1,2}:\d{2}\]?\s*", "", line)
        # Unicode-aware — see transcripts_to_vtt.py: an accented speaker name silently
        # stops being a speaker, which costs the episode its host rather than erroring.
        m = re.match(r"^([A-ZÀ-ÖØ-Þ][\w .'\-]{0,40}):\s+(.+)$", line)
        if not m:
            continue
        speaker = m.group(1).strip()
        text = m.group(2).strip()
        if text:
            segments.append({"speaker_label": speaker, "text": text})

    # Real times where the audio's RTTM is beside the transcript (operator 2026-10-15): a clip cut
    # at a segment's time played other words when every line was stamped on a 6 s grid the TTS
    # audio does not follow. The grid stays only for a transcript without an RTTM.
    times = measured_line_times(transcript_path, segments)
    for i, seg in enumerate(segments):
        seg["start"], seg["end"] = times[i] if times else (float(i * 6), float(i * 6 + 6))

    # Roster: unique speakers in first-seen order, role from the header.
    roster: list[dict[str, str]] = []
    seen: set[str] = set()
    for seg in segments:
        label = seg["speaker_label"]
        if label in seen:
            continue
        seen.add(label)
        if host_name and label == host_name:
            role = "host"
        elif label in guest_names:
            role = "guest"
        else:
            role = "host" if not roster else "guest"
        roster.append({"id": f"speaker_{len(roster) + 1}", "name": label, "role": role})
    return segments, roster


def format_screenplay_with_offsets(
    segments: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Self-contained mirror of the pipeline screenplay formatter.

    Returns ``(text, offset_segments)`` where each offset segment carries
    ``char_start`` / ``char_end`` such that ``text[char_start:char_end] == text``.
    Kept inline so this fixture generator stays dependency-light (no ML imports).
    """
    parts: list[str] = []
    out: list[dict[str, Any]] = []
    cursor = 0
    prev_label: str | None = None

    def emit(fragment: str) -> int:
        nonlocal cursor
        start = cursor
        parts.append(fragment)
        cursor += len(fragment)
        return start

    for seg in sorted(segments, key=lambda s: float(s.get("start") or 0.0)):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        label = str(seg.get("speaker_label") or seg.get("speaker") or "SPEAKER")
        if label != prev_label:
            if prev_label is not None:
                emit("\n")
            emit(f"{label}: ")
            prev_label = label
        char_start = emit(text)
        out.append(
            {
                "start": float(seg.get("start") or 0.0),
                "end": float(seg.get("end") or 0.0),
                "speaker_label": label,
                "text": text,
                "char_start": char_start,
                "char_end": cursor,
            }
        )
    if prev_label is not None:
        emit("\n")
    return "".join(parts), out


def person_id_for(label: str, roster: list[dict[str, str]]) -> str:
    """Stable Person node id for a speaker label, e.g. ``person:speaker-01``."""
    for i, sp in enumerate(roster):
        if sp["name"] == label:
            return f"person:speaker-{i + 1:02d}"
    return f"person:speaker-{(len(roster) + 1):02d}"


_GREETING_PREFIXES = (
    "welcome back to",
    "welcome to",
    "hello and welcome",
    "hi and welcome",
    "thanks for joining",
    "thanks for listening",
    "you're listening to",
    "i'm your host",
    "before we get started",
    "in today's episode",
    "on today's episode",
    "today we're talking about",
    # Thanking the host by name opens a guest's first turn ("Thank you, Beatriz. My pleasure — …",
    # 2026-10-11). The comma is the address: "Thanks to better data, …" is substance and stays.
    "thank you,",
    "thanks,",
)
_FILLER_MARKERS = (
    "yeah, exactly. and it ties into what we're covering today",
    "that's a great question",
    "let's dive in",
    "more on that after the break",
    # The guest's side of the opening handshake and the host's sign-off (added 2026-10-02). These
    # are authored by `_render_episode` as ordinary turns, so they became Insights typed `claim`
    # and — once consumers started ranking by salience — the LEAD quote on a grouping page, because
    # a greeting opens the episode and the position tiebreak puts the earliest line first.
    "excited for this one",
    "great to be back",
    "thanks for being here",
    "happy to be the boring one",
    "and i'll be the reckless one",
    "always happy to talk shop",
    # The v3 generator's connective templates (2026-10-11): a callback, a mention, a segue and its
    # generic reply. They exist to exercise recurrence and name mentions (the KG and bridge carry
    # those); none says anything, so none is an insight.
    "before we get into it —",
    "i want to flag something —",
    "let's pivot —",
    "that's where the conversation gets interesting, because the trade-offs around",
    # The same templates in the translated shows, as their English renders word them (a non-English
    # line is judged through its translation, ``realign_fixture_gi``). Translation paraphrases, so
    # these are the renders' own phrasings, not the English templates' (2026-10-12).
    "before we get started",
    "before we get into the",
    "ties in with what we",
    "connects to what we",
    "i want to point something out",
    "i want to point out something",
    "i'd like to point something out",
    "let's change the subject",
    "that's all for today's episode",
    "that's it for this",
    "thank you again to our friends at",
    "right back, after",
    "that's where the conversation gets interesting",
    "that's where the conversation becomes interesting",
    "thank our friends at",
    # The host's closing thanks — "<guest>, thanks for the conversation." — in every show. It
    # opens with the guest's name, so the "thanks," prefix never saw it, and it was a moment.
    "thanks for the conversation",
    "thank you for the conversation",
    "thank you for this conversation",
    # Host prompts that end in a full stop rather than a question mark — the generator's
    # HOST_TRANSITIONS and two authored ones. A prompt asks; it is not a take.
    "let's start there.",
    "take me through the decision.",
    "walk me through a concrete example.",
    "push back on the conventional wisdom for me.",
    "say more.",
    "unpack that.",
    "take me through the decision",
)


def is_greeting_or_filler(text: str) -> bool:
    """True when an utterance is an opening or connective filler rather than substance.

    Used by the builder to keep greetings out of Insights/Quotes, and available to the fixture
    guard so the rule the builder applies and the rule the tests assert are the SAME rule — the
    greeting-summary bug survived because the two were never connected.
    """
    low = " ".join(str(text or "").split()).lower().lstrip("\"'“‘")
    if any(low.startswith(p) for p in _GREETING_PREFIXES):
        return True
    return any(m in low for m in _FILLER_MARKERS)


ABOUT_STOP = {
    "the",
    "a",
    "an",
    "of",
    "and",
    "or",
    "to",
    "in",
    "on",
    "for",
    "is",
    "are",
    "with",
    "as",
    "at",
    "by",
    "how",
    "what",
    "why",
    "that",
    "this",
    "it",
}


def _singular(w: str) -> str:
    """A plain plural's singular ("effects" -> "effect"; "process", "analysis" stay)."""
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us")) else w


def about_tokens(s: str) -> set[str]:
    """Significant tokens for the ABOUT rule (see :func:`about_topic_ids`), singular, so "the
    second-order effect" is about the topic "second-order effects" (2026-10-11: the plural alone
    kept a storyline's anchor topic from every insight that names it)."""
    return {
        _singular(w)
        for w in re.findall(r"[a-z0-9]+", s.lower())
        if len(w) > 2 and w not in ABOUT_STOP
    }


def about_topic_ids(text: str, topics: list[tuple[str, str]], cap: int = 2) -> list[str]:
    """The topics an insight is ABOUT: those whose label's significant tokens ALL appear in the
    insight text, at most ``cap`` (the real extractor's top-2). ``topics`` is ``[(id, label)]``."""
    itoks = about_tokens(text)
    return [tid for tid, label in topics if (t := about_tokens(label)) and t <= itoks][:cap]


def build_gi(
    episode_id: str,
    podcast_id: str,
    title: str,
    publish_date: str,
    excerpts: dict[str, list[str]],
    quote_segments: list[dict[str, Any]],
    roster: list[dict[str, str]],
    transcript_ref: str,
    metadata_relative_path: str | None = None,
    duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Build a GI artifact matching the pipeline schema, with diarization (#876/#974).

    Quotes are grounded in the diarized transcript: each carries ``speaker_id`` +
    ``char_start`` / ``char_end`` (into the ad-free transcript) + timestamps, with a
    Person node per speaker and a SPOKEN_BY edge (quote → person). Insights link to
    quotes via SUPPORTED_BY (matching real GI).
    """
    ep_node_id = f"episode:{episode_id}"
    # RFC-097 v3 episode_node: schema is additionalProperties:false and allows only
    # {podcast_id, title, publish_date, audio_url, duration_ms, feed_id} — matching a real
    # corpus. (episode_id / metadata_relative_path are NOT v3 fields; resolution is via the
    # catalog metadata_path, not a gi Episode-node prop.)
    ep_props: dict[str, Any] = {
        "podcast_id": podcast_id,
        "feed_id": podcast_id,
        "title": title,
        "publish_date": publish_date,
        # The MEASURED duration when the caller has one. It was hardcoded to 1800000 for every
        # episode, so the GI layer kept the uniform-duration defect after metadata.json was fixed:
        # 1 distinct value across 36 episodes, which is the exact shape of "nothing here varies, so
        # nothing here is being tested". 1800000 remains only as the last-resort default.
        "duration_ms": int(round((duration_seconds or 1800.0) * 1000)),
    }
    _ = metadata_relative_path  # accepted for signature compat; not a v3 Episode-node field
    nodes: list[dict[str, Any]] = [
        {
            "id": ep_node_id,
            "type": "Episode",
            "properties": ep_props,
        }
    ]
    edges: list[dict[str, Any]] = []
    topic_ids: list[str] = []
    for label in excerpts["topics"]:
        tid = topic_id(label)
        topic_ids.append(tid)
        nodes.append(
            {
                "id": tid,
                "type": "Topic",
                "properties": {"label": label},
            }
        )
        edges.append({"type": "MENTIONS", "from": ep_node_id, "to": tid})
    # RFC-097 v3 insight types (deterministic spread so the §S8 compare insight_type
    # filter has claim/observation/recommendation to select over).
    _INSIGHT_TYPES = ("claim", "observation", "recommendation")
    # RFC-097 v3 ABOUT edges: mirror the real extractor (
    # top-2 topics by relevance, insights below the similarity floor get NO ABOUT edge). Blanket
    # fan-out (every insight ABOUT every episode topic) is WRONG: it makes filler/greeting lines
    # "about" contested topics, so topic_perspectives returns dozens of bogus speakers. No-ML
    # deterministic proxy for the cosine match: an insight is ABOUT a topic only when ALL of the
    # topic label's significant tokens appear in the insight text; capped at ABOUT_EDGE top-2.
    insight_ids: list[str] = []
    for ii, txt in enumerate(excerpts["insights"]):
        iid = gil_insight_node_id(episode_id, ii, txt)
        insight_ids.append(iid)
        nodes.append(
            {
                "id": iid,
                "type": "Insight",
                "properties": {
                    "text": txt,
                    "episode_id": episode_id,
                    "grounded": True,
                    "insight_type": _INSIGHT_TYPES[ii % len(_INSIGHT_TYPES)],
                    "position_hint": round(0.2 + 0.15 * (ii % 5), 3),
                    **_route_and_tag(txt),
                },
            }
        )
        edges.append({"type": "HAS_INSIGHT", "from": ep_node_id, "to": iid})
        # ABOUT only for topics whose label the insight actually discusses (`about_topic_ids`).
        for tid in about_topic_ids(txt, list(zip(topic_ids, excerpts["topics"]))):
            edges.append({"type": "ABOUT", "from": iid, "to": tid})

    # Person nodes for every speaker that actually appears in a quote.
    persons_emitted: set[str] = set()

    # Diarized Quotes grounded in the ad-free transcript. Cap at a handful so the
    # artifact stays small but each speaker is represented.
    # Quotes must be grounded in real segments (they carry char offsets and
    # timestamps), so they come from the diarized stream rather than the cleaned
    # sentence list — and the diarized stream opens with the host's welcome every
    # single time. Taking [:6] verbatim shipped "Welcome back to …" as a Quote in
    # every episode: the greeting defect one layer below the summary, using the
    # same rule the summary fix already had but never applied here.
    # Each insight is grounded in the segment that SAYS it (2026-10-11). Quotes used to be the first
    # six non-greeting segments handed out round-robin (`insight_ids[qi % n]`), so an insight's
    # quote was whichever line came next — a sponsor read, "Thanks, Sam", the neighbouring
    # insight's sentence — and only by accident its own. A quote now backs its insight or does not
    # exist: the segment whose text contains the insight's sentence, with that segment's offsets,
    # times and speaker.
    def _norm(s: str) -> str:
        return " ".join(re.findall(r"[a-z0-9']+", s.lower()))

    for qi, (iid, itxt) in enumerate(zip(insight_ids, excerpts["insights"])):
        want = _norm(itxt.rstrip("…"))
        seg = next(
            (q for q in quote_segments if want and want in _norm(str(q.get("text") or ""))), None
        )
        if seg is None:
            continue  # no segment says it: no quote rather than someone else's
        label = str(seg.get("speaker_label") or "SPEAKER")
        pid = person_id_for(label, roster)
        if pid not in persons_emitted:
            persons_emitted.add(pid)
            nodes.append({"id": pid, "type": "Person", "properties": {"name": label}})
        qtext = str(seg.get("text") or "").strip()
        qid = f"quote:{short_hash(f'{episode_id}:{qi}:{qtext}')}"
        nodes.append(
            {
                "id": qid,
                "type": "Quote",
                "properties": {
                    "text": qtext,
                    "episode_id": episode_id,
                    "speaker_id": pid,
                    "char_start": int(seg.get("char_start") or 0),
                    "char_end": int(seg.get("char_end") or 0),
                    "timestamp_start_ms": int(float(seg.get("start") or 0.0) * 1000),
                    "timestamp_end_ms": int(float(seg.get("end") or 0.0) * 1000),
                    "transcript_ref": transcript_ref,
                },
            }
        )
        edges.append({"type": "SPOKEN_BY", "from": qid, "to": pid})
        edges.append({"type": "SUPPORTED_BY", "from": iid, "to": qid})
    # RFC-097 v3: insight → person (MENTIONS_PERSON). Each insight names a roster person so
    # the person-mention graph isn't empty (test_gi_v3_emission_contract requires >0 across the
    # corpus; the checked-in fixture linked insights to speaker persons, e.g.
    # insight → person:speaker-02). Deterministic: sorted persons, cycled by insight index.
    person_list = sorted(persons_emitted)
    if person_list:
        for ii, iid in enumerate(insight_ids):
            edges.append(
                {"type": "MENTIONS_PERSON", "from": iid, "to": person_list[ii % len(person_list)]}
            )
    return {
        "schema_version": "3.1",
        "model_version": "synthetic-validation-corpus-v1",
        "prompt_version": "n/a",
        "episode_id": episode_id,
        "nodes": nodes,
        "edges": edges,
    }


def _route_and_tag(text: str) -> dict:
    """``tier`` / ``routing_tag`` / ``salience`` for a synthetic insight.

    Mirrors ``_apply_route_and_tag`` in ``podcast_scraper/gi/pipeline.py`` — same tiers, same
    salience formula ``(tier/3)*0.7 + 0.2 grounded + 0.1 surfaceable`` — so a fixture insight
    carries the fields a REAL one does and consumers behave here the way they behave on a real
    corpus.

    Why this exists (2026-10-02): the three fields were simply absent. Consumers sort by
    ``salience`` desc and exclude ``routing_tag == "drop"``, so with none of them
    present every insight tied at 0.0, the sort fell through to ``position_hint`` ascending, and the
    earliest line in the episode won. The earliest line is the host saying hello — which is how
    "Thanks, Maya. Excited for this one" became the lead quote on a storyline page while the real
    pipeline would have dropped it as filler.

    Filler is classified by :func:`is_greeting_or_filler`, the recogniser this module already owns.
    My first cut declared a second ``_FILLER_MARKERS`` list here and SHADOWED that one — Python
    keeps the later binding, so the real list (which carries "yeah, exactly…", "that's a great
    question", "let's dive in") was silently replaced by my shorter one and
    ``test_openings_and_filler_are_recognised`` went red. One rule, one place: that function's own
    docstring says it exists so "the rule the builder applies and the rule the tests assert are the
    SAME rule".

    Not an import from the pipeline, deliberately: this generator runs with no ML extras and
    ``gi.pipeline`` pulls the full stack. The formula is duplicated and named here so the drift is
    visible if the pipeline's ever changes.
    """
    tier = 0 if is_greeting_or_filler(text) else 2
    if tier <= 0:
        return {"tier": tier, "routing_tag": "drop", "salience": 0.3}
    # grounded + surfaceable, as every non-filler synthetic insight is authored to be.
    salience = round(min(1.0, (tier / 3.0) * 0.7 + 0.2 + 0.1), 4)
    return {"tier": tier, "routing_tag": "surface", "salience": salience}


def build_kg(
    episode_id: str,
    title: str,
    excerpts: dict[str, list[str]],
    transcript_ref: str,
    extracted_at: str,
    podcast_id: str,
    publish_date: str,
    metadata_relative_path: str | None = None,
) -> dict[str, Any]:
    """Build a KG artifact matching the RFC-097 v2.0 write-side shape.

    Node types are Episode + Topic (the synthetic corpus has no NER source, so no
    Person / Organization nodes are fabricated). RFC-097 v2.0 episode_node is
    additionalProperties:false, required {podcast_id, title, publish_date}. ``extraction``
    carries the strict-required fields (``model_version`` / ``extracted_at`` /
    ``transcript_ref``).
    """
    ep_node_id = f"episode:{episode_id}"
    ep_props: dict[str, Any] = {
        "podcast_id": podcast_id,
        "title": title,
        "publish_date": publish_date,
    }
    _ = metadata_relative_path  # accepted for signature compat; not a v2.0 Episode-node field
    nodes: list[dict[str, Any]] = [
        {
            "id": ep_node_id,
            "type": "Episode",
            "properties": ep_props,
        }
    ]
    edges: list[dict[str, Any]] = []
    # Carry every topic over as a KG Topic node for cross-link parity with
    # GI. Single-topic-only KGs were insufficient: V2 (digest pill click)
    # requires the kg_topic node matching ``topic:<digest-headline-slug>``
    # to exist on at least one loaded episode for the FSM apply to find
    # it. Emitting all topics also makes V4 (topic-cluster) richer and is
    # what production KGs do.
    seen_tids: set[str] = set()
    for label in excerpts["topics"]:
        tid = topic_id(label)
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        nodes.append(
            {"id": tid, "type": "Topic", "properties": {"label": label, "slug": slug(label)}}
        )
        edges.append({"type": "MENTIONS", "from": ep_node_id, "to": tid})
    return {
        "schema_version": "2.0",
        "episode_id": episode_id,
        "extraction": {
            "model_version": "provider:synthetic-validation-corpus-v1",
            "extracted_at": extracted_at,
            "transcript_ref": transcript_ref,
        },
        "nodes": nodes,
        "edges": edges,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rss-dir", type=Path, default=Path("tests/fixtures/rss"))
    p.add_argument(
        "--transcripts-dir",
        type=Path,
        default=Path("tests/fixtures/transcripts")
        / Path("tests/fixtures/FIXTURES_VERSION").read_text(encoding="utf-8").strip(),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("tests/fixtures/viewer-validation-corpus"),
    )
    p.add_argument("--max-feeds", type=int, default=9)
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
    args = p.parse_args()

    if not args.rss_dir.is_dir():
        sys.exit(f"--rss-dir does not exist: {args.rss_dir}")
    if not args.transcripts_dir.is_dir():
        sys.exit(f"--transcripts-dir does not exist: {args.transcripts_dir}")

    # Version the output under <output>/<version> (like the app corpus) so the
    # viewer corpus follows the <category>/<version> pattern — not a root dump.
    version = Path("tests/fixtures/FIXTURES_VERSION").read_text(encoding="utf-8").strip()
    # Same ground truth the app corpus reads, derived the same way. Both
    # surfaces are UI over one fixture set, so a topic that exists for one
    # must exist for the other — see episode_topics_for.
    gt_dir = args.transcripts_dir.parent.parent / "ground-truth" / version / "ground_truth"
    out = (args.output / version).resolve()
    # What the committed manifests record as their ``path``. NOT ``str(out)``.
    #
    # ``out`` is absolute and resolved, so every corpus/*.json recorded whoever's working
    # directory happened to build it: the committed fixture carried
    # ``/workspace/Projects/podcast_scraper-FUTURE/...`` for a year. Rebuilt on a Mac the same
    # line writes ``/Users/<name>/...``, which is an OS-username leak in a public repo —
    # tests/unit/test_no_home_paths_in_fixtures.py exists to catch exactly that. It never
    # fired here because its regex matches ``/Users/`` and ``/home/``, and the old value
    # started with ``/workspace/``: the same bug, wearing a prefix the guard did not know.
    #
    # The server computes this field per request from the corpus it was pointed at, and no
    # test compares it to the baked value, so a repo-relative label is both portable and
    # more honest about what the fixture is.
    corpus_path_label = str(_repo_relative(out))
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus").mkdir(exist_ok=True)
    (out / "artifacts").mkdir(exist_ok=True)

    # Pick the canonical RSS per podcast (p01, p02, ..., p09), skipping
    # test-only variants (``_fast``, ``_multi``, ``_selection``,
    # ``_with_transcript``, ``_episode_selection``, ``_fast_with_transcript``).
    # The canonical file is the one with a topic suffix:
    #   p01_mtb.xml, p02_software.xml, p03_scuba.xml, p04_photo.xml,
    #   p05_investing.xml, p06_edge_cases.xml, p07_sustainability.xml,
    #   p08_solar.xml, p09_biohacking.xml
    # All others are variants for pipeline-edge testing, not for
    # representing distinct podcasts here.
    variant_markers = {
        "fast",
        "multi",
        "selection",
        "with_transcript",
        "episode_selection",
        "fast_with_transcript",
    }
    all_rss = sorted(args.rss_dir.glob("p*.xml"))
    by_podcast: dict[str, Path] = {}
    for f in all_rss:
        # Parse "pNN_<suffix>.xml"
        m = re.match(r"^(p\d+)_(.+)\.xml$", f.name)
        if not m:
            continue
        podcast_key = m.group(1)
        suffix = m.group(2)
        if suffix in variant_markers or any(suffix.startswith(v + "_") for v in variant_markers):
            continue
        # First canonical file wins; deterministic via sorted iteration.
        if podcast_key not in by_podcast:
            by_podcast[podcast_key] = f
    rss_files = [by_podcast[k] for k in sorted(by_podcast)][: args.max_feeds]
    print(f"feeds: {len(rss_files)}/{len(by_podcast)} picked (max={args.max_feeds})")

    feeds: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    episode_details: dict[str, dict[str, Any]] = {}
    artifact_index: list[dict[str, Any]] = []
    # All episodes within the default 7-day graph lens so every episode
    # shows in the default Library / Graph view (no manual lens widening
    # needed for Tier-3 validation). Spread across last 7 days.
    base_date = (
        datetime.now(timezone.utc)
        .replace(tzinfo=None)
        .replace(hour=12, minute=0, second=0, microsecond=0)
    )

    for fi, rss_path in enumerate(rss_files):
        feed_meta = parse_rss_feed_metadata(rss_path)
        feed_prefix = rss_path.stem.split("_")[0]  # e.g. p01

        # Find transcripts named pNN_eM.txt for this feed.
        transcripts = sorted(args.transcripts_dir.glob(f"{feed_prefix}_e[0-9]*.txt"))
        transcripts = [t for t in transcripts if "_multi_" not in t.stem and "_fast" not in t.stem]
        if args.max_episodes_per_feed is not None:
            transcripts = transcripts[: args.max_episodes_per_feed]

        feed_episode_count = 0
        for ei, transcript_path in enumerate(transcripts):
            ep_label = transcript_path.stem  # e.g. p01_e01
            ep_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, ep_label))
            # Spread within last 6 days so default 7-day lens captures
            # everything. Cycle: feed 0 ep 0 = today, feed 0 ep 1 = -1
            # day, ..., feed 8 ep 2 = -6 days mod 7. Determinism via
            # modulo + feed/ep indices.
            days_back = (fi + ei * 2) % 6
            publish = (base_date - timedelta(days=days_back)).strftime("%Y-%m-%d")
            title = f"{feed_meta['display_title']} — Episode {ei + 1}"
            podcast_id = feed_meta["feed_id"]
            metadata_rel = f"feeds/{feed_prefix}/metadata/{ep_label}.metadata.json"
            gi_rel = f"feeds/{feed_prefix}/metadata/{ep_label}.gi.json"
            kg_rel = f"feeds/{feed_prefix}/metadata/{ep_label}.kg.json"

            excerpts = read_transcript_excerpts(transcript_path)
            # ALIGNMENT with the app corpus (#2147). `read_transcript_excerpts` derives topics
            # with a regex for capitalised phrases, which on these chatty fixtures produced
            # "welcome back to" as a topic — and `cli topic-clusters` then promoted it to
            # tc:welcome-back-to, a greeting rendered as a theme on the viewer's topic surfaces.
            #
            # The app corpus never had this because it reads the AUTHORED topics from the v3
            # ground truth. These are two UI surfaces over the same transcripts, so they now
            # read the same source. The regex output stays as the fallback for an episode with
            # no authored topics, filtered so a greeting can never become one again.
            authored = episode_topics_for(ep_label, gt_dir)
            if authored:
                excerpts["topics"] = authored
            else:
                excerpts["topics"] = [t for t in excerpts["topics"] if not is_greeting_or_filler(t)]
            # #774a — cross-cutting umbrella topics so multiple podcasts share
            # topic ids. Without these, topic-bands and topic-clusters are all
            # singletons (no cross-episode hits) and V2 / V4 validation rows fail.
            umbrellas = CROSS_CUTTING_TOPICS.get(feed_prefix, [])
            # Inject one rotating digest-headline topic per episode so that
            # at least one episode in each feed carries each headline label.
            # The cycle (ei % len) gives every episode index a different
            # headline; across 23 episodes every headline appears 7-8x.
            headline_topic = DIGEST_HEADLINE_TOPICS[ei % len(DIGEST_HEADLINE_TOPICS)]
            # ORDER AND LENGTH, both load-bearing, both previously wrong (#2147).
            #
            # This used to be ``umbrellas + [headline] + topics[: 3 - len(umbrellas) - 1]``.
            # For p01 that slice is ``[:0]``: the episode's OWN topics were computed and
            # then thrown away, so every episode of a show carried the identical two or
            # three feed-wide labels. The whole corpus collapsed to one theme cluster and
            # topic_consensus had nothing to disagree about.
            #
            # Now it matches build_app_validation_corpus exactly — episode-specific first,
            # umbrellas appended for the cross-show overlap, nothing truncated. Both
            # corpora are UI over the same transcripts; "what is this episode about" has
            # to have one answer. The headline stays in the list because build_kg emits a
            # kg_topic node per topic and the digest handoff needs that exact node id.
            excerpts["topics"] = excerpts["topics"] + [
                t for t in umbrellas + [headline_topic] if t not in excerpts["topics"]
            ]
            # #876/#974 — synthesize a diarized two-artifact transcript so the
            # corpus resembles a real reprocessed one: raw screenplay + ad-free
            # sidecars, indexed transcript segments, and diarized graph quotes.
            diar_segments, roster = parse_diarized_segments(transcript_path)
            raw_text, offset_segs = format_screenplay_with_offsets(diar_segments)
            # Synthetic transcripts carry no ad regions → the ad-free base is the
            # identity of the raw screenplay (a valid processing base, #974).
            adfree_text, adfree_segs = raw_text, offset_segs
            transcript_rel_eproot = f"transcripts/{ep_label}.txt"  # relative to episode root

            gi = build_gi(
                ep_uuid,
                podcast_id,
                title,
                publish + "T12:00:00",
                excerpts,
                quote_segments=adfree_segs,
                roster=roster,
                transcript_ref=transcript_rel_eproot,
                metadata_relative_path=metadata_rel,
            )
            kg = build_kg(
                ep_uuid,
                title,
                excerpts,
                transcript_ref=transcript_rel_eproot,
                extracted_at=publish + "T12:00:00",
                podcast_id=podcast_id,
                publish_date=publish + "T12:00:00",
                metadata_relative_path=metadata_rel,
            )

            # Lay artifacts out at the paths referenced by ``episodes.json``
            # so the real backend's ``/api/artifacts/<path>`` handler can
            # serve them from disk. Also write a minimal metadata.json so
            # the corpus-detail endpoint can resolve the episode.
            gi_full = out / gi_rel
            kg_full = out / kg_rel
            metadata_full = out / metadata_rel
            bridge_rel = f"feeds/{feed_prefix}/metadata/{ep_label}.bridge.json"
            bridge_full = out / bridge_rel
            gi_full.parent.mkdir(parents=True, exist_ok=True)
            gi_full.write_text(json.dumps(gi, indent=2, sort_keys=True) + "\n")
            fixture_kg().write_kg(kg_full, kg, normalize_language_tag(feed_meta.get("language")))

            # Two-artifact transcript (#974): raw screenplay + ad-free sidecars,
            # laid out under <episode_root>/transcripts/ so the indexer's
            # ``_transcript_path`` resolves them (it prefers the .adfree.txt base)
            # and produces transcript segments — the segment search tier.
            tr_dir = out / f"feeds/{feed_prefix}/transcripts"
            tr_dir.mkdir(parents=True, exist_ok=True)
            (tr_dir / f"{ep_label}.txt").write_text(raw_text, encoding="utf-8")
            (tr_dir / f"{ep_label}.adfree.txt").write_text(adfree_text, encoding="utf-8")
            (tr_dir / f"{ep_label}.adfree.segments.json").write_text(
                json.dumps(adfree_segs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (tr_dir / f"{ep_label}.adfree.admap.json").write_text(
                json.dumps(
                    {"excised_ranges": [], "chars_removed": 0, "schema_version": "1"},
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            # bridge.json — required by
            # ``build_cil_digest_topics_for_row`` in the API server. Without
            # one, ``cil_digest_topics`` is empty in the digest response,
            # so the per-row CIL topic pills don't render and V2 has no
            # clickable handoff target. Identities mirror the episode's
            # topic list (umbrellas + headline + transcript-derived).
            bridge_full.write_text(
                json.dumps(
                    {
                        "schema_version": "1",
                        "episode_id": ep_uuid,
                        "identities": [
                            {
                                "id": topic_id(t),
                                "display_name": t,
                            }
                            for t in excerpts["topics"]
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            # #774a — rich metadata so the API's dynamic digest /
            # corpus-library computations have ``cil_digest_topics``,
            # ``summary_*`` etc. to work with. Minimal versions caused
            # the digest endpoint to return empty bands.
            # No [:3]. The cap kept the umbrellas (which sorted first) and dropped the
            # episode's own topics from metadata.json — the file topic_clusters and the
            # search index read. See the composition note above.
            ep_topics_for_metadata = excerpts["topics"]
            ep_summary_for_metadata = (
                excerpts["insights"][0]
                if excerpts["insights"]
                else f"Synthesised summary for {ep_label}."
            )
            ep_bullets_for_metadata = excerpts["insights"][:3] or [
                f"Bullet {n + 1}" for n in range(3)
            ]
            # Production-shaped nested schema. ``corpus_catalog`` +
            # ``indexer`` both read ``doc["episode"]["episode_id"]`` /
            # ``doc["feed"]["feed_id"]`` / ``doc["grounded_insights"]
            # ["artifact_path"]`` / ``doc["knowledge_graph"]["artifact_path"]``.
            # Flat top-level fields (``summary_*``, ``cil_digest_topics``)
            # remain for any consumer that reads them directly.
            metadata_full.write_text(
                json.dumps(
                    {
                        "schema_version": "1",
                        "episode": {
                            "episode_id": ep_uuid,
                            "title": title,
                            "published_date": publish,
                            # Per-episode language (#2185). Inherited from the feed here: these
                            # fixtures have no per-feed override, and an episode in a different
                            # language from its show is a Phase 2 shape, not a Phase 0 one.
                            "language": normalize_language_tag(feed_meta.get("language")),
                            "language_source": "rss" if feed_meta.get("language") else None,
                        },
                        "feed": {
                            "feed_id": podcast_id,
                            "title": feed_meta["display_title"],
                            "url": feed_meta["rss_url"],
                            "description": feed_meta["description"],
                            # Language (#2185). The RSS parser above already extracted it; it
                            # was simply never written, which is why every episode in this corpus
                            # had NO feed.language at all and the S0.4 audit reported it as
                            # "not enabled in the registry". `language` is the normalized primary
                            # subtag, `language_raw` the publisher's original, and
                            # `language_source` says which precedence level answered -- the field
                            # that lets an audit tell a measured corpus from a defaulted one.
                            "language": normalize_language_tag(feed_meta.get("language")),
                            "language_raw": feed_meta.get("language") or None,
                            "language_source": "rss" if feed_meta.get("language") else None,
                        },
                        # #876/#974 — content block carrying the diarized two-artifact
                        # transcript pointer + speaker roster, as a real corpus has.
                        "content": {
                            "transcript_file_path": transcript_rel_eproot,
                            "transcript_source": "synthetic",
                            "speakers": roster,
                            "diarization_num_speakers": len(roster),
                        },
                        "grounded_insights": {
                            "artifact_path": gi_rel,
                            "schema_version": "1.0",
                        },
                        "knowledge_graph": {
                            "artifact_path": kg_rel,
                            "schema_version": "1.1",
                        },
                        "summary": {
                            "title": f"{title} — synthetic",
                            "bullets": ep_bullets_for_metadata,
                            "text": "\n".join(ep_bullets_for_metadata),
                            "preview": (
                                ep_summary_for_metadata[:140] + "…"
                                if len(ep_summary_for_metadata) > 140
                                else ep_summary_for_metadata
                            ),
                        },
                        # Flat compatibility fields (read directly by older
                        # callers and digest topic-band derivation):
                        "episode_id": ep_uuid,
                        "episode_title": title,
                        "publish_date": publish,
                        "feed_id": podcast_id,
                        "feed_display_title": feed_meta["display_title"],
                        "summary_title": f"{title} — synthetic",
                        "summary_bullets": ep_bullets_for_metadata,
                        "summary_text": "\n".join(ep_bullets_for_metadata),
                        "summary_preview": (
                            ep_summary_for_metadata[:140] + "…"
                            if len(ep_summary_for_metadata) > 140
                            else ep_summary_for_metadata
                        ),
                        "topics": ep_topics_for_metadata,
                        "summary_bullet_graph_topic_ids": [
                            topic_id(t) for t in ep_topics_for_metadata
                        ],
                        "cil_digest_topics": [
                            {
                                "topic_id": topic_id(t),
                                "label": t,
                                "in_topic_cluster": t in umbrellas,
                                "topic_cluster_compound_id": (
                                    f"tc:{slug(t)}-cluster" if t in umbrellas else None
                                ),
                            }
                            for t in _digest_pill_topics(ep_topics_for_metadata, umbrellas)
                        ],
                        "gi_relative_path": gi_rel,
                        "kg_relative_path": kg_rel,
                        "has_gi": True,
                        "has_kg": True,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )

            artifact_index.append(
                {
                    "name": f"{ep_label}.gi.json",
                    "relative_path": gi_rel,
                    "kind": "gi",
                    "size_bytes": gi_full.stat().st_size,
                    "mtime_utc": "2026-05-01T00:00:00Z",
                    "publish_date": publish,
                }
            )
            artifact_index.append(
                {
                    "name": f"{ep_label}.kg.json",
                    "relative_path": kg_rel,
                    "kind": "kg",
                    "size_bytes": kg_full.stat().st_size,
                    "mtime_utc": "2026-05-01T00:00:00Z",
                    "publish_date": publish,
                }
            )

            ep_summary = (
                excerpts["insights"][0]
                if excerpts["insights"]
                else f"Synthesised summary for {ep_label}."
            )
            ep_bullets = excerpts["insights"][:3] or [f"Bullet {n + 1}" for n in range(3)]
            episodes.append(
                {
                    "metadata_relative_path": metadata_rel,
                    "feed_id": podcast_id,
                    "feed_display_title": feed_meta["display_title"],
                    "feed_rss_url": feed_meta["rss_url"],
                    "feed_description": feed_meta["description"],
                    "topics": excerpts["topics"],
                    "summary_title": f"{title} — synthetic",
                    "summary_bullets_preview": ep_bullets,
                    "summary_bullet_graph_topic_ids": [topic_id(t) for t in excerpts["topics"]],
                    "summary_preview": (
                        (ep_summary[:140] + "…") if len(ep_summary) > 140 else ep_summary
                    ),
                    "episode_id": ep_uuid,
                    "episode_title": title,
                    "publish_date": publish,
                    "feed_image_url": None,
                    "episode_image_url": None,
                    "duration_seconds": 1800,
                    "gi_relative_path": gi_rel,
                    "kg_relative_path": kg_rel,
                    "has_gi": True,
                    "has_kg": True,
                    "cil_digest_topics": [
                        {
                            "topic_id": topic_id(t),
                            "label": t,
                            "in_topic_cluster": False,
                            "topic_cluster_compound_id": None,
                        }
                        for t in excerpts["topics"][:2]
                    ],
                }
            )

            episode_details[metadata_rel] = {
                "path": corpus_path_label,
                "metadata_relative_path": metadata_rel,
                "feed_id": podcast_id,
                "episode_id": ep_uuid,
                "episode_title": title,
                "publish_date": publish,
                "summary_title": f"{title} — synthetic",
                "summary_bullets": ep_bullets,
                "summary_text": "\n".join(ep_bullets),
                "gi_relative_path": gi_rel,
                "kg_relative_path": kg_rel,
                "has_gi": True,
                "has_kg": True,
                "cil_digest_topics": [],
            }
            feed_episode_count += 1

        feeds.append(
            {
                **feed_meta,
                "episode_count": feed_episode_count,
                "image_url": None,
                "image_local_relpath": None,
            }
        )
        print(f"  {rss_path.name}: {feed_episode_count} episodes")

    # Top-level corpus files.
    def write(rel: str, payload: Any) -> None:
        (out / rel).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    write("corpus/feeds.json", {"path": corpus_path_label, "feeds": feeds})
    write(
        "corpus/episodes.json",
        {"path": corpus_path_label, "feed_id": None, "items": episodes, "next_cursor": None},
    )
    write("corpus/episode-details.json", episode_details)

    # #774a — topic clusters + digest topic-bands derived from the
    # umbrella topics. For each umbrella (technology, outdoor, gear,
    # environment, health), gather every episode whose topic_ids include
    # the umbrella's slug. Multi-member clusters and multi-hit topic-bands
    # emerge naturally from the cross-podcast injection.
    umbrella_labels: set[str] = set()
    for labels in CROSS_CUTTING_TOPICS.values():
        umbrella_labels.update(labels)
    by_umbrella: dict[str, list[dict[str, Any]]] = {label: [] for label in umbrella_labels}
    for ep in episodes:
        for t_label in ep["topics"]:
            if t_label in umbrella_labels:
                by_umbrella[t_label].append(ep)

    clusters: list[dict[str, Any]] = []
    topic_bands: list[dict[str, Any]] = []
    for label, eps_in_umbrella in by_umbrella.items():
        if not eps_in_umbrella:
            continue
        umbrella_id = topic_id(label)
        compound_id = f"tc:{slug(label)}-cluster"
        clusters.append(
            {
                "graph_compound_parent_id": compound_id,
                "cil_alias_target_topic_id": umbrella_id,
                "canonical_label": label.title(),
                "canonical_topic_id": umbrella_id,
                "member_count": 1,
                "members": [{"topic_id": umbrella_id}],
            }
        )
        # Mark these episodes as participating in the cluster.
        for ep in eps_in_umbrella:
            for tid in ep["cil_digest_topics"]:
                if tid["topic_id"] == umbrella_id:
                    tid["in_topic_cluster"] = True
                    tid["topic_cluster_compound_id"] = compound_id
        # Digest topic band: list of hits per umbrella.
        topic_bands.append(
            {
                "topic_id": f"t-{slug(label)}",
                "label": label.title(),
                "query": label,
                "graph_topic_id": umbrella_id,
                "hits": [
                    {
                        "metadata_relative_path": ep["metadata_relative_path"],
                        "episode_title": ep["episode_title"],
                        "feed_id": ep["feed_id"],
                        "feed_display_title": ep["feed_display_title"],
                        "publish_date": ep["publish_date"],
                        "score": 0.85,
                        "summary_preview": ep["summary_preview"],
                        "episode_id": ep["episode_id"],
                        "gi_relative_path": ep["gi_relative_path"],
                        "kg_relative_path": ep["kg_relative_path"],
                        "has_gi": True,
                        "has_kg": True,
                    }
                    for ep in eps_in_umbrella
                ],
            }
        )

    # All singletons (non-umbrella topics that only appear once).
    all_topic_ids: set[str] = set()
    for ep in episodes:
        for tid_info in ep["cil_digest_topics"]:
            all_topic_ids.add(tid_info["topic_id"])
    umbrella_ids = {topic_id(label) for label in umbrella_labels}
    singletons = all_topic_ids - umbrella_ids

    write(
        "corpus/topic-clusters.json",
        {
            "schema_version": "2",
            "clusters": clusters,
            "topic_count": len(all_topic_ids),
            "cluster_count": len(clusters),
            "singletons": len(singletons),
        },
    )

    # Digest: recent rows from episodes + topic bands derived above.
    digest_recent = episodes[:5]
    write(
        "corpus/digest.json",
        {
            "path": corpus_path_label,
            "window": "all",
            "window_start_utc": "2025-01-01T00:00:00Z",
            "window_end_utc": "2027-01-01T00:00:00Z",
            "compact": False,
            "rows": digest_recent,
            "topic_bands": topic_bands,
            "topics_unavailable_reason": (
                None if topic_bands else "synthetic-validation-corpus has no topic bands"
            ),
        },
    )

    write(
        "corpus/stats.json",
        {
            "path": corpus_path_label,
            "publish_month_histogram": {"2026-05": len(episodes)},
            "catalog_episode_count": len(episodes),
            "catalog_feed_count": len(feeds),
            "digest_topics_configured": 0,
        },
    )
    write("corpus/coverage.json", {"path": corpus_path_label, "items": []})
    write("corpus/persons-top.json", {"path": corpus_path_label, "persons": [], "total_persons": 0})
    write("corpus/runs-summary.json", {"path": corpus_path_label, "items": []})
    write(
        "corpus/index-stats.json",
        {
            "available": False,
            "reason": "synthetic-validation-corpus has no vector index",
            "stats": None,
            "reindex_recommended": False,
        },
    )
    write("corpus/artifacts.json", {"path": corpus_path_label, "artifacts": artifact_index})

    # Manifest.
    total_size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    write(
        "manifest.json",
        {
            "schema_version": "1",
            "kind": "synthetic-validation-corpus",
            "generated_from": str(args.rss_dir.resolve()).replace(str(pathlib.Path.home()), "~"),
            "feed_count": len(feeds),
            "episode_count": len(episodes),
            "total_size_bytes": total_size,
        },
    )
    print(f"\nfixture written to {out}")
    print(f"  feeds: {len(feeds)}")
    print(f"  episodes: {len(episodes)}")
    print(f"  total size: {total_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
