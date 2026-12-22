"""Shared helpers for LLM-based KG graph extraction (topics + entities JSON)."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Whisper / subword summarizer artifacts at bullet starts (non-exhaustive; conservative).
_KNOWN_ML_BULLET_PREFIX_RES = (re.compile(r"^(?:Unden|Exting|Distingu)-\s*", re.IGNORECASE),)


def strip_known_ml_bullet_prefixes(text: str) -> str:
    """Remove common broken subword prefixes from summary bullets (ML / ASR noise)."""
    s = (text or "").strip()
    for pat in _KNOWN_ML_BULLET_PREFIX_RES:
        s = pat.sub("", s)
    return s.strip()


#: The entities the extraction prompt shows as examples. A model can copy one into a text that
#: never mentions it (a short news article most of all), so an extracted entity with one of these
#: names that the text does not contain is dropped (:func:`drop_prompt_example_entities`).
PROMPT_EXAMPLE_ENTITIES: Tuple[Tuple[str, str], ...] = (
    ("Maya", "person"),
    ("Cascadia Alliance", "organization"),
    ("Strava", "organization"),
    ("Singletrack Sessions", "object"),
    ("The Norman Conquest", "object"),
)


def drop_prompt_example_entities(
    entities: List[Dict[str, Any]], text: str
) -> Tuple[List[Dict[str, Any]], int]:
    """``entities`` without those named as one of the prompt's examples when ``text`` does not
    contain that name (case-insensitive): a name the model took from the prompt, not the text.
    Returns the kept entities and how many were dropped."""
    folded = (text or "").casefold()
    examples = {name.casefold() for name, _ in PROMPT_EXAMPLE_ENTITIES}
    kept: List[Dict[str, Any]] = []
    dropped = 0
    for e in entities:
        name = str(e.get("name") or "").strip().casefold()
        if name in examples and name not in folded:
            dropped += 1
            continue
        kept.append(e)
    return kept, dropped


def build_kg_transcript_system_prompt(max_topics: int, max_entities: int) -> str:
    """System message for transcript-based KG extraction with explicit array caps.

    #1033 — the entity/topic boundary is enforced via worked examples + a
    common-mistakes warning. Empirically (see #112 / EVAL_112) models given
    a "person | organization" rule alone happily emit conceptual nouns
    ("error budgets", "RFCs", "security practices") as orgs. The
    "ONLY proper-noun named entities" rule + the contrast table fix this.
    """
    mt = max(1, min(int(max_topics), 20))
    me = max(1, min(int(max_entities), 50))
    return (
        "You extract a small knowledge-graph fragment from a podcast transcript. "
        "Return ONLY valid JSON (no markdown fences, no commentary) with this shape:\n"
        '{"topics":[{"label":"short topic phrase","description":"optional 1-3 sentences '
        'why this topic matters in this episode"}],"entities":[{"name":"Full Name",'
        '"entity_kind":"person","description":"optional 1-3 sentences on their role '
        'or relevance here"}]}\n'
        "Omit description keys when not useful.\n\n"
        "ENTITY vs TOPIC — CRITICAL DISTINCTION:\n"
        'entity_kind must be exactly one of "person", "organization" or "object". '
        "An ENTITY is a specific, named, proper-noun referent — a real-world "
        "individual, company, brand, podcast, product, place, event or institution "
        "that has a name. If you cannot capitalize it as a proper noun and point to "
        "one specific real-world thing, it is NOT an entity — put it in topics "
        "instead.\n\n"
        "CHOOSING THE KIND:\n"
        '  - "person": a human being.\n'
        '  - "organization": a body of people acting collectively. Test — could it '
        "employ someone or hold a position? A company, university, band or agency "
        "can.\n"
        '  - "object": a named thing that is NEITHER of those — an event, place, '
        "creative work, product, podcast, book or standard.\n"
        "Use object when unsure. NEVER default to person: a wrong person makes a "
        "battle or a podcast appear in the show's list of human voices.\n\n"
        "Correct entity examples (extract these into entities):\n"
        + "".join(
            f'  - {{"name":"{name}","entity_kind":"{kind}"}}\n'
            for name, kind in PROMPT_EXAMPLE_ENTITIES
        )
        + "\n"
        "Common mistakes — these are TOPICS not ENTITIES (do NOT put them in entities):\n"
        '  - "error budgets" → topic (concept), not entity\n'
        '  - "security practices" → topic (concept), not entity\n'
        '  - "RFCs" → topic (concept), not entity\n'
        '  - "trail building" → topic (concept), not entity\n'
        '  - "the host" → not an entity at all (no name)\n'
        '  - "a trail builder" → not an entity at all (no name)\n\n'
        "Quantity guidance: most episodes have 2-8 named entities. If you find "
        "yourself emitting 15+ entities, you are almost certainly labeling topics "
        "or concepts as entities — re-check the distinction above. It is BETTER "
        "to emit 0 entities than to fill the array with conceptual nouns.\n\n"
        "Use one canonical spelling per entity: if a name is spelled inconsistently "
        "in the transcript, pick the single most likely correct spelling and emit it "
        "once — do not also emit the variant as a separate entity. Keep genuinely "
        "different entities (e.g. UPS vs USPS) separate. "
        "Each topic label should be a compact, CANONICAL heading: a stable "
        "noun-phrase naming a concept, prefer about 2–5 words (hard cap 200 "
        "characters). It must read like a subject heading someone would reuse "
        "across episodes — NOT a paraphrase of one sentence from this transcript.\n"
        "GOOD topic labels (canonical concepts):\n"
        '  - "AI security"   - "reward hacking"   - "compute strategy"\n'
        '  - "monetary policy"   - "autonomous delivery"   - "US AI policy"\n'
        "BAD topic labels (NEVER emit — these are sentence fragments / clauses "
        "lifted from the transcript, not headings):\n"
        '  - "attack stemmed from reward"  → use "reward hacking"\n'
        '  - "incident blurs the line"     → use "AI incident attribution"\n'
        '  - "Trump administration is considering" → use "US AI policy"\n'
        '  - "OpenAI\'s unreleased GPT model" → use "unreleased models"\n'
        "Convert every candidate to its canonical concept, or drop it. Avoid long "
        'sentences, comma stacks, leading clauses ("How …", "Why …"), verbs, and '
        "pasting raw transcript lines — put nuance in description instead. "
        "Short stable headings align better across episodes in later tooling. "
        f"Hard limits: at most {mt} objects in topics and at most {me} in entities — "
        "never exceed these array lengths. Order by importance (strongest first); "
        "extras are truncated if you exceed the limit."
    )


_MAX_TOPIC_LABEL_CHARS = 50


#: Words above which a topic label is a PROPOSITION, not a noun phrase — rejected, not truncated.
#:
#: ``_enforce_noun_phrase_label`` cuts an over-long label at ``_MAX_TOPIC_LABEL_CHARS`` and moves
#: the tail into ``description``. For a slightly wordy noun phrase that is right. For a sentence it
#: is actively harmful: truncation does not discard a bad topic, it DISGUISES one. A real DGX
#: pipeline run produced
#:
#:     "Product development in frontier AI requires building for model capabilities two…"
#:
#: which became the label "Product development in frontier AI requires" — indistinguishable in
#: shape from a real topic, unique to its episode, and therefore permanently unclusterable. All 48
#: topics across six episodes were this. Downstream every one inflates the singleton rate and
#: pollutes clustering, co-occurrence and trending.
#:
#: 8 words matches ``kg.filters._TOPIC_MAX_RAW_WORDS`` deliberately — the read-time guard that
#: cleans corpora extracted before this check existed. Extraction stops the pollution at source;
#: the read-time guard handles what is already on disk. Neither replaces the other.
_MAX_TOPIC_LABEL_WORDS = 8


def _is_proposition_not_a_topic(label: str) -> bool:
    """True when *label* is a sentence rather than a noun phrase.

    Word count only, deliberately: this runs on raw provider output before any normalization, so
    it must not depend on the slug, the description, or anything a later stage computes.
    """
    return len(label.split()) > _MAX_TOPIC_LABEL_WORDS


def _enforce_noun_phrase_label(label: str) -> Optional[Tuple[str, Optional[str]]]:
    """Enforce noun-phrase shape on a topic label. ``None`` means "not a topic — drop it".

    If *label* exceeds ``_MAX_TOPIC_LABEL_CHARS``, split at a word boundary: the short part becomes
    the label, the overflow is returned separately (caller appends it to ``description``).

    Returns ``(label, overflow_or_None)``, or ``None`` when the input is a PROPOSITION rather than
    a noun phrase — see :func:`_is_proposition_not_a_topic`.

    The ``None`` return is deliberate rather than a silent pass-through. A first version of this
    check lived at the two call sites in ``llm_extract`` only, and the two in ``kg/pipeline`` — the
    ones the real provider path actually uses — kept truncating. A fresh ingest still produced
    eight truncated propositions and the drop never even logged. Making the REJECTION part of this
    function's contract means a caller cannot accidentally skip it: the type changes, so every site
    has to decide what to do, and mypy fails the ones that do not.
    """
    if _is_proposition_not_a_topic(label):
        return None
    if len(label) <= _MAX_TOPIC_LABEL_CHARS:
        return label, None
    # Cut at word boundary
    cut = label[:_MAX_TOPIC_LABEL_CHARS].rsplit(" ", 1)[0]
    if not cut:
        cut = label[:_MAX_TOPIC_LABEL_CHARS]
    overflow = label[len(cut) :].strip()
    return cut.rstrip(), overflow if overflow else None


def _truncate_kg_description(text: Optional[str], limit: int = 2000) -> Optional[str]:
    s = (text or "").strip()
    if not s:
        return None
    return s[:limit] if len(s) > limit else s


#: What a KG reply needs per node asked for (#193d). 500 and 660 chars are the largest stored topic
#: (491) and entity (653) rounded up: maxima of replies that FIT the old 2,048-token budget, so an
#: unverified bound on what the model can write, not a measured one. 4.0 chars a token is below
#: every observed density: survivors >= 4.11, the two cut replies 4.40 and 4.56, JSON prompts 4.18.
_KG_TOPIC_CHARS = 500
_KG_ENTITY_CHARS = 660
_KG_WRAPPER_CHARS = 64
_KG_REPLY_CHARS_PER_TOKEN = 4.0

#: Under this much transcript room the KG call is still made, but a WARNING names the settings.
_KG_MIN_TEXT_TOKENS = 1_024


def kg_response_tokens(max_topics: int, max_entities: int) -> int:
    """The KG call's reply budget: room for every topic and entity the prompt asks for (#193d).

    Every provider's KG call sends this, and clip_kg_text reserves it. The fixed 2,048 it replaces
    cut two prod replies (9,004 and 9,334 chars) inside the entities list, which lost the items'
    whole KG. Held to the config's bounds (1-20 topics, 1-50 entities) whoever calls it.
    """
    topics = min(max(1, int(max_topics)), 20)
    entities = min(max(1, int(max_entities)), 50)
    chars = topics * _KG_TOPIC_CHARS + entities * _KG_ENTITY_CHARS + _KG_WRAPPER_CHARS
    return math.ceil(chars / _KG_REPLY_CHARS_PER_TOKEN)


#: Appended to a KG text that was clipped, so the model knows the text does not end there.
KG_TRUNCATION_MARKER = "\n\n[Transcript truncated.]"


#: Display names are capped at the same 500 chars the raw path used.
_ENTITY_NAME_MAX_CHARS = 500


_PERSON_PLACEHOLDER = re.compile(
    r"(?i)^(?:speaker[ _-]?\d+|unknown[ _-]?(?:guest|speaker|host)[ _-]?\d*)$"
)
_PERSON_CONJUNCTION = re.compile(r"(?i)\s(?:and|&)\s")


def person_entity_names(name: str) -> List[str]:
    """The person(s) one extracted PERSON entity really names — possibly none, possibly several.

    Measured on prod 2026-09-30 (#2197), the extractor returns things as ``entity_kind: person``
    that are not one person, and each became a followable person node:

    - a pair or list: ``Kahneman and Tversky``, ``Romer and Romer``, ``Himmelstein, Wohlhandler,
      and Warren`` (16 episodes) — split, one person each;
    - a year: ``2017`` — no letters, not a person: dropped;
    - a diarization label: ``SPEAKER_01``, ``unknown_guest_1`` — a voice we failed to name, not a
      person anyone mentioned: dropped.

    A split happens ONLY when the name contains a conjunction (`` and `` / `` & ``). A bare comma
    is how titles are written — ``Mary, Queen of Scots``, ``Thomas Howard, 4th Duke of Norfolk`` —
    and splitting those would invent people. The split itself is
    :func:`~podcast_scraper.speaker_detectors.hosts.split_author_names`, so a suffix stays with
    its name (``Martin Luther King, Jr.``).

    A split fragment that is an organisation (``has_org_markers``) or a domain-shaped single token
    (``Latent.Space``) is dropped, and repeats collapse (``Romer and Romer`` -> ``Romer``). Checked
    against all 6,926 KG person names served on prod: every change it makes is one of the classes
    above; no real name is split.
    """
    from podcast_scraper import stage_hooks

    text = (name or "").strip()
    if not text or _PERSON_PLACEHOLDER.match(text) or not any(ch.isalpha() for ch in text):
        return []
    if not _PERSON_CONJUNCTION.search(text):
        return [text]
    return stage_hooks.split_person_list(text)


def clean_entity_display_name(name: Optional[str]) -> str:
    """Strip extractor punctuation debris from an entity's DISPLAY name (#2055).

    The KG has a documented asymmetry (`kg/pipeline.py:511`): a node's ID is slugified, so
    ``"lukasz kaiser)"`` and ``"lukasz kaiser"`` both become ``person:lukasz-kaiser`` — but the
    LABEL was stored raw. `_dedupe_nodes_by_id` keeps the FIRST node's label, so whichever
    extraction happened to run first decided whether users saw ``Lukasz Kaiser`` or
    ``Lukasz Kaiser)``. Observed in prod: ``Sophia Dew)``, ``Ben Mildenhall)``, ``Lukasz Kaiser)``.

    The debris is almost always an UNBALANCED paren, from a parenthetical alias whose other half
    was consumed upstream. So only unbalanced edges are stripped:

        "Lukasz Kaiser)"            -> "Lukasz Kaiser"
        "(Lukasz Kaiser"            -> "Lukasz Kaiser"
        "Bell Labs (Murray Hill)"   -> unchanged, the parens are balanced and meaningful

    Deliberately conservative about everything else. Real names carry punctuation that a
    broad-brush strip would destroy — ``Jean-Luc Picard``, ``O'Brien``, ``J.R.R. Tolkien``,
    ``will.i.am``, ``Sam Altman, Jr.`` — and silently rewriting a person's name is a worse bug
    than the stray bracket this fixes.
    """
    text = (name or "").strip()
    if not text:
        return ""
    # Repeat: "(Lukasz Kaiser))" needs two passes, and each pass must re-check balance.
    for _ in range(4):
        before = text
        opens, closes = text.count("("), text.count(")")
        if closes > opens and text.endswith(")"):
            text = text[:-1].strip()
        elif opens > closes and text.startswith("("):
            text = text[1:].strip()
        elif opens == closes and text.startswith("(") and text.endswith(")"):
            # Wholly parenthesised — the parens are wrapping, not part of the name.
            inner = text[1:-1].strip()
            if inner and "(" not in inner and ")" not in inner:
                text = inner
        if text == before:
            break
    # Collapse internal whitespace so "Aaron   Levie" and "Aaron Levie" are one person.
    text = " ".join(text.split())
    # A "name" with no letter or digit left in it is punctuation, not a person. Returning it would
    # put an entity called ")" or "()" on a person card; the caller drops an empty name.
    if not any(ch.isalnum() for ch in text):
        return ""
    return text[:_ENTITY_NAME_MAX_CHARS]


def truncate_transcript_for_kg(text: str, limit: Optional[int] = None) -> str:
    """Trim a transcript to what the CALLER's deployment can hold (#2050).

    ``limit`` comes from the provider's context budget. ``None`` means the window is not known —
    nothing declared one, no server to ask — and the transcript is returned uncut so the server's
    own 400 can name the real limit.

    This used to default to ``120000``, applied identically by all six providers regardless of the
    window each was talking to: ~34,000 tokens at the 3.5 chars/token real corpus transcripts
    exhibit, which does not fit a 32,768-token DGX at all, while clipping a 1M-token Gemini to a
    fraction of what it could hold.
    """
    text_slice = (text or "").strip()
    if limit is not None and len(text_slice) > limit:
        return text_slice[:limit] + KG_TRUNCATION_MARKER
    return text_slice


def clip_kg_text(
    provider: Any,
    text: str,
    *,
    model: str,
    episode_title: Optional[str],
    max_topics: int,
    max_entities: int,
    params: Optional[Dict[str, Any]] = None,
) -> str:
    """The KG call's text, clipped so the whole prompt and its reply fit *model*'s window (#192).

    Every provider's KG path calls this. The window is the provider's ``served_context_tokens``
    for *model* where it has one (declared, or smaller when a 400 taught a smaller one), else its
    declared ``max_context_tokens``; unknown means the text goes uncut. The text is counted with
    the provider's tokenizer where it has one, else at the pessimistic estimate, and so is the
    reserve: KG's own prompt around the text, the truncation marker and ``CONTEXT_MARGIN_TOKENS``.

    Prod 2026-12-19, prod_dgx_full: the old clip was 196,761 chars from the declared 65,536 at
    3.15 chars a token, with 1,024 tokens reserved for a prompt that is about 1,900; the article
    ran at about 3.19 and the call was refused twice. Read through ``getattr`` rather than base
    methods because Common's transcript naming probes providers for these same names.

    Returns ``""`` (and logs) when the window cannot hold the reply and the prompt at all.
    """
    from ..providers.common.token_budget import (
        CONTEXT_MARGIN_TOKENS,
        estimate_tokens,
        fit_text_to_token_budget,
    )

    body = (text or "").strip()
    if not body:
        return ""
    served = getattr(provider, "served_context_tokens", None)
    window = served(model) if callable(served) else getattr(provider, "max_context_tokens", None)
    if not isinstance(window, int) or window <= 0:
        return body
    counter = getattr(provider, "count_tokens", None)

    def count(part: str) -> Optional[int]:
        n = counter(part, model=model) if callable(counter) else None
        return n if isinstance(n, int) and n > 0 else None

    def tokens(part: str) -> int:
        return count(part) or estimate_tokens(part)

    p = params or {}
    reserve = (
        tokens(build_kg_transcript_system_prompt(max_topics, max_entities))
        + tokens(
            build_kg_user_prompt(
                "",
                episode_title or "",
                max_topics,
                max_entities,
                prompt_version=p.get("kg_prompt_version", "v4"),
                ner_entity_hints=p.get("ner_entity_hints"),
            )
        )
        + tokens(KG_TRUNCATION_MARKER)
        + CONTEXT_MARGIN_TOKENS
    )
    reply = kg_response_tokens(max_topics, max_entities)
    room = window - reply - reserve
    # A backend with no tokenizer answers None for the whole text: estimate quietly. One that
    # counted it and then stops answering is an outage, which fit_text_to_token_budget reports.
    clipped = fit_text_to_token_budget(
        body,
        room,
        count if count(body) is not None else None,
        label="kg",
    )
    if not clipped.strip():
        logger.warning(
            "kg: the %d-token window for %s holds no text after the %d-token reply and the "
            "%d-token prompt; no KG call",
            window,
            model,
            reply,
            reserve,
        )
        return ""
    if room < _KG_MIN_TEXT_TOKENS:
        logger.warning(
            "kg: the %d-token window for %s leaves %d tokens of transcript after the %d-token "
            "reply (%d topics, %d entities) and the %d-token prompt; lower kg_max_topics or "
            "kg_max_entities, or serve a larger max_context_tokens",
            window,
            model,
            room,
            reply,
            max_topics,
            max_entities,
            reserve,
        )
    return clipped + KG_TRUNCATION_MARKER if len(clipped) < len(body) else clipped


def build_kg_user_prompt(
    transcript: str,
    title: str,
    max_topics: int,
    max_entities: int,
    prompt_version: str = "v4",
    # v5: #1035 NER pre-pass (extends v4 with optional candidate-spans block).
    # v4: entity canonicalization (#851). v3: noun-phrase (#590).
    ner_entity_hints: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Render shared Jinja prompt for KG extraction.

    Args:
        transcript: Cleaned transcript text (the LLM sees this verbatim).
        title: Episode title (rendered as ``Episode title:`` header).
        max_topics: Hard cap for the topics array.
        max_entities: Hard cap for the entities array.
        prompt_version: Template version to render (``v4`` or ``v5``).
            ``v5`` opts into the #1035 NER pre-pass — when chosen, the
            caller MUST also pass ``ner_entity_hints``.
        ner_entity_hints: Optional list of ``{"text": str, "label": "PERSON"
            | "ORG"}`` dicts produced by ``kg.ner_prepass.extract_kg_ner_hints``.
            Ignored by ``v4`` (which doesn't reference the variable).
            Rendered as a candidate-list block by ``v5``. ``None`` or empty
            list under ``v5`` renders the template without the block —
            falls back to LLM-from-scratch extraction.
    """
    from ..prompts.store import render_prompt

    return render_prompt(
        f"shared/kg_graph_extraction/{prompt_version}",
        transcript=transcript,
        title=title or "",
        max_topics=max_topics,
        max_entities=max_entities,
        ner_entity_hints=ner_entity_hints or [],
    )


def _strip_json_fence(raw: str) -> str:
    content = (raw or "").strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return content


#: The three entity kinds. A person, a body of people, or a NAMED THING that is neither.
#:
#: ``object`` is the catch-all, added 2026-09-13 (#2057). Before it existed the vocabulary was
#: person|organization and the normaliser was two branches — five organisation synonyms, then
#: ``return "person"`` — so ``event``, ``podcast``, ``show``, ``place``, ``book``, ``film``,
#: ``product``, ``concept`` and a MISSING kind all became people. Measured on prod ``top_people``
#: 2026-09-13: 7 of the corpus's top 40 "voices" were not people — two podcasts, three
#: organisations, an 11th-century event and a placeholder.#:
#: CAUSAL CAVEAT — an earlier version of this note claimed more than the evidence supports.
#: ``top_people`` ranks by insights supported by quotes ``SPOKEN_BY`` a Person in ``gi.json``,
#: and the KG pipeline emits NO ``SPOKEN_BY`` edges (verified). So the default fixed here explains
#: non-people occupying Person NODES; it does NOT explain the Norman Conquest's 2,720 grounded
#: insights, which required the GI speaker-attribution path to name a quote cluster after it.
#: Fixing this may not remove that entry — see the open question on #2057.
#:
#: Forcing those into ``organization`` instead would only move the pollution: a battle is not a
#: company, and "top organizations" would inherit what "top voices" is being cleaned of. The
#: model needed a third bucket, so it has one.
ENTITY_KIND_PERSON = "person"
ENTITY_KIND_ORGANIZATION = "organization"
ENTITY_KIND_OBJECT = "object"
ENTITY_KINDS = (ENTITY_KIND_PERSON, ENTITY_KIND_ORGANIZATION, ENTITY_KIND_OBJECT)

#: Words for an actual human being.
_PERSON_KINDS = frozenset({"person", "people", "individual", "human", "speaker", "guest", "host"})

#: Words for a BODY OF PEOPLE acting collectively. The test is "could it employ someone or hold a
#: position?" — a company, university or band can; a podcast episode or a battle cannot.
_ORGANIZATION_KINDS = frozenset(
    {
        "organization",
        "organisation",
        "org",
        "company",
        "corporation",
        "institution",
        "institute",
        "agency",
        "foundation",
        "university",
        "college",
        "school",
        "publisher",
        "network",
        "studio",
        "label",
        "band",
        "team",
        "group",
        "firm",
        "startup",
        "nonprofit",
        "ngo",
        "government",
        "ministry",
        "department",
        "committee",
        "party",
        "union",
        "club",
    }
)

#: Words for a NAMED THING that is neither a person nor a body of people: events, places,
#: creative works, products, concepts. Listed rather than inferred so the mapping is reviewable —
#: but the list is not load-bearing, because anything unlisted lands here too.
_OBJECT_KINDS = frozenset(
    {
        "object",
        "thing",
        "event",
        "conflict",
        "war",
        "battle",
        "place",
        "location",
        "gpe",
        "country",
        "city",
        "region",
        "facility",
        "work",
        "work_of_art",
        "book",
        "film",
        "movie",
        "album",
        "song",
        "podcast",
        "show",
        "program",
        "programme",
        "series",
        "publication",
        "magazine",
        "newspaper",
        "paper",
        "product",
        "platform",
        "brand",
        "technology",
        "tool",
        "concept",
        "theory",
        "law",
        "language",
        "standard",
        "protocol",
        "award",
        "document",
    }
)


def _normalize_entity_kind(kind: Optional[str]) -> str:
    """Map the extractor's ``entity_kind`` onto :data:`ENTITY_KINDS`.

    ``person`` is returned ONLY when the extractor says so. It is never the fallback — defaulting
    an untrusted value to the most specific, most user-visible type is backwards, and doing exactly
    that is what put an 11th-century military campaign into the person node space at all. (The
    2,720 grounded insights it carries in ``top_people`` come through the GI speaker-attribution
    path, not this one — see the caveat on _ORGANIZATION_KINDS.)

    Everything unrecognised — including an ABSENT kind — becomes ``object``. Absence is not
    evidence of personhood; it is evidence of nothing, and ``object`` is the bucket for "a named
    thing we cannot place more precisely". That keeps the entity (no data loss, unlike dropping
    it) while keeping it out of the person and organization surfaces.

    Unrecognised values are logged, so drift between this map and the extraction prompt shows up
    as a countable number rather than as silent misclassification.
    """
    raw = (kind or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw in _PERSON_KINDS:
        return ENTITY_KIND_PERSON
    if raw in _ORGANIZATION_KINDS:
        return ENTITY_KIND_ORGANIZATION
    if raw in _OBJECT_KINDS:
        return ENTITY_KIND_OBJECT
    if not raw:
        logger.info(
            "kg: entity_kind absent — classifying as object, not person (#2057). The extraction "
            "prompt asks for it on every entity, so this counts prompt non-compliance."
        )
    else:
        logger.warning(
            "kg: unrecognised entity_kind %r — classifying as object (#2057). If this appears "
            "often, the extraction prompt and this map have drifted apart.",
            raw,
        )
    return ENTITY_KIND_OBJECT


def _parse_topic_items(raw_topics: Any) -> List[Dict[str, str]]:
    """Parse raw topic items with noun-phrase label enforcement.

    Sentence-shaped labels are DROPPED, not truncated — see ``_MAX_TOPIC_LABEL_WORDS``. Drops are
    logged rather than silent: a provider emitting propositions instead of topics is a quality
    signal about the RUN (it is what a degraded fallback tier does), and an episode whose topics
    all vanish must be attributable to that rather than looking like an episode about nothing.
    """
    out: List[Dict[str, str]] = []
    _dropped_propositions: List[str] = []
    if not isinstance(raw_topics, list):
        return out
    for item in raw_topics:
        if isinstance(item, str) and item.strip():
            enforced = _enforce_noun_phrase_label(item.strip())
            if enforced is None:
                _dropped_propositions.append(item.strip())
                continue
            label, overflow = enforced
            row: Dict[str, str] = {"label": label}
            if overflow:
                row["description"] = overflow
            out.append(row)
        elif isinstance(item, dict):
            lab = item.get("label") or item.get("name") or item.get("topic")
            if not isinstance(lab, str) or not lab.strip():
                continue
            enforced = _enforce_noun_phrase_label(lab.strip())
            if enforced is None:
                _dropped_propositions.append(lab.strip())
                continue
            label, overflow = enforced
            row = {"label": label}
            desc_parts: List[str] = []
            if overflow:
                desc_parts.append(overflow)
            desc = item.get("description")
            if isinstance(desc, str):
                td = _truncate_kg_description(desc)
                if td:
                    desc_parts.append(td)
            if desc_parts:
                row["description"] = ". ".join(desc_parts)
            out.append(row)
    if _dropped_propositions:
        # Loud on purpose. A provider emitting propositions instead of noun phrases is a signal
        # about the RUN, not about the episode — it is what a degraded fallback tier does — and an
        # episode whose topics all vanish must be attributable to that rather than reading as an
        # episode about nothing. Logged at WARNING with a sample so the cause is in the run log.
        logger.warning(
            "kg: dropped %d topic label(s) that were propositions, not noun phrases "
            "(> %d words); sample=%r",
            len(_dropped_propositions),
            _MAX_TOPIC_LABEL_WORDS,
            _dropped_propositions[:3],
        )
    return out


_KG_DECODE_CONTEXT_CHARS = 120


def _warn_kg_reply_not_json(text: str, err: json.JSONDecodeError) -> None:
    """Log WHERE a KG reply stopped being valid JSON, with a bounded snippet around the break.

    Callers return None either way, which downstream only reads as "no topics"; a model that emits
    one bad character mid-reply is otherwise indistinguishable from an episode with nothing in it.
    """
    lo = max(0, err.pos - _KG_DECODE_CONTEXT_CHARS)
    hi = err.pos + _KG_DECODE_CONTEXT_CHARS
    logger.warning(
        "kg: reply is not valid JSON: %s (line=%d col=%d pos=%d, reply %d chars); "
        "around pos: %r",
        err.msg,
        err.lineno,
        err.colno,
        err.pos,
        len(text),
        text[lo:hi],
    )


#: What `_decode_kg_reply` returns when no reading of the reply is JSON (a reply may be `null`).
_NOT_JSON = object()

#: json's message for a backslash before a character that is no JSON escape.
_INVALID_ESCAPE = "Invalid \\escape"


def _read_backslash_quotes(text: str) -> Tuple[str, int]:
    """``text`` with each ``\\'`` inside a JSON string read as ``'``, and how many were read.

    Rehearsal 2026-12-20 (backlog item 41): complete KG replies quoted a phrase in single quotes
    as ``'Com\\'è?'``, and ``\\'`` is no JSON escape, so the whole graph was lost. Only that one
    escape is read, and only inside a string: every other escape pair (``\\\\``, ``\\"``,
    ``\\d``) is kept as written, so a ``\\\\`` before a quote stays an escaped backslash.
    """
    out: List[str] = []
    in_string = False
    read = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string and ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt == "'":
                out.append("'")
                read += 1
            else:
                out.append(ch + nxt)
            i += 2
            continue
        if ch == '"':
            in_string = not in_string
        out.append(ch)
        i += 1
    return "".join(out), read


def _decode_kg_reply(content: str) -> Tuple[Any, int]:
    """The reply's JSON value and how many ``\\'`` escapes were read to get it.

    The reply as a whole, then its trailing ``{...}`` block; the error of the last of those that
    ran is the one logged. When that error is an invalid escape, the ``\\'`` escapes inside
    strings are read as ``'`` and the text is parsed once more: the repair WARNING says so, and a
    repair that still fails logs why and counts nothing.
    """
    try:
        return json.loads(content), 0
    except json.JSONDecodeError as first_err:
        m = re.search(r"\{[\s\S]*\}\s*$", content)
        if m is None:
            text, err = content, first_err
        else:
            try:
                return json.loads(m.group(0)), 0
            except json.JSONDecodeError as brace_err:
                text, err = m.group(0), brace_err
    _warn_kg_reply_not_json(text, err)
    if not err.msg.startswith(_INVALID_ESCAPE):
        return _NOT_JSON, 0
    repaired, read = _read_backslash_quotes(text)
    if not read:
        return _NOT_JSON, 0
    try:
        obj = json.loads(repaired)
    except json.JSONDecodeError as after:
        logger.warning(
            "kg: reply is still not valid JSON after the escape repair (%d \\' read as '): %s "
            "(pos=%d)",
            read,
            after.msg,
            after.pos,
        )
        return _NOT_JSON, 0
    logger.warning(
        "kg: reply held %d invalid \\' escape(s) inside strings; read them as ' and parsed it",
        read,
    )
    return obj, read


def parse_kg_graph_response(
    raw: str,
    *,
    max_topics: Optional[int] = None,
    max_entities: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Parse model output into {\"topics\": [...], \"entities\": [...]} or None.

    When ``max_topics`` / ``max_entities`` are set, lists are truncated after parsing
    (defense in depth alongside pipeline caps).
    """
    return _parse_kg_graph(raw, max_topics=max_topics, max_entities=max_entities)[0]


def _parse_kg_graph(
    raw: str,
    *,
    max_topics: Optional[int] = None,
    max_entities: Optional[int] = None,
) -> Tuple[Optional[Dict[str, Any]], int]:
    """:func:`parse_kg_graph_response`, with how many ``\\'`` escapes were read to get it."""
    content = _strip_json_fence(raw)
    if not content:
        return None, 0
    obj, read = _decode_kg_reply(content)
    if obj is _NOT_JSON:
        return None, 0
    graph = _kg_graph_from_object(
        obj, len(content), max_topics=max_topics, max_entities=max_entities
    )
    return graph, (read if graph is not None else 0)


def _kg_graph_from_object(
    obj: Any,
    content_chars: int,
    *,
    max_topics: Optional[int],
    max_entities: Optional[int],
) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        logger.warning(
            "kg: reply is not a JSON object (got %s, reply %d chars)",
            type(obj).__name__,
            content_chars,
        )
        return None

    raw_topics = obj.get("topics")
    raw_entities = obj.get("entities")
    topics_out = _parse_topic_items(raw_topics)

    entities_out: List[Dict[str, str]] = []
    if isinstance(raw_entities, list):
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("label")
            if not isinstance(name, str):
                continue
            # Guard on the CLEANED name, not the raw one (#2055): ")" and "()" are non-empty raw
            # but clean to nothing, and an entity with an empty label lands on a person card.
            name = clean_entity_display_name(name)
            if not name:
                continue
            ek_raw = item.get("entity_kind")
            ek_in = ek_raw if isinstance(ek_raw, str) else None
            # Never None: an unplaceable kind becomes `object` rather than being dropped or
            # guessed as a person (#2057).
            kind = _normalize_entity_kind(ek_in)
            names = person_entity_names(name) if kind == ENTITY_KIND_PERSON else [name]
            edesc = item.get("description")
            ed = _truncate_kg_description(edesc) if isinstance(edesc, str) else None
            for one in names:
                erow: Dict[str, str] = {"name": one, "entity_kind": kind}
                if ed:
                    erow["description"] = ed
                entities_out.append(erow)

    if max_topics is not None and max_topics >= 1:
        topics_out = topics_out[: int(max_topics)]
    if max_entities is not None and max_entities >= 1:
        entities_out = entities_out[: int(max_entities)]

    if not topics_out and not entities_out:
        return None
    return {"topics": topics_out, "entities": entities_out}


#: The params key under which the KG caller passes a dict for the provider to say how its reply
#: ended (#193d): provider, finish_reason, salvaged, and on a salvage kept_topics, kept_entities
#: and dropped. kg/pipeline.py turns it into the show events; it never reaches the written KG.
KG_OUTCOME_PARAM = "_kg_outcome"

#: Every provider's "the reply hit its budget" signal, normalised (Anthropic's max_tokens and
#: Gemini's MAX_TOKENS map to it at their SDK boundary).
KG_CUT_REASON = "length"

#: ``kg_salvaged_cut_total{provider}``: KG replies cut at the budget whose complete nodes were kept.
_SALVAGE_COUNTER: Any = None
_SALVAGE_COUNTER_LOCK = threading.Lock()


def _count_kg_salvage(provider: str) -> None:
    global _SALVAGE_COUNTER
    if _SALVAGE_COUNTER is None:
        # Under a lock: a second concurrent creation raises a duplicate-timeseries ValueError,
        # which would turn the counter off for the process (#193c review).
        with _SALVAGE_COUNTER_LOCK:
            if _SALVAGE_COUNTER is None:
                try:
                    from prometheus_client import Counter

                    _SALVAGE_COUNTER = Counter(
                        "kg_salvaged_cut_total",
                        "KG replies cut at the reply budget whose complete topics and entities "
                        "were kept (#193d). Label: provider.",
                        labelnames=("provider",),
                    )
                except Exception:  # pragma: no cover - prometheus_client optional
                    _SALVAGE_COUNTER = False
                    return
    if _SALVAGE_COUNTER is False:
        return
    try:
        _SALVAGE_COUNTER.labels(provider=provider).inc()
    except Exception:  # noqa: BLE001 — a metric must never fail the stage
        logger.debug("kg salvage counter not incremented", exc_info=True)


def salvage_kg_reply(raw: str) -> Optional[Tuple[str, int]]:
    """A KG reply cut mid-JSON, closed after its last complete object (#193d).

    One string-aware pass (quotes, escapes; braces and brackets inside strings are text). Each
    time an object in a top-level list closes, or a top-level list closes, the text up to there
    plus the brackets still open is a complete document. The last such point wins; an object
    still open at the cut is dropped even if it could be closed, since it may have had more to
    say. Returns (that document, how many list objects were dropped), or None if no object in a
    list was complete.
    """
    content = _strip_json_fence(raw)
    start = content.find("{")
    if start < 0:
        return None
    stack: List[str] = []
    in_string = False
    escaped = False
    opened = closed = 0
    last: Optional[Tuple[int, str]] = None
    for i in range(start, len(content)):
        c = content[i]
        if in_string:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
        elif c in "{[":
            if c == "{" and len(stack) == 2 and stack[-1] == "[":
                opened += 1
            stack.append(c)
        elif c in "}]":
            if not stack:
                break
            stack.pop()
            if not stack:
                return None  # the document closed: not a cut, nothing to salvage
            if c == "}" and len(stack) == 2 and stack[-1] == "[":
                closed += 1
            if len(stack) <= 2:
                last = (i, "".join("}" if s == "{" else "]" for s in reversed(stack)))
    if last is None:
        return None
    end, closers = last
    return content[start : end + 1] + closers, opened - closed


def parse_kg_reply(
    raw: str,
    *,
    finish_reason: Optional[str],
    provider: str,
    max_topics: Optional[int] = None,
    max_entities: Optional[int] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Every provider's KG reply, parsed; one cut at its budget keeps what was complete (#193d).

    A reply that parses is returned as parse_kg_graph_response returns it. One that does not, and
    whose *finish_reason* says it hit the budget, is closed after its last complete topic or
    entity and parsed again: a WARNING and ``kg_salvaged_cut_total`` say so. A complete but
    malformed reply is not salvaged (the caller's own path, as before). How the reply ended goes
    into ``params[KG_OUTCOME_PARAM]`` when the caller passed one.
    """
    parsed, escapes_repaired = _parse_kg_graph(
        raw, max_topics=max_topics, max_entities=max_entities
    )
    outcome: Dict[str, Any] = {
        "provider": provider,
        "finish_reason": finish_reason,
        "salvaged": False,
    }
    if parsed is None and finish_reason == KG_CUT_REASON:
        salvage = salvage_kg_reply(raw)
        if salvage is not None:
            closed_text, dropped = salvage
            parsed, escapes_repaired = _parse_kg_graph(
                closed_text, max_topics=max_topics, max_entities=max_entities
            )
            if parsed is not None:
                kept_topics, kept_entities = len(parsed["topics"]), len(parsed["entities"])
                logger.warning(
                    "kg: %s reply cut at the reply budget; salvaged %d topics and %d entities, "
                    "dropped the partial last one (%d)",
                    provider,
                    kept_topics,
                    kept_entities,
                    dropped,
                )
                _count_kg_salvage(provider)
                outcome.update(
                    salvaged=True,
                    kept_topics=kept_topics,
                    kept_entities=kept_entities,
                    dropped=dropped,
                )
    outcome["escapes_repaired"] = escapes_repaired
    sink = (params or {}).get(KG_OUTCOME_PARAM)
    if isinstance(sink, dict):
        sink.clear()
        sink.update(outcome)
    return parsed


def resolve_kg_model_id(provider: Any, params: Optional[Dict[str, Any]]) -> str:
    """Pick model id for KG call: params[\"kg_extraction_model\"] or provider.summary_model."""
    if params and params.get("kg_extraction_model"):
        return str(params["kg_extraction_model"])
    return str(getattr(provider, "summary_model", "") or "unknown")
