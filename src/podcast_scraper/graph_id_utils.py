"""Stable graph node ids for GI and KG artifacts.

Episode nodes share ``episode:{episode_id}`` across layers. Topic, Entity, and Person
use global slug-style ids. Insight and Quote
use opaque hashes keyed by episode + content so they stay unique without embedding
episode id in the string (``properties.episode_id`` remains the anchor).

Canonical label→slug rules live in ``podcast_scraper.identity.slugify``;
this module applies graph-specific fallbacks (``topic``, ``unknown``) and length caps.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Dict, FrozenSet, Iterable, Optional

# Re-exported so callers that already depend on this module (the roster) reach the ONE
# implementation rather than keeping a second copy. `canonical_person_name` lives in
# `identity.slugify` because that is the lowest layer every id path goes through.
from podcast_scraper.identity.slugify import (  # noqa: F401
    canonical_person_name,
    CREDENTIAL_SUFFIXES,
    GENERATIONAL_SUFFIXES,
    letters_or_digits_at_the_edges,
    person_identity_name,
    slugify as canonical_slugify,
)

#: v2.0 (RFC-097) plus legacy: node types treated as Person/Org "entity-like".
#: Node types carrying a named real-world referent. ``Object`` joined in v2.1 (#2057) as the
#: catch-all for named things that are neither a person nor a body of people — events, places,
#: creative works, products. ``Entity`` is the pre-v2.0 legacy type, retained for reads.
PERSON_ORG_NODE_TYPES = frozenset({"Entity", "Person", "Organization", "Object"})

#: A numbered diarization label the roster never resolved: ``SPEAKER_00``, ``Speaker 3``,
#: ``speaker-12``. Diarization numbers are assigned per-episode and are NOT stable across
#: episodes, so such a label must be episode-scoped, never a global id (#1b).
_BARE_SPEAKER_LABEL_RE = re.compile(r"^\s*speaker[\s_\-]*\d+\s*$", re.IGNORECASE)

#: The speaker detector's failure default (``speaker_detectors.constants.DEFAULT_SPEAKER_NAMES``):
#: ``unknown_guest_1``. A label, never a person; it once slugged to the GLOBAL id
#: ``person:unknown-guest-1`` and rendered as a speaker card, because the numbered pattern above
#: needs "speaker".
_DETECTOR_DEFAULT_LABEL_RE = re.compile(r"^\s*unknown[\s_\-]*guest[\s_\-]*\d+\s*$", re.IGNORECASE)

#: ROLE words that name a position in the conversation, not a human being.
#:
#: Identical failure to the numbered labels above, and it went unnoticed because the regex only
#: matched digits. "Host" is not one person: every episode whose host the pipeline failed to
#: resolve produced the id ``person:host``, and slugification merged them ALL into one global
#: node. Measured on prod 2026-09-13: ``person:host`` spanned **54 episodes** with **1,437
#: grounded insights** and ranked #2 in "top voices" — a phantom human assembled from dozens of
#: unrelated shows' hosts, its top topics (meaning-of-life, happiness science, AI) simply several
#: different people's material fused together.
#:
#: Scoping these per episode does not give the person a name, but it stops one node impersonating
#: many people. Resolving them to the real human is a separate problem.
#:
#: Deliberately NOT included: "narrator", "announcer", "caller", "audience". Those can be a
#: show's actual recurring credited role; the four here are pure conversational positions.
_ROLE_LABELS = frozenset(
    {
        "host",
        "co-host",
        "cohost",
        "guest",
        "speaker",
        "interviewer",
        "interviewee",
        "moderator",
        "panelist",
        "the host",
        "the guest",
        "unknown",
        "unknown speaker",
        "unidentified",
        "unidentified speaker",
    }
)


#: Slug forms of :data:`_ROLE_LABELS`, i.e. the discriminators a role-scoped person id can end
#: with. Derived, never hand-listed: the placeholder FILTER and the id BUILDER must agree, and
#: they did not when role labels were first added — `person:speaker-{ep}-host` was minted as a
#: placeholder and then failed `_SPEAKER_PLACEHOLDER_PATTERN`, which requires trailing digits.
#: Twelve modules consult that predicate, so the mismatch would have surfaced one followable
#: "Host" person PER EPISODE — strictly worse than the single global phantom it replaced (#2059).
ROLE_LABEL_SLUGS = frozenset(canonical_slugify(r) or r for r in _ROLE_LABELS)


def is_scoped_placeholder_person_id(person_id: Optional[str]) -> bool:
    """True for an episode-scoped placeholder id: ``person:speaker-{ep}-{n|role}``.

    The counterpart to :func:`is_bare_speaker_label` on the ID side. A numbered discriminator is
    matched by shape; a role discriminator is matched against :data:`ROLE_LABEL_SLUGS` rather
    than a wildcard, because ``person:speaker-john-knight`` is a real person named "Speaker John
    Knight" and must not be swept up.
    """
    if not person_id:
        return False
    # LEGACY, pre-#2059: a role word that was slugified straight into a global id. These are on
    # disk right now — `person:host` spans 54 episodes and 1,437 grounded insights — and stay
    # there until those episodes are re-derived. Recognising them here filters the phantom off
    # every surface immediately, without waiting for a corpus pass.
    if person_id.startswith("person:") and person_id[len("person:") :] in ROLE_LABEL_SLUGS:
        return True
    if not person_id.startswith("person:speaker-"):
        return False
    tail = person_id.rsplit("-", 1)[-1]
    return tail.isdigit() or tail in ROLE_LABEL_SLUGS


def is_numbered_speaker_label(name: Optional[str]) -> bool:
    """True when *name* is a numbered diarization label (``SPEAKER_03``, ``Speaker 3``).

    Numbered labels only, without the role words :func:`is_bare_speaker_label` also matches:
    the corpus graph tells an unnamed host *voice* from a named host by this, and a voice
    labelled "Host" is a named host there.
    """
    return bool(name and _BARE_SPEAKER_LABEL_RE.match(str(name)))


def is_raw_speaker_label(name: Optional[str]) -> bool:
    """True when *name* is a raw label that must never be shown as a speaker.

    A numbered diarization label (``SPEAKER_07``, ``Speaker 3``) or the speaker detector's failure
    default (``unknown_guest_1``). Role words are NOT raw: "Host" stays readable inside its own
    episode; :func:`is_bare_speaker_label` is the wider placeholder test that includes them.
    """
    if not name:
        return False
    text = str(name)
    return bool(_BARE_SPEAKER_LABEL_RE.match(text) or _DETECTOR_DEFAULT_LABEL_RE.match(text))


_RAW_LABEL_ID_TAIL = re.compile(r"(?:^|-)(?:\d+|unknown-guest-\d+)$")
_LEGACY_DETECTOR_DEFAULT_ID = re.compile(r"^person:unknown-guest-\d+$")


def is_raw_label_person_id(person_id: Optional[str]) -> bool:
    """True for the id of a voice whose only name is a raw label.

    ``person:speaker-{ep}-{n}`` (a numbered diarization voice), its detector-default family
    ``person:speaker-{ep}-unknown-guest-{n}``, and the legacy GLOBAL ``person:unknown-guest-{n}``
    the detector default used to slug to. A role voice (``person:speaker-{ep}-host``) is not one:
    "Host" stays readable inside its episode. No surface may build a display name from these ids.
    """
    if not person_id:
        return False
    pid = str(person_id).strip()
    if _LEGACY_DETECTOR_DEFAULT_ID.match(pid):
        return True
    if not pid.startswith("person:speaker-"):
        return False
    return bool(_RAW_LABEL_ID_TAIL.search(pid))


def is_bare_speaker_label(name: Optional[str]) -> bool:
    """True when *name* is a placeholder rather than a real person.

    Covers two shapes, both of which must be episode-scoped rather than given a global id:

    * a numbered diarization label — ``SPEAKER_03`` (#1b);
    * a ROLE word — ``Host``, ``Guest``, ``Interviewer`` (#2059). Same bug, missed for a year
      because the regex required digits;
    * the speaker detector's failure default — ``unknown_guest_1``, which neither
      shape matched, so it became a global person.
    """
    if not name:
        return False
    text = str(name).strip()
    if _BARE_SPEAKER_LABEL_RE.match(text) or _DETECTOR_DEFAULT_LABEL_RE.match(text):
        return True
    return text.casefold() in _ROLE_LABELS


_SPEAKER_PLACEHOLDER_PATTERN = re.compile(
    r"^(?:person:)?speaker[_\-]?\d+$"  # global: SPEAKER_03 / person:speaker-03
    r"|^person:speaker-.+-\d+$"  # episode-scoped: person:speaker-{ep}-03 (#1b)
    # Episode-scoped BARE NAME: person:unresolved-{name}-{ep} (#1685). A first name with no
    # surname anywhere in the episode identifies someone within that episode and nobody
    # globally — the same under-specification as SPEAKER_03, so it belongs in the same bucket.
    # This one line is what makes the whole change land: the predicate is consulted in twelve
    # modules, INCLUDING `kg_view.entities_from_kg`, which is the single source for entity
    # cards, discover ranking rows and derived interests. Without it the scoped ids would still
    # be followable episode-local people — the thing the change exists to prevent.
    r"|^person:unresolved-.+$",
    re.IGNORECASE,
)


def is_unresolved_speaker_placeholder(person_id: str, name: str | None = None) -> bool:
    """True when *person_id* / *name* looks like a per-episode diarization label.

    Upstream NER / speaker-link sometimes leaves diarization output
    (``SPEAKER_00``, ``SPEAKER_18``) un-resolved to a real Person. The
    pipeline still slugs them as ``person:speaker-NN`` and puts them in
    the Person table. Each episode's ``SPEAKER_NN`` is independent —
    ``SPEAKER_00`` in episode A has nothing to do with ``SPEAKER_00`` in
    episode B — so corpus-scope enrichers that aggregate across episodes
    must drop them or they over-count the same label's cross-episode
    coincidence as a real co-occurrence / co-grounding.
    """
    if person_id and _SPEAKER_PLACEHOLDER_PATTERN.match(person_id):
        return True
    # ROLE placeholders (#2059): `person:speaker-{ep}-host` and the legacy global `person:host`.
    # The regex above requires trailing DIGITS, so it matched neither — and this predicate is
    # consulted in twelve modules, so the gap would have surfaced one followable "Host" person
    # per episode, strictly worse than the single phantom it replaced. The rule lives in
    # graph_id_utils beside the id BUILDER and the label set, so filter and builder cannot drift.
    if is_scoped_placeholder_person_id(person_id):
        return True
    if name and _SPEAKER_PLACEHOLDER_PATTERN.match(name):
        return True
    # A raw role word as the display NAME, for artifacts whose id was minted before #2059.
    if name and is_bare_speaker_label(name):
        return True
    return False


#: Words dropped when canonicalising a TOPIC label (#1933). Prepositions and articles are what
#: split one concept across variants — ``ai in education`` / ``ai education`` / ``ai and
#: education`` are one topic written three ways, and as separate ids they can never co-occur.
_TOPIC_STOPWORDS = frozenset({"the", "a", "an", "of", "and", "in", "for", "to", "on", "with"})

#: ``-``, ``_`` and ``/`` are WORD SEPARATORS in a topic label, not punctuation to strip. Treating
#: them as punctuation is what made an earlier measurement of this conclude only 0.8% of topics
#: collapse: ``open-source ai models`` became ``opensourceaimodels`` and never matched
#: ``open source ai models`` — two 16-episode topics, one hyphen apart (#1933).
_TOPIC_WORD_SEPARATORS = re.compile(r"[-_/]+")
_TOPIC_NON_WORD = re.compile(r"[^a-z0-9\s]+")


def _crude_singular(word: str) -> str:
    """Enough singularisation for topic labels; deliberately not a stemmer.

    ``creator economies``/``creator economy`` and ``dark factories``/``dark factory`` are the same
    topic. A real stemmer would over-merge (``policy``/``police``), which is worse here than
    missing a plural.
    """
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("ses"):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def canonical_topic_slug(label: str, max_len: int = 80) -> str:
    """Slug for a TOPIC label, canonicalised so spelling variants share one id (#1933).

    Lowercase; ``-_/`` become word separators; articles/prepositions dropped; crude
    singularisation; remaining tokens sorted. Two labels that mean the same thing collapse to the
    same slug, so they co-occur instead of splitting the concept's frequency across variants.

    Measured on the 2,618-label prod topic set: 50 families / 109 labels / 229 episodes of
    frequency currently split. Merging them raised pairs seen in >=3 episodes from 1 to 8.

    Sorting tokens is the aggressive part, and it is deliberate: it is what merges
    ``us-china ai competition`` with ``china-us ai competition`` and ``strait of hormuz
    disruption`` with ``hormuz strait disruption``.

    KNOWN false positives, reviewed across all 50 families on 2026-09-06 — both caused by
    dropping the preposition, which is the SAME mechanism that correctly merges ``ai in
    education`` with ``ai education``:

    * ``ai investment`` vs ``ai in investment`` — investing in AI vs using AI for investing;
    * ``ai scientist agents`` vs ``ai agents for scientists`` — agents that ARE scientists vs
      agents serving scientists.

    Both are 1+1 episodes. 229 episodes correctly merged against ~4 incorrectly is the trade, and
    it is accepted knowingly rather than unnoticed.

    Only the ID is canonicalised. The DISPLAY label is untouched — a reader still sees
    ``ai in education``, not ``ai education``.

    A label on the reviewed exceptions list (:data:`TOPIC_MINT_EXCEPTIONS`, CADR-003 decision 2)
    keeps its plain slug, so it never collapses onto a different concept whose words sort the
    same ("machine learning" vs "learning machine").
    """
    if slugify_label(label) in TOPIC_MINT_EXCEPTIONS:
        return slugify_label(label, max_len=max_len)
    return _sorted_topic_slug(label, max_len=max_len)


def _fold_accents(text: str) -> str:
    """NFKD with the combining marks dropped: ``schrödinger`` is ``schrodinger``."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def _sorted_topic_slug(label: str, max_len: int = 80) -> str:
    """:func:`canonical_topic_slug` without the exceptions list: the word-sorted slug."""
    base = (label or "").strip()
    if not base:
        return "topic"
    # Folded before the word split (mint 3): unfolded, the split cut a word at its accent.
    text = _TOPIC_WORD_SEPARATORS.sub(" ", _fold_accents(base).lower())
    text = _TOPIC_NON_WORD.sub(" ", text)
    tokens = [_crude_singular(w) for w in text.split() if w and w not in _TOPIC_STOPWORDS]
    if not tokens:
        # A label that is ENTIRELY stopwords ("the a of") has no concept in it. Fall back to the
        # plain slug rather than returning the shared "topic" bucket, which would merge every
        # such label into one id.
        return slugify_label(base, max_len=max_len)
    return slugify_label(" ".join(sorted(tokens)), max_len=max_len)


def _scoped_speaker_person_id(label: str, episode_id: str) -> str:
    """Episode-scoped person id for an unnamed voice: ``person:speaker-{ep}-{n|role}``.

    Keyed on (episode, label) so ``SPEAKER_00`` in two different episodes — which may be two
    different people — never collapses into one phantom cross-episode person (#1b). Stays
    recognisable as a placeholder (``person:speaker-...``) for the corpus-scope drop filters.

    The discriminator is the NUMBER for a numbered label and the ROLE WORD for a role label
    (#2059). Deriving it from digits alone was correct while only ``SPEAKER_<n>`` reached here;
    once ``Host`` and ``Guest`` did, both stripped to no digits, fell back to ``0``, and produced
    the SAME id — merging one episode's host and guest into a single person. That would have
    traded a cross-episode phantom for a within-episode one.
    """
    ep_slug = slugify_label(str(episode_id))
    digits = re.sub(r"\D", "", label)
    if _DETECTOR_DEFAULT_LABEL_RE.match(label):
        # Its own family: digits alone would give `unknown_guest_1` the id of `SPEAKER_1`. Still a
        # placeholder by shape (`person:speaker-...` ending in a digit).
        discriminator = f"unknown-guest-{digits}"
    else:
        discriminator = digits if digits else (slugify_label(label) or "0")
    return f"person:speaker-{ep_slug}-{discriminator}"


def slugify_label(label: str, max_len: int = 80) -> str:
    """Lowercase filesystem-safe slug from a human label (CIL slugify + KG max length).

    Empty or unslugifiable labels return ``topic`` so topic dedupe in GI/KG stays safe.
    """
    base = (label or "").strip()
    if not base:
        return "topic"
    try:
        s = canonical_slugify(_fold_accents(base))
    except ValueError:
        return "topic"
    if max_len and len(s) > max_len:
        s = s[:max_len]
    return s


def episode_node_id(episode_id: str) -> str:
    """Episode anchor node id (shared by GI and KG)."""
    return f"episode:{episode_id}"


def topic_node_id_from_slug(slug: str) -> str:
    """Topic node id from an already-normalized slug."""
    return f"topic:{slug}"


def topic_node_id(label: str) -> str:
    """A topic label's node id, the one mint GI and KG both call (CADR-003 decisions 1 and 9).

    Minted from the whole label, stripped and never capped: GI's behaviour. KG capped the label at
    500 characters before minting, and a word sorted to the front from past the cap would then
    give KG a different id from GI's.
    """
    return topic_node_id_from_slug(canonical_topic_slug(label))


#: The topic mint's version (CADR-003 decision 9). CADR-003 has every rows build and index build
#: record it; none does yet (2026-12-02): nothing reads this but the golden test. 1 was #1933's
#: word-sorted slug; 2 adds :data:`TOPIC_MINT_EXCEPTIONS`; 3 folds accents before the word split.
#: Changing the mint, its stopwords, its singulariser, its ``max_len`` or the
#: exceptions list is a corpus re-id, run through the record framework, and raises this.
TOPIC_MINT_VERSION = 3


def load_topic_mint_exceptions(labels: Iterable[str]) -> FrozenSet[str]:
    """The exceptions list's keys: each entry's plain slug, ``slugify_label(label)``.

    Refuses an entry whose plain slug is its sorted slug: it would mint the shared id anyway and
    separate nothing, so the other side of its pair is the entry (CADR-003 decision 2).
    """
    keys = set()
    for label in labels:
        plain = slugify_label(label)
        if not str(label or "").strip() or plain == _sorted_topic_slug(label):
            raise ValueError(
                f"topic mint exception {label!r}: its plain slug {plain!r} is its sorted slug, "
                "so it separates nothing; enter the other label of its pair"
            )
        keys.add(plain)
    return frozenset(keys)


#: Labels that mint their plain slug, one side of each topic pair the CADR-003 evidence review
#: judged two concepts (Common ``docs/wip/cadr003/topic_pair_verdicts.json``). An entry is added
#: or removed only from a review of the pair's evidence, as a corpus change.
TOPIC_MINT_EXCEPTIONS = load_topic_mint_exceptions(
    (
        "ai for development",
        "ai in intelligence",
        "ai ethics in governance",
        "strategy alignment",
        "integration infrastructure",
        "risk infrastructure",
        "leadership for resilience",
        "legacy of control",
        "technology and integration",
        "infrastructure adaptation",
        "machine learning",
        "resilience in storytelling",
    )
)


def entity_node_id(entity_kind: str, name: str, episode_id: Optional[str] = None) -> str:
    """KG entity node id: ``person:{slug}``, ``org:{slug}`` or ``object:{slug}``.

    When ``episode_id`` is given and ``name`` is a bare diarization label (``SPEAKER_03``), the
    person id is episode-scoped so the same anonymous label in different episodes never merges
    into one phantom person (#1b). Real names and orgs keep their global slug id.
    """
    # `object` is the catch-all kind (#2057). This function used to read
    # `... else "person"`, so an entity typed anything other than person/organization was given a
    # PERSON id — the id-level twin of the extraction bug, and the reason a battle could occupy a
    # person node. Unknown now lands on `object:`, never on `person:`.
    ek = entity_kind if entity_kind in ("person", "organization", "object") else "object"
    base = (name or "").strip()
    if ek == "person":
        # Normalise HERE so every writer agrees on the id, whatever decoration it was handed.
        base = person_identity_name(base) or base
    if episode_id and ek == "person" and is_bare_speaker_label(base):
        return _scoped_speaker_person_id(base, episode_id)
    slug = slugify_label(base) if base else "unknown"
    if ek == "organization":
        return f"org:{slug}"
    if ek == "object":
        return f"object:{slug}"
    return f"person:{slug}"


def person_node_id(display_name: str, episode_id: Optional[str] = None) -> str:
    """GIL person node id from a diarization / display name.

    Real names → global ``person:{slug}`` (a recurring named person is one node across episodes).
    A bare diarization label (``SPEAKER_00``) the roster never resolved is episode-scoped when
    ``episode_id`` is supplied (``person:speaker-{ep}-{n}``) so anonymous voices don't merge
    across episodes (#1b).
    """
    base = (display_name or "").strip()
    if not base:
        return "person:unknown"
    if episode_id and is_bare_speaker_label(base):
        return _scoped_speaker_person_id(base, episode_id)
    # The id drops a leading title, exactly as `person_id` / `entity_node_id` do: this was the one
    # minting path that slugified the display name raw, so the GI speaker path wrote
    # person:professor-hannah-fry beside the KG's person:hannah-fry for the same person (prod
    # verify 0010/0017 after the 2026-10-03 deepen runs, Google DeepMind and StarTalk).
    base = person_identity_name(base) or base
    try:
        slug = canonical_slugify(base)
    except ValueError:
        return "person:unknown"
    return f"person:{slug}"


def gil_insight_node_id(episode_id: str, index: int, insight_text: str) -> str:
    """Opaque insight id (stable for fixed episode, index, and text prefix)."""
    text_key = (insight_text or "").strip()[:2000]
    payload = f"{episode_id}\0{index}\0{text_key}".encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()[:16]
    return f"insight:{h}"


def gil_quote_node_id(
    episode_id: str,
    quote_index: int,
    quote_text: str,
    char_start: Any,
    char_end: Any,
) -> str:
    """Opaque quote id (stable for fixed episode, index, span, and text prefix)."""
    text_key = (quote_text or "").strip()[:2000]
    payload = f"{episode_id}\0{quote_index}\0{text_key}\0{char_start}\0{char_end}".encode("utf-8")
    h = hashlib.sha256(payload).hexdigest()[:16]
    return f"quote:{h}"


def is_person_or_org_node(node_type: Any) -> bool:
    """True for both legacy ``Entity`` and v2.0 ``Person`` / ``Organization`` (RFC-097)."""
    return isinstance(node_type, str) and node_type in PERSON_ORG_NODE_TYPES


def normalized_entity_kind_from_node(node: Dict[str, Any]) -> str:
    """Return ``"person"`` | ``"organization"`` | ``"object"`` regardless of artifact shape.

    v1.x: ``Entity`` node with ``properties.kind`` = ``"person"`` / ``"org"`` (v1.2)
    or ``properties.entity_kind`` = ``"person"`` / ``"organization"`` (legacy).
    v2.0 (RFC-097): ``Person`` or ``Organization`` node (kind encoded in node type).
    v2.1 (#2057): ``Object`` — a named thing that is neither.

    The ``Object`` branch is not cosmetic. Without it an Object node fell through to the
    ``"person"`` tail below, and because ``Object`` was simultaneously added to
    :data:`PERSON_ORG_NODE_TYPES`, the GI relational-edge pass picked Objects up and wrote
    ``{"id": "object:...", "type": "Person"}`` into ``gi.json`` — a node type that file's schema
    does not define. The Norman Conquest would have been re-materialised as a person one layer
    down from the fix that stopped calling it one.
    """
    nt = node.get("type") if isinstance(node, dict) else None
    if nt == "Person":
        return "person"
    if nt == "Organization":
        return "organization"
    if nt == "Object":
        return "object"
    props = node.get("properties") if isinstance(node, dict) else None
    if not isinstance(props, dict):
        return "person"
    raw = props.get("kind")
    if raw == "org":
        return "organization"
    if raw == "person":
        return "person"
    raw_ek = props.get("entity_kind")
    if raw_ek == "organization":
        return "organization"
    if raw_ek == "person":
        return "person"
    return "person"


def strip_layer_prefixes(raw_id: str) -> str:
    """A graph node id without the viewer's layer prefix (``g:`` GI, ``k:`` / ``kg:`` KG)."""
    s = str(raw_id).strip()
    if s.startswith("g:"):
        s = s[2:]
    if s.startswith("k:") and not s.startswith("kg:"):
        s = s[2:]
    if s.startswith("kg:"):
        s = s[3:]
    return s
