"""A show's English name, description and category: ``feeds/<feed>/show.translation.json`` (#2776).

The app is English (the operator, 2026-12-10; D-42 amended), so a non-English show is served under
an English name, description and category, the source kept beside each. They are translated once
per feed per run, before the episodes, into this one file (one writer, so concurrent episodes
cannot give a show two names); the import reads it into the ``sources`` row.

Each English text carries the sha256 of the source it was made from (``source_sha256``: the same
stripped string the rows store, ``corpus_catalog._feed_display_title`` / ``_feed_description`` /
``_feed_category`` of the metadata ``feed`` block). :func:`english_of` is the reader's rule: the
English is used only for the source it was made from, so a feed that changed its text is served
in the source until the next run translates it again.

Not ``show.json``: that is a derived, never-raising, backfillable sidecar
(``workflow/show_metadata.py``) and holds no model output.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional

SHOW_TRANSLATION_FILENAME = "show.translation.json"
SHOW_TRANSLATION_VERSION = "1.0"
#: The three show texts, each written as ``<field>_en`` and ``<field>_source_sha256``.
SHOW_FIELDS = ("title", "description", "category")
#: ``category_how``: the English is one of Apple's category names, or the source mapped to none
#: and this is its translation (the operator, 2026-12-10, §8 item 3).
CATEGORY_APPLE = "apple"
CATEGORY_TRANSLATED = "translated"

#: Apple Podcasts' categories and subcategories as a feed's ``itunes:category text`` spells them
#: (podcasters.apple.com/support/1691-apple-podcasts-categories, read 2026-12-11). Apple's page
#: labels two Sports subcategories "American Football" and "Football (Soccer)"; a feed's tag
#: carries "Football" and "Soccer".
APPLE_CATEGORIES: tuple[str, ...] = (
    "Arts",
    "Books",
    "Design",
    "Fashion & Beauty",
    "Food",
    "Performing Arts",
    "Visual Arts",
    "Business",
    "Careers",
    "Entrepreneurship",
    "Investing",
    "Management",
    "Marketing",
    "Non-Profit",
    "Comedy",
    "Comedy Interviews",
    "Improv",
    "Stand-Up",
    "Education",
    "Courses",
    "How To",
    "Language Learning",
    "Self-Improvement",
    "Fiction",
    "Comedy Fiction",
    "Drama",
    "Science Fiction",
    "Government",
    "History",
    "Health & Fitness",
    "Alternative Health",
    "Fitness",
    "Medicine",
    "Mental Health",
    "Nutrition",
    "Sexuality",
    "Kids & Family",
    "Education for Kids",
    "Parenting",
    "Pets & Animals",
    "Stories for Kids",
    "Leisure",
    "Animation & Manga",
    "Automotive",
    "Aviation",
    "Crafts",
    "Games",
    "Hobbies",
    "Home & Garden",
    "Video Games",
    "Music",
    "Music Commentary",
    "Music History",
    "Music Interviews",
    "News",
    "Business News",
    "Daily News",
    "Entertainment News",
    "News Commentary",
    "Politics",
    "Sports News",
    "Tech News",
    "Religion & Spirituality",
    "Buddhism",
    "Christianity",
    "Hinduism",
    "Islam",
    "Judaism",
    "Religion",
    "Spirituality",
    "Science",
    "Astronomy",
    "Chemistry",
    "Earth Sciences",
    "Life Sciences",
    "Mathematics",
    "Natural Sciences",
    "Nature",
    "Physics",
    "Social Sciences",
    "Society & Culture",
    "Documentary",
    "Personal Journals",
    "Philosophy",
    "Places & Travel",
    "Relationships",
    "Sports",
    "Baseball",
    "Basketball",
    "Cricket",
    "Fantasy Sports",
    "Football",
    "Golf",
    "Hockey",
    "Rugby",
    "Running",
    "Soccer",
    "Swimming",
    "Tennis",
    "Volleyball",
    "Wilderness",
    "Wrestling",
    "Technology",
    "True Crime",
    "TV & Film",
    "After Shows",
    "Film History",
    "Film Interviews",
    "Film Reviews",
    "TV Reviews",
)


def _category_key(text: str) -> str:
    # "Society and Culture", "society & culture", "Society  &  Culture." name one category.
    words = re.sub(r"\band\b", "&", text.lower().strip().rstrip("."))
    return " ".join(words.replace("&", " & ").split())


_BY_KEY = {_category_key(name): name for name in APPLE_CATEGORIES}


def apple_category(text: Optional[str]) -> Optional[str]:
    """Apple's spelling of the category *text* names, or None when it names none."""
    if not isinstance(text, str) or not text.strip():
        return None
    return _BY_KEY.get(_category_key(text))


def source_sha256(text: Optional[str]) -> Optional[str]:
    """The sha256 of *text* as the rows store it (stripped), or None when there is no text."""
    if not isinstance(text, str) or not text.strip():
        return None
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def show_translation_path(feed_dir: str | Path) -> Path:
    """The path of the feed's ``show.translation.json``."""
    return Path(feed_dir) / SHOW_TRANSLATION_FILENAME


def load_show_translation(feed_dir: str | Path) -> Optional[dict[str, Any]]:
    """The feed's ``show.translation.json``, or None when it is absent or not a JSON object."""
    try:
        found = json.loads(show_translation_path(feed_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def english_of(
    field: str, source: Optional[str], doc: Optional[Mapping[str, Any]]
) -> Optional[str]:
    """The English for the show's *field* (``title``, ``description`` or ``category``) when *doc*
    holds one made from this *source*, else None (the source is served). An English text equal to
    the source is None too: there is nothing to put beside it."""
    if doc is None or field not in SHOW_FIELDS:
        return None
    english = doc.get(f"{field}_en")
    if not isinstance(english, str) or not english.strip():
        return None
    sha = source_sha256(source)
    if sha is None or doc.get(f"{field}_source_sha256") != sha:
        return None
    english = english.strip()
    return None if english == (source or "").strip() else english
