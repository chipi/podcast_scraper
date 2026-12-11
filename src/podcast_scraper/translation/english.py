"""An episode's English title and description in place of the source's, the source kept beside
(#2776): the app is English, the transcript the only place a listener chooses a language (the
operator, 2026-12-10).

One function, :func:`with_english`, for every way an episode is served: the rows import and the
nightly writer (``db.corpus_rows.item_row``), the files catalog (``server.corpus_catalog``) and
the files search index (``search.indexer``), so a surface is English whichever way it is built.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from podcast_scraper.translation.artifacts import translation_json_path

#: What an English description must carry unchanged from its source: links, addresses, handles.
_KEPT_VERBATIM = re.compile(r"https?://\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|@\w+")
_FINAL_PUNCTUATION = ".!?…"


def _str(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def english_title(source: str, english: Optional[str]) -> Optional[str]:
    """``english`` as the title, ending as the source does: the model adds a full stop the source
    never had (item 10: "Building Trails That Last.")."""
    english = (english or "").strip()
    if not english:
        return None
    if english[-1] == "." and source.rstrip()[-1:] not in _FINAL_PUNCTUATION:
        english = english[:-1].rstrip()
    return english or None


def keeps_verbatim(source: str, english: str) -> bool:
    """Whether every link, address and handle of ``source`` is in ``english`` unchanged."""
    return all(token.rstrip(".,;:)") in english for token in _KEPT_VERBATIM.findall(source))


def _made_from(translation: Mapping[str, Any], field: str, source: str) -> bool:
    """Whether the English of ``field`` was made from ``source``: its ``<field>_source_sha256`` is
    the source's, or the file states none."""
    from podcast_scraper.translation.show_texts import source_sha256

    stated = translation.get(f"{field}_source_sha256")
    return stated is None or stated == source_sha256(source)


def with_english(
    title: str, type_attrs: Mapping[str, Any], translation: Optional[Mapping[str, Any]]
) -> tuple[str, dict[str, Any]]:
    """An episode's served ``title`` and ``type_attrs`` with its English title and description in
    place of the source's, each source kept beside it (``title_original``,
    ``description_original``). ``translation`` is the episode's ``.translation.json`` (its
    ``item_sidecars`` row): ``title_en`` is kept whatever the body's outcome, as the title is
    translated apart from it; a description is used only when every link, address and handle
    survived. No translation, or an English text that is empty or the source's own, leaves that
    field as it is; so does one whose ``<field>_source_sha256`` names another source (the feed
    changed the text since the stage ran; a file from before the hashes has none). A row already
    made English gives itself back."""
    attrs = dict(type_attrs)
    found = translation or {}
    source_title = _str(attrs.get("title_original")) or title
    english = english_title(source_title, found.get("title_en"))
    if english and english != source_title and _made_from(found, "title", source_title):
        title, attrs["title_original"] = english, source_title
    source_text = _str(attrs.get("description_original")) or _str(attrs.get("description"))
    english_text = _str(found.get("description_en"))
    if not _made_from(found, "description", source_text or ""):
        english_text = None
    if source_text and english_text and english_text != source_text:
        if keeps_verbatim(source_text, english_text):
            attrs["description"], attrs["description_original"] = english_text, source_text
    return title, attrs


def with_show_english(
    title: Optional[str],
    category: Optional[str],
    type_attrs: Mapping[str, Any],
    show: Optional[Mapping[str, Any]],
) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
    """A show's served ``title``, ``category`` and ``type_attrs`` with the English of its name,
    description (``feed_description``) and category in place of the source's, each source kept
    beside it (``title_original``, ``feed_description_original``, ``category_original``).
    ``show`` is the feed's ``show.translation.json``; whether its English is used is
    :func:`show_texts.english_of`'s rule, the stage's own. Each field stands alone; a description
    is used only when every link, address and handle survived. A row already made English gives
    itself back."""
    from podcast_scraper.translation.show_texts import english_of

    attrs = dict(type_attrs)
    source_title = _str(attrs.get("title_original")) or title
    english = english_of("title", source_title, show)
    if english and source_title:
        title = english_title(source_title, english) or english
        attrs["title_original"] = source_title
    source_text = _str(attrs.get("feed_description_original")) or _str(
        attrs.get("feed_description")
    )
    english = english_of("description", source_text, show)
    if english and source_text and keeps_verbatim(source_text, english):
        attrs["feed_description"], attrs["feed_description_original"] = english, source_text
    source_category = _str(attrs.get("category_original")) or category
    english = english_of("category", source_category, show)
    if english:
        category, attrs["category_original"] = english, source_category
    return title, category, attrs


def show_translation(metadata_path: str | Path) -> Optional[dict[str, Any]]:
    """The feed's ``show.translation.json`` for the episode whose metadata is at
    ``metadata_path`` (``feeds/<feed>/run_<id>/metadata/…``), or None with no feed layout, no
    file, or a file that is not a JSON object."""
    from podcast_scraper.translation.show_texts import load_show_translation
    from podcast_scraper.workflow.show_metadata import feed_dir_for_run

    feed = feed_dir_for_run(Path(metadata_path).parent.parent)
    return None if feed is None else load_show_translation(feed)


def episode_translation(
    metadata_path: str | Path, doc: Mapping[str, Any]
) -> Optional[dict[str, Any]]:
    """Files mode: the episode's ``.translation.json`` beside the transcript its metadata names
    (``content.transcript_file_path``, relative to the run directory), or None when it names none
    or the file is absent or not a JSON object. An absolute (container) transcript path is read
    from the run directory by its name, as the files catalog reads transcripts."""
    content = doc.get("content")
    named = _str(content.get("transcript_file_path")) if isinstance(content, Mapping) else None
    if named is None:
        return None
    run = Path(metadata_path).parent.parent
    rel = named
    if os.path.isabs(named):
        rel = os.path.join("transcripts", os.path.basename(named))
    try:
        found = json.loads(Path(translation_json_path(rel, str(run))).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None
