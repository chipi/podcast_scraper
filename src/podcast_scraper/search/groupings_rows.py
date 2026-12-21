"""Themes and storylines from rows: what the search joins and the index build read from the
groupings files, from the published cluster build (``intents.clusters_of_kind``), in the shapes
the installed extension gives them from the files (:mod:`podcast_scraper.search.groupings`). No
corpus file is opened.

What differs from the files: a member's label is its ``shown_label`` (every member has one), and
a storyline's size is its member rows (a member whose topic the import did not find is not one).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from sqlalchemy.engine import Connection

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.search.groupings import IndexRow, STORYLINE_DOC_TYPE


def theme_map(themes: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, str]]:
    """``topic_id`` to its theme's ``graph_compound_parent_id``, ``canonical_label`` and
    ``cil_alias_target_topic_id`` (when the theme has an anchor); a later theme wins a topic, as
    in the file."""
    out: Dict[str, Dict[str, str]] = {}
    for c in themes:
        entry = {"graph_compound_parent_id": c["natural_id"], "canonical_label": c["label"]}
        if c.get("anchor"):
            entry["cil_alias_target_topic_id"] = c["anchor"]
        for m in c["members"]:
            out[m["topic_id"]] = dict(entry)
    return out


def cluster_members(conn: Connection, kinds: Sequence[str]) -> Dict[str, List[str]]:
    """Each published cluster of ``kinds`` (``theme``, ``storyline``) by natural id, to its
    members' topic ids."""
    from podcast_scraper.db.intents import clusters_of_kind

    return {
        c["natural_id"]: [m["topic_id"] for m in c["members"]]
        for kind in kinds
        # Themes and storylines are one answer for everyone (RFC-138 §4): the public view.
        for c in clusters_of_kind(conn, kind, viewer=Viewer.PUBLIC)
    }


def storyline_anchor(cluster: Mapping[str, Any]) -> Optional[str]:
    """The anchor the registry marked, else the member with the highest lift (tie: topic id asc),
    as the extension picks it from the file."""
    if cluster.get("anchor"):
        return str(cluster["anchor"])
    ranked = sorted(
        cluster["members"], key=lambda m: (-(m.get("lift_to_cluster") or 0.0), m["topic_id"])
    )
    return str(ranked[0]["topic_id"]) if ranked else None


def storyline_summary(cluster: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """``{id, label, size, anchor_topic_id}``; ``None`` for a storyline with no member to open."""
    anchor = storyline_anchor(cluster)
    if anchor is None:
        return None
    return {
        "id": cluster["natural_id"],
        "label": cluster["label"],
        "size": cluster["member_count"],
        "anchor_topic_id": anchor,
    }


def storyline_episode_ids(cluster: Mapping[str, Any]) -> "frozenset[str]":
    """The episodes the storyline's members appear in."""
    return frozenset(e for m in cluster["members"] for e in m.get("episode_ids") or [])


def storyline_index_rows(conn: Connection) -> List[IndexRow]:
    """One aux row per storyline of the published build: the label, its earlier names and its
    members' labels as the text, as the extension indexes the file."""
    from podcast_scraper.db.intents import clusters_of_kind

    rows: List[IndexRow] = []
    # One answer for everyone, the public view (RFC-138 §4).
    for c in clusters_of_kind(conn, "storyline", viewer=Viewer.PUBLIC):
        summary = storyline_summary(c)
        if summary is None:
            continue
        aliases = [str(a).strip() for a in c.get("aliases") or [] if str(a).strip()]
        labels = [str(m["label"]).strip() for m in c["members"] if str(m["label"] or "").strip()]
        text = " ".join([summary["label"], *aliases, *labels]).strip()
        if not text:
            continue
        rows.append(
            (
                f"storyline:{summary['id']}",
                text,
                {
                    "doc_type": STORYLINE_DOC_TYPE,
                    "episode_id": None,
                    "feed_id": None,
                    "publish_date": None,
                    "source_id": summary["id"],
                    "storyline_label": summary["label"],
                    "storyline_size": summary["size"],
                    "anchor_topic_id": summary["anchor_topic_id"],
                },
            )
        )
    return rows
