#!/usr/bin/env python3
"""Rewrite the fixture corpora's KG 2.x files as KG 3.0, in the current writer's shape (2026-11-29).

Prod's KG files are all 3.0 since migration 0051, and their MENTIONS all run from the entity to the
item (database and ingestion's census, harness-20261128: 0 the other way). The importer read the
fixtures' older shapes through two branches (the v3 adapter and the item-to-entity MENTIONS swap,
``db/importers/corpus_kg.py``); the fixtures were the only older shape left, so they are rewritten
and the branches go.

Each ``*.kg.json`` under the corpora given becomes ``kg.v3_file.to_v3_file`` of itself (0051's
conversion, with the episode's language from its metadata and no publisher registry, so no
``PUBLISHED_BY`` is added), and then:

- every MENTIONS from the ``ContentItem`` to an entity is reversed, as ``kg/pipeline.py`` writes
  it; a MENTIONS edge between any other pair of node types stops the run, naming the file and the
  edge;
- a Topic node with no ``slug`` gets its label's plain slug (``graph_id_utils.slugify_label``), as
  ``kg/pipeline.py`` writes it: since CADR-003 the id is word-sorted, so its tail is not the slug.
  A node with no label takes the id's tail; a Topic id without the ``topic:`` prefix stops the run;
- the builder's ``topic_source: "extracted"`` marker leaves the KG, which v3 does not let carry it.
  The split it recorded, model-extracted topics against the authored ground truth, is written to
  ``<corpus>/ground_truth/extracted_topics.json`` (each KG file's path without ``.kg.json``, to
  its extracted topic ids), the file ``build_app_validation_corpus.py`` now writes.

Every result validates strictly against ``kg.v3.schema.json`` before anything is written.

Usage::

    .venv/bin/python scripts/tools/rewrite_fixture_kg_v3.py CORPUS...          # dry run, counts
    .venv/bin/python scripts/tools/rewrite_fixture_kg_v3.py --apply CORPUS...  # rewrites the files

Idempotent: a second ``--apply`` changes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from podcast_scraper.db.importers.corpus_kg import ENTITY_NODES
from podcast_scraper.graph_id_utils import slugify_label
from podcast_scraper.kg.schema import validate_artifact
from podcast_scraper.kg.v3_file import to_v3_file
from podcast_scraper.upgrade.file_rewrite import dump_json
from podcast_scraper.upgrade.migrations.m0051_kg_3_0 import _language

ITEM_NODES = frozenset({"ContentItem", "Episode"})
TOPIC_PREFIX = "topic:"
#: The authored-versus-extracted split, relative to the corpus root.
EXTRACTED_TOPICS = Path("ground_truth") / "extracted_topics.json"


class Refused(Exception):
    pass


def _types(kg: Mapping[str, Any]) -> Dict[str, str]:
    return {str(n.get("id")): str(n.get("type")) for n in kg.get("nodes") or []}


def mentions(kg: Mapping[str, Any]) -> Dict[str, int]:
    """MENTIONS by direction: ``item_to_entity``, ``entity_to_item`` and ``other``."""
    types = _types(kg)
    out = {"item_to_entity": 0, "entity_to_item": 0, "other": 0}
    for edge in kg.get("edges") or []:
        if edge.get("type") != "MENTIONS":
            continue
        src, dst = types.get(str(edge.get("from"))), types.get(str(edge.get("to")))
        if src in ITEM_NODES and dst in ENTITY_NODES:
            out["item_to_entity"] += 1
        elif src in ENTITY_NODES and dst in ITEM_NODES:
            out["entity_to_item"] += 1
        else:
            out["other"] += 1
    return out


_FROM_METADATA = object()


def rewritten(
    kg: Mapping[str, Any], path: Path, *, language: Any = _FROM_METADATA
) -> Tuple[Dict[str, Any], List[str]]:
    """The file in the writer's shape, and its topics the builder marked extracted. ``language``
    is the episode's; by default it is read from the metadata beside ``path``, as 0051 reads it."""
    lang = _language(path) if language is _FROM_METADATA else language
    out = to_v3_file(kg, language=lang, registry=None)
    extracted: List[str] = []
    for node in out.get("nodes") or []:
        if node.get("type") != "Topic":
            continue
        node_id = str(node.get("id"))
        props = node.setdefault("properties", {})
        source = props.pop("topic_source", None)
        if source is not None:
            if source != "extracted":
                raise Refused(f"{path}: Topic {node_id} has topic_source {source!r}")
            extracted.append(node_id)
        if "slug" not in props:
            if not node_id.startswith(TOPIC_PREFIX) or len(node_id) == len(TOPIC_PREFIX):
                raise Refused(
                    f"{path}: Topic {node_id} has no slug and no topic: id to take it from"
                )
            label = str(props.get("label") or "").strip()
            props["slug"] = slugify_label(label) if label else node_id[len(TOPIC_PREFIX) :]
    types = _types(out)
    for edge in out.get("edges") or []:
        if edge.get("type") != "MENTIONS":
            continue
        src, dst = types.get(str(edge.get("from"))), types.get(str(edge.get("to")))
        if src == "ContentItem" and dst in ENTITY_NODES:
            edge["from"], edge["to"] = edge["to"], edge["from"]
        elif not (src in ENTITY_NODES and dst == "ContentItem"):
            raise Refused(
                f"{path}: MENTIONS {edge.get('from')} ({src}) -> {edge.get('to')} ({dst})"
            )
    validate_artifact(out, strict=True)
    return out, sorted(extracted)


def write_kg(path: Path, kg: Mapping[str, Any], language: Optional[str]) -> List[str]:
    """Write ``kg``, built in 2.x names, as the writer's KG 3.0 file at ``path`` (what the corpus
    builders call); returns its extracted topic ids for the corpus's split."""
    out, extracted = rewritten(kg, path, language=language)
    path.write_text(dump_json(out), encoding="utf-8")
    return extracted


def write_extracted_topics(corpus: Path, found: Mapping[str, List[str]]) -> None:
    """The corpus's ``ground_truth/extracted_topics.json``, one entry per KG file with any: a file
    with no extracted topic has no entry, as the rewrite above writes it."""
    path = corpus / EXTRACTED_TOPICS
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = {key: ids for key, ids in sorted(found.items()) if ids}
    path.write_text(dump_json(kept), encoding="utf-8")


def _extracted_file(corpus: Path, found: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """``found`` merged over what the corpus's split already says (a second run finds no marker)."""
    path = corpus / EXTRACTED_TOPICS
    have: Dict[str, List[str]] = (
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    )
    return dict(sorted({**have, **found}.items()))


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("corpora", nargs="+", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    for corpus in args.corpora:
        before = {"files": 0, "nodes": 0, "edges": 0}
        after = dict(before)
        dir_before = {"item_to_entity": 0, "entity_to_item": 0, "other": 0}
        dir_after = dict(dir_before)
        writes: Dict[Path, str] = {}
        found: Dict[str, List[str]] = {}
        for path in sorted(corpus.rglob("*.kg.json")):
            kg = json.loads(path.read_text(encoding="utf-8"))
            try:
                out, extracted = rewritten(kg, path)
            except Refused as exc:
                print(f"REFUSED {exc}", file=sys.stderr)
                return 1
            if extracted:
                found[path.relative_to(corpus).as_posix()[: -len(".kg.json")]] = extracted
            for counts, doc, dirs in ((before, kg, dir_before), (after, out, dir_after)):
                counts["files"] += 1
                counts["nodes"] += len(doc.get("nodes") or [])
                counts["edges"] += len(doc.get("edges") or [])
                for key, n in mentions(doc).items():
                    dirs[key] += n
            text = dump_json(out)
            if text != path.read_text(encoding="utf-8"):
                writes[path] = text
        changed = len(writes)
        if found:
            split = corpus / EXTRACTED_TOPICS
            text = dump_json(_extracted_file(corpus, found))
            if not split.is_file() or split.read_text(encoding="utf-8") != text:
                writes[split] = text
        print(
            f"{corpus}: files {before['files']}, changed {changed}; nodes {before['nodes']} -> "
            f"{after['nodes']}; edges {before['edges']} -> {after['edges']}; MENTIONS "
            f"item->entity {dir_before['item_to_entity']} -> {dir_after['item_to_entity']}, "
            f"entity->item {dir_before['entity_to_item']} -> {dir_after['entity_to_item']}, "
            f"other {dir_before['other']} -> {dir_after['other']}; extracted topics "
            f"{sum(len(v) for v in found.values())} in {len(found)} files"
        )
        if args.apply:
            for path, text in writes.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
