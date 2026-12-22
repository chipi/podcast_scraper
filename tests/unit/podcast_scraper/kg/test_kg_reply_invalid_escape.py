"""A complete KG reply with a ``\\'`` escape is read, and a KG with nothing extracted says so.

Rehearsal 2026-12-20 (backlog item 41, rehearsal item 8201): two KG replies ended with
finish_reason "stop" and failed json.loads twice on ``Invalid \\escape``. Each had a JSON string
holding a quoted phrase written as ``'Com\\'è?'``: ``\\'`` is not a JSON escape. The cut-reply
salvage (#193d) covers only finish_reason "length", so the item got no Topic or Entity nodes, and
the KG stage block still said "ok".

- the parser reads ``\\'`` inside a string as ``'`` and parses again; nothing else is repaired
  (an unquoted value, the other failure in the same log, stays unparsed);
- the KG stage block of an episode whose extraction produced nothing has status "empty".

Every reply here is synthetic, in the logged shape; no transcript text is copied.
"""

from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, Optional

import pytest

from podcast_scraper.kg import llm_extract
from podcast_scraper.workflow import processing_manifest as pm

pytestmark = pytest.mark.unit


def _topic(i: int, description: Optional[str] = None) -> Dict[str, str]:
    return {"label": f"Topic number {i}", "description": description or f"What was said on {i}."}


def _entity(i: int) -> Dict[str, str]:
    return {"name": f"Entity Corp {i}", "entity_kind": "organization", "description": f"Firm {i}."}


def _reply_with_bad_escape() -> str:
    """Valid JSON from json.dumps, then the one quoted phrase rewritten as the model wrote it."""
    marker = "QUOTED_PHRASE"
    topics = [_topic(i) for i in range(3)]
    topics.append(_topic(3, f"People ask {marker} to greet someone, a regional habit."))
    reply = json.dumps({"topics": topics, "entities": [_entity(i) for i in range(2)]}, indent=2)
    return reply.replace(marker, "'Com\\'è?'")


def _parse(raw: str, finish: Optional[str] = "stop", params: Optional[Dict[str, Any]] = None):
    return llm_extract.parse_kg_reply(
        raw, finish_reason=finish, provider="vllm", max_topics=10, max_entities=15, params=params
    )


def test_the_logged_shape_fails_json_today():
    with pytest.raises(json.JSONDecodeError, match="Invalid \\\\escape"):
        json.loads(_reply_with_bad_escape())


def test_a_complete_reply_with_a_backslash_quote_is_read():
    parsed = _parse(_reply_with_bad_escape())

    assert parsed is not None
    assert [t["label"] for t in parsed["topics"]] == [f"Topic number {i}" for i in range(4)]
    assert [e["name"] for e in parsed["entities"]] == ["Entity Corp 0", "Entity Corp 1"]
    assert "'Com'è?'" in parsed["topics"][3]["description"]


def test_the_outcome_says_the_escape_was_repaired():
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}
    _parse(_reply_with_bad_escape(), params=params)

    outcome = params[llm_extract.KG_OUTCOME_PARAM]
    assert outcome["escapes_repaired"] == 1
    assert outcome["salvaged"] is False


def test_a_valid_reply_with_an_escaped_backslash_before_a_quote_is_unchanged():
    description = "A path written C:\\'s root, as said."
    reply = json.dumps({"topics": [_topic(0, description)], "entities": []})
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}

    parsed = _parse(reply, params=params)

    assert parsed is not None
    assert parsed["topics"][0]["description"] == description
    assert params[llm_extract.KG_OUTCOME_PARAM].get("escapes_repaired", 0) == 0


def test_a_backslash_quote_outside_a_string_is_not_repaired():
    reply = json.dumps({"topics": [_topic(0)], "entities": []}).replace('"topics"', "\\'topics\\'")

    assert _parse(reply) is None


def test_an_unquoted_value_stays_unparsed():
    reply = json.dumps({"topics": [_topic(0, "XVALUE")], "entities": []})
    reply = reply.replace('"XVALUE"', "A festival held every year")

    assert _parse(reply) is None


def _write_kg_block(kg_meta: Any) -> Dict[str, Any]:
    from podcast_scraper.workflow import metadata_generation as mg

    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "transcripts"))
    rel = "transcripts/0001 - X.txt"
    mg._write_downstream_manifest_blocks(
        output_dir=d,
        transcript_file_path=rel,
        feed_id="f",
        episode_id="e",
        cfg=SimpleNamespace(run_id=None),
        summary_metadata=None,
        summary_elapsed=None,
        summary_call_metrics=None,
        gi_meta=None,
        gi_elapsed=None,
        gi_cost=None,
        kg_meta=kg_meta,
        kg_elapsed=1.0,
        kg_cost=0.0,
    )
    with open(pm.manifest_path(d, rel), encoding="utf-8") as fh:
        return json.load(fh)


def test_a_kg_with_nothing_extracted_is_empty_not_ok():
    data = _write_kg_block(
        SimpleNamespace(node_count=3, edge_count=2, schema_version="3.0", extraction_failed=True)
    )

    assert data["stages"]["kg"]["status"] == "empty"
    assert "kg_extraction_failed" in data["quality_flags"]


def test_an_extracted_kg_keeps_no_status():
    data = _write_kg_block(
        SimpleNamespace(node_count=41, edge_count=88, schema_version="3.0", extraction_failed=False)
    )

    assert "status" not in data["stages"]["kg"]
    assert "kg_extraction_failed" not in data.get("quality_flags", [])


def test_the_metadata_records_a_failed_extraction():
    from podcast_scraper.workflow.metadata_generation import KnowledgeGraphMetadata

    fields = KnowledgeGraphMetadata.model_fields
    assert "extraction_failed" in fields
    assert fields["extraction_failed"].default is False
