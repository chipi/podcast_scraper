"""A complete KG reply with a ``\\'`` escape is read, and a KG with nothing extracted says so.

Rehearsal 2026-12-20 (backlog item 41, rehearsal item 8201): two KG replies ended with
finish_reason "stop" and failed json.loads twice on ``Invalid \\escape``. Each had a JSON string
holding a quoted phrase written as ``'Com\\'è?'``: ``\\'`` is not a JSON escape. The cut-reply
salvage (#193d) covers only finish_reason "length", so the item got no Topic or Entity nodes, and
the KG stage block still said "ok".

- the parser reads ``\\'`` inside a string as ``'`` and parses again; nothing else is repaired
  (an unquoted value, the other failure in the same log, stays unparsed);
- since batch 4 item 6.2 (operator's go, 2026-12-23) it reads every backslash inside a string that
  starts no JSON escape as text, through the shared reader (``utils.json_parsing``): prod lost a
  summary to TLA+'s ``\\in``, and KG replies have the same exposure;
- the KG stage block of an episode whose extraction produced nothing has status "empty".

Every reply here is synthetic, in the logged shape; no transcript text is copied.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from types import SimpleNamespace
from typing import Any, cast, Dict, Optional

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


def _two_topics(first: str, second: str) -> str:
    """Valid JSON, then each marker replaced by raw reply text (so escapes are as written)."""
    reply = json.dumps({"topics": [_topic(0, "FIRST"), _topic(1, "SECOND")], "entities": []})
    return reply.replace('"FIRST"', f'"{first}"').replace('"SECOND"', f'"{second}"')


def test_a_valid_reply_parses_as_today_and_counts_nothing():
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}

    parsed = _parse(_two_topics("a plain line", "another"), params=params)

    assert parsed is not None
    assert params[llm_extract.KG_OUTCOME_PARAM]["escapes_repaired"] == 0


def test_an_escaped_backslash_before_a_quote_survives_next_to_a_bad_escape():
    # Raw text: a literal backslash then a quote (valid), and a bad \' in the next string.
    parsed = _parse(_two_topics("C:\\\\'s root", "it\\'s here"))

    assert parsed is not None
    assert parsed["topics"][0]["description"] == "C:\\'s root"
    assert parsed["topics"][1]["description"] == "it's here"


def test_an_escaped_backslash_then_a_bad_escape_is_read_as_both():
    # Raw text \\\' : an escaped backslash, then a bad \' escape.
    parsed = _parse(_two_topics("x\\\\\\'y", "plain"))

    assert parsed is not None
    assert parsed["topics"][0]["description"] == "x\\'y"


def test_a_backslash_quote_outside_a_string_is_left_alone(caplog):
    reply = _two_topics("it\\'s here", "plain").replace(', "entities"', ", \\'x\\' \"entities\"")

    with caplog.at_level(logging.WARNING, logger=llm_extract.__name__):
        assert _parse(reply) is None

    # K3 reads this count: only the one escape inside a string is read, not the two outside.
    assert "after the escape repair (1 backslash(es) read as text)" in caplog.text


def test_a_reply_failing_before_its_bad_escape_is_not_repaired(caplog):
    reply = _two_topics("plain", "it\\'s here").replace('"topics": [', '"topics": [,', 1)

    with caplog.at_level(logging.WARNING, logger=llm_extract.__name__):
        assert _parse(reply) is None

    # K2 and K3 count repair lines; a reply json stopped on another error is not one.
    assert "escape repair" not in caplog.text
    assert "start no JSON escape" not in caplog.text


@pytest.mark.parametrize("escape", ["\\d", "\\_", "\\in", "/\\", "\\A", "\\user"])
def test_other_invalid_escapes_are_read_as_text(escape, caplog):
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}

    with caplog.at_level(logging.WARNING, logger=llm_extract.__name__):
        parsed = _parse(_two_topics(f"a {escape} b", "plain"), params=params)

    assert parsed is not None
    assert parsed["topics"][0]["description"] == f"a {escape} b"
    assert params[llm_extract.KG_OUTCOME_PARAM]["escapes_repaired"] == 1
    assert "reply held 1 backslash(es) inside strings that start no JSON escape" in caplog.text


def test_a_tla_description_is_read():
    # The prod summary's shape, in a KG reply: TLA+ operators written with one backslash.
    parsed = _parse(_two_topics("x \\in S and P /\\ Q", "\\A x : P(x)"))

    assert parsed is not None
    assert [t["description"] for t in parsed["topics"]] == ["x \\in S and P /\\ Q", "\\A x : P(x)"]


def test_a_repair_that_still_fails_counts_nothing_and_logs_why(caplog):
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}
    reply = _two_topics("it\\'s here", "plain").replace('"entities": []', '"entities": [,]')

    with caplog.at_level(logging.WARNING, logger=llm_extract.__name__):
        assert _parse(reply, params=params) is None

    assert params[llm_extract.KG_OUTCOME_PARAM]["escapes_repaired"] == 0
    assert "after the escape repair" in caplog.text


@pytest.mark.parametrize(
    "wrap",
    [lambda r: f"```json\n{r}\n```", lambda r: f"Here is the graph:\n{r}"],
    ids=["fenced", "prose_prefixed"],
)
def test_a_wrapped_reply_with_a_bad_escape_is_read(wrap):
    parsed = _parse(wrap(_two_topics("it\\'s here", "plain")))

    assert parsed is not None
    assert parsed["topics"][0]["description"] == "it's here"


def test_a_reply_cut_at_its_budget_with_a_bad_escape_is_salvaged():
    reply = _reply_with_bad_escape()
    cut = reply[: reply.index('"entities"') + len('"entities": [') + 20]
    params: Dict[str, Any] = {llm_extract.KG_OUTCOME_PARAM: {}}

    parsed = _parse(cut, finish="length", params=params)

    assert parsed is not None
    assert len(parsed["topics"]) == 4
    assert params[llm_extract.KG_OUTCOME_PARAM]["salvaged"] is True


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
        cfg=cast(Any, SimpleNamespace(run_id=None)),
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
        manifest: Dict[str, Any] = json.load(fh)
    return manifest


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


def test_the_stored_metadata_never_carries_extraction_failed():
    """The allowlist guard reads declared fields; this pins that the field stays off disk."""
    from datetime import datetime, timezone

    from podcast_scraper.workflow.metadata_generation import KnowledgeGraphMetadata

    meta = KnowledgeGraphMetadata(
        artifact_path="x.kg.json",
        node_count=0,
        edge_count=0,
        generated_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
        extraction_failed=True,
    )
    assert meta.extraction_failed is True
    assert "extraction_failed" not in json.loads(meta.model_dump_json(exclude_none=False))


def _write_twice(first: Any, second: Any) -> Dict[str, Any]:
    from podcast_scraper.workflow import metadata_generation as mg

    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "transcripts"))
    rel = "transcripts/0001 - X.txt"
    for kg_meta in (first, second):
        mg._write_downstream_manifest_blocks(
            output_dir=d,
            transcript_file_path=rel,
            feed_id="f",
            episode_id="e",
            cfg=cast(Any, SimpleNamespace(run_id=None)),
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
        manifest: Dict[str, Any] = json.load(fh)
    return manifest


def test_a_good_rerun_clears_the_flag_and_the_empty_status():
    failed = SimpleNamespace(
        node_count=3, edge_count=2, schema_version="3.0", extraction_failed=True
    )
    good = SimpleNamespace(
        node_count=41, edge_count=88, schema_version="3.0", extraction_failed=False
    )

    data = _write_twice(failed, good)

    assert "status" not in data["stages"]["kg"]
    assert "kg_extraction_failed" not in data.get("quality_flags", [])


def test_the_flag_is_in_the_vocabulary():
    assert "kg_extraction_failed" in pm.QUALITY_FLAGS


@pytest.mark.parametrize(
    ("model_version", "failed"),
    [("provider:extraction_failed", True), ("no_extractor", True), ("provider:some-model", False)],
)
def test_the_metadata_is_built_from_the_payload(model_version, failed):
    from podcast_scraper.workflow import metadata_generation as mg

    builder = getattr(mg, "_kg_metadata_from_payload", None)
    if builder is None:
        pytest.fail("metadata_generation._kg_metadata_from_payload does not exist yet")
    payload = {"extraction": {"model_version": model_version}, "nodes": [{}], "edges": []}

    meta = builder(payload, kg_path="/out/k.kg.json", output_dir="/out")

    assert meta.extraction_failed is failed
    assert meta.node_count == 1
