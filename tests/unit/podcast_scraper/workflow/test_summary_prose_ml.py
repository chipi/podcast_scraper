"""The ML summarizers' prose is the episode summary, with no bullets (summary_prose D2, F6).

Record: ``docs/wip/changes/summary_prose.md``, the scenario table: ``transformers`` writes its
prose to ``summary``; ``summllama`` writes a paragraph-style reply to ``summary``; ML bullets:
none. Before this change the prose went through the bullet parser, came out "degraded", sat in
``raw_text``, and its sentences were stored as bullets.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from podcast_scraper import config
from podcast_scraper.providers.ml.summllama_provider import SummLlamaProvider
from podcast_scraper.workflow import metadata_generation as mg

pytestmark = pytest.mark.unit

PROSE = (
    "The guest explains why the ports moved north after the river silted up. The host asks "
    "what the crown did about it, and the guest says it taxed whatever was left behind."
)
TRANSCRIPT = "Host: Why did the ports move? Guest: The river silted up. " * 40


def _cfg(**fields: Any) -> config.Config:
    return config.Config.model_validate(
        {
            "rss_url": "https://example.com/feed.xml",
            "generate_summaries": True,
            "generate_metadata": True,
            **fields,
        }
    )


def _run(tmp_path: Path, provider_name: str, reply: str, **fields: Any) -> Any:
    (tmp_path / "ep.txt").write_text(TRANSCRIPT, encoding="utf-8")
    provider = SimpleNamespace(summarize=lambda **_: {"summary": reply})
    cfg = _cfg(summary_provider=provider_name, **fields)
    meta, _metrics = mg._generate_episode_summary(
        "ep.txt", str(tmp_path), cfg, 1, summary_provider=provider
    )
    return meta


@pytest.mark.parametrize("provider_name", ["transformers", "summllama"])
def test_ml_prose_is_the_summary_and_there_are_no_bullets(tmp_path, provider_name) -> None:
    meta = _run(tmp_path, provider_name, f"  {PROSE}\n")
    assert meta.summary == PROSE
    assert meta.bullets == []
    assert meta.raw_text is None
    assert meta.schema_status == "valid"


def test_an_ml_config_whose_reply_is_a_json_summary_parses_it_as_before(tmp_path) -> None:
    # A fallback vendor behind an ML primary answers in the bullets contract.
    reply = json.dumps({"title": "T", "bullets": ["The river silted up.", "The crown taxed it."]})
    meta = _run(tmp_path, "transformers", reply)
    assert meta.bullets == ["The river silted up.", "The crown taxed it."]
    assert meta.summary is None


def test_an_ml_config_whose_reply_is_a_cut_json_summary_is_not_stored_as_prose(tmp_path) -> None:
    # The bullet parser's repair reads it, as before; it is never the summary's prose.
    reply = '{"title": "T", "bullets": ["The river silted up.", "The crown taxed'
    meta = _run(tmp_path, "transformers", reply)
    assert meta.summary is None
    assert meta.bullets[0] == "The river silted up."


def test_an_llm_prose_reply_is_not_taken_as_an_ml_summary(tmp_path) -> None:
    # An LLM's plain prose goes to the bullet parser, not to the ML branch's prose-only summary.
    meta = _run(tmp_path, "vllm", PROSE, vllm_api_base="http://localhost:1/v1")
    assert meta.bullets != []


def test_bullets_are_optional_on_the_metadata() -> None:
    meta = mg.SummaryMetadata(generated_at=mg.utc_now(), summary=PROSE)
    assert meta.bullets == []


def test_summllama_writes_paragraphs_by_default() -> None:
    assert SummLlamaProvider(_cfg(summary_provider="summllama"))._style == "paragraph"


@pytest.mark.parametrize("step", ["repair", "reconcile"])
def test_the_entity_steps_write_their_text_to_the_summary(monkeypatch, step) -> None:
    corrected = PROSE.replace("guest", "Guest")
    if step == "repair":
        monkeypatch.setattr(mg, "_check_summary_faithfulness", lambda **_: (True, ["Crown"]))
        monkeypatch.setattr(mg, "_auto_repair_summary", lambda text, ents, nlp: corrected)
        monkeypatch.setattr(mg, "_reconcile_entities", lambda ents, text, nlp: (text, []))
    else:
        monkeypatch.setattr(mg, "_check_summary_faithfulness", lambda **_: (False, []))
        monkeypatch.setattr(mg, "_reconcile_entities", lambda ents, text, nlp: (corrected, ["x"]))
    meta = mg.SummaryMetadata(generated_at=mg.utc_now(), bullets=[], summary=PROSE)
    text, _ = mg._reconcile_entities_in_summary(
        cast(Any, SimpleNamespace(idx=1)),
        _cfg(summary_provider="transformers"),
        meta,
        meta.summary,
        None,
        ".",
        None,
        ["Host"],
        None,
        object(),
        None,
    )
    assert text == corrected
    assert meta.summary == corrected
    assert meta.bullets == [] and meta.raw_text is None
