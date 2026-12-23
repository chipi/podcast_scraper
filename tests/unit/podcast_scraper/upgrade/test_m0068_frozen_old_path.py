"""m0068's frozen copy of the old reply sanitiser, and the parser it was run before.

0068 recognises what bbafb89c0's ``sanitize_summary`` did to a stored reply, so the copy must stay
byte for byte what that commit held, and ``schemas/summary_schema.py`` (the old path's parse step,
not frozen) must stay what it was. A failure here is a deliberate re-check of the guard, not noise.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from pathlib import Path

import pytest

from podcast_scraper.schemas import summary_schema
from podcast_scraper.upgrade.migrations import m0068_summaries_from_stored_replies as m

pytestmark = [pytest.mark.unit]

_REPLY = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "summary"
    / "vllm_reply_mentions_transcript.txt"
).read_text(encoding="utf-8")

_FROZEN = {
    "POST_SUMMARY_SANITIZATION_PATTERNS": (
        "35884129b0652e3c024919678366acb78e4801a2c0f3dd34533a401cd8d99921"
    ),
    "sanitize_summary": "75b2e18baa627db9d0e6549c75071f641517c89f7bd78887659c6ad39698adbb",
}
# Moved for batch 3 item 30 (2026-12-12): its repairs run only where the guard refused the reply;
# over the 4,114 stored Langfuse replies, 0 that bbafb89c0's parser parsed parse differently.
# Moved for batch 4 item 6.2 (2026-12-23, operator's go), the stray-backslash read: over the same
# 4,114 replies, 0 differ in the parse, m0068's old and new summary, or the prose fields.
_PARSER_SHA256 = "8c987cd98f7a71a326a71b506b8fc1040fe9a28688e95bfd3bf22e6cbcc39bbe"


def _segment(source: str, name: str) -> str:
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node) or ""
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.get_source_segment(source, node) or ""
    raise AssertionError(f"{name} is not defined in the module")


@pytest.mark.parametrize("name", sorted(_FROZEN))
def test_the_frozen_definition_is_byte_for_byte_bbafb89c0s(name: str) -> None:
    segment = _segment(inspect.getsource(m), name)
    assert hashlib.sha256(segment.encode("utf-8")).hexdigest() == _FROZEN[name], (
        f"{name} no longer matches bbafb89c0's preprocessing/core.py; the frozen copy exists to "
        "recognise what that code produced, so a change to it is a re-check of 0068's guard"
    )


def test_the_old_paths_parse_step_is_unchanged() -> None:
    body = Path(summary_schema.__file__).read_bytes()
    assert hashlib.sha256(body).hexdigest() == _PARSER_SHA256, (
        "schemas/summary_schema.py changed since bbafb89c0; the guard calls it unfrozen, so this "
        "is a deliberate re-check of 0068's guard (re-derive the old path's output) before the "
        "hash here is moved"
    )


def test_the_old_path_reproduces_prods_cut_bullets_on_item_886s_reply() -> None:
    block = m.old_summary(_REPLY)
    assert [len(b) for b in block["bullets"]] == [12, 28, 3, 274, 219, 271, 232, 265]
    assert block["schema_status"] == "valid"
