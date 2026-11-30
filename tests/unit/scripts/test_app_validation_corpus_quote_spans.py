"""A generated quote's span slices the transcript the corpus serves, and its text is verbatim.

The v3 corpus shipped 47 of 178 quotes whose ``char_start``/``char_end`` did not slice the served
transcript: two authored quotes kept a claim's wording over a stamped ``0..len`` span, and 45
translated-episode quotes kept offsets into the (shorter) ad-free body.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "build_app_validation_corpus.py"
_spec = importlib.util.spec_from_file_location("_bavc_spans", _SCRIPT)
assert _spec and _spec.loader
_bavc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bavc)

_SAID = (
    "This is the point. The way I see it, a portfolio is a system of correlated bets. "
    "A handful you understand deeply is more robust than a hundred you don't, because you can see."
)
_BODY = f"Nora: Welcome back.\nScott: {_SAID}"
_SEGS = [
    {"start": 1.0, "end": 2.0, "speaker_label": "Nora", "text": "Welcome back."},
    {"start": 3.0, "end": 9.0, "speaker_label": "Scott", "text": _SAID},
]


def test_authored_quote_differing_in_case_and_punctuation_is_the_transcript_substring() -> None:
    claim = (
        "A portfolio is a system of correlated bets; a handful you understand deeply is more "
        "robust than a hundred you don't."
    )
    anchor = _bavc.authored_quote_anchor(claim, _SEGS, _BODY, speaker="Scott")
    assert anchor is not None
    assert anchor["text"] == (
        "a portfolio is a system of correlated bets. A handful you understand deeply is more "
        "robust than a hundred you don't"
    )
    assert _BODY[anchor["char_start"] : anchor["char_end"]] == anchor["text"]


def test_authored_quote_found_verbatim_keeps_its_text() -> None:
    claim = "This is the point."
    anchor = _bavc.authored_quote_anchor(claim, _SEGS, _BODY, speaker="Scott")
    assert anchor is not None and "text" not in anchor
    assert _BODY[anchor["char_start"] : anchor["char_end"]] == claim


_REF = "transcripts/e.adfree.txt"


def _gi(text: str, start: int) -> dict:
    props = {
        "text": text,
        "char_start": start,
        "char_end": start + len(text),
        "transcript_ref": _REF,
    }
    return {"nodes": [{"id": "quote:q", "type": "Quote", "properties": props}]}


def test_anchor_quote_spans_moves_a_span_cut_from_a_shorter_body() -> None:
    gi = _gi("Welcome back.", 0)
    body = "Sponsor read. Nora: Welcome back."
    assert _bavc.anchor_quote_spans(gi, {_REF: body}) == 1
    p = gi["nodes"][0]["properties"]
    assert body[p["char_start"] : p["char_end"]] == "Welcome back."


def test_anchor_quote_spans_picks_the_occurrence_nearest_the_old_start() -> None:
    gi = _gi("Yes, see.", 300)
    body = "Yes, see. " + "x" * 30 + " Yes, see. " + "y" * 400 + " Yes, see."
    _bavc.anchor_quote_spans(gi, {_REF: body})
    assert gi["nodes"][0]["properties"]["char_start"] == body.rindex("Yes, see.")


def test_anchor_quote_spans_leaves_a_slicing_span_alone() -> None:
    gi = _gi("Welcome back.", 6)
    assert _bavc.anchor_quote_spans(gi, {_REF: "Nora: Welcome back."}) == 0


def test_anchor_quote_spans_refuses_text_that_is_not_in_the_body() -> None:
    with pytest.raises(ValueError, match="not in the transcript"):
        _bavc.anchor_quote_spans(_gi("never said", 0), {_REF: "Nora: Welcome back."})
