"""The episode summary prompt: one spec for every prompt that asks for a summary (#2818).

The summary is prose from its own spec, never derived from the bullets. ``summary_spec`` renders
the rules once; the staged summary call and the bundled prompts carry the same text, so there is
one way to make a summary. Prompt names are fixed here: no setting selects a summary prompt.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from ..prompts.store import render_prompt
from ..providers.common.summary_use_case import SummaryUseCase

SUMMARY_SPEC_PROMPT = "shared/summarization/summary_spec_v1"
SUMMARY_SYSTEM_PROMPT = "shared/summarization/summary_system_v1"
SUMMARY_USER_PROMPT = "shared/summarization/summary_v1"

#: The same prompts, named as a ``summarize`` use case resolves them: under each provider's prompt
#: folder, falling back to ``shared/``.
SUMMARY_SYSTEM_USE_CASE_PROMPT = "summarization/summary_system_v1"
SUMMARY_USER_USE_CASE_PROMPT = "summarization/summary_v1"

#: The field each form is stored in (record summary_prose, D1).
SUMMARY_FORM_FIELDS = {"short": "summary", "long": "summary_long"}

#: ``short`` is matched to what readers were shown before #2818 (55 words at the median); ``long``
#: is the episode page's multi-paragraph form. Whether both ship is decided by the measure.
SUMMARY_FORMS = ("short", "long")

#: The reply budget per form. 70 words is about 100 tokens and 650 about 900 in English; the rest is
#: room for languages that take more tokens a word, so a reply is never cut at its upper length.
SUMMARY_REPLY_TOKENS = {"short": 512, "long": 1536}


def summary_reply_tokens(form: str) -> int:
    """The max_tokens a summary call of ``form`` sends."""
    if form not in SUMMARY_FORMS:
        raise ValueError(f"unknown summary form {form!r}; expected one of {SUMMARY_FORMS}")
    return SUMMARY_REPLY_TOKENS[form]


def summary_spec(form: str) -> str:
    """The summary rules for ``form``, as the text every summary prompt carries."""
    if form not in SUMMARY_FORMS:
        raise ValueError(f"unknown summary form {form!r}; expected one of {SUMMARY_FORMS}")
    return render_prompt(SUMMARY_SPEC_PROMPT, form=form).strip()


def summary_template_params() -> Dict[str, str]:
    """The spec variables every bundled prompt renders its summary fields from.

    ``summary_long_spec`` is carried while the long summary is an arm of the measure; the bundles
    then answer both forms in their one call.
    """
    return {"summary_spec": summary_spec("short"), "summary_long_spec": summary_spec("long")}


def summary_prompts(form: str, *, transcript: str, title: Optional[str]) -> Tuple[str, str]:
    """The system and user prompts for a summary call of ``form``."""
    system = render_prompt(SUMMARY_SYSTEM_PROMPT).strip()
    user = render_prompt(
        SUMMARY_USER_PROMPT,
        transcript=transcript,
        title=title,
        summary_spec=summary_spec(form),
    ).strip()
    return system, user


def summary_use_case(form: str, *, transcript: str, title: Optional[str]) -> SummaryUseCase:
    """The staged path's summary call of ``form``, as a ``summarize`` use case: the same retries,
    cost rows and guardrails as the bullets call, the transcript clipped as the episode prompts
    are, and one retry when the reply is cut (record summary_prose, D2 and D4)."""
    return SummaryUseCase(
        system_prompt=SUMMARY_SYSTEM_USE_CASE_PROMPT,
        user_prompt=SUMMARY_USER_USE_CASE_PROMPT,
        stage="summarization",
        max_length=summary_reply_tokens(form),
        params={"transcript": transcript, "title": title, "summary_spec": summary_spec(form)},
        transcript_param="transcript",
        retry_when_cut=True,
    )
