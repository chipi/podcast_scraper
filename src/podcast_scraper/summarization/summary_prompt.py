"""The episode summary prompt: one spec for every prompt that asks for a summary (#2818).

The summary is prose from its own spec, never derived from the bullets. ``summary_spec`` renders
the rules once; the staged summary call and the bundled prompts carry the same text, so there is
one way to make a summary. Prompt names are fixed here: no setting selects a summary prompt.
"""

from __future__ import annotations

from typing import Optional, Tuple

from ..prompts.store import render_prompt

SUMMARY_SPEC_PROMPT = "shared/summarization/summary_spec_v1"
SUMMARY_SYSTEM_PROMPT = "shared/summarization/summary_system_v1"
SUMMARY_USER_PROMPT = "shared/summarization/summary_v1"

#: ``short`` is matched to what readers were shown before #2818 (55 words at the median); ``long``
#: is the episode page's multi-paragraph form. Whether both ship is decided by the measure.
SUMMARY_FORMS = ("short", "long")


def summary_spec(form: str) -> str:
    """The summary rules for ``form``, as the text every summary prompt carries."""
    if form not in SUMMARY_FORMS:
        raise ValueError(f"unknown summary form {form!r}; expected one of {SUMMARY_FORMS}")
    return render_prompt(SUMMARY_SPEC_PROMPT, form=form).strip()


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
