"""Replies for a mocked ``render_prompt`` in a provider's summarize test.

A summarize call renders the provider's system and user prompts and, since #2797, the bullet-count
rule (``summarization.bullet_rule``) that the user prompt carries. A plain list of replies runs out
on that third render. :func:`prompt_replies` gives the provider's own prompts the test's replies,
in order, and renders the rule for real.
"""

from __future__ import annotations

from typing import Any, Callable

from podcast_scraper.prompts import store
from podcast_scraper.summarization.bullet_rule import BULLET_RULE_PROMPT

_RENDER = store.render_prompt


def prompt_replies(*replies: str) -> Callable[..., str]:
    """A ``side_effect`` for a patched ``render_prompt``: the replies in order, the rule real."""
    left = list(replies)

    def render(name: str, **params: Any) -> str:
        if name == BULLET_RULE_PROMPT:
            return _RENDER(name, **params)
        return left.pop(0)

    return render
