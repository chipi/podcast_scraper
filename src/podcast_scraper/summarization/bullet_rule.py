"""How many bullets a summary asks for: one rule for every bullets prompt (#2797, #2818).

The count follows the episode's length as a soft guide, never a limit: the staged bullets prompt,
the bundled prompts and the megabundle all render ``bullet_rule`` from here, so every pipeline
mode asks the same way.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..prompts import store
from ..providers.common.token_budget import estimate_tokens

BULLET_RULE_PROMPT = "shared/summarization/bullet_rule_v1"

#: (tokens below which the guide applies, the guide) in ascending order; the last has no bound.
#: The evaluation's bands for #2797's option D, measured on the staged prompt.
BULLET_GUIDE_BANDS = ((3_000, 4), (25_000, 6), (None, 8))


def bullet_guide(transcript_tokens: int) -> int:
    """The number of bullets the prompt suggests for a transcript of this many tokens."""
    for below, n in BULLET_GUIDE_BANDS:
        if below is None or transcript_tokens < below:
            return n
    raise AssertionError("the last band has no bound")


def transcript_tokens(provider: Any, text: str, model: Optional[str] = None) -> int:
    """The transcript's token count by the provider's own tokenizer, else the pessimistic estimate.

    Most backends expose no tokenizer (``count_tokens`` absent or ``None``); there the estimate
    reads high, so an episode near a band's edge can get the next band's guide.
    """
    count = getattr(provider, "count_tokens", None)
    exact = count(text, model=model) if callable(count) else None
    return exact if exact is not None else estimate_tokens(text)


def bullet_rule(tokens: int) -> str:
    """The bullet-count rule as the list item every bullets prompt carries."""
    # Through the module, not a name bound at import: a caller's patch of the store is then the
    # rule's too, and only while it lasts.
    return store.render_prompt(BULLET_RULE_PROMPT, n=bullet_guide(tokens)).strip()


def bullet_template_params(tokens: int) -> Dict[str, str]:
    """The variable every bullets prompt renders its count rule from."""
    return {"bullet_rule": bullet_rule(tokens)}
