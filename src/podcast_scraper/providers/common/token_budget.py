"""Fit a transcript to a token budget by COUNTING, not estimating (#2050).

Every context-overflow bug in this repo has the same shape: a budget expressed in tokens, a
transcript measured in characters, and a guessed conversion rate between them. The guess is always
wrong somewhere, because the rate depends on the content:

    tests/fixtures/transcripts/v2/*   4.44 chars/token   (prod's format, simple vocabulary)
    real corpus transcripts           at most 3.48       (a ceiling; see FALLBACK_CHARS_PER_TOKEN)

Sizing at the fixture rate "proves" a budget fits when production proves it does not — measured
2026-09-13, vLLM rejected the same 106,905-char prompt 508 times in 30 days, each time at a bound
of 30,721 input tokens against a 32,768 limit. Over by ONE token, deterministically, because the
conversion rate was fractionally optimistic.

A server that can tokenize ends the argument. vLLM exposes ``POST /tokenize``; ask it, clip to
what actually fits, and no constant can be wrong. The estimate survives only as the fallback for
backends with no tokenizer, and is deliberately pessimistic there.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from typing import Callable, Optional, Tuple

logger = logging.getLogger(__name__)

#: Fallback conversion rate when the backend cannot tokenize.
#:
#: 3.5 alone is NOT pessimistic enough: production's rejections bound the rate at 3.48 or below
#: (106,905 chars / 30,721 tokens, 508 rejections in 30 days), so sizing at 3.5 can land
#: fractionally over — which is precisely the one-token overflow this module exists to delete. The
#: margin below is what makes the fallback safe, so the two are always applied together via
#: :data:`FALLBACK_EFFECTIVE_CHARS_PER_TOKEN`.
#:
#: 3.48 is a ceiling derived from vLLM's echoed bound, not a measured rate. Measured, as evidence
#: only (2026-12-25): prod's tokenizer (Qwen3-30B-A3B-Instruct-2507, offline, no model call) over
#: 1,117 transcript bodies of more than 80,000 chars on the rebuild clone gave a minimum of 3.731
#: chars/token and a median of 4.36. The fallback stays pessimistic anyway: it serves providers
#: whose tokenizers were not measured.
FALLBACK_CHARS_PER_TOKEN = 3.5

#: Headroom on the fallback, matching ``CONTEXT_BUDGET_SAFETY_MARGIN``. Over-estimating costs a
#: little transcript; under-estimating costs the entire stage for that episode.
FALLBACK_SAFETY_MARGIN = 0.9

#: What the fallback actually sizes at. Strictly below the ceiling production's rejections give, by
#: design. "3.48" above is 106,905 chars over 30,721, and 30,721 is vLLM's own bound (limit -
#: max_tokens + 1, vLLM #42474), not a count: the prompt held at least that many, so 3.48 is a
#: ceiling (#192).
FALLBACK_EFFECTIVE_CHARS_PER_TOKEN = FALLBACK_CHARS_PER_TOKEN * FALLBACK_SAFETY_MARGIN

#: Tokens no count sees: the chat template around the counted contents, a stray special token.
#: Every window budget and every reply clamp leaves this much unspent (#192).
CONTEXT_MARGIN_TOKENS = 96


def estimate_tokens(text: str) -> int:
    """The pessimistic token count of *text* where nothing can count it."""
    return math.ceil(len(text or "") / FALLBACK_EFFECTIVE_CHARS_PER_TOKEN)


#: Exact counts a provider keeps, one per distinct (model, text). Bounded: a long-running process
#: budgets every transcript it ever sees, and nothing else would let one go (#193a review).
TOKEN_COUNT_CACHE_MAX = 4_096

TokenCountKey = Tuple[str, int, int]

# A lookup and its move_to_end are two steps: another thread could evict the key between them,
# and the KeyError would fail the stage (#193a review). Held for dict work only, never for I/O.
_TOKEN_COUNT_CACHE_LOCK = threading.Lock()


def new_token_count_cache() -> "OrderedDict[TokenCountKey, int]":
    """An empty least-recently-used token count cache."""
    return OrderedDict()


def cached_token_count(
    cache: "OrderedDict[TokenCountKey, int]", key: TokenCountKey
) -> Optional[int]:
    """The cached count for *key*, marking it recently used, or None."""
    with _TOKEN_COUNT_CACHE_LOCK:
        count = cache.get(key)
        if count is not None:
            cache.move_to_end(key)
        return count


def remember_token_count(
    cache: "OrderedDict[TokenCountKey, int]", key: TokenCountKey, count: int
) -> None:
    """Keep *count*, dropping the least recently used beyond ``TOKEN_COUNT_CACHE_MAX``."""
    with _TOKEN_COUNT_CACHE_LOCK:
        cache[key] = count
        cache.move_to_end(key)
        while len(cache) > TOKEN_COUNT_CACHE_MAX:
            cache.popitem(last=False)


#: How many measure-and-shrink rounds before giving up and taking the last safe clip. Convergence
#: is fast because chars->tokens is very nearly linear within one document; 4 is generous.
_MAX_ROUNDS = 4

#: Shrink slightly past the target each round so we converge from below rather than oscillating.
_UNDERSHOOT = 0.98


def fit_text_to_token_budget(
    text: str,
    max_tokens: int,
    count_tokens: Optional[Callable[[str], Optional[int]]] = None,
    *,
    label: str = "transcript",
) -> str:
    """Return the longest prefix of *text* that fits *max_tokens*, measured rather than assumed.

    ``count_tokens`` is the backend's tokenizer. When it is ``None`` — or returns ``None``, which
    is how a transient tokenizer failure is reported — this falls back to the pessimistic character
    estimate rather than sending an unmeasured prompt.

    ``max_tokens`` of 0 or less returns ``""``: the caller's reserves already exhaust the window,
    and an empty transcript is the honest answer, not a negative slice.
    """
    if max_tokens <= 0:
        return ""
    text = text or ""
    if not text:
        return text

    if count_tokens is None:
        return _estimate_clip(text, max_tokens)

    actual = count_tokens(text)
    if actual is None:
        logger.warning(
            "tokenizer unavailable while budgeting %s; falling back to the pessimistic "
            "%.2f chars/token estimate (#2050)",
            label,
            FALLBACK_EFFECTIVE_CHARS_PER_TOKEN,
        )
        return _estimate_clip(text, max_tokens)

    if actual <= max_tokens:
        return text

    clipped = text
    for _ in range(_MAX_ROUNDS):
        # chars->tokens is near-linear within a document, so scaling by the measured ratio lands
        # close on the first round; the undershoot keeps us approaching from the safe side.
        ratio = max_tokens / actual
        target = max(1, int(len(clipped) * ratio * _UNDERSHOOT))
        if target >= len(clipped):
            target = len(clipped) - 1
        clipped = clipped[:target]
        measured = count_tokens(clipped)
        if measured is None:
            return _estimate_clip(text, max_tokens)
        if measured <= max_tokens:
            logger.info(
                "%s clipped to %d chars = %d tokens (budget %d), measured not estimated (#2050)",
                label,
                len(clipped),
                measured,
                max_tokens,
            )
            return clipped
        actual = measured

    # Did not converge — take the pessimistic estimate, which is strictly shorter than anything
    # we measured as still-too-long.
    logger.warning(
        "%s did not converge on a token budget in %d rounds; using the pessimistic estimate",
        label,
        _MAX_ROUNDS,
    )
    return _estimate_clip(text, max_tokens)


def _estimate_clip(text: str, max_tokens: int) -> str:
    return text[: max(0, int(max_tokens * FALLBACK_EFFECTIVE_CHARS_PER_TOKEN))]
