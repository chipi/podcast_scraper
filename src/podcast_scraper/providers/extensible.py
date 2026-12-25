"""Methods a provider class gains from the stage that owns them (E04 split line, S1).

A provider class keeps the generic calls public uses (summary, translation, the basic KG pass).
The methods a moving stage adds (insight extraction, grounding, speaker and host detection) are a
separate class the stage owns. :class:`ExtensibleProvider` adds them back when a provider is built:
``OpenAIProvider(cfg)`` returns an instance of ``OpenAIProvider`` combined with every methods class
an owner registers for it or for one of its bases (``PipelineHooks.provider_methods``). Lookup
order is the one a direct base gave: the provider's own methods first, then the stage's.

Registrations are dotted import paths, so building one provider never imports another's SDK.
"""

from __future__ import annotations

import importlib
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .common import token_budget

logger = logging.getLogger(__name__)

_CACHE: Dict[Tuple[type, Tuple[type, ...]], type] = {}
_LOCK = threading.Lock()


def _class_path(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _load(path: str) -> type:
    module, _, name = path.rpartition(".")
    loaded = getattr(importlib.import_module(module), name)
    if not isinstance(loaded, type):
        raise TypeError(f"provider methods {path!r} is not a class")
    return loaded


def methods_for(cls: type) -> Tuple[type, ...]:
    """The methods classes registered for ``cls`` or any of its bases, nearest class first."""
    from .. import stage_hooks

    registered = stage_hooks.provider_methods()
    out: List[type] = []
    for klass in cls.__mro__:
        for path in registered.get(_class_path(klass), ()):
            methods = _load(path)
            if methods not in out:
                out.append(methods)
    return tuple(out)


def composed_class(cls: type) -> type:
    """``cls`` with its registered methods classes after it, or ``cls`` when none is registered."""
    methods = methods_for(cls)
    if not methods:
        return cls
    key = (cls, methods)
    with _LOCK:
        composed = _CACHE.get(key)
        if composed is None:
            composed = type(
                cls.__name__,
                (cls, *methods),
                {
                    "__module__": cls.__module__,
                    "__qualname__": cls.__qualname__,
                    "_stage_methods_composed": True,
                },
            )
            _CACHE[key] = composed
    return composed


class _StageMethodsMeta(type):
    """Class-level access sees the registered methods too, as a direct base showed them:
    ``OpenAIProvider.generate_insights``, ``patch.object(OpenAIProvider, ...)`` (the patch lands
    on the provider class, which the composed class finds first) and ``dir()``."""

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        for methods in methods_for(cls):
            if hasattr(methods, name):
                return getattr(methods, name)
        raise AttributeError(f"type object {cls.__name__!r} has no attribute {name!r}")

    def __dir__(cls) -> List[str]:
        names = set(super().__dir__())
        for methods in methods_for(cls):
            names.update(dir(methods))
        return sorted(names)


class ExtensibleProvider(metaclass=_StageMethodsMeta):
    """Base of a provider whose stage methods are registered rather than inherited.

    It also holds the one transcript budget every LLM stage of every provider reads (#2050, #195):
    what the provider can count, the window it serves, and a clip to that window. All three are in
    ``summarization.fallback._NEVER_WRAPPED``: a window and a count belong to this deployment's
    model, and a failover provider would answer for another one.
    """

    def count_tokens(self, text: str, model: Optional[str] = None) -> Optional[int]:
        """Exact token count from the backend's tokenizer, or ``None`` if it has none (#2050).

        ``None`` is not a failure: most backends expose no tokenizer, and the caller falls back
        to a pessimistic character estimate. VLLMProvider overrides it with ``/tokenize``.
        """
        return None

    def served_context_tokens(self, model: Optional[str] = None) -> Optional[int]:
        """This deployment's context window for *model* (default the summary model), in tokens.

        Two sources (#2050): ``_context_limits[model]``, learned from a 400 that named the limit
        (only the OpenAI-compatible family learns one), and ``max_context_tokens``, declared
        (discovered from ``GET /v1/models`` where the backend advertises it, else configured, else
        the provider's published default). The smaller wins (#192): a learned limit below the
        declared one is the server correcting us, while one above it does not widen a window the
        deployment declared. ``None`` when neither is known.

        Both are read with ``getattr`` and neither is a class attribute: ``capabilities`` reads
        ``max_context_tokens`` of a provider that has none as 0.
        """
        name = model or getattr(self, "summary_model", None)
        learned = (getattr(self, "_context_limits", None) or {}).get(name) if name else None
        declared = getattr(self, "max_context_tokens", None)
        windows = [w for w in (declared, learned) if isinstance(w, int) and w > 0]
        return min(windows) if windows else None

    def prompt_tokens(self, *parts: str, model: Optional[str] = None) -> int:
        """The tokens of a request's prompt around the transcript, plus the margin (#195).

        Each non-empty part is counted with :meth:`count_tokens`, or estimated where that answers
        ``None`` or less than 1, one part at a time. ``CONTEXT_MARGIN_TOKENS`` covers what no count
        sees. This is the reserve every stage passes to :meth:`clip_transcript_to_budget`,
        replacing the fixed 1,024 (#195 step 2), which was below the real overhead: the
        bundled-quote shell measures up to 2,476 tokens with prod's tokenizer.
        """
        total = token_budget.CONTEXT_MARGIN_TOKENS
        for part in parts:
            if not part:
                continue
            counted = self.count_tokens(part, model=model)
            if not isinstance(counted, int) or counted <= 0:
                counted = token_budget.estimate_tokens(part)
            total += counted
        return total

    def clip_summary_transcript(
        self,
        text: str,
        *,
        response_tokens: int,
        build_prompts: Callable[[str], Sequence[Any]],
    ) -> str:
        """*text* clipped to the served window for a summary, the prompt around it counted (#195).

        *build_prompts* renders the request for a transcript and answers ``(system, user, ...)``;
        it is called once, on an empty transcript, to measure the prompt the transcript sits in.
        Sends *text* whole when no window is known, as :meth:`clip_transcript_to_budget` does.
        """
        if not self.served_context_tokens():
            return text
        system_prompt, user_prompt = build_prompts("")[:2]
        model = getattr(self, "summary_model", None)
        return self.clip_transcript_to_budget(
            text,
            response_tokens=response_tokens,
            instruction_tokens=self.prompt_tokens(system_prompt, user_prompt, model=model),
            label="summarization transcript",
        )

    def clip_transcript_to_budget(
        self,
        text: str,
        *,
        response_tokens: int,
        instruction_tokens: int,
        label: str = "transcript",
        model: Optional[str] = None,
    ) -> str:
        """Clip *text* to what this deployment can actually hold, COUNTED where possible (#2050).

        Prefers the backend's own tokenizer over any chars-per-token constant. That rate varies
        with content (3.48 on real corpus transcripts vs 4.44 on the simpler-vocabulary fixtures),
        and every context-overflow bug in this repo came from a constant being fractionally wrong
        in the optimistic direction: 508 rejections in 30 days, each over by exactly one token.

        The window less ``response_tokens`` less ``instruction_tokens`` is the room for *text*.
        ``instruction_tokens`` has no default: the caller passes :meth:`prompt_tokens` of the prompt
        it sends around the text, since a fixed reserve is the one that was too small. A provider
        with no tokenizer answers ``None`` for the whole text and is clipped at the pessimistic
        estimate without a log line; one that counted the text and then stops answering is an
        outage, which ``fit_text_to_token_budget`` reports.

        Returns *text* unchanged when the served window is unknown: not knowing is self-correcting
        via the server's 400, whereas guessing is not. When the reserves alone exhaust the window
        the answer is ``""``. Every cut logs one WARNING naming *label* and what was dropped.
        """
        window = self.served_context_tokens(model)
        if not window:
            return text
        room = window - response_tokens - instruction_tokens
        clipped = self._clip_to_room(text, room, label=label, model=model)
        if len(clipped) < len(text or ""):
            logger.warning(
                "%s clipped to the served window (%d tokens, %d left for text): kept %d of %d "
                "chars, dropped %d",
                label,
                window,
                max(room, 0),
                len(clipped),
                len(text),
                len(text) - len(clipped),
            )
        return clipped

    def _clip_to_room(self, text: str, room: int, *, label: str, model: Optional[str]) -> str:
        whole: Dict[str, Optional[int]] = {}
        if text and room > 0:
            counted = self.count_tokens(text, model=model)
            if counted is None:
                return token_budget.fit_text_to_token_budget(text, room, None, label=label)
            whole["text"] = counted

        def count(part: str) -> Optional[int]:
            # The answer for the whole text is the one just asked for, not a second request.
            if part is text and "text" in whole:
                return whole.pop("text")
            return self.count_tokens(part, model=model)

        return token_budget.fit_text_to_token_budget(text, room, count, label=label)

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        # A composed class (a copy, an unpickle) is built as it is, never composed again.
        if cls.__dict__.get("_stage_methods_composed"):
            return object.__new__(cls)
        return object.__new__(composed_class(cls))
