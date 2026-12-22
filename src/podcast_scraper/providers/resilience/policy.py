"""Self-hosted-model resilience policy (ADR-122): backoff -> trip -> hold, by run context.

Two run contexts share the same building blocks (:class:`~.breakers.CircuitBreaker`,
:func:`~.deadlines.run_with_watchdog`, the caller's duration-scaled timeout) but resolve a
blown fuse differently:

- ``RunContext.SERVE`` -> optimise availability (today's behaviour, unchanged): fail fast,
  trip the breaker on the first hard timeout, raise so the wrapping ``FallbackChain``
  (RFC-106 / #1198) can advance to the next model. Providers keep their own inline
  fail-fast logic for this context; :class:`ResiliencePolicy` is not involved (see
  ``whisper_provider._transcribe_via_dgx``'s serve branch).
- ``RunContext.REPROCESS`` -> optimise consistency: :meth:`ResiliencePolicy.run` retries the
  SAME callable (never a different model) with exponential backoff, trips the fuse only
  after ``retries_before_trip`` failures-despite-backoff, and on a blown fuse pauses and
  probes the endpoint (half-open) rather than raising for a fallover, up to
  ``on_open_max_wait_sec`` before surfacing :class:`ResilienceFuseOpenError` (the operator
  alert) to the caller.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional, Sequence, TypeVar

from ..guardrails.exceptions import GuardrailViolation
from .breakers import CircuitBreaker
from .deadlines import run_with_watchdog, WATCHDOG_GRACE_SEC

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ADR-122 reprocess-mode defaults — FINAL (config-tunable per run; see Config.resilience_*).
# Rationale: a reprocess runs on a DGX the operator dedicates (GPU exclusivity is handled
# operationally, ADR-122 #3-out-of-scope), so contention is rare and these act as a safety net.
# 3 retries over 30+60+120s (~3.5 min) ride out a transient co-tenant blip; if it persists the fuse
# opens and pause-and-probes for 15 min before alerting — long enough to survive a service restart,
# short enough not to stall a run indefinitely. Tune from observed behaviour, not a priori.
DEFAULT_RETRIES_BEFORE_TRIP = 3
DEFAULT_BACKOFF_SCHEDULE_SEC: tuple[float, ...] = (30.0, 60.0, 120.0)
DEFAULT_ON_OPEN_MAX_WAIT_SEC = 900.0
DEFAULT_PROBE_INTERVAL_SEC = 30.0


class RunContext(str, Enum):
    """Which resilience behaviour a self-hosted-model call should use (ADR-122)."""

    SERVE = "serve"
    REPROCESS = "reprocess"


class FailureStrategy(str, Enum):
    """ADR-122: the resolution strategy when the chosen self-hosted/primary model fails.

    One shared knob honoured by BOTH the self-hosted-ASR family (whisper/diarize/MOSS) and the
    LLM class (summary/GI). Decoupled from :class:`RunContext` — the context only supplies the
    *default* (serve -> FAILOVER, reprocess -> HOLD); a profile/registry may override it.

    - ``FAILOVER`` -> availability: trip fast and fall over to the next provider in the configured
      chain (ASR: ``FallbackChain``; LLM: the summary-fallback chain, e.g. DGX-vLLM -> gemini). A
      mixed-backend corpus is accepted as the price of staying up.
    - ``HOLD`` -> consistency: backoff-retry the SAME chosen model, trip only after the policy
      threshold, pause-and-probe a blown fuse, then raise :class:`ResilienceFuseOpenError` to halt
      the batch. Never switches models.
    """

    FAILOVER = "failover"
    HOLD = "hold"


def resolve_failure_strategy(cfg: object) -> FailureStrategy:
    """Resolve the ADR-122 failure strategy for ``cfg``.

    An explicitly-set ``resilience_failure_strategy`` wins (detected via pydantic's
    ``model_fields_set`` so a value that merely equals the field default is not mistaken for an
    override). Otherwise the strategy is derived from ``resilience_run_context`` — serve ->
    FAILOVER, reprocess -> HOLD — which keeps a hand-built ``Config(resilience_run_context=...)``
    consistent even when it never flowed through profile resolution.
    """
    explicit = getattr(cfg, "resilience_failure_strategy", None)
    fields_set: set = getattr(cfg, "model_fields_set", set()) or set()
    if explicit is not None and "resilience_failure_strategy" in fields_set:
        return FailureStrategy(str(explicit))
    ctx = str(getattr(cfg, "resilience_run_context", "serve"))
    return FailureStrategy.HOLD if ctx == "reprocess" else FailureStrategy.FAILOVER


class ResilienceFuseOpenError(RuntimeError):
    """Reprocess mode exhausted pause-and-probe without the endpoint recovering.

    This is the "alert the operator" signal ADR-122 calls for — distinct from a plain
    timeout/connection error. Reprocess mode never falls over to another model, so raising
    this simply fails the current call once the endpoint has had ``on_open_max_wait_sec`` to
    recover and hasn't.
    """


class ResilienceInputFailedError(RuntimeError):
    """The endpoint is up and answered every attempt at this one input with an error.

    Not an outage, so neither a hold nor the operator alert: the probe would resend the same input
    and get the same answer. Colombia Calling 639 (26d7aade, 2026-11-11 to 11-14) made
    faster-whisper answer 500 on every attempt and every probe while it served 130-188 other
    episodes a night, and each night held transcription for 900 s and reported "endpoint did not
    recover". The caller records the input's failure; repeated, it is parked.
    """


def _emit_fuse_open_alert(name: str, waited_sec: float) -> None:
    """Operator alert for a sustained fuse-open (ADR-122): a reprocess held the chosen model for
    the full max-wait and the endpoint never recovered. Capture it as a Sentry issue (level=error)
    so the operator's alerting fires — distinct from the per-call breadcrumbs. Guarded: a missing
    or unconfigured ``sentry_sdk`` degrades to the ERROR log the caller already emits."""
    try:
        import sentry_sdk

        sentry_sdk.capture_message(
            f"Resilience fuse open (no recovery): {name} held for {waited_sec:.0f}s in reprocess "
            "mode and did not recover — batch is blocked; no cross-model fallover by design.",
            level="error",
        )
    except Exception:  # noqa: BLE001 - alerting must never break the pipeline
        logger.debug("sentry unavailable; fuse-open alert for %s not sent to Sentry", name)


@dataclass(frozen=True)
class ResiliencePolicy:
    """Backoff -> trip-after-N -> hold-and-probe, for reprocess-context calls.

    Wraps a "call the chosen model" callable. The SAME callable is retried on every
    attempt/probe — this policy never switches models. Reuses the existing
    :class:`CircuitBreaker` (callers pass in their process-wide, per-endpoint instance)
    rather than owning its own breaker state.
    """

    breaker: CircuitBreaker
    retries_before_trip: int = DEFAULT_RETRIES_BEFORE_TRIP
    backoff_schedule_sec: Sequence[float] = DEFAULT_BACKOFF_SCHEDULE_SEC
    on_open_max_wait_sec: float = DEFAULT_ON_OPEN_MAX_WAIT_SEC
    probe_interval_sec: float = DEFAULT_PROBE_INTERVAL_SEC
    name: str = "resilience"
    # Both set: attempts that all end in an answered error (``answered(exc)``, e.g. an HTTP 5xx)
    # while ``endpoint_up()`` holds fail the input with ResilienceInputFailedError instead of
    # holding. Either unset: the hold as before.
    answered: Optional[Callable[[Exception], bool]] = None
    endpoint_up: Optional[Callable[[], bool]] = None

    def _backoff_for(self, attempt_index: int) -> float:
        """Wait before the attempt after ``attempt_index`` (0-based). Repeats the
        schedule's last entry once exhausted (ADR-122: "...x2, capped")."""
        if not self.backoff_schedule_sec:
            return 0.0
        idx = min(attempt_index, len(self.backoff_schedule_sec) - 1)
        return self.backoff_schedule_sec[idx]

    def run(
        self,
        call: Callable[[], T],
        *,
        timeout_sec: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> T:
        """Run ``call`` under the reprocess policy; see the module docstring for the flow.

        Raises :class:`ResilienceFuseOpenError` if the endpoint never recovers within
        ``on_open_max_wait_sec`` of pause-and-probe. Any other exception is ``call``'s own
        (unclassified) failure, surfaced only once ``retries_before_trip`` attempts and the
        subsequent hold-and-probe are both exhausted.

        Deliberately checks ``breaker.state`` (read-only) rather than ``breaker.allow()`` to
        decide which branch to take: ``allow()`` has the side effect of consuming the single
        half-open probe, and that consumption belongs to :meth:`_pause_and_probe`'s polling
        loop, not to this dispatch check.
        """
        if self.breaker.state == "closed":
            try:
                return self._attempt_with_backoff(call, timeout_sec, sleep)
            except (GuardrailViolation, ResilienceInputFailedError):
                raise
            except Exception as exc:  # noqa: BLE001 - retries exhausted; breaker now open
                logger.warning(
                    "%s: retries exhausted (%d attempts); holding and probing rather than "
                    "falling over: %s",
                    self.name,
                    self.retries_before_trip,
                    exc,
                )
        return self._pause_and_probe(call, timeout_sec, sleep)

    def _attempt_with_backoff(
        self, call: Callable[[], T], timeout_sec: float, sleep: Callable[[float], None]
    ) -> T:
        """Retry ``call`` up to ``retries_before_trip`` times with exponential backoff
        between attempts. Trips the breaker (hard) only once every attempt has failed —
        the policy's own retry count is the trip gate, bypassing the breaker's own
        rolling-window threshold (mirrors how a serve-mode hard timeout already force-trips
        bypassing that same threshold)."""
        last_exc: Exception | None = None
        all_answered = self.answered is not None and self.endpoint_up is not None
        for attempt in range(self.retries_before_trip):
            try:
                result = run_with_watchdog(call, timeout_sec + WATCHDOG_GRACE_SEC, label=self.name)
            except GuardrailViolation:
                # The endpoint answered; the answer failed a content check (ADR-099: no retry
                # against the same endpoint). Not an outage, so neither a retry nor a breaker
                # failure: an Italian parliament sitting (2026-10-12) returned the same 417 words
                # for 66 minutes on every attempt and probe, and the hold blocked the episodes
                # behind it.
                raise
            except Exception as exc:  # noqa: BLE001 - retried below; re-raised once exhausted
                last_exc = exc
                all_answered = all_answered and bool(self.answered and self.answered(exc))
                logger.warning(
                    "%s: attempt %d/%d failed (%s); backing off",
                    self.name,
                    attempt + 1,
                    self.retries_before_trip,
                    exc,
                )
                if attempt < self.retries_before_trip - 1:
                    sleep(self._backoff_for(attempt))
                continue
            self.breaker.record_success()
            return result
        assert last_exc is not None
        if all_answered and self.endpoint_up is not None and self.endpoint_up():
            logger.warning(
                "%s: the endpoint is up and answered all %d attempts at this input with an error; "
                "failing the input, not holding: %s",
                self.name,
                self.retries_before_trip,
                last_exc,
            )
            raise ResilienceInputFailedError(
                f"{self.name}: the endpoint is up and answered this input with an error on all "
                f"{self.retries_before_trip} attempts: {last_exc}"
            ) from last_exc
        self.breaker.record_failure(hard=True)
        raise last_exc

    def _pause_and_probe(
        self, call: Callable[[], T], timeout_sec: float, sleep: Callable[[float], None]
    ) -> T:
        """Poll the breaker until it allows a half-open probe, try exactly one probe call
        per allowed window, and keep polling until either a probe succeeds or
        ``on_open_max_wait_sec`` elapses (no cross-model fallover, ever)."""
        waited = 0.0
        while waited <= self.on_open_max_wait_sec:
            if self.breaker.allow():
                try:
                    result = run_with_watchdog(
                        call, timeout_sec + WATCHDOG_GRACE_SEC, label=self.name
                    )
                except GuardrailViolation:
                    # An answer, so the endpoint is back; its content is the caller's problem.
                    self.breaker.record_success()
                    raise
                except Exception as exc:  # noqa: BLE001 - keep probing until max-wait
                    logger.warning("%s: probe failed (%s); still holding", self.name, exc)
                    self.breaker.record_failure(hard=True)
                else:
                    self.breaker.record_success()
                    return result
            sleep(self.probe_interval_sec)
            waited += self.probe_interval_sec
        # A dedicated operator alert (ADR-122): a reprocess that held the chosen model for the full
        # max-wait and never recovered is an operator-actionable event (the DGX is genuinely down,
        # and — unlike serve mode — we will NOT silently degrade to another model). Surface it to
        # Sentry as an issue so the operator's alerting fires, not just an ERROR log nobody tails.
        _emit_fuse_open_alert(self.name, self.on_open_max_wait_sec)
        raise ResilienceFuseOpenError(
            f"{self.name}: endpoint did not recover within {self.on_open_max_wait_sec:.0f}s "
            "of pause-and-probe; alerting operator (reprocess mode never falls over to "
            "another model)"
        )


__all__ = [
    "DEFAULT_BACKOFF_SCHEDULE_SEC",
    "DEFAULT_ON_OPEN_MAX_WAIT_SEC",
    "DEFAULT_PROBE_INTERVAL_SEC",
    "DEFAULT_RETRIES_BEFORE_TRIP",
    "FailureStrategy",
    "ResilienceFuseOpenError",
    "ResilienceInputFailedError",
    "ResiliencePolicy",
    "RunContext",
    "resolve_failure_strategy",
]
