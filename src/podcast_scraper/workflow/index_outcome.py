"""Did this process's single-feed run build the corpus index it set out to build?

``run_pipeline`` returns ``(episode_count, summary)`` and every runner (the CLI's injected one, the
service's, text-in) shares that shape, so the finalize step has no return channel for "the run
finished but its index build failed". Like the work-list report this is process-scoped: the CLI
resets it at the start of a single-feed run and reads it after, and the multi-feed batch never
touches it (its feeds defer the index to ``finalize_multi_feed_batch``, which reports through its
summary).

Only an index that was ATTEMPTED and failed is recorded. A run with ``vector_search`` off, or one
that defers the build to a batch, attempted nothing and failed nothing.
"""

from __future__ import annotations

import threading
from typing import Optional

_lock = threading.Lock()
_failure: Optional[str] = None


def reset_index_outcome() -> None:
    """Forget a previous run's outcome; the CLI calls it before a single-feed run."""
    global _failure
    with _lock:
        _failure = None


def note_index_failed(reason: str) -> None:
    """Record that the run's corpus index build was attempted and failed."""
    global _failure
    with _lock:
        _failure = reason


def index_failed() -> bool:
    """Whether a corpus index build failed since the last :func:`reset_index_outcome`."""
    with _lock:
        return _failure is not None
