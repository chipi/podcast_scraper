"""The nightly chain's derive link (RFC-145 §1): themes, then ``corpus_indexed``, then the manifest.

``python -m podcast_scraper.workflow.derive --chain <handoff>``, exec'd by the index link with the
index write lock held on an inherited descriptor. It holds that lock until it ends and takes no
second one: a second ``flock`` on the file would wait for this process itself.

- **Themes** (``build_topic_clusters_for_corpus``, with the handoff's ``topic_cluster_threshold``),
  skipped on an empty delta when the themes artifact is current (the same gate the finalizes use).
- **``stage_hooks.corpus_indexed``**: the extensions' hooks, then the projections build. Skipped
  on an empty delta (Decision 1), and still run when the themes failed.
- **The fingerprint manifest** advances only when the themes and every hook succeeded, so the next
  run retries what failed.

A failed derivation never changes the chain's exit code (Decision 2). It is reported as a
``corpus_derive.completed`` event whose status is exactly ``failed`` (Decision 5).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from podcast_scraper.corpus_delta import write_fingerprint_manifest
from podcast_scraper.workflow import chain

logger = logging.getLogger(__name__)


class _Failed(Exception):
    pass


def _themes_current(corpus: Path) -> bool:
    """Whether the themes artifact matches the live index, so an empty delta may skip it."""
    from podcast_scraper.search.hybrid_search import lance_index_dir
    from podcast_scraper.workflow.orchestration import skip_topic_clusters_on_empty_delta

    resolved = corpus.resolve()
    return bool(skip_topic_clusters_on_empty_delta(resolved / "search", lance_index_dir(resolved)))


def _build_themes(corpus: Path, *, threshold: Optional[float]) -> None:
    from podcast_scraper.search.groupings import build_topic_clusters_for_corpus

    kwargs: Dict[str, Any] = {}
    if threshold is not None:
        kwargs["threshold"] = threshold
    payload = build_topic_clusters_for_corpus(str(corpus), **kwargs)
    if payload is None:
        logger.info("derive: themes skipped (no installed extension provides themes)")
    else:
        logger.info(
            "derive: themes built (topics=%s clusters=%s)",
            payload.get("topic_count"),
            payload.get("cluster_count"),
        )


def _derive(handoff: Path, data: Dict[str, Any]) -> Optional[str]:
    """Run the derivations; return None when all succeeded, else the failure's error class."""
    from podcast_scraper import stage_hooks

    corpus = Path(str(data["corpus_parent"]))
    delta = data.get("corpus_delta") or {}
    empty = bool(delta.get("computed")) and bool(delta.get("is_empty"))
    threshold = chain.handoff_config(handoff).get("topic_cluster_threshold")
    failure: Optional[str] = None
    if empty and _themes_current(corpus):
        logger.info("derive: themes skipped (empty delta, themes current)")
    else:
        try:
            _build_themes(corpus, threshold=threshold)
        except Exception as exc:  # noqa: BLE001 — the hooks still run, as in the finalizes
            logger.warning("derive: themes rebuild did not complete: %s", exc, exc_info=True)
            failure = "ThemesFailed"
    if empty:
        logger.info("derive: corpus_indexed skipped (empty delta)")
    elif stage_hooks.corpus_indexed(corpus) is not True:
        logger.warning("derive: a corpus_indexed hook or the projections build did not complete")
        failure = failure or "HooksFailed"
    # An empty delta leaves the manifest as it is: its fingerprints are the ones already there.
    fingerprints = None if empty else chain.handoff_fingerprints(handoff)
    if failure is None and fingerprints is not None:
        write_fingerprint_manifest(corpus, fingerprints)
    elif fingerprints is not None:
        logger.warning("derive: fingerprint manifest not advanced (%s); next run retries", failure)
    return failure


def run_chain_link(handoff: Path) -> int:
    """Run the derive link from ``handoff`` and end the chain; return the chain's exit code."""
    started = time.monotonic()
    chain.begin_step(handoff, chain.LINK_DERIVE)
    data = chain.read_handoff(handoff)
    lock_fd = data.get("index_lock_fd")
    try:
        failure = _derive(handoff, data)
    except Exception as exc:  # noqa: BLE001 — a failed derivation, never a failed chain
        logger.exception("derive: failed")
        failure = type(exc).__name__
    finally:
        if isinstance(lock_fd, int):
            try:
                os.close(lock_fd)
            except OSError:
                pass
    status = "failed" if failure else "succeeded"
    chain.end_step(handoff, chain.LINK_DERIVE, status=status, rc=1 if failure else 0)
    chain.link_completed(
        handoff,
        chain.LINK_DERIVE,
        status=status,
        duration_s=time.monotonic() - started,
        error_class=failure,
    )
    return chain.finish(handoff)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``--chain <handoff>``: the derive link. An unreadable handoff fails it with 1."""
    parser = argparse.ArgumentParser(
        prog="podcast_scraper.workflow.derive",
        description="The nightly chain's derive link (RFC-145).",
    )
    parser.add_argument("--chain", required=True, help="The chain's handoff file.")
    args = parser.parse_args(argv)
    try:
        return run_chain_link(Path(args.chain))
    except chain.HandoffError as exc:
        logger.error("derive: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
