"""``news-recheck``: one run of the news re-check job over a corpus's configured sources (n-w9).

It takes the pipeline's own arguments (``--config``, ``--profile``, ``--feeds-spec``,
``--output-dir``), so a source's config is built exactly as the batch loop builds it: the CLI's
config for the entry, the entry's own overrides merged in, and the source's directory under the
corpus. Podcast sources are left out; the job takes only the items of the sources it is given.

A source's window is 0 until it is set (corpus_0015), so on a corpus with no window set a run
enrols nothing and checks nothing.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Callable, List, Optional, Sequence

from .. import content_types
from ..rss.feeds_spec import RssFeedEntry
from ..utils import filesystem
from . import recheck_job

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_INVALID_ARGS = 2

BuildConfig = Callable[..., Any]


def source_runs(
    corpus_parent: str,
    entries: Sequence[RssFeedEntry],
    build_config: BuildConfig,
) -> List[recheck_job.SourceRun]:
    """The configured text sources of ``entries``, each with the config the batch loop gives it;
    podcast entries are left out."""
    _, transports = content_types.registry()
    runs: List[recheck_job.SourceRun] = []
    for entry in entries:
        ctype = content_types.content_type(getattr(entry, "content_type", None))
        if ctype.name == content_types.PODCAST_EPISODE:
            continue
        transport_name = getattr(entry, "transport", None) or ctype.default_transport
        if transport_name not in transports:
            raise content_types.RegistryError(
                f"source names transport {transport_name!r}, which nothing registers"
            )
        out_path = filesystem.corpus_source_output_dir(
            corpus_parent, entry.url, getattr(entry, "content_type", None)
        )
        cfg = build_config(entry, output_dir_override=out_path)
        runs.append(recheck_job.SourceRun(cfg, entry, ctype, transports[transport_name]))
    return runs


def run_news_recheck_cli(
    args: argparse.Namespace,
    log: logging.Logger,
    *,
    resolve_targets: Callable[[argparse.Namespace], List[RssFeedEntry]],
    build_config: BuildConfig,
    run: Optional[Callable[..., Any]] = None,
) -> int:
    """Build the sources from ``--feeds-spec`` and run the job once; 2 on bad arguments or no
    pipeline database, 1 when the run raises, else 0."""
    from ..db.settings import pipeline_is_configured

    if not getattr(args, "feeds_spec", None):
        log.error("news-recheck: --feeds-spec is required")
        return EXIT_INVALID_ARGS
    try:
        corpus_parent = filesystem.validate_and_normalize_output_dir(
            (getattr(args, "output_dir", None) or "").strip()
        )
    except ValueError as exc:
        log.error("news-recheck: invalid corpus output directory: %s", exc)
        return EXIT_INVALID_ARGS
    if not pipeline_is_configured():
        log.error("news-recheck: PODCAST_DATABASE_PIPELINE_RW_URL is not set")
        return EXIT_INVALID_ARGS
    try:
        sources = source_runs(
            corpus_parent,
            resolve_targets(args),
            lambda entry, **kw: build_config(args, entry, **kw),
        )
    except (ValueError, content_types.RegistryError) as exc:
        log.error("news-recheck: %s", exc)
        return EXIT_INVALID_ARGS
    if not sources:
        log.info("news-recheck: the feeds spec has no text source")
        return EXIT_OK
    from ..db.engines import pipeline_rw_engine

    try:
        done = (run or recheck_job.run)(pipeline_rw_engine(), sources)
    except Exception:
        log.exception("news-recheck: the run failed")
        return EXIT_FAILED
    print(f"news-recheck: {len(sources)} source(s): {dict(sorted(done.items()))}")
    return EXIT_OK
