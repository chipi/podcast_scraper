"""CLI for ``podcast serve``."""

from __future__ import annotations

import argparse
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Any, Callable, cast, Sequence


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


def _merged_bool_flag(cli: bool, env_name: str) -> bool:
    return bool(cli) or _env_truthy(env_name)


def _ensure_app_logging() -> None:
    """Give application INFO logs a console handler when nothing else has configured logging.

    ``serve`` returns from the CLI before ``apply_log_level`` runs, and uvicorn configures only its
    own loggers — so under a plain ``make serve-api`` the root logger has no handler and sits at
    WARNING, and every app INFO line is dropped. That includes the ADR-119 ``sink="log"`` events
    (magic-link sign-in), which were then visible locally only through the optional VictoriaLogs dev
    push (measured 2026-10-03).

    Prod is untouched: ``opentelemetry-instrument`` has already attached a root handler by the time
    this runs, and ``basicConfig`` is a no-op whenever one exists.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _sync_reload_environ(args: Namespace, output_dir: Path) -> None:
    """Persist ``podcast serve`` flags for uvicorn --reload and reload-time app kwargs."""
    os.environ["PODCAST_SERVE_OUTPUT_DIR"] = str(output_dir)
    feeds_on = _merged_bool_flag(
        getattr(args, "enable_feeds_api", False), "PODCAST_SERVE_ENABLE_FEEDS_API"
    )
    op_on = _merged_bool_flag(
        getattr(args, "enable_operator_config_api", False),
        "PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API",
    )
    jobs_on = _merged_bool_flag(
        getattr(args, "enable_jobs_api", False), "PODCAST_SERVE_ENABLE_JOBS_API"
    )
    if feeds_on:
        os.environ["PODCAST_SERVE_ENABLE_FEEDS_API"] = "1"
    else:
        os.environ.pop("PODCAST_SERVE_ENABLE_FEEDS_API", None)
    if op_on:
        os.environ["PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API"] = "1"
    else:
        os.environ.pop("PODCAST_SERVE_ENABLE_OPERATOR_CONFIG_API", None)
    if jobs_on:
        os.environ["PODCAST_SERVE_ENABLE_JOBS_API"] = "1"
    else:
        os.environ.pop("PODCAST_SERVE_ENABLE_JOBS_API", None)
    if getattr(args, "config_file", None):
        os.environ["PODCAST_SERVE_CONFIG_FILE"] = str(Path(args.config_file).expanduser().resolve())


def _load_create_app() -> Callable[..., Any]:
    """Return the app factory lazily (unit tests patch this; avoids importing FastAPI early)."""
    from podcast_scraper.server.app import create_app

    return create_app


def parse_serve_argv(argv: Sequence[str]) -> Namespace:
    """Parse arguments after the ``serve`` token."""
    parser = argparse.ArgumentParser(
        prog="podcast serve",
        description=(
            "Run the Workbench HTTP API (use pip install -e '.[dev]' or matching pins from "
            "docker/api/Dockerfile)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Corpus output directory (metadata with .gi.json / .kg.json).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="TCP port (default: 8000).",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Dev only: restart workers when Python files change.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("PODCAST_SERVE_WORKERS") or 1),
        help=(
            "Worker processes (default 1, or PODCAST_SERVE_WORKERS). With more than one, the cron "
            "scheduler runs in one leader per host, and metrics need PROMETHEUS_MULTIPROC_DIR."
        ),
    )
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Do not mount built SPA assets from web/workbench/dist even if present.",
    )
    parser.add_argument(
        "--enable-feeds-api",
        action="store_true",
        help="Expose GET/PUT /api/feeds (feeds.spec.yaml under corpus root).",
    )
    parser.add_argument(
        "--enable-operator-config-api",
        action="store_true",
        help="Expose GET/PUT /api/operator-config (non-secret YAML only).",
    )
    parser.add_argument(
        "--enable-jobs-api",
        action="store_true",
        help="Expose POST/GET /api/jobs pipeline subprocess jobs (Phase 2).",
    )
    parser.add_argument(
        "--config-file",
        default=None,
        metavar="PATH",
        help=(
            "Pin one operator YAML for all corpora (GET/PUT /api/operator-config and jobs). "
            "Default: each corpus uses <corpus>/viewer_operator.yaml next to feeds.spec.yaml."
        ),
    )
    args = parser.parse_args(list(argv))
    args.command = "serve"
    return args


def _run_workers(
    uvicorn: Any, args: Namespace, forwarded_allow_ips: str, log: logging.Logger
) -> int:
    """``serve --workers N`` (N > 1): uvicorn starts N processes, each building the app from the
    environment ``_sync_reload_environ`` set. With metrics on, ``PROMETHEUS_MULTIPROC_DIR`` must be
    an empty-able directory: each worker writes its samples there and ``/metrics`` adds them up.
    It is emptied here, before any worker starts, or a restart would add old samples to new."""
    from podcast_scraper.server import leader

    metrics_on = os.environ.get("PODCAST_METRICS_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    multiproc = os.environ.get("PROMETHEUS_MULTIPROC_DIR", "").strip()
    if metrics_on and not multiproc:
        log.error(
            "serve --workers %d with PODCAST_METRICS_ENABLED needs PROMETHEUS_MULTIPROC_DIR "
            "(a directory per container): without it /metrics shows one worker's counts only.",
            args.workers,
        )
        return 2
    if multiproc:
        mdir = Path(multiproc)
        mdir.mkdir(parents=True, exist_ok=True)
        for stale in mdir.glob("*.db"):
            stale.unlink()
    os.environ[leader.ENV_WORKERS] = str(args.workers)
    os.environ.setdefault(leader.ENV_LOCK_FILE, str(leader.default_lock_file(args.port)))
    if getattr(args, "no_static", False):
        os.environ["PODCAST_SERVE_NO_STATIC"] = "1"
    log.info("serve: %d workers on %s:%d", args.workers, args.host, args.port)
    uvicorn.run(
        "podcast_scraper.server.app:create_app_for_uvicorn",
        factory=True,
        host=args.host,
        port=args.port,
        workers=args.workers,
        proxy_headers=True,
        forwarded_allow_ips=forwarded_allow_ips,
        access_log=False,
    )
    return 0


def run_serve(args: Namespace, log: logging.Logger) -> int:
    """Start uvicorn with :func:`podcast_scraper.server.app.create_app`."""
    try:
        import uvicorn
    except ImportError:
        log.error(
            "Missing server dependencies. Install with: pip install -e '.[dev]'",
        )
        return 1

    out = Path(args.output_dir).expanduser().resolve()
    if out.exists() and not out.is_dir():
        log.error("Output directory is not a directory: %s", out)
        return 2
    if not out.exists():
        from podcast_scraper.db.settings import corpus_served_from_rows

        if not corpus_served_from_rows():
            log.error("Output directory does not exist: %s", out)
            return 2
        log.info("Output directory %s does not exist; the corpus is served from its rows", out)

    _ensure_app_logging()
    _sync_reload_environ(args, out)
    static_kw: bool | None = False if getattr(args, "no_static", False) else None

    # Honor X-Forwarded-Proto/Host so request-derived URLs (e.g. the OAuth callback,
    # ``request.url_for``) resolve to the public https origin when running behind a
    # reverse proxy (Caddy edge -> nginx -> uvicorn). Default trusts loopback only;
    # a proxied deployment opts in via ``FORWARDED_ALLOW_IPS`` (e.g. ``*`` when the
    # backend is only reachable through its own trusted proxy — see player-public).
    forwarded_allow_ips = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")

    if getattr(args, "workers", 1) > 1 and not args.reload:
        return _run_workers(uvicorn, args, forwarded_allow_ips, log)

    if args.reload:
        uvicorn.run(
            "podcast_scraper.server.app:create_app_for_uvicorn",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
            proxy_headers=True,
            forwarded_allow_ips=forwarded_allow_ips,
            access_log=False,
        )
        return 0

    create_app = _load_create_app()
    from podcast_scraper.server.app import serve_feature_kwargs_from_environ

    kw = serve_feature_kwargs_from_environ()
    app = create_app(
        out,
        static_dir=static_kw,
        enable_feeds_api=bool(kw["enable_feeds_api"]),
        enable_operator_config_api=bool(kw["enable_operator_config_api"]),
        enable_jobs_api=bool(kw["enable_jobs_api"]),
        operator_config_file=cast(str | os.PathLike[str] | None, kw["operator_config_file"]),
    )
    # _load_create_app is typed as Callable[..., Any]; uvicorn expects an ASGI callable.
    uvicorn.run(
        cast(Any, app),
        host=args.host,
        port=args.port,
        reload=False,
        proxy_headers=True,
        forwarded_allow_ips=forwarded_allow_ips,
        # The app's AccessLogMiddleware (podcast.access) logs each request with its trace id;
        # uvicorn's own access line repeated it with the client IP and the raw query.
        access_log=False,
    )
    return 0
