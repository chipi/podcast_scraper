"""``podcast_scraper facts``: read the transcripts of chosen shows for facts (RFC-150).

``read`` stores what it finds through ``pipeline_rw``. It costs money and may send the text to an
outside provider, so it needs a method, the shows and a budget, and ``--allow-outside`` for a method
whose models do not run on the operator's own machines.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Sequence


def parse_facts_argv(argv: Sequence[str]) -> argparse.Namespace:
    """The arguments of ``facts``, as a namespace."""
    parser = argparse.ArgumentParser(prog="podcast_scraper facts", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("methods", help="the methods this build knows, and what is known of each")
    read = sub.add_parser("read", help="read items that the method has not read yet")
    read.add_argument("--method", required=True, help="a name from `facts methods`")
    read.add_argument("--show", action="append", required=True, help="a show's id; repeatable")
    read.add_argument("--budget", type=float, required=True, help="the most to spend, in dollars")
    read.add_argument("--max-items", type=int, default=10)
    read.add_argument("--allow-outside", action="store_true", help="the text may leave")
    read.add_argument(
        "--config", help="the pipeline's settings file, for a method that asks the configured model"
    )
    args = parser.parse_args(list(argv))
    args.command = "facts"
    return args


def run_facts_cli(args: argparse.Namespace, log: logging.Logger) -> int:
    """Run one ``facts`` command and return its exit code: 1 for a run that is refused or that a
    provider ended."""
    from podcast_scraper.facts import job
    from podcast_scraper.facts.methods import load_methods

    methods = load_methods()
    if args.action == "methods":
        for name, m in methods.items():
            where = "sends the text outside" if m.outside else "keeps the text at home"
            print(f"{name}: {m.finder.model} finds, {m.checker.model} checks; {where}")
            print(f"  {m.measured or 'not measured'}")
        return 0
    if args.method not in methods:
        log.error("facts: no method %s; known: %s", args.method, ", ".join(sorted(methods)))
        return 1
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.facts.methods import Chat, configured

    method = methods[args.method]
    try:
        own = None
        if method.asks_configured:
            if not args.config:
                raise ValueError(f"{args.method} asks the configured model: name it with --config")
            from podcast_scraper.config import Config, load_config_file

            own = configured(Config(**load_config_file(args.config)))
            if own.outside and not args.allow_outside:
                raise job.NotAllowed("the configured model is an outside provider's; allow it")
        report = job.run(
            pipeline_rw_engine(),
            args.method,
            method,
            args.show,
            budget_usd=args.budget,
            max_items=args.max_items,
            allow_outside=args.allow_outside,
            connect=lambda spec: Chat(spec, own=own),
        )
    except (job.NotAllowed, ValueError) as exc:
        log.error("facts: %s", exc)
        return 1
    print(json.dumps(report.as_dict(), indent=2))
    return 1 if report.items["failed"] else 0
