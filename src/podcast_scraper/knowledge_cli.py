"""``podcast_scraper knowledge``: load a dataset's release, decide what may be shown of it, undo.

``load`` reads a file on disk, or fetches the dataset's own address. It stores through
``pipeline_rw`` and shows nothing by itself: a new dataset is ``to_verify`` until ``show`` sets it.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

#: A dataset's file is read whole into memory.
MAX_BYTES = 256 * 1024 * 1024


def parse_knowledge_argv(argv: Sequence[str]) -> argparse.Namespace:
    """The arguments of ``knowledge``, as a namespace."""
    parser = argparse.ArgumentParser(prog="podcast_scraper knowledge", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("known", help="the datasets this build knows how to read")
    sub.add_parser("list", help="the datasets loaded, with their release and what is shown")
    load = sub.add_parser("load", help="load a dataset's current file")
    load.add_argument("name", help="a name from `knowledge known`")
    load.add_argument("--file", type=Path, help="a file already fetched, instead of its address")
    load.add_argument("--allow-loss", action="store_true", help="a much smaller file is whole")
    load.add_argument("--allow-older", action="store_true", help="load an older release")
    held = sub.add_parser(
        "held",
        help="list what refuses a load: ids that other rows hold, with their items",
        description="Each id of the dataset that a row no dataset stated holds, with the items "
        "that name it as a node, an entity or an insight's mention. An id held only through an "
        "asset, a quote or a search chunk shows no item: `db check-corpus` finds those.",
    )
    held.add_argument("name", help="a name from `knowledge known`")
    held.add_argument("--file", type=Path, help="a file already fetched, instead of its address")
    show = sub.add_parser("show", help="set what a read may show of a dataset")
    show.add_argument("name", help="a known name, or provider/dataset as `list` prints it")
    show.add_argument("value", choices=("yes", "conditional", "no", "to_verify"))
    show.add_argument("--by", required=True, help="who decides this")
    show.add_argument("--basis", help="what it rests on; for conditional, the condition")
    undo = sub.add_parser("undo", help="take back a dataset's newest release")
    undo.add_argument("name", help="a known name, or provider/dataset as `list` prints it")
    args = parser.parse_args(list(argv))
    args.command = "knowledge"
    return args


def known() -> dict[str, tuple[Any, Any]]:
    """``name -> (reader, dataset)`` of every module that declares readers."""
    from podcast_scraper.knowledge_types import modules

    out: dict[str, tuple[Any, Any]] = {}
    for module in modules():
        for reader in module.dataset_readers.values():
            for name, spec in reader.datasets.items():
                if name in out:
                    raise ValueError(f"dataset {name!r} is declared twice")
                out[name] = (reader, spec)
    return out


def _fetch(url: str) -> bytes:
    from podcast_scraper.knowledge_data import UnreadableDataset
    from podcast_scraper.rss.downloader import fetch_url

    answer = fetch_url(url, "podcast-scraper", 120)
    if answer is None:
        raise UnreadableDataset(f"{url} could not be fetched")
    if len(answer.content) > MAX_BYTES:
        raise UnreadableDataset(f"{url} is larger than {MAX_BYTES} bytes")
    return bytes(answer.content)


def run_knowledge_cli(args: argparse.Namespace, log: logging.Logger) -> int:
    """Run one ``knowledge`` command and return its exit code."""
    from podcast_scraper.db import knowledge, knowledge_store as store
    from podcast_scraper.db.analyze import AnalyzeRefused
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.knowledge_data import UnreadableDataset
    from podcast_scraper.knowledge_types import registry

    specs = known()
    if args.action == "known":
        for name, (_, spec) in sorted(specs.items()):
            print(f"{name:22} {spec.title}")
        return 0
    engine = pipeline_rw_engine()
    if args.action == "list":
        with engine.connect() as conn:
            print(json.dumps(knowledge.dataset_list(conn), indent=2))
        return 0
    # A dataset stays manageable when the module that reads it is gone: `show` and `undo` take the
    # id its row has.
    reader, spec = specs.get(args.name, (None, None))
    provider, _, dataset_id = args.name.partition("/")
    if spec is not None:
        provider, dataset_id = spec.provider, spec.dataset_id
    elif args.action in ("load", "held") or not dataset_id:
        print(f"unknown dataset {args.name!r}: see `knowledge known`", file=sys.stderr)
        return 2
    try:
        with engine.begin() as conn:
            if args.action == "show":
                # The licence as its publisher states it, taken on by whoever decides to show it.
                stated = (
                    {"licence": spec.licence, "licence_url": spec.licence_url}
                    if spec is not None and args.value in ("yes", "conditional")
                    else {}
                )
                licence = {name: value for name, value in stated.items() if value}
                after = store.set_show(
                    conn,
                    provider,
                    dataset_id,
                    by=args.by,
                    show=args.value,
                    basis=args.basis,
                    **licence,
                )
                print(json.dumps(after))
            elif args.action == "undo":
                ordinal = store.undo_release(conn, provider, dataset_id)
                print(json.dumps({"current": ordinal}))
            else:
                if args.file and args.file.stat().st_size > MAX_BYTES:
                    raise store.ReleaseRefused(f"{args.file} is larger than {MAX_BYTES} bytes")
                raw = args.file.read_bytes() if args.file else _fetch(spec.url)
                if args.action == "held":
                    print(json.dumps(store.held_by_others(conn, reader.read(raw)), indent=2))
                    return 0
                report = store.load_release(
                    conn,
                    spec,
                    reader.read(raw),
                    store.Fetched(raw, spec.url, datetime.now(timezone.utc)),
                    registry(),
                    allow_loss=args.allow_loss,
                    allow_older=args.allow_older,
                )
                print(json.dumps(report.as_dict()))
    except (store.ReleaseRefused, AnalyzeRefused, UnreadableDataset) as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    return 0
