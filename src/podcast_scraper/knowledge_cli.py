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
from typing import Any, Mapping, Optional, Sequence

from podcast_scraper.knowledge_data import DatasetSpec, Reader
from podcast_scraper.knowledge_refresh import dated, fetched, known, MAX_BYTES, read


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
    joins = sub.add_parser(
        "joins",
        help="which things of different datasets the rules take for one; reads only",
    )
    joins.add_argument(
        "--evidence",
        action="store_true",
        help="the joins as identity evidence entries, in the proposed shape",
    )
    same = sub.add_parser(
        "same",
        help="store which entities are one, and a person's word on two of them",
        description="`rebuild` works the joins out and stores them, as `refresh` does at its end. "
        "`join` and `apart` record a person's word on two entities, `withdraw` takes it back, and "
        "each takes effect at once. `decisions` lists the words that stand. `check` puts the pairs "
        "that the rules only propose to the language model of the given configuration, keeps "
        "its answers, and rebuilds: a `same` joins where no limit of the rules is broken. "
        "`answers` lists the kept answers.",
    )
    same.add_argument(
        "what",
        choices=("rebuild", "join", "apart", "withdraw", "decisions", "check", "answers"),
    )
    same.add_argument("ids", nargs="*", help="the two entities, by id, for join, apart, withdraw")
    same.add_argument("--by", help="who decides this")
    same.add_argument("--reason", default="", help="why")
    same.add_argument(
        "--config",
        help="for check: the platform configuration file whose summary provider is asked",
    )
    same.add_argument(
        "--limit", type=int, default=2000, help="for check: the most questions asked in one run"
    )
    sub.add_parser(
        "refresh", help="fetch every source that is kept up to date, and load what is new"
    )
    expect = sub.add_parser(
        "expect",
        help="ask the loaded platform what a vertical is expected to answer; reads only",
        description="Each row of the file is a real entity with the answer its publisher gives. "
        "Exit 1 when one does not hold: a finding about a source or a mapping.",
    )
    expect.add_argument("--file", type=Path, help="expectations of your own, not the shipped ones")
    describe = sub.add_parser(
        "describe",
        help="print a vertical's page from its module of the ontology; reads only",
        description="The page of the docs is this output. `--count` counts what is loaded and "
        "prints the inventory as JSON, to keep beside the page; `--inventory` puts a kept one "
        "into the page.",
    )
    describe.add_argument("module", help="the module that declares the vertical, such as security")
    describe.add_argument("--count", action="store_true", help="print the inventory, counted now")
    describe.add_argument("--inventory", type=Path, help="a kept inventory to put into the page")
    onto = sub.add_parser(
        "ontology",
        help="the ontology the database holds: show it, fill it, or load a module",
        description="The ontology is data in the database. `show` lists its modules with their "
        "version and what they hold. `fill` loads the shipped modules where the database has "
        "none or an earlier version, as every load of a dataset does first. `load` puts one "
        "module's file in, in place of the version there was: a changed module carries a new "
        "version, and one that takes away a type which stored statements are of is refused. "
        "`remove` takes a module out under the same two checks; its loaded versions stay kept.",
    )
    onto.add_argument("what", choices=("show", "fill", "load", "remove", "reset"))
    onto.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="for load: the module's file (YAML); for remove: its name",
    )
    onto.add_argument("--by", help="for load: who loads it")
    maps = sub.add_parser(
        "mappings",
        help="how each source's words are read in the ontology's terms: show, fill, or load",
        description="A mapping is data in the database, one per reader. `show` lists them, or "
        "prints one whole when named. `fill` loads the shipped mappings where the database has "
        "none or an earlier version, as every command that writes does first. `load` puts the "
        "mappings of a file in, each whole in place of the one there was: a changed mapping "
        "carries a new version, and one that maps to a type the ontology does not hold is "
        "refused. What a person loads is theirs: a fill leaves it. `reset` gives one back to "
        "the build.",
    )
    maps.add_argument("what", choices=("show", "fill", "load", "reset"))
    maps.add_argument(
        "target", nargs="?", help="for show and reset: a mapping's name; for load: a file"
    )
    maps.add_argument("--by", help="for load: who loads it")
    ref = sub.add_parser(
        "reference",
        help="the reference lists the database holds: show, fill, load, or give one back",
        description="A reference list is a named document that code reads: `countries` (codes "
        "and the names publishers write), `country-outlines`, `expected-security` (what the "
        "vertical is expected to answer). `show` lists them, or prints one whole when named. "
        "`fill` loads the shipped lists the database lacks. `load <name> <file>` puts a version "
        "of your own in, whole (JSON or YAML, with a version of its own); what a person loaded "
        "is theirs, and `reset <name>` gives it back to the build.",
    )
    ref.add_argument("what", choices=("show", "fill", "load", "reset"))
    ref.add_argument("name", nargs="?", help="a list's name")
    ref.add_argument("file", nargs="?", type=Path, help="for load: the file")
    ref.add_argument("--by", help="for load: who loads it")
    sets = sub.add_parser(
        "settings",
        help="the settings of reference knowledge the database holds: show, set, or reset one",
        description="A setting is a value a person may change, such as how many kilometres "
        "from a recorded place an event still counts as near it. `show` lists each with its "
        "value, its default, its bounds and who set it. `set <name> <value> --by <who>` changes "
        "one: it is checked against the setting's kind and bounds, and stays through a fill. "
        "`reset <name>` gives one back to its default.",
    )
    sets.add_argument("what", choices=("show", "set", "reset"))
    sets.add_argument("name", nargs="?", help="a setting's name")
    sets.add_argument("value", nargs="?", help="for set: the value")
    sets.add_argument("--by", help="for set: who sets it")
    src = sub.add_parser(
        "sources",
        help="the list of sources the database holds: show it, fill it, or change it",
        description="The list of sources is data in the database. `show` prints it. `fill` "
        "writes the shipped list and the deployment's own file into it, as every command that "
        "writes does first; what a person changed stays. `load` puts the sources of a file in as "
        "a person's own, and disables the shipped ones it does without. `enable`, `disable`, "
        "`remove` and `reset` take a source's name; `reset` gives a source a person changed back "
        "to the shipped list or the file. Every change is logged with who made it.",
    )
    src.add_argument(
        "what", choices=("show", "fill", "load", "enable", "disable", "remove", "reset")
    )
    src.add_argument("target", nargs="?", help="for load: a file; else: a source's name")
    src.add_argument("--by", help="who changes it; needed for all but show and fill")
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
    assess = sub.add_parser("assess", help="what a loaded dataset is worth, in numbers")
    assess.add_argument("name", help="a known name, or provider/dataset as `list` prints it")
    undo = sub.add_parser("undo", help="take back a dataset's newest release")
    undo.add_argument("name", help="a known name, or provider/dataset as `list` prints it")
    args = parser.parse_args(list(argv))
    args.command = "knowledge"
    return args


def _describe(args: argparse.Namespace) -> int:
    """Print a vertical's page, or count its inventory on what is loaded."""
    from podcast_scraper import knowledge_describe

    try:
        if args.count:
            from podcast_scraper.db.engines import corpus_ro_engine, read_connection

            knowledge_describe.describe(args.module)
            with read_connection(corpus_ro_engine()) as conn:
                counted = knowledge_describe.inventory(conn, args.module)
            today = datetime.now(timezone.utc).date().isoformat()
            print(json.dumps({"measured_on": today, **counted}, indent=2))
            return 0
        kept = json.loads(args.inventory.read_text(encoding="utf-8")) if args.inventory else None
        print(knowledge_describe.describe(args.module, kept), end="")
    except (knowledge_describe.NoSuchVertical, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"cannot describe: {exc}", file=sys.stderr)
        return 2
    return 0


def _same(args: argparse.Namespace, engine: Any, order: Sequence[str]) -> int:
    """Store the joins, or a person's word on two entities and the joins that follow from it."""
    from podcast_scraper.db import knowledge_same

    if args.what == "decisions":
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        with read_connection(corpus_ro_engine()) as conn:
            print(json.dumps(knowledge_same.decisions(conn), indent=2))
        return 0
    if args.what == "answers":
        from podcast_scraper.db import knowledge_check
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        with read_connection(corpus_ro_engine()) as conn:
            print(json.dumps(knowledge_check.answers(conn), indent=2))
        return 0
    if args.what == "check":
        return _check(args, engine, order)
    said: Any = None
    if args.what != "rebuild":
        if len(args.ids) != 2 or not (args.by or "").strip():
            print(f"`same {args.what}` takes two ids and --by", file=sys.stderr)
            return 2
    from podcast_scraper import ontology
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.leases import LeaseRefused

    try:
        with (
            store.writing(engine, f"same-{args.what}"),
            engine.begin() as conn,
            ontology.within(ontology.for_writing(conn)),
        ):
            if args.what == "withdraw":
                said = {"withdrawn": knowledge_same.withdraw(conn, *args.ids, by=args.by)}
            elif args.what != "rebuild":
                kind = knowledge_same.SAME if args.what == "join" else knowledge_same.APART
                said = knowledge_same.decide(
                    conn, *args.ids, kind=kind, reviewer=args.by, reason=args.reason
                )
            stored = knowledge_same.rebuild(conn, order)
    except (knowledge_same.DecisionRefused, LeaseRefused) as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"decision": said, "stored": stored} if said else stored, indent=2))
    return 0


#: How many answers are kept at a time, so that a run that is stopped keeps what it asked.
_KEPT_AT_A_TIME = 25
#: After this many questions in a row that the provider fails, the run stops.
_FAILS = 5


def _asker(path: str) -> tuple[Any, str]:
    """The function that puts a use case to the summary provider of the configuration at
    ``path``, and the name the answers are kept under: the provider and its model."""
    from podcast_scraper import config
    from podcast_scraper.summarization.factory import create_summarization_provider
    from podcast_scraper.utils.provider_metrics import ProviderCallMetrics

    cfg = config.Config(**config.load_config_file(path))
    provider: Any = create_summarization_provider(cfg)
    provider.initialize()
    model = getattr(cfg, f"{cfg.summary_provider}_summary_model", None) or cfg.summary_model

    def ask(use: Any) -> str:
        reply = provider.summarize(
            text="",
            episode_title=None,
            episode_description=None,
            params={"use_case": use},
            pipeline_metrics=None,
            call_metrics=ProviderCallMetrics(),
        )
        return str(reply.get("summary") or "") if isinstance(reply, dict) else str(reply or "")

    return ask, f"{cfg.summary_provider}:{model}"


def _check(args: argparse.Namespace, engine: Any, order: Sequence[str]) -> int:
    """Put the proposed pairs to the configured language model, keep its answers, and rebuild.
    No lock is held while the model is asked: the pairs are read first, and the answers are
    written a few at a time."""
    from podcast_scraper import knowledge_check as kc, ontology
    from podcast_scraper.db import knowledge_check, knowledge_same, knowledge_store as store
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection
    from podcast_scraper.db.leases import LeaseRefused

    if not args.config or args.limit < 0:
        print(
            "`same check` takes --config, the configuration whose provider is asked, and a "
            "--limit that is not negative",
            file=sys.stderr,
        )
        return 2
    try:
        ask, checker = _asker(args.config)
    except Exception as exc:  # noqa: BLE001 - whatever stops a provider from starting
        print(f"no provider to ask, nothing was written: {exc}", file=sys.stderr)
        return 1
    with read_connection(corpus_ro_engine()) as conn:
        questions, settled, stale, passed_over = knowledge_check.pending(conn, checker, order)
    said: dict[str, int] = {}
    left = max(0, len(questions) - args.limit)
    rows, fails, stopped = list(settled), 0, ""
    stored: Any = None

    def keep(these: list) -> None:
        if these:
            with store.writing(engine, "same-check"), engine.begin() as conn:
                knowledge_check.record(conn, these)

    try:
        # First of all: no join rests on an answer to a question that is no longer the pair's.
        if stale:
            with store.writing(engine, "same-check"), engine.begin() as conn:
                knowledge_check.forget(conn, stale)
        for question in questions[: args.limit]:
            use = kc.use_case(question.rule, question.why, question.first, question.second)
            try:
                got = kc.answer_of(ask(use))
            except Exception as exc:  # noqa: BLE001 - one question lost, the run goes on
                fails += 1
                said["the provider failed"] = said.get("the provider failed", 0) + 1
                if fails >= _FAILS:
                    stopped = f"the provider failed {_FAILS} times in a row: {exc}"
                    break
                continue
            fails = 0
            if got is None:
                said["a reply that is no answer"] = said.get("a reply that is no answer", 0) + 1
                continue
            said[got[0]] = said.get(got[0], 0) + 1
            rows.append(knowledge_check.answered(question, got[0], got[1], checker))
            if len(rows) >= _KEPT_AT_A_TIME:
                keep(rows)
                rows = []
        keep(rows)
        with (
            store.writing(engine, "same-rebuild"),
            engine.begin() as conn,
            ontology.within(ontology.for_writing(conn)),
        ):
            stored = knowledge_same.rebuild(conn, order)
    except LeaseRefused as exc:
        # Somebody else is writing. What was kept stays kept; the rest is asked at the next run.
        stopped = f"another writer holds the knowledge base: {exc}"
    report = {
        "checker": checker,
        "question": kc.QUESTION,
        "asked": sum(v for k, v in said.items()),
        "answers": said,
        "answered_without_asking": len(settled),
        "passed_over": passed_over,
        "left_for_the_next_run": left,
        "stored": stored,
    }
    if stopped:
        report["stopped"] = stopped
    print(json.dumps(report, indent=2))
    return 1 if stopped else 0


def _ontology(args: argparse.Namespace) -> int:
    """Show the ontology the database holds, fill it from the seed, or load one module."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import ontology
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import corpus_ro_engine, pipeline_rw_engine, read_connection
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.knowledge_types import TypeRegistryError

    if args.what == "show":
        with read_connection(corpus_ro_engine()) as conn:
            held = ontology.stored(conn)
        for m in held:
            core = m.name == ontology.CORE
            things = m.core_types if core else m.entity_types
            links = m.core_relationships if core else m.relationship_types
            print(
                f"{m.name:10} {m.version:6} {len(things):3} {'core' if core else 'entity'} types "
                f"{len(links):3} {'core relationships' if core else 'relationship types'} "
                f"{len(m.questions):2} questions  {m.title}"
            )
        if not held:
            print("the database holds no ontology yet: `knowledge ontology fill`", file=sys.stderr)
        return 0
    if args.what == "load" and (args.file is None or not (args.by or "").strip()):
        print("`ontology load` takes the module's file and --by", file=sys.stderr)
        return 2
    if args.what in ("remove", "reset") and args.file is None:
        print(f"`ontology {args.what}` takes the module's name", file=sys.stderr)
        return 2
    engine = pipeline_rw_engine()
    try:
        with store.writing(engine, f"ontology-{args.what}"), engine.begin() as conn:
            if args.what == "fill":
                print(json.dumps({"loaded": ontology.ensure(conn), "kept": ontology.kept(conn)}))
            elif args.what == "reset":
                name = str(args.file)
                print(json.dumps({"module": name, "written": ontology.reset(conn, name)}))
            elif args.what == "remove":
                name = str(args.file)
                print(json.dumps({"module": name, "removed": ontology.remove(conn, name)}))
            else:
                module = ontology.read(args.file)
                written = ontology.load(conn, module, by=args.by.strip())
                said = {"module": module.name, "version": module.version, "written": written}
                print(json.dumps(said))
    except (TypeRegistryError, LeaseRefused, OSError, ValueError, SQLAlchemyError) as exc:
        print(f"refused, nothing was written: {str(exc).splitlines()[0]}", file=sys.stderr)
        return 1
    return 0


def _mappings(args: argparse.Namespace) -> int:
    """Show the mappings the database holds, fill them from the seed, load a file of them, or
    give one back to the build."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import knowledge_mappings as km, ontology
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import (
        corpus_ro_engine,
        DatabaseNotReady,
        pipeline_rw_engine,
        read_connection,
    )
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.db.settings import DatabaseNotConfigured
    from podcast_scraper.knowledge_types import TypeRegistryError

    by = (args.by or "").strip()
    if args.what == "load" and (not args.target or not by):
        print("`mappings load` takes a file and --by", file=sys.stderr)
        return 2
    if args.what == "reset" and not args.target:
        print("`mappings reset` takes a mapping's name", file=sys.stderr)
        return 2
    refusals = (
        ValueError,
        TypeRegistryError,
        LeaseRefused,
        DatabaseNotConfigured,
        DatabaseNotReady,
        SQLAlchemyError,
    )
    try:
        if args.what == "show":
            with read_connection(corpus_ro_engine()) as conn:
                held, whose = km.stored(conn), km.owners(conn)
            if args.target:
                found = [m for m in held if m.name == args.target]
                if not found:
                    print(f"the database holds no mapping {args.target!r}", file=sys.stderr)
                    return 1
                # A file that `mappings load` reads: the whole mapping, to start one's own from.
                print(km.as_file(found), end="")
                return 0
            for m in held:
                print(
                    f"{m.name:18} {m.version:6} {len(m.terms()):3} terms  "
                    f"{len(m.entity_types_stated):2} entity types "
                    f"{len(m.relationship_types_stated):2} relationship types  "
                    f"loaded by {whose[m.name]}"
                )
            if not held:
                print(
                    "the database holds no mappings yet: `knowledge mappings fill`", file=sys.stderr
                )
            return 0
        engine = pipeline_rw_engine()
        with store.writing(engine, f"mappings-{args.what}"), engine.begin() as conn:
            ontology.ensure(conn)
            said: Any = {"loaded": km.ensure(conn), "kept": km.kept(conn)}
            if args.what == "load":
                read_with = {(r.mapping or kind) for kind, (r, _s) in _readers().items()}
                given = km.read(Path(args.target))
                said = {m.name: km.load(conn, m, by=by) for m in given}
                unused = sorted(m.name for m in given if m.name not in read_with)
                if unused:
                    print(
                        f"no reader of this build reads with: {', '.join(unused)}", file=sys.stderr
                    )
            elif args.what == "reset":
                said = {"mapping": args.target, "written": km.reset(conn, args.target)}
            print(json.dumps(said))
    except refusals as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    km.forget()
    return 0


def _readers() -> dict[str, tuple[Any, Any]]:
    """Every reader of this build, by its short name."""
    from podcast_scraper.extensions import load_extensions

    return {
        kind: (reader, extension.name)
        for extension in load_extensions()
        for kind, reader in extension.dataset_readers.items()
    }


def _reference(args: argparse.Namespace) -> int:
    """Show the reference lists the database holds, fill them, load one, or give one back."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import knowledge_reference as kr
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import (
        corpus_ro_engine,
        DatabaseNotReady,
        pipeline_rw_engine,
        read_connection,
    )
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.db.settings import DatabaseNotConfigured

    by = (args.by or "").strip()
    if args.what == "load" and (not args.name or args.file is None or not by):
        print("`reference load` takes a list's name, a file and --by", file=sys.stderr)
        return 2
    if args.what == "reset" and not args.name:
        print("`reference reset` takes a list's name", file=sys.stderr)
        return 2
    refusals = (ValueError, LeaseRefused, DatabaseNotConfigured, DatabaseNotReady, SQLAlchemyError)
    try:
        if args.what == "show":
            with read_connection(corpus_ro_engine()) as conn:
                have = kr.held(conn)
                whole = kr.stored(conn, args.name) if args.name else None
            if args.name:
                if whole is None:
                    print(f"the database holds no list {args.name!r}", file=sys.stderr)
                    return 1
                print(json.dumps(whole.document, ensure_ascii=False, indent=1))
                return 0
            for name, (version, _sha, loaded_by) in sorted(have.items()):
                known = kr.lists()
                about = known[name].about if name in known else ""
                print(f"{name:20} {version:6} loaded by {loaded_by}  {about}")
            if not have:
                print(
                    "the database holds no lists yet: `knowledge reference fill`", file=sys.stderr
                )
            return 0
        engine = pipeline_rw_engine()
        with store.writing(engine, f"reference-{args.what}"), engine.begin() as conn:
            said: Any = {"loaded": kr.ensure(conn), "kept": kr.kept(conn)}
            if args.what == "load":
                written = kr.load(conn, kr.read(args.name, args.file), by=by)
                said = {"list": args.name, "written": written}
            elif args.what == "reset":
                said = {"list": args.name, "written": kr.reset(conn, args.name)}
            print(json.dumps(said))
    except refusals as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    kr.forget()
    return 0


def _settings(args: argparse.Namespace) -> int:
    """Show the settings the database holds, set one as a person, or give one back."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import knowledge_settings as ks
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import (
        corpus_ro_engine,
        DatabaseNotReady,
        pipeline_rw_engine,
        read_connection,
    )
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.db.settings import DatabaseNotConfigured

    by = (args.by or "").strip()
    if args.what == "set" and (not args.name or args.value is None or not by):
        print("`settings set` takes a setting's name, a value and --by", file=sys.stderr)
        return 2
    if args.what == "reset" and not args.name:
        print("`settings reset` takes a setting's name", file=sys.stderr)
        return 2
    refusals = (ValueError, LeaseRefused, DatabaseNotConfigured, DatabaseNotReady, SQLAlchemyError)
    try:
        if args.what == "show":
            with read_connection(corpus_ro_engine()) as conn:
                have = ks.stored(conn)
            rows = [
                {
                    "name": name,
                    "value": have[name][0] if name in have else one.default,
                    "default": one.default,
                    "set_by": have[name][1] if name in have else "nobody: the default is read",
                    "minimum": one.minimum,
                    "maximum": one.maximum,
                    "about": one.about,
                }
                for name, one in ks.declared().items()
            ]
            print(json.dumps(rows, indent=2))
            return 0
        engine = pipeline_rw_engine()
        with store.writing(engine, f"settings-{args.what}"), engine.begin() as conn:
            ks.ensure(conn)
            if args.what == "set":
                taken = ks.set_value(conn, args.name, args.value, by=by)
            else:
                taken = ks.reset(conn, args.name)
            print(json.dumps({"setting": args.name, "value": taken}))
    except refusals as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    ks.forget()
    return 0


def _sources(args: argparse.Namespace) -> int:
    """Show the list of sources the database holds, fill it, or change it as a person."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import knowledge_sources as ks, ontology
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import corpus_ro_engine, pipeline_rw_engine, read_connection
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.db.settings import DatabaseNotConfigured
    from podcast_scraper.knowledge_types import TypeRegistryError

    by = (args.by or "").strip()
    if args.what not in ("show", "fill") and (not args.target or not by):
        wants = "file" if args.what == "load" else "name"
        print(f"`sources {args.what}` takes a {wants} and --by", file=sys.stderr)
        return 2
    refusals = (
        ks.SourceError,
        TypeRegistryError,
        LeaseRefused,
        DatabaseNotConfigured,
        OSError,
        SQLAlchemyError,
    )
    try:
        if args.what == "show":
            with read_connection(corpus_ro_engine()) as conn:
                held = ks.stored(conn)
            rows = [
                {
                    "name": h.source.name,
                    "enabled": h.enabled,
                    "enabled_by": h.enabled_by,
                    "came_from": h.came_from,
                    "changed_by_a_person": h.own,
                    "changed_by": h.changed_by,
                    **ks.describe([h.source])[0],
                }
                for h in held
            ]
            print(json.dumps(rows, indent=2))
            if not held:
                print(
                    "the database holds no sources yet: `knowledge sources fill`", file=sys.stderr
                )
            return 0
        engine = pipeline_rw_engine()
        with store.writing(engine, f"sources-{args.what}"), engine.begin() as conn:
            # A person changes the filled list: the shipped sources are there to change,
            # disable or do without.
            ontology.ensure(conn)
            said: Any = ks.ensure(conn)
            if args.what == "load":
                sources, without = ks.read_file(Path(args.target))
                said = {n: "disabled" for n in without if ks.enable(conn, n, False, by=by)}
                said.update({s.name: ks.put(conn, s, by=by) for s in sources})
            elif args.what == "remove":
                said = {"source": args.target, "removed": ks.remove(conn, args.target, by=by)}
            elif args.what == "reset":
                said = ks.reset(conn, args.target, by=by)
            elif args.what in ("enable", "disable"):
                on = args.what == "enable"
                said = {"source": args.target, "changed": ks.enable(conn, args.target, on, by=by)}
            print(json.dumps(said))
    except refusals as exc:
        # The whole reason: it never repeats what was written in a source (a key might be).
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    return 0


#: The commands that write reference knowledge: the ontology is filled before they start.
_WRITES = ("load", "refresh", "same", "show", "undo")


def _filled() -> int:
    """Fill the ontology and the list of sources from their seeds, the ontology first: a build
    that brings a new type and a source that asserts it must be able to load both."""
    from sqlalchemy.exc import SQLAlchemyError

    from podcast_scraper import (
        knowledge_mappings,
        knowledge_reference,
        knowledge_settings,
        knowledge_sources,
        ontology,
    )
    from podcast_scraper.db import knowledge_store as store
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.knowledge_types import TypeRegistryError

    engine = pipeline_rw_engine()
    try:
        with store.writing(engine, "fill"), engine.begin() as conn:
            ontology.ensure(conn)
            knowledge_mappings.ensure(conn)
            knowledge_reference.ensure(conn)
            knowledge_settings.ensure(conn)
            knowledge_sources.ensure(conn)
    except (TypeRegistryError, ValueError, LeaseRefused, SQLAlchemyError) as exc:
        # ValueError: a list of sources or a mapping that does not read.
        print(f"refused, nothing was written: filling the database: {exc}", file=sys.stderr)
        return 1
    ontology.forget()
    knowledge_mappings.forget()
    knowledge_reference.forget()
    knowledge_settings.forget()
    return 0


def run_knowledge_cli(args: argparse.Namespace, log: logging.Logger) -> int:
    """Run one ``knowledge`` command and return its exit code."""
    from podcast_scraper.knowledge_sources import SourceError

    # Before the sources are read: these two must work when sources and ontology do not fit.
    if args.action == "describe":
        return _describe(args)
    if args.action == "ontology":
        return _ontology(args)
    if args.action == "sources":
        return _sources(args)
    if args.action == "mappings":
        return _mappings(args)
    if args.action == "reference":
        return _reference(args)
    if args.action == "settings":
        return _settings(args)
    writes = args.action in _WRITES and not (
        args.action == "same" and args.what in ("decisions", "answers")
    )
    if writes and _filled():
        return 1
    try:
        specs = known()
    except SourceError as exc:
        print(
            f"the list of sources is not usable: {exc}. `knowledge sources show` and "
            "`knowledge ontology show` list what the database holds; `fill` fills either",
            file=sys.stderr,
        )
        return 1
    if args.action == "known":
        for name, (_, one) in specs.items():
            print(f"{name:22} {one.title}  [{one.licence}]")
        return 0
    return _run(args, specs)


def _run(args: argparse.Namespace, specs: Mapping[str, tuple[Reader, DatasetSpec]]) -> int:
    """Run a command that reads or writes what is loaded, over the known sources."""
    from podcast_scraper import knowledge_mappings, ontology
    from podcast_scraper.db import knowledge, knowledge_store as store
    from podcast_scraper.db.analyze import AnalyzeRefused
    from podcast_scraper.db.engines import pipeline_rw_engine
    from podcast_scraper.db.leases import LeaseRefused
    from podcast_scraper.knowledge_data import UnreadableDataset
    from podcast_scraper.knowledge_mappings import MappingError
    from podcast_scraper.knowledge_types import TypeRegistryError

    if args.action in ("list", "joins", "expect"):
        # What only reads asks as a reader does, not with the pipeline's rights.
        from podcast_scraper import knowledge_expect
        from podcast_scraper.db import knowledge_members
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        with read_connection(corpus_ro_engine()) as conn:
            if args.action == "expect":
                try:
                    checked = knowledge_expect.check(conn, knowledge_expect.rows(args.file))
                except (knowledge_expect.BadExpectation, OSError) as exc:
                    print(f"cannot ask: {exc}", file=sys.stderr)
                    return 2
                print(json.dumps(checked, indent=2))
                if not checked["asked"]:
                    # Nothing asked is not a pass: no installed module brings expected answers.
                    print("nothing was asked: no module brings expected answers", file=sys.stderr)
                    return 2
                return 0 if checked["hold"] == checked["asked"] else 1
            if args.action == "list":
                print(json.dumps(knowledge.dataset_list(conn), indent=2))
                return 0
            order = [f"{s.provider}/{s.dataset_id}" for _reader, s in specs.values()]
            made = knowledge_members.evidence if args.evidence else knowledge_members.report
            print(json.dumps(made(conn, order), indent=2))
        return 0
    engine = pipeline_rw_engine()
    if args.action == "same":
        return _same(
            args, engine, [f"{s.provider}/{s.dataset_id}" for _reader, s in specs.values()]
        )
    if args.action == "refresh":
        from podcast_scraper.knowledge_refresh import refresh

        refreshed = refresh(engine)
        print(json.dumps(refreshed.as_dict(), indent=2))
        return 1 if refreshed.failed else 0
    # A dataset stays manageable when the module that reads it is gone: `show` and `undo` take the
    # id its row has.
    reader: Optional[Reader]
    spec: Optional[DatasetSpec]
    reader, spec = specs.get(args.name, (None, None))
    provider, _, dataset_id = args.name.partition("/")
    if spec is not None:
        provider, dataset_id = spec.provider, spec.dataset_id
    if (reader is None or spec is None) and (args.action in ("load", "held") or not dataset_id):
        print(f"unknown dataset {args.name!r}: see `knowledge known`", file=sys.stderr)
        return 2
    if args.action == "assess":
        from podcast_scraper.db import knowledge_assess
        from podcast_scraper.db.engines import corpus_ro_engine, read_connection

        try:
            with read_connection(corpus_ro_engine()) as conn:
                print(json.dumps(knowledge_assess.assess(conn, provider, dataset_id), indent=2))
        except knowledge_assess.NotLoaded as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0
    try:
        release, file = None, None
        if args.action in ("load", "held"):
            # Fetched and read before any transaction is open: a transaction holds no file read
            # and no call to another machine.
            assert reader is not None and spec is not None  # refused above
            if args.file and args.file.stat().st_size > MAX_BYTES:
                raise store.ReleaseRefused(f"{args.file} is larger than {MAX_BYTES} bytes")
            raw = args.file.read_bytes() if args.file else fetched(reader, spec)
            # Read with the mappings of the database this command writes to.
            with engine.connect() as asked:
                pinned = {m.name: m for m in knowledge_mappings.stored(asked)}
            with knowledge_mappings.within(pinned or knowledge_mappings.current()):
                release, version = read(reader, spec, raw)
            if args.action == "load":
                file = store.Fetched(raw, spec.url, datetime.now(timezone.utc), version)
        if args.action == "held":
            from podcast_scraper.db.engines import corpus_ro_engine, read_connection

            assert release is not None
            with read_connection(corpus_ro_engine()) as conn:
                print(json.dumps(store.held_by_others(conn, release), indent=2))
            return 0
        with (
            store.writing(engine, args.action),
            engine.begin() as conn,
            ontology.within(ontology.for_writing(conn)) as types,
        ):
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
                assert spec is not None and release is not None and file is not None
                report = store.load_release(
                    conn,
                    spec,
                    dated(release, spec),
                    file,
                    types,
                    allow_loss=args.allow_loss,
                    allow_older=args.allow_older,
                )
                print(json.dumps(report.as_dict()))
            # Which entities are one depends on what is loaded and shown: worked out again.
            from podcast_scraper.db import knowledge_same

            order = [f"{s.provider}/{s.dataset_id}" for _reader, s in specs.values()]
            knowledge_same.rebuild(conn, order)
    except (
        store.ReleaseRefused,
        AnalyzeRefused,
        UnreadableDataset,
        LeaseRefused,
        TypeRegistryError,
        MappingError,
    ) as exc:
        print(f"refused, nothing was written: {exc}", file=sys.stderr)
        return 1
    return 0
