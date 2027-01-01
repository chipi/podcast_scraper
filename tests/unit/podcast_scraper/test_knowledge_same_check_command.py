"""`knowledge same check`: the run that puts the proposed pairs to the configured model. The
database and the provider are stand-ins here; ``db/test_db_knowledge_check`` holds the rest."""

from __future__ import annotations

import argparse
import contextlib
import json
from typing import Any

import pytest

from podcast_scraper import knowledge_check as kc, knowledge_cli as cli
from podcast_scraper.db import knowledge_check as check

pytestmark = pytest.mark.unit

SIDE = kc.Side("x", (kc.Said("C", "One", (("Description", "x" * 50),)),))


def _question(n: int) -> check.Question:
    return check.Question(f"a{n:03d}", f"b{n:03d}", "rule", "why", SIDE, SIDE, f"hash{n}")


class _Engine:
    @contextlib.contextmanager
    def begin(self) -> Any:
        yield "conn"


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Any:
    """Run the command over ``questions`` with ``replies``; gives the exit code, the report and
    the rows that were kept, in the batches they were kept in."""
    from podcast_scraper import ontology
    from podcast_scraper.db import engines, knowledge_same, knowledge_store

    def go(
        questions: list, replies: list, limit: int = 2000, settled: tuple = (), stale: tuple = ()
    ) -> Any:
        kept: list[Any] = []
        given = iter(replies)

        def ask(_use: Any) -> str:
            reply = next(given)
            if isinstance(reply, Exception):
                raise reply
            return str(reply)

        monkeypatch.setattr(cli, "_asker", lambda path: (ask, "test:model"))
        found = (questions, list(settled), list(stale), {"x": 1})
        monkeypatch.setattr(check, "pending", lambda *a: found)
        monkeypatch.setattr(check, "record", lambda conn, rows: kept.append(list(rows)))
        monkeypatch.setattr(check, "forget", lambda conn, pairs: kept.append(("forgot", pairs)))
        monkeypatch.setattr(knowledge_same, "rebuild", lambda conn, order: {"sets": 7})
        monkeypatch.setattr(knowledge_store, "writing", lambda *a: contextlib.nullcontext())
        monkeypatch.setattr(engines, "corpus_ro_engine", lambda: None)
        monkeypatch.setattr(engines, "read_connection", lambda e: contextlib.nullcontext("conn"))
        monkeypatch.setattr(ontology, "for_writing", lambda conn: None)
        monkeypatch.setattr(ontology, "within", lambda known: contextlib.nullcontext())
        args = argparse.Namespace(what="check", config="provider.yaml", limit=limit, ids=[])
        code = cli._check(args, _Engine(), [])
        out = capsys.readouterr()
        return code, (json.loads(out.out) if out.out.strip() else out.err), kept

    return go


def test_answers_are_kept_and_a_reply_that_is_no_answer_is_counted_and_not_kept(run: Any) -> None:
    replies = [
        '{"answer": "same", "reason": "one actor"}',
        "I think they are the same.",
        '{"answer": "apart", "reason": "two programs"}',
        '{"answer": "cannot_tell"}',
    ]
    code, report, kept = run([_question(n) for n in range(4)], replies)
    assert code == 0
    assert report["answers"] == {
        "same": 1,
        "a reply that is no answer": 1,
        "apart": 1,
        "cannot_tell": 1,
    }
    assert (report["checker"], report["question"]) == ("test:model", kc.QUESTION)
    assert report["passed_over"] == {"x": 1} and report["stored"] == {"sets": 7}
    rows = [row for batch in kept for row in batch]
    assert [(r["a"], r["answer"], r["reason"], r["read_hash"]) for r in rows] == [
        ("a000", "same", "one actor", "hash0"),
        ("a002", "apart", "two programs", "hash2"),
        ("a003", "cannot_tell", "", "hash3"),
    ]
    assert all(r["checker"] == "test:model" and r["why"] == "why" for r in rows)


def test_no_more_than_the_limit_is_asked_and_the_rest_is_said(run: Any) -> None:
    same = '{"answer": "same", "reason": "r"}'
    settled = ({"a": "s", "b": "t", "answer": "cannot_tell"},)
    code, report, kept = run([_question(n) for n in range(60)], [same] * 60, 52, settled)
    assert code == 0 and report["asked"] == 52 and report["left_for_the_next_run"] == 8
    assert report["answered_without_asking"] == 1
    # Kept a few at a time, so that a run that is stopped keeps what it asked.
    assert [len(batch) for batch in kept] == [25, 25, 3]
    assert kept[0][0] == settled[0]


def test_a_provider_that_keeps_failing_stops_the_run_and_what_was_asked_is_kept(run: Any) -> None:
    same = '{"answer": "same", "reason": "r"}'
    down = RuntimeError("connection refused")
    replies = [same, down, same, *[down] * 5, same]
    code, report, kept = run([_question(n) for n in range(20)], replies)
    assert code == 1
    assert report["answers"] == {"same": 2, "the provider failed": 6}
    assert "failed 5 times in a row: connection refused" in report["stopped"]
    assert [r["a"] for batch in kept for r in batch] == ["a000", "a002"]


def test_stale_answers_are_taken_away_before_anything_is_asked(run: Any) -> None:
    """A join must not rest on an answer to a question that is no longer the pair's, also when
    the new reply cannot be read or the provider is down."""
    stale = (("a000", "b000"),)
    code, report, kept = run([_question(0)], ["no answer at all"], stale=stale)
    assert code == 0 and report["answers"] == {"a reply that is no answer": 1}
    assert kept == [("forgot", [("a000", "b000")])]


def test_a_writer_that_holds_the_knowledge_base_stops_the_run_with_a_report(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.db import knowledge_store
    from podcast_scraper.db.leases import LeaseRefused

    same = '{"answer": "same", "reason": "r"}'

    def refuse(*_a: Any) -> Any:
        raise LeaseRefused("a migration is running")

    code, report, _kept = run([_question(0)], [same])
    assert code == 0
    original = knowledge_store.writing
    monkeypatch.setattr(knowledge_store, "writing", refuse)
    args = argparse.Namespace(what="check", config="provider.yaml", limit=5, ids=[])
    assert cli._check(args, _Engine(), []) == 1
    monkeypatch.setattr(knowledge_store, "writing", original)


def test_the_check_needs_a_configuration_and_a_provider_that_starts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(what="check", config=None, limit=5, ids=[])
    assert cli._check(args, _Engine(), []) == 2
    assert "takes --config" in capsys.readouterr().err
    args = argparse.Namespace(what="check", config="x.yaml", limit=-1, ids=[])
    assert cli._check(args, _Engine(), []) == 2
    assert "not negative" in capsys.readouterr().err
    args = argparse.Namespace(what="check", config=None, limit=5, ids=[])

    def broken(path: str) -> Any:
        raise ValueError("no such provider")

    monkeypatch.setattr(cli, "_asker", broken)
    args.config = "x.yaml"
    assert cli._check(args, _Engine(), []) == 1
    assert "no provider to ask, nothing was written: no such provider" in capsys.readouterr().err
