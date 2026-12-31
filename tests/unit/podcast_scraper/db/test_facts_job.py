"""A run of the facts job on the test database: what it reads, what it stores and when it refuses
(RFC-150 §2). The models are plain functions."""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine

from podcast_scraper.db.schema import content_items, item_facts, item_readings, sources
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.facts import job, prompts
from podcast_scraper.facts.methods import Method, ModelSpec
from podcast_scraper.facts.reading import Reply
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_facts import item as _item  # noqa: F401

pytestmark = pytest.mark.unit

HOME = ModelSpec(endpoint="box", model="small", outside=False, usd_in=0, usd_out=0)
AWAY = ModelSpec(endpoint="far", model="small", outside=True, usd_in=1, usd_out=1)
FACT = {"a": "The mill", "b": "the river", "quote": "The mill needs the river"}


@pytest.fixture
def served(url: str) -> Iterator[tuple[Engine, str]]:  # noqa: F811
    """The engine of a corpus with one item that has a text, committed, and its show's id."""
    engine = create_engine(normalize_url(url))
    with engine.begin() as conn:
        made = _item.__wrapped__(conn)  # type: ignore[attr-defined]
        show = conn.execute(
            select(sources.c.natural_id)
            .join(content_items, content_items.c.source_id == sources.c.source_id)
            .where(content_items.c.item_id == made.id)
        ).scalar_one()
    yield engine, str(show)
    engine.dispose()
    _empty_corpus(url)


class _Model:
    """Finds ``FACT`` where its words stand, says right step by step, and names the role
    ``role`` each time it is asked what the one thing is to the other."""

    model = "small-1"

    def __init__(self, role: str = prompts.KEEPS) -> None:
        self.role, self.asked = role, 0

    def __call__(self, prompt: str, _max_tokens: int) -> Reply:
        self.asked += 1
        if "Answer with JSON only, no other text" in prompt:
            pid = prompt.split("Passages:\n\n[")[1].split("]")[0]
            found = [FACT] if FACT["quote"] in prompt else []
            return Reply(json.dumps({"p": pid, "facts": found}), 5, 5, self.model)
        if "VERDICT" in prompt:
            return Reply("1. so\nVERDICT: right", 5, 5, self.model)
        wanted = prompts.ROLES[self.role] % {"a": FACT["a"], "b": FACT["b"]}
        letter = next(line[0] for line in prompt.splitlines() if line[3:] == wanted)
        return Reply(f"so\nANSWER: {letter}", 5, 5, self.model)


def _stored(engine: Engine) -> list[tuple[Any, ...]]:
    with engine.connect() as conn:
        rows = select(item_facts.c.from_text, item_facts.c.to_text, item_facts.c.verdict)
        return [tuple(r) for r in conn.execute(rows)]


def test_the_free_method_reads_an_item_once_and_only_proposes(served: tuple[Engine, str]) -> None:
    engine, show = served
    method = Method(per_request=1, check="careful", proposes=True, finder=HOME, checker=HOME)
    model = _Model()
    first = job.run(
        engine, "local-t", method, [show], budget_usd=0, max_items=5, connect=lambda _s: model
    )
    assert first.items["read"] == 1 and first.spent_usd == 0 and first.stopped is None
    assert first.counts["checked: right"] == 1
    assert _stored(engine) == [("The mill", "the river", "unsure")]
    with engine.connect() as conn:
        assert list(conn.execute(select(item_readings.c.method)).scalars()) == ["local-t"]
    asked = model.asked
    again = job.run(
        engine, "local-t", method, [show], budget_usd=0, max_items=5, connect=lambda _s: model
    )
    assert again.items["read before"] == 1 and "read" not in again.items and model.asked == asked


def test_a_role_other_than_use_refuses_the_fact(served: tuple[Engine, str]) -> None:
    engine, show = served
    method = Method(per_request=1, check="careful", proposes=True, finder=HOME, checker=HOME)
    model = _Model("affects")
    job.run(engine, "local-t", method, [show], budget_usd=0, max_items=5, connect=lambda _s: model)
    assert _stored(engine) == [("The mill", "the river", "wrong")]


def test_what_a_run_is_refused_for(served: tuple[Engine, str]) -> None:
    engine, show = served
    paid = Method(finder=AWAY, checker=HOME)
    connect: Any = lambda _s: _Model()  # noqa: E731
    with pytest.raises(job.NotAllowed, match="outside provider"):
        job.run(engine, "paid", paid, [show], budget_usd=1, max_items=1, connect=connect)
    with pytest.raises(job.NotAllowed, match="name the shows"):
        job.run(engine, "paid", paid, [], budget_usd=1, max_items=1, connect=connect)
    with pytest.raises(job.NotAllowed, match="no such show: podcast:none"):
        free = Method(finder=HOME, checker=HOME)
        job.run(engine, "x", free, ["podcast:none"], budget_usd=0, max_items=1, connect=connect)
    # A model that answers under another name is refused, and nothing of it is stored.
    other = SimpleNamespace(model="another")
    stray = Method(per_request=1, finder=HOME, checker=HOME)
    said = job.run(
        engine,
        "x",
        stray,
        [show],
        budget_usd=0,
        max_items=1,
        connect=lambda _s: lambda _p, _n: Reply("[]", 1, 1, other.model),
    )
    assert said.items["unreadable"] >= 1 and _stored(engine) == []
