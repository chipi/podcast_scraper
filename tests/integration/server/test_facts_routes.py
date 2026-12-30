"""Reading facts and judging them, from the job's run to Studio's routes (RFC-150 §2, §4, §5)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, insert, select
from sqlalchemy.engine import Engine

from podcast_scraper.db import engines
from podcast_scraper.db.schema import content_items, documents, item_readings, segments, sources
from podcast_scraper.db.settings import ENV_CORPUS_RO_URL, ENV_PIPELINE_RW_URL, normalize_url
from podcast_scraper.facts import job
from podcast_scraper.facts.methods import Method
from podcast_scraper.facts.reading import Reply
from podcast_scraper.server.app import _OPERATOR_PUBLIC_READ_ROUTES, create_app
from podcast_scraper.server.app_operator_guard import is_operator_path
from podcast_scraper.server.routes import facts as facts_route
from tests.unit.podcast_scraper.db.test_corpus_writer import _empty_corpus
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401

pytestmark = [pytest.mark.integration]

SHOW = "podcast:facts-test"
BODY = "The mill needs the river. The baker affects the mill."
MODEL = {"endpoint": "test", "outside": False, "usd_in": 1.0, "usd_out": 1.0, "max_tokens": 100}
METHOD = Method.model_validate(
    {"finder": {**MODEL, "model": "find"}, "checker": {**MODEL, "model": "check"}}
)
FOUND = [
    {"a": "The mill", "b": "the river", "quote": "The mill needs the river"},
    {"a": "The baker", "b": "the mill", "quote": "The baker affects the mill"},
]


@pytest.fixture
def engine(url: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[Engine]:  # noqa: F811
    """Two served episodes of one show, the second in German."""
    for name in (ENV_PIPELINE_RW_URL, ENV_CORPUS_RO_URL):
        monkeypatch.setenv(name, url)
    engines.reset_engines()
    made = create_engine(normalize_url(url))
    with made.begin() as conn:
        source = conn.execute(
            insert(sources)
            .values(
                natural_id=SHOW, content_type="podcast_episode", title="Mills", audience="public"
            )
            .returning(sources.c.source_id)
        ).scalar_one()
        for n, language in (("1", "en-US"), ("2", "de")):
            item = conn.execute(
                insert(content_items)
                .values(
                    natural_id=f"episode:facts-{n}",
                    slug=f"facts-{n}",
                    source_id=source,
                    external_item_id=f"facts-{n}",
                    content_type="podcast_episode",
                    title=f"Episode {n}",
                    language=language,
                    audience="public",
                )
                .returning(content_items.c.item_id)
            ).scalar_one()
            document = conn.execute(
                insert(documents)
                .values(
                    item_id=item,
                    kind="transcript",
                    variant="raw",
                    body_sha256=hashlib.sha256(BODY.encode()).hexdigest(),
                )
                .returning(documents.c.document_id)
            ).scalar_one()
            conn.execute(
                insert(segments).values(
                    item_id=item, document_id=document, seq=0, text=BODY, start_ms=5000, end_ms=9000
                )
            )
    yield made
    made.dispose()
    engines.reset_engines()
    _empty_corpus(url)


class Models:
    """Both models of a method, as functions; ``down`` makes the finder's provider fail."""

    def __init__(self, down: bool = False) -> None:
        self.down = down
        self.calls: list[str] = []

    def __call__(self, spec: Any) -> Any:
        def ask(prompt: str, _max_tokens: int) -> Reply:
            self.calls.append(spec.model)
            if spec.model == "find":
                if self.down:
                    raise httpx.ConnectError("down")
                return Reply(json.dumps([{"p": "p001", "facts": FOUND}]), 1000, 1000, "find")
            right = 'Claim: "The mill"' in prompt
            return Reply(json.dumps({"verdict": "right" if right else "wrong"}), 10, 10, "check")

        return ask


def _run(engine: Engine, models: Models, **kw: Any) -> job.RunReport:
    asked: dict[str, Any] = {"budget_usd": 1.0, "max_items": 5, "connect": models, **kw}
    return job.run(engine, "m-1", kw.pop("method", METHOD), [SHOW], **asked)


def _readings(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(select(func.count()).select_from(item_readings)).scalar_one())


def test_a_run_reads_each_english_item_once(engine: Engine) -> None:
    models = Models()
    first = _run(engine, models)
    assert dict(first.items) == {"read": 1} and first.stopped is None
    assert first.counts["checked: right"] == 1 and first.counts["checked: wrong"] == 1
    assert first.spent_usd == pytest.approx(0.00204)
    calls = len(models.calls)
    assert dict(_run(engine, models).items) == {"read before": 1} and len(models.calls) == calls


def test_a_run_stops_at_its_budget_and_stores_nothing_half(engine: Engine) -> None:
    models = Models()
    report = _run(engine, models, budget_usd=0.0021)
    assert report.stopped and "budget" in report.stopped
    assert _readings(engine) == 0 and models.calls == ["find"]


def test_a_provider_that_is_down_ends_the_run(engine: Engine) -> None:
    report = _run(engine, Models(down=True))
    assert report.stopped == "the provider: ConnectError" and _readings(engine) == 0


def test_a_run_needs_its_shows_and_leave_to_send_the_text_out(engine: Engine) -> None:
    out = METHOD.model_copy(update={"finder": METHOD.finder.model_copy(update={"outside": True})})
    models = Models()
    ask = {"budget_usd": 1.0, "max_items": 1, "connect": models}
    with pytest.raises(job.NotAllowed, match="outside"):
        job.run(engine, "m-1", out, [SHOW], **ask)
    with pytest.raises(job.NotAllowed, match="podcast:none"):
        job.run(engine, "m-1", METHOD, ["podcast:none"], **ask)
    with pytest.raises(job.NotAllowed):
        job.run(engine, "m-1", METHOD, [], **ask)
    assert models.calls == []
    assert job.run(engine, "m-1", out, [SHOW], allow_outside=True, **ask).items["read"] == 1


def test_an_admin_reads_and_judges_facts(engine: Engine, tmp_path: Path) -> None:
    _run(engine, Models())
    client = TestClient(create_app(tmp_path, static_dir=None))
    got = client.get("/api/facts").json()
    assert got["total"] == 1
    (fact,) = got["facts"]
    assert (fact["from"], fact["to"], fact["start_ms"]) == ("The mill", "the river", 5000)
    assert fact["item"]["title"] == "Episode 1" and fact["source"]["title"] == "Mills"
    where = f"/api/facts/{fact['id']}/decision"
    said = client.put(where, json={"kind": "wrong", "reason": "a joke"})
    assert said.status_code == 200 and said.json()["decided"] == "wrong"
    assert client.get("/api/facts").json()["total"] == 0
    (hidden,) = client.get("/api/facts?state=wrong").json()["facts"]
    assert hidden["reason"] == "a joke" and hidden["reviewer"]
    assert client.put(where, json={"kind": None}).status_code == 200
    assert client.get("/api/facts?state=new").json()["total"] == 1
    assert client.get("/api/facts?state=refused").json()["total"] == 1


def test_what_the_routes_refuse(engine: Engine, tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path, static_dir=None))
    assert client.get("/api/facts?state=all").status_code == 422
    assert client.put("/api/facts/1/decision", json={"kind": "maybe"}).status_code == 422
    assert client.put("/api/facts/1/decision", json={}).status_code == 422
    assert client.put("/api/facts/999999/decision", json={"kind": "right"}).status_code == 404


def test_the_public_player_does_not_have_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PODCAST_SERVE_APP_ONLY", "1")
    paths = create_app(tmp_path, static_dir=None).openapi()["paths"]
    assert paths and not [p for p in paths if p.startswith("/api/facts")]


def test_they_are_an_admins_and_not_in_the_public_operator_set() -> None:
    assert is_operator_path("/api/facts") and is_operator_path("/api/facts/1/decision")
    assert facts_route not in _OPERATOR_PUBLIC_READ_ROUTES
