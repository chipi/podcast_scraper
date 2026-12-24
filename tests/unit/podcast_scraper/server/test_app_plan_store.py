"""The plan policy row (RFC-142 §4): what the free plan has and the plan a new account takes."""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from podcast_scraper.db import ro_engine
from podcast_scraper.db.schema import plan_policy
from podcast_scraper.server.app_plan_store import load_policy, PlanPolicy, save_policy


def test_no_row_reads_as_the_defaults() -> None:
    assert load_policy() == PlanPolicy(free_features=(), default_plan="premium", persisted=False)


def test_a_process_without_a_database_reads_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    from podcast_scraper.db import reset_engines

    reset_engines()
    monkeypatch.delenv("PODCAST_DATABASE_URL", raising=False)
    assert load_policy() == PlanPolicy()


def test_a_save_replaces_the_one_row_sorted_and_deduplicated() -> None:
    save_policy(["zeta", "Alpha", "zeta"], "free")
    assert load_policy() == PlanPolicy(("Alpha", "zeta"), "free", persisted=True)

    saved = save_policy(["app.news_2-x"], "premium")

    assert saved == load_policy() == PlanPolicy(("app.news_2-x",), "premium", persisted=True)
    with ro_engine().connect() as conn:
        assert conn.execute(select(func.count()).select_from(plan_policy)).scalar() == 1


@pytest.mark.parametrize("bad", ["", "1news", "-x", "a b", "news\n", "a" * 65, "né"])
def test_a_bad_feature_id_is_refused_and_nothing_is_written(bad: str) -> None:
    with pytest.raises(ValueError, match="feature id"):
        save_policy(["ok", bad], "free")
    assert load_policy().persisted is False


def test_at_most_100_ids() -> None:
    hundred = [f"f{i}" for i in range(100)]
    assert len(save_policy(hundred + ["f0"], "free").free_features) == 100
    with pytest.raises(ValueError, match="100"):
        save_policy(hundred + ["one_more"], "free")
    assert save_policy(["a" * 64], "free").free_features == ("a" * 64,)


def test_a_bad_default_plan_is_refused() -> None:
    with pytest.raises(ValueError, match="plan"):
        save_policy([], "gold")
    assert load_policy().persisted is False
