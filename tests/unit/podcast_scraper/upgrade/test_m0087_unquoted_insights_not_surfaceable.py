"""0087's rule without a database: an insight with no supporting quote takes the GI writer's
flags, not surfaceable and routed by its tier (Common ``_apply_route_and_tag``)."""

from __future__ import annotations

from types import SimpleNamespace

from podcast_scraper.upgrade.migrations.m0075_insight_voice_flags import differs
from podcast_scraper.upgrade.migrations.m0087_unquoted_insights_not_surfaceable import target


def _row(**over: object) -> SimpleNamespace:
    base = dict(surfaceable=None, routing_tag="surface", salience=0.8, tier=3, grounded=False)
    return SimpleNamespace(**{**base, **over})


def test_a_tier_3_surface_row_becomes_connect_and_not_surfaceable() -> None:
    assert target(_row()) == {"surfaceable": False, "routing_tag": "connect", "salience": 0.7}


def test_a_tier_2_surface_row_becomes_connect() -> None:
    values = target(_row(tier=2, salience=0.5667))
    assert values == {"surfaceable": False, "routing_tag": "connect", "salience": 0.4667}


def test_a_tier_0_row_stays_drop_and_loses_the_shown_weight() -> None:
    values = target(_row(tier=0, routing_tag="drop", salience=0.1))
    assert values == {"surfaceable": False, "routing_tag": "drop", "salience": 0.0}


def test_a_row_already_the_writers_does_not_differ() -> None:
    row = _row(surfaceable=False, routing_tag="connect", salience=0.7)
    assert not differs(row, target(row))


def test_a_row_stored_above_the_rule_differs() -> None:
    """The one tier 3 ungrounded row stored at salience 1.0 (record §5 spot check)."""
    row = _row(salience=1.0)
    assert differs(row, target(row)) and target(row)["salience"] == 0.7


def test_a_row_with_no_integer_tier_keeps_its_routing_and_salience() -> None:
    assert target(_row(tier=None)) == {"surfaceable": False}
