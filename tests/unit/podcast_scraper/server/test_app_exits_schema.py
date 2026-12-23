"""``AppExitsBody`` evidence fields (#2279): optional, bounded, route is a path only."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from podcast_scraper.server.schemas import AppExitEntry, AppExitsBody

pytestmark = [pytest.mark.unit]

_BASE = {"source": "webview_terminated", "reason": "webcontent_terminated"}


def test_entry_without_evidence_is_valid() -> None:
    entry = AppExitEntry.model_validate(_BASE)
    assert entry.app_state is None
    assert entry.available_memory_mb is None
    assert entry.uptime_s is None
    assert entry.route is None


def test_entry_carries_the_evidence() -> None:
    body = AppExitsBody.model_validate(
        {
            "platform": "ios",
            "entries": [
                {
                    **_BASE,
                    "app_state": "background_audio",
                    "available_memory_mb": 312,
                    "uptime_s": 4021,
                    "route": "/episode/:slug",
                }
            ],
        }
    )
    e = body.entries[0]
    assert (e.app_state, e.available_memory_mb, e.uptime_s, e.route) == (
        "background_audio",
        312,
        4021,
        "/episode/:slug",
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"app_state": "suspended"},
        {"available_memory_mb": -1},
        {"uptime_s": -5},
        {"route": "/search?q=secret"},
        {"route": "/episode/x#frag"},
        {"route": "episode/x"},
        {"route": "https://example.com/a"},
        {"route": "/" + "a" * 200},
    ],
)
def test_entry_refuses_values_outside_the_contract(bad: dict) -> None:
    with pytest.raises(ValidationError):
        AppExitEntry.model_validate({**_BASE, **bad})
