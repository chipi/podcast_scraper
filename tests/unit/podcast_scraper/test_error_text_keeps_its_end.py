"""A long error text stored or shown at a bounded length keeps the words after its long path
(audit D24): one test per site whose text a reader acts on, each red on a cut from the end."""

from __future__ import annotations

import pytest

from podcast_scraper import health_contract as hc
from podcast_scraper.utils.llm_error_taxonomy import terminal_message
from podcast_scraper.utils.sentry_init import _group_database_error

pytestmark = pytest.mark.unit

LONG_PATH = "/srv/corpus/" + "/".join(f"feed-{i:03d}" for i in range(40)) + "/transcript.json"
TAIL = "is unreadable: permission denied"


def test_a_failed_health_check_keeps_why_it_failed() -> None:
    def check() -> hc.Reading:
        raise OSError(f"{LONG_PATH} {TAIL}")

    probe = hc.ComponentProbe("database", "database", check, clock=lambda: 1_800_000_000.0)
    probe.probe_once()
    reason = probe.component()["reason"]
    assert len(reason) <= 300
    assert reason.endswith(TAIL)
    assert reason.startswith("OSError: /srv/corpus/")


def test_a_terminal_provider_stop_keeps_the_raw_errors_end() -> None:
    msg = terminal_message("openai", Exception(f"quota: {LONG_PATH} {TAIL}"))
    raw = msg.split("Raw provider error: ", 1)[1]
    assert len(raw) <= 200
    assert raw.endswith(TAIL)


class _Driver(Exception):
    sqlstate = "42P01"


def test_a_grouped_database_error_keeps_its_first_lines_end() -> None:
    driver = _Driver(f'relation "{LONG_PATH}" {TAIL}\nDETAIL: key (id)=(7)')
    event: dict = {"exception": {"values": [{"type": "_Driver", "value": str(driver)}]}}
    _group_database_error(event, driver, driver)
    value = event["exception"]["values"][0]["value"]
    assert value.startswith("[42P01] relation ")
    assert value.endswith(TAIL)
    assert "DETAIL" not in value
