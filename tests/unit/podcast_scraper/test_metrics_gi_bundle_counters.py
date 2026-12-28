"""The reply counters a caller bumps on the run's metrics: a quote bundle split in two; a quote or
entailment bundle reply that is not JSON; a bundle salvaged from text after its document; a reply
whose stray backslashes were read as text; a structured re-roll. Declared here so an extension's
``+= 1`` needs no ``getattr`` default, and serialized so the run's metrics file carries them."""

from __future__ import annotations

import pytest

from podcast_scraper.workflow import metrics

pytestmark = [pytest.mark.unit, pytest.mark.module_workflow]

COUNTERS = (
    "gi_evidence_extract_quotes_bundled_bisects",
    "gi_quote_bundle_json_invalid",
    "gi_entailment_bundle_json_invalid",
    "gi_quote_bundle_salvaged",
    "gi_entailment_bundle_salvaged",
    "llm_reply_backslashes_read",
    "llm_structured_rerolls",
)


@pytest.mark.parametrize("name", COUNTERS)
def test_a_new_run_declares_the_counter_at_zero(name: str) -> None:
    assert getattr(metrics.Metrics(), name) == 0


@pytest.mark.parametrize("name", COUNTERS)
def test_the_run_metrics_carry_what_the_extension_counted(name: str) -> None:
    run = metrics.Metrics()
    setattr(run, name, getattr(run, name) + 2)
    assert run.finish()[name] == 2
