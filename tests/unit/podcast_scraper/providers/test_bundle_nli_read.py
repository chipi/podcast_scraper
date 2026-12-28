"""What reading a bundled entailment reply took, for the caller holding the run's metrics (row 0m).

As for quotes (``parse_bundled_extract_response_read``): ``salvaged`` when the scores were a
complete document the model kept writing after, ``backslashes_read`` for stray backslashes read as
text. A salvaged reply is scored, not sent to the per-pair fallback.
"""

from __future__ import annotations

import pytest

from podcast_scraper.providers.common.bundle_nli_parser import (
    BundleNliParseError,
    BundleNliRead,
    parse_bundled_nli_response,
    parse_bundled_nli_response_read,
)
from podcast_scraper.workflow.metrics import Metrics

pytestmark = pytest.mark.unit


def test_a_clean_reply_took_nothing() -> None:
    scores, read = parse_bundled_nli_response_read('{"0": 0.9, "1": 0.1}', 2)
    assert scores == {0: 0.9, 1: 0.1}
    assert read == BundleNliRead(salvaged=False, backslashes_read=0)


def test_a_document_followed_by_more_text_is_salvaged() -> None:
    scores, read = parse_bundled_nli_response_read('{"0": 0.8, "1": 0.3}\n{"0": 0.1}', 2)
    assert scores == {0: 0.8, 1: 0.3}
    assert read.salvaged is True


def test_stray_backslashes_are_counted() -> None:
    reply = '{"0": 0.7, "why": "x \\in S and y \\in T"}'
    scores, read = parse_bundled_nli_response_read(reply, 1)
    assert scores == {0: 0.7}
    assert read.backslashes_read == 2


def test_broken_json_still_raises() -> None:
    with pytest.raises(BundleNliParseError):
        parse_bundled_nli_response_read('{"0": 0.8 "1": 0.3}', 2)


def test_the_old_name_returns_the_scores_only() -> None:
    assert parse_bundled_nli_response('{"0": 0.5}', 1) == {0: 0.5}
    assert parse_bundled_nli_response('{"0": 0.5}\nmore', 1) == {0: 0.5}


def test_no_pairs_read_nothing() -> None:
    assert parse_bundled_nli_response_read("anything", 0) == ({}, BundleNliRead())


def test_the_run_metrics_carry_the_entailment_salvage_count() -> None:
    metrics = Metrics()
    metrics.gi_entailment_bundle_salvaged += 1
    assert metrics.finish()["gi_entailment_bundle_salvaged"] == 1
