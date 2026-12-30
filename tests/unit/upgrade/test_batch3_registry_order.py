"""Batch 3's rows migrations run in one order across Public and an extension (lock run sheet §2).

The runner applies the first pending of ``_row_migrations()``; that order is what the lock's chain
runs. The real Common cannot load here (ADR-170), so stand-ins take its 0074 and 0076.
"""

from __future__ import annotations

from typing import List, Tuple

import pytest

from podcast_scraper.extensions import Extension, use_extensions
from podcast_scraper.upgrade.cli_handlers import _row_migrations
from podcast_scraper.upgrade.rows import RowMigration

pytestmark = pytest.mark.unit

PUBLIC = [
    ("0068_summaries_from_stored_replies", "2.8.18"),
    ("0070_entity_type_counts", "2.8.20"),
    ("0071_source_publishers", "2.8.21"),
    ("0072_published_names_completed", "2.8.22"),
    ("0073_voice_records_agree", "2.8.23"),
    ("0075_insight_voice_flags", "2.8.25"),
    ("0077_summaries_from_unparsed_replies", "2.8.27"),
    ("0078_news_items_source_title", "2.8.28"),
    ("0079_operations_rows_from_files", "2.8.29"),
    ("0080_host_names_guarded", "2.8.30"),
    ("0081_bridge_ids_on_their_rows", "2.8.31"),
    ("0082_adfree_cut_on_rows", "2.8.32"),
    ("0083_segment_speakers_by_stored_label", "2.8.33"),
    ("0084_cleaned_documents_deleted", "2.8.34"),
    ("0085_asr_loops_cut", "2.8.35"),
    ("0087_unquoted_insights_not_surfaceable", "2.8.37"),
    ("0088_unnamed_voice_reasons_current", "2.8.38"),
    ("0089_insight_support_nli_score", "2.8.39"),
    ("0091_short_form_voices_listed", "2.8.41"),
    ("0092_quote_speakers_attributed_again", "2.8.42"),
    ("0093_misattributed_quotes_listed", "2.8.43"),
    ("0094_shared_name_voices_unnamed", "2.8.44"),
    ("0095_grounding_confidence_from_support", "2.8.45"),
    ("0096_about_edges_ranked", "2.8.46"),
    ("0097_job_ended_runs_closed", "2.8.47"),
]
COMMON = [("0074_quotes_inside_one_turn", "2.8.24"), ("0076_turns_from_rows", "2.8.26")]


def _stand_in(mid: str, version: str) -> RowMigration:
    class StandIn(RowMigration):
        id = mid
        to_version = version
        description = "stand-in for Common's migration"

        def apply_rows(self, ctx):  # type: ignore[no-untyped-def]
            raise AssertionError("never run")

    return StandIn()


def _batch3() -> List[Tuple[str, str]]:
    return [(m.id, m.to_version) for m in _row_migrations() if m.id >= "0068"]


def _strictly_increasing(versions: List[str]) -> bool:
    keys = [tuple(int(p) for p in v.split(".")) for v in versions]
    return all(a < b for a, b in zip(keys, keys[1:]))


def test_public_registers_batch_3_in_order() -> None:
    with use_extensions([]):
        got = _batch3()
    assert got == PUBLIC
    assert _strictly_increasing([v for _, v in got])


def test_an_extensions_0074_and_0076_run_between_publics() -> None:
    ext = Extension(
        name="common-stand-in", corpus_migrations=lambda: [_stand_in(*m) for m in COMMON]
    )
    with use_extensions([ext]):
        got = _batch3()
    assert got == sorted(PUBLIC + COMMON)
    assert [m for m, _ in got][4:7] == [
        "0073_voice_records_agree",
        "0074_quotes_inside_one_turn",
        "0075_insight_voice_flags",
    ]
    assert _strictly_increasing([v for _, v in got])
