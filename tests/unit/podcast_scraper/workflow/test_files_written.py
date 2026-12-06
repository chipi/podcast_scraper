"""What the metadata stage tells the corpus sync this run wrote (``files_written``): under rows the
sync replaces an existing item's rows only from these files (``corpus_writer.sync_rows``)."""

from __future__ import annotations

from pathlib import Path

from podcast_scraper.workflow.metadata_generation import files_written

GI, KG, BRIDGE = "/c/e.gi.json", "/c/e.kg.json", "/c/e.bridge.json"


def test_each_file_its_writer_reported_is_written() -> None:
    got = files_written(gi_path=GI, kg_path=KG, bridge_path=BRIDGE)
    assert got == [Path(GI), Path(KG), Path(BRIDGE)]


def test_a_run_with_no_kg_claims_the_bridge_it_built_from_its_gi() -> None:
    assert files_written(gi_path=GI, kg_path=None, bridge_path=BRIDGE) == [Path(GI), Path(BRIDGE)]


def test_a_bridge_built_from_the_kg_file_a_failed_extraction_kept_is_not_this_runs() -> None:
    """metadata_generation keeps the previous kg.json when extraction fails and builds the bridge
    from it: that bridge carries ids this run did not produce (pre-0066 ones, on a migrated item).
    """
    got = files_written(gi_path=GI, kg_path=None, bridge_path=BRIDGE, bridge_from_old_kg=True)
    assert got == [Path(GI)]


def test_a_step_the_profile_turned_off_reports_nothing() -> None:
    assert files_written(gi_path=None, kg_path=None, bridge_path=None) == []
