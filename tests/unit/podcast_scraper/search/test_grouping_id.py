from podcast_scraper.search.groupings import grouping_id


def test_a_groupings_id_is_its_graph_compound_parent_id() -> None:
    assert grouping_id({"graph_compound_parent_id": " tc:ai "}) == "tc:ai"


def test_a_v1_row_with_only_a_cluster_id_has_no_id() -> None:
    assert grouping_id({"cluster_id": "tc:ai"}) is None
    assert grouping_id({"graph_compound_parent_id": "", "cluster_id": "tc:ai"}) is None
