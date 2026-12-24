"""The plan features extensions declare (RFC-142): their union is the catalogue."""

from __future__ import annotations

from podcast_scraper.extensions import (
    Extension,
    plan_feature_catalogue,
    PlanFeature,
    use_extensions,
)


def test_with_no_extension_declaring_any_the_catalogue_is_empty() -> None:
    with use_extensions([Extension(name="quiet")]):
        assert plan_feature_catalogue() == []


def test_the_catalogue_is_the_union_in_load_order_and_the_first_declaration_wins() -> None:
    first = PlanFeature("a", "A")
    second = PlanFeature("b", "B", requires=("a",))
    third = PlanFeature("c", "C")
    extensions = [
        Extension(name="one", plan_features=lambda: (first, second)),
        Extension(name="two", plan_features=lambda: (PlanFeature("a", "again"), third)),
    ]
    with use_extensions(extensions):
        assert plan_feature_catalogue() == [first, second, third]
