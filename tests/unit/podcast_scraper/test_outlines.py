"""Whether a point lies inside a country's outline: real places, and points at sea."""

from __future__ import annotations

import pytest

from podcast_scraper import outlines

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "lat, lon, code",
    [
        (52.37, 4.90, "NLD"),  # Amsterdam
        (52.52, 13.405, "DEU"),  # Berlin
        (38.4942, 43.38, "TUR"),  # Van
        (38.5503, 44.9521, "IRN"),  # Khoy
        (38.91, 43.7259, "TUR"),  # the point of the Erciş earthquake
        (-6.2088, 106.8456, "IDN"),  # Jakarta, on an island
        (-41.29, 174.78, "NZL"),  # Wellington
        (64.15, -21.94, "ISL"),  # Reykjavik
        (-29.6, 28.2, "LSO"),  # Lesotho, a hole in South Africa
        (-26.2, 28.05, "ZAF"),  # Johannesburg, outside the hole
        (-17.7, 178.0, "FJI"),  # Fiji, by the line where east meets west
        # At sea: no country, however near a coast.
        (55.0, 3.0, None),  # the North Sea
        (44.0264, 147.6085, None),  # the point of the earthquake east of Hokkaido
        (-9.4194, 111.8264, None),  # the point of the earthquake south of Java
        (0.0, -30.0, None),  # the Atlantic
    ],
)
def test_a_point_is_in_the_country_whose_outline_holds_it(
    lat: float, lon: float, code: str | None
) -> None:
    assert outlines.country_at(lat, lon) == code
    if code is not None:
        assert outlines.inside(code, lat, lon) is True
    assert outlines.inside("CHE", lat, lon) is False


def test_what_has_no_outline_cannot_be_told_and_says_so() -> None:
    # A code no outline is kept for: not "outside", unknown.
    assert outlines.has("NLD") is True and outlines.has("XXX") is False
    assert outlines.inside("XXX", 1.0, 1.0) is None
    # Not a place on the globe.
    assert outlines.country_at(95.0, 0.0) is None and outlines.inside("NLD", 52.0, 400.0) is False
    # Every outline is of a code, and most are of a country that can be watched.
    from podcast_scraper import countries

    known = [code for code in outlines.codes() if code in countries.NAMES]
    assert len(outlines.codes()) == 240 and len(known) == 236


@pytest.mark.parametrize(
    "lat, lon, code",
    [
        # Drawn apart by the outlines' source, and part of these countries by their ISO codes:
        # whoever watches the country must not miss a point there.
        (9.56, 44.06, "SOM"),  # Hargeisa
        (35.25, 33.4, "CYP"),  # north of Nicosia
        (45.0, 34.1, "UKR"),  # Simferopol, which the outlines' source draws with Russia
    ],
)
def test_a_watcher_of_a_country_does_not_miss_what_the_outlines_draw_apart(
    lat: float, lon: float, code: str
) -> None:
    assert outlines.inside(code, lat, lon) is True


def test_a_place_drawn_with_another_country_is_told_to_both() -> None:
    # Told to the watcher of either: a point there is missed by neither.
    assert outlines.inside("RUS", 45.0, 34.1) is True and outlines.inside("UKR", 45.0, 34.1) is True
    # Only the land that is drawn there: the sea beside it is no country's.
    assert outlines.inside("UKR", 44.0, 33.0) is False
    # And the rest of both countries is as it was.
    assert (
        outlines.inside("UKR", 55.75, 37.62) is False
        and outlines.inside("RUS", 50.45, 30.52) is False
    )
