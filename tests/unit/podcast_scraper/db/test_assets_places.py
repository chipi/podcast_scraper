"""Places in the asset inventory, held against events: three earthquakes as USGS published them
on 2026-12-31, a storm with the point GDACS gives, and a rule on trade with a country. The
distances are worked out here a second time, by hand, in the comments. Every test rolls back."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Connection

from podcast_scraper.assets import findings as af, store
from podcast_scraper.db import rw_engine
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.knowledge_data import Entity, Relationship, Release
from podcast_scraper.modules.event import readers as ek
from tests._database import worker_database_url
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_knowledge import _load, _show, SPEC

pytestmark = pytest.mark.unit

QUAKES = replace(SPEC, provider="usgs", dataset_id="earthquakes", title="USGS earthquakes")
RULES = replace(SPEC, provider="test", dataset_id="rules", title="Trade rules")
TODAY = datetime.now(timezone.utc).date()


def _quake(
    key: str, mag: float | int, place: str, lon: float, lat: float, day: date
) -> dict[str, Any]:
    """One earthquake in the form the source's answer is kept in."""
    when = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)
    known = {"mag": mag, "place": place, "time": when, "url": "https://q.test", "alert": "yellow"}
    return {"id": key, **known, "tsunami": 0, "where": [lon, lat]}


@pytest.fixture(autouse=True)
def _database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    found = worker_database_url()
    assert found, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    monkeypatch.setenv("PODCAST_DATABASE_URL", found)


def _matters(release: Release, days: dict[str, int]) -> Release:
    """As a refresh does: each event with the day until which its source says it matters."""
    things = []
    for one in release.entities:
        if one.key in days:
            until = (TODAY + timedelta(days=days[one.key])).isoformat()
            one = replace(one, props={**one.props, "matters_until": until})
        things.append(one)
    return replace(release, entities=tuple(things))


@pytest.fixture
def corpus(url: str) -> Iterator[Connection]:  # noqa: F811
    """Four earthquakes (one of them no longer matters) and one rule, loaded and shown."""
    week = TODAY - timedelta(days=7)
    rows = [
        _quake("ercis", 5.8, "34 km ESE of Erciş, Turkey", 43.7259, 38.91, week),
        _quake("java", 6, "144 km S of Boyolangu, Indonesia", 111.8264, -9.4194, week),
        _quake("hokkaido", 7.1, "East of Hokkaido, Japan", 147.6085, 44.0264, week),
        _quake("old", 6.2, "10 km N of Sendai, Japan", 140.87, 38.36, TODAY - timedelta(days=200)),
    ]
    quakes = _matters(
        ek.read_usgs(json.dumps(rows).encode()),
        {"ercis": 83, "java": 83, "hokkaido": 83, "old": -110},
    )
    rule = Entity(
        "r1", "test", "event.rule", "Rule on chips for Turkey", {"known_on": "2026-11-02"}
    )
    turkey = Entity("TUR", "iso3166", "country", "Turkey")
    limits = Relationship("r1|TUR", "event.limits", "r1", "TUR")
    rules = Release("1", datetime(2026, 11, 2, tzinfo=timezone.utc), (rule, turkey), (limits,))
    engine = create_engine(normalize_url(url))
    with engine.connect() as conn:
        for release, spec in ((quakes, QUAKES), (rules, RULES)):
            report = _load(conn, release, spec=spec)
            assert not report.skipped, report.skipped
            _show(conn, spec=spec)
        yield conn
        conn.rollback()
    engine.dispose()


@pytest.fixture
def app() -> Iterator[Connection]:
    with rw_engine().connect() as conn:
        yield conn
        conn.rollback()


def _place(name: str, country: str, lat: Any = None, lon: Any = None) -> dict[str, Any]:
    return {"kind": "site", "name": name, "country": country, "lat": lat, "lon": lon}


def test_a_place_is_stored_by_its_country_with_coordinates_when_it_has_them(
    app: Connection,
) -> None:
    store.add(app, _place("Plant in Van", "Turkey", "38.4942", 43.38), by="ann")
    store.add(app, _place("Weekend house", "jpn"), by="ann")
    held = {a["name"]: a for a in store.listed(app)}
    plant, house = held["Plant in Van"], held["Weekend house"]
    # A country is kept as its code, however it was written.
    assert (plant["kind"], plant["country"], plant["lat"], plant["lon"]) == (
        "site",
        "TUR",
        38.4942,
        43.38,
    )
    assert (house["country"], house["lat"], house["lon"]) == ("JPN", None, None)
    for wrong, why in (
        (_place("Nowhere", ""), "has a country"),
        (_place("Nowhere", "Atlantis"), "is not a country"),
        (_place("Half", "Turkey", 38.5), "both a latitude and a longitude"),
        (_place("Far", "Turkey", 138.5, 43.4), "latitude is between"),
        (_place("Far", "Turkey", 38.5, 243.4), "longitude is between"),
        (_place("Text", "Turkey", "north", "east"), "are numbers"),
    ):
        with pytest.raises(store.Refused, match=why):
            store.add(app, wrong, by="ann")
    # The same place is there once; another place of the same name elsewhere is another asset.
    with pytest.raises(store.Refused, match="there already"):
        store.add(app, _place("Weekend house", "Japan"), by="ann")
    store.add(app, _place("Weekend house", "Turkey"), by="ann")
    # A table can hold both kinds: a row says which it is.
    table = (
        "kind,name,version,country,lat,lon\nplace,Home,,Germany,52.52,13.405\n,nginx,1.24.0,,,\n"
    )
    assert [(r["kind"], r["name"], r["country"]) for r in store.read_file(table)] == [
        ("site", "Home", "Germany"),
        ("software", "nginx", ""),
    ]


def test_a_place_is_held_against_events_by_country_and_by_the_point_a_source_gives(
    app: Connection, corpus: Connection
) -> None:
    for place in (
        # 38.4942 N 43.3800 E. To the point of the Erciş earthquake (38.91 N 43.7259 E):
        # 0.4158 degrees of latitude are 46 km, 0.3459 of longitude at that latitude 30 km: 55 km.
        _place("Plant in Van", "Turkey", 38.4942, 43.38),
        # 6.2088 S 106.8456 E. To 9.4194 S 111.8264 E: 357 km south and 549 km east: 655 km.
        _place("Office in Jakarta", "Indonesia", -6.2088, 106.8456),
        # 38.5503 N 44.9521 E, in Iran. To the Erciş point: 40 km north, 106 km west: 114 km.
        # No source names Iran: only the point tells.
        _place("Depot in Khoy", "Iran", 38.5503, 44.9521),
        _place("Home in Berlin", "Germany", 52.52, 13.405),
        # No coordinates: only the country can tell.
        _place("Weekend house", "Japan"),
    ):
        store.add(app, place, by="ann")
    found = af.findings(app, corpus)
    by = {(f["asset"]["name"], f["subject"]["label"]): f for f in found["findings"]}
    assert sorted((name, f["level"]) for (name, _), f in by.items()) == [
        ("Depot in Khoy", "near_stated_point"),
        ("Office in Jakarta", "in_named_country"),
        ("Plant in Van", "in_named_country"),
        ("Plant in Van", "near_stated_point"),
        ("Weekend house", "in_named_country"),
    ]
    ercis = "M 5.8 earthquake, 34 km ESE of Erciş, Turkey"
    near = by[("Plant in Van", ercis)]
    assert 52 <= near["distance_km"] <= 58 and near["country_named"] is True
    border = by[("Depot in Khoy", ercis)]
    assert 110 <= border["distance_km"] <= 118 and border["country_named"] is False
    far = by[("Office in Jakarta", "M 6 earthquake, 144 km S of Boyolangu, Indonesia")]
    assert 645 <= far["distance_km"] <= 665 and far["country_named"] is True
    house = by[("Weekend house", "M 7.1 earthquake, East of Hokkaido, Japan")]
    assert house["distance_km"] is None
    # A rule on trade with the country of a place is a finding of that place too.
    assert by[("Plant in Van", "Rule on chips for Turkey")]["distance_km"] is None
    # What its source says no longer matters is counted, and is no finding.
    assert found["over"] == 1
    # Every place is watched, the one nothing is stated of too.
    assert [a["not_watched"] for a in found["assets"]] == [None] * 5
    assert {a["name"]: a["matched"] and a["matched"]["label"] for a in found["assets"]} == {
        "Depot in Khoy": "Iran",
        "Home in Berlin": "Germany",
        "Office in Jakarta": "Indonesia",
        "Plant in Van": "Turkey",
        "Weekend house": "Japan",
    }


def test_a_finding_of_a_place_says_what_is_stated_and_what_is_worked_out(
    app: Connection, corpus: Connection
) -> None:
    store.add(app, _place("Depot in Khoy", "Iran", 38.5503, 44.9521), by="ann")
    (one,) = af.findings(app, corpus)["findings"]
    assert one["subject"]["entity_type"] == "event.disaster"
    assert one["subject"]["url"] == "https://q.test" and one["watch_km"] == af.watch_km()
    mine, stated = one["path"]
    assert (mine["from"], mine["relationship"], mine["to"]) == (
        "Depot in Khoy",
        "is at",
        "38.5503, 44.9521 (Iran)",
    )
    assert mine["sources"][0]["dataset"] == "Your inventory"
    assert (stated["from"], stated["relationship"], stated["to"]) == (
        "M 5.8 earthquake, 34 km ESE of Erciş, Turkey",
        "is at",
        "38.9100, 43.7259",
    )
    assert [s["dataset"] for s in stated["sources"]] == ["USGS earthquakes"]
    # The distance is ours, not the source's: the finding says so.
    assert one["worked_out"] == "the distance between the two points"
    # Without its coordinates the same place is only in its country, which no source names.
    store.remove(app, one["asset"]["id"])
    store.add(app, _place("Depot in Khoy", "Iran"), by="ann")
    assert af.findings(app, corpus)["findings"] == []


def test_software_and_places_are_one_inventory(app: Connection, corpus: Connection) -> None:
    store.add(app, {"name": "nginx", "version": "1.24.0", "cpe": "cpe:2.3:a:f5:nginx"}, by="ann")
    store.add(app, _place("Weekend house", "Japan"), by="ann")
    found = af.findings(app, corpus)
    kinds = {a["name"]: (a["kind"], a["not_watched"]) for a in found["assets"]}
    # No catalogue of software is loaded here: the software is not watched, the place is.
    assert kinds == {"nginx": ("software", af._NOT_LISTED), "Weekend house": ("site", None)}
    assert [f["asset"]["name"] for f in found["findings"]] == ["Weekend house"]
    # A person's answer works for a place as for software.
    one = found["findings"][0]
    store.answer(
        app,
        one["asset"]["id"],
        one["subject"]["id"],
        "not_affected",
        justification="far inland",
        by="ann",
    )
    again = af.findings(app, corpus)
    assert again["open"] == 0 and again["findings"][0]["status"]["justification"] == "far inland"


def test_no_catalogue_of_events_by_place_means_places_are_not_watched(
    app: Connection, corpus: Connection
) -> None:
    store.add(app, _place("Home in Berlin", "Germany", 52.52, 13.405), by="ann")
    for spec in (QUAKES, RULES):
        _show(corpus, "no", spec=spec)
    (home,) = af.findings(app, corpus)["assets"]
    assert home["not_watched"] == af._NO_PLACES


@pytest.mark.parametrize(
    "written, stored",
    [
        ("Guinea Bissau", "GNB"),
        ("South Georgia", "SGS"),
        ("germany", "DEU"),
        ("Jersey", "JEY"),
        # A text that only holds a country's name is refused: it is not stored as that country.
        ("Congo (somewhere)", None),
        ("Atlanta, Georgia", None),
        ("New Mexico", None),
        ("Mexico City", None),
        ("Not Germany", None),
    ],
)
def test_a_country_is_taken_only_as_a_whole_name_or_code(
    app: Connection, written: str, stored: str | None
) -> None:
    if stored is None:
        with pytest.raises(store.Refused, match="is not a country"):
            store.add(app, _place("X", written), by="ann")
    else:
        store.add(app, _place("X", written), by="ann")
        assert store.listed(app)[0]["country"] == stored


def test_a_table_does_not_lose_what_it_says_of_a_place() -> None:
    # Coordinates under their long names are the coordinates.
    long = "kind,name,country,latitude,longitude\nplace,Home,Germany,52.52,13.405\n"
    (row,) = store.read_file(long)
    assert (row["lat"], row["lon"]) == ("52.52", "13.405")
    # A row that gives a country or a point and does not say it is a place: said, not dropped.
    for table in (
        "name,country\nBerlin office,Germany\n",
        "kind,name,lat,lon\nsoftware,nginx,52.5,13.4\n",
    ):
        with pytest.raises(store.Refused, match="say that it is a place"):
            store.read_file(table)
    with pytest.raises(store.Refused, match="say that it is a place"):
        store._clean({"name": "nginx", "country": "Germany"})


def test_what_is_over_is_counted_by_event_and_the_edges_are_on_the_right_side(
    app: Connection, corpus: Connection
) -> None:
    # Two places in the country of one event that no longer matters: one event is over.
    for name in ("House", "Flat"):
        store.add(app, _place(name, "Japan"), by="ann")
    found = af.findings(app, corpus)
    assert found["over"] == 1
    assert {f["subject"]["label"] for f in found["findings"]} == {
        "M 7.1 earthquake, East of Hokkaido, Japan"
    }
    # An event matters through the day its source gives, that day included.
    today = TODAY.isoformat()
    still = {"id": "e", "label": "E", "where": None, "matters_until": today, "sources": []}
    site = {"id": 1, "kind": "site", "name": "P", "country": "JPN", "lat": None, "lon": None}
    site["statuses"] = {}
    assert (
        af._over(still, today) is False and af._over({**still, "matters_until": ""}, today) is False
    )
    assert af._over({**still, "matters_until": "2020-01-01"}, today) is True
    # The distance that counts as near is included; a kilometre more is not near.
    here = {**site, "lat": 0.0, "lon": 0.0}
    event = {
        **still,
        **{k: None for k in ("entity_type", "number", "known_on", "known_as", "action", "url")},
    }
    edge = af.watch_km() / 111.195  # degrees of longitude on the equator
    assert (
        af._of_place(here, {**event, "where": (0.0, edge - 0.005)}, None)["distance_km"]
        <= af.watch_km()
    )
    assert af._of_place(here, {**event, "where": (0.0, edge + 0.01)}, None) is None
    # Across the line where east meets west two points are near, not a world apart.
    assert af._distance((10.0, 179.9), (10.0, -179.9)) == 22
    assert (
        af._distance((90.0, 0.0), (-90.0, 0.0)) == 20015
        and af._distance((5.0, 5.0), (5.0, 5.0)) == 0
    )


def test_a_whole_country_is_watched_by_name_and_by_a_point_inside_its_outline(
    app: Connection, corpus: Connection
) -> None:
    """ "I want to watch the Netherlands": an area. An event concerns it when its source names
    the country, or gives a point that lies inside the country's outline."""
    week = (TODAY - timedelta(days=7)).isoformat()

    def event(key: str, label: str, lon: float, lat: float) -> Entity:
        props = {"known_on": week, "where": [lon, lat]}
        return Entity(key, "test", "event.disaster", label, props)

    events = (
        event("inland", "Storm over Utrecht", 5.12, 52.09),  # names no country
        event("sea", "Storm on the North Sea", 3.0, 55.0),  # at sea
        event("flood", "Flood on the Waal", 5.86, 51.84),  # named, and inside (Nijmegen)
        event("named", "Drought, Western Europe", 2.35, 48.85),  # named, with a point in France
    )
    netherlands = Entity("NLD", "iso3166", "country", "Netherlands")
    hits = tuple(Relationship(f"{k}|NLD", "event.hit", k, "NLD") for k in ("flood", "named"))
    spec = replace(SPEC, provider="test", dataset_id="storms", title="Storms")
    stated = Release("1", datetime(2026, 12, 1, tzinfo=timezone.utc), (*events, netherlands), hits)
    assert not _load(corpus, stated, spec=spec).skipped
    _show(corpus, spec=spec)
    area = {"kind": "area", "name": "The Netherlands", "country": "Netherlands"}
    store.add(app, area, by="ann")
    # A table's row of an area needs no name of its own: the country is its name.
    (row,) = store.read_file("kind,name,country\narea,,Japan\n")
    assert store._clean(row)["name"] == "Japan"
    with pytest.raises(store.Refused, match="with a point it is a place"):
        store.add(app, {**area, "name": "A point", "lat": 52.0, "lon": 5.0}, by="ann")
    found = af.findings(app, corpus)
    by = {f["subject"]["label"]: f for f in found["findings"]}
    assert {label: f["level"] for label, f in by.items()} == {
        "Storm over Utrecht": "point_in_area",
        "Flood on the Waal": "in_named_country",
        "Drought, Western Europe": "in_named_country",
    }
    inland = by["Storm over Utrecht"]
    assert (inland["inside_outline"], inland["country_named"], inland["distance_km"]) == (
        True,
        False,
        None,
    )
    assert inland["worked_out"] == "whether the point lies inside the outline of the country"
    assert [(p["from"], p["relationship"], p["to"]) for p in inland["path"]] == [
        ("The Netherlands", "is the whole of", "Netherlands"),
        ("Storm over Utrecht", "is at", "52.0900, 5.1200"),
    ]
    # Named by its source: said so, with whether its point is inside as well.
    flood = by["Flood on the Waal"]
    assert (flood["inside_outline"], flood["country_named"]) == (True, True)
    assert by["Drought, Western Europe"]["inside_outline"] is False
    (asset,) = found["assets"]
    assert (asset["kind"], asset["outline"], asset["not_watched"]) == ("area", True, None)
    # The map is drawn from every event that gives a point, the one at sea too.
    drawn = af.on_map(corpus)
    assert drawn["watch_km"] == af.watch_km()
    at = {e["label"]: (e["lat"], e["lon"], e["over"]) for e in drawn["events"]}
    assert at["Storm on the North Sea"] == (55.0, 3.0, False)
    assert at["10 km N of Sendai, Japan".join(["M 6.2 earthquake, ", ""])][2] is True
    # A country no outline is kept for is watched by name alone, and says so.
    store.add(app, {"kind": "area", "name": "The Rock", "country": "Gibraltar"}, by="ann")
    rock = [a for a in af.findings(app, corpus)["assets"] if a["name"] == "The Rock"][0]
    assert (rock["country"], rock["outline"], rock["not_watched"]) == ("GIB", False, None)
