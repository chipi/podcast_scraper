"""The asset inventory over HTTP, for an admin in Studio.

- ``GET /api/assets``: the inventory.
- ``POST /api/assets``, ``DELETE /api/assets/{id}``: add an asset, take one out.
  (The path names it ``id``, as the platform's other routes do.)
- ``POST /api/assets/import``: what a file would add; with ``apply``, add it.
- ``PUT /api/assets/{id}/match``: say which catalogue entry an asset means, or that it means none.
- ``GET /api/assets/findings``: the inventory held against the catalogues.
- ``PUT /api/assets/findings/status``: a person's answer to a finding, or its withdrawal.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

router = APIRouter(tags=["assets"])

_MAX_FILE = 5_000_000


class AssetIn(BaseModel):
    """An asset as a person gives it."""

    kind: Literal["software", "site", "area"] = "software"
    name: str = Field(min_length=1, max_length=300)
    version: str = Field(default="", max_length=300)
    cpe: str = Field(default="", max_length=300)
    purl: str = Field(default="", max_length=300)
    note: str = Field(default="", max_length=300)
    # Of a place: its country by name or ISO 3166 code, and where it is when that is known.
    country: str = Field(default="", max_length=100)
    lat: Optional[float] = None
    lon: Optional[float] = None


class FileIn(BaseModel):
    """A file's text: a CycloneDX document or a table."""

    text: str = Field(min_length=1, max_length=_MAX_FILE)
    apply: bool = False


class EntryChoice(BaseModel):
    """The catalogue entry an asset means; none to withdraw it."""

    entity_id: Optional[str] = Field(default=None, max_length=1200)


class StatusIn(BaseModel):
    """A person's answer to a finding; no status to take it back."""

    asset_id: int
    subject_id: str = Field(min_length=1, max_length=1200)
    status: Optional[Literal["affected", "not_affected", "fixed", "under_investigation"]] = None
    justification: str = Field(default="", max_length=300)


class Stated(BaseModel):
    """Who states a step, with the release it is stated in."""

    dataset: str
    version: str
    released_at: Optional[str] = None


class Step(BaseModel):
    """One step of the path a finding rests on."""

    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")
    relationship: str
    to: str
    sources: list[Stated]


class Matched(BaseModel):
    """The catalogue entry an asset means, and how it came to mean it."""

    id: str
    label: str
    how: Literal["identifier", "picked"]


class Answer(BaseModel):
    """A person's answer to a finding."""

    status: str
    justification: str
    by: str
    at: str


class AssetOut(BaseModel):
    """An asset with the entry it means, or why it is not watched."""

    id: int
    kind: str
    name: str
    version: str
    cpe: str
    purl: str
    note: str
    outline: Optional[bool] = None
    country: str
    lat: Optional[float] = None
    lon: Optional[float] = None
    matched: Optional[Matched] = None
    also_matched: list[str] = []
    not_watched: Optional[str] = None


class Subject(BaseModel):
    """What a finding is about, as its sources state it."""

    id: str
    label: str
    entity_type: str
    number: Optional[str] = None
    known_on: str
    known_as: str
    action: str
    url: Optional[str] = None


class FindingAsset(BaseModel):
    """The asset of a finding."""

    id: int
    name: str
    version: str


class Finding(BaseModel):
    """Something a catalogue states that concerns an asset, with the path between them."""

    id: str
    asset: FindingAsset
    matched: Matched
    subject: Subject
    level: Literal[
        "affected_by_version",
        "version_unknown",
        "versions_not_stated",
        "check_by_hand",
        "near_stated_point",
        "point_in_area",
        "in_named_country",
    ]
    # Of a place: the kilometres to the point the event's source gives (worked out here, never
    # stated), whether the source names the place's country, and the distance within which a
    # point counts as near.
    distance_km: Optional[int] = None
    # Of an area: whether the point the event's source gives lies inside the country's outline.
    inside_outline: Optional[bool] = None
    country_named: Optional[bool] = None
    watch_km: Optional[int] = None
    worked_out: str = ""
    fixed_in: list[str]
    stated_versions: list[dict[str, str]]
    more_versions: int
    every_version: bool
    only_with: list[str]
    only_for: list[str]
    conditions_vary: bool
    truncated: bool
    path: list[Step]
    status: Optional[Answer] = None


class Outside(BaseModel):
    """An asset whose version is outside what a source states of its product."""

    asset: FindingAsset
    subject_id: str


class ReachedBy(BaseModel):
    """An event that a catalogue states of what a finding is about, in the catalogue's word for
    the relationship (a campaign "targets" a vulnerability). Stated, and nothing concluded."""

    id: str
    label: str
    entity_type: str
    number: Optional[str] = None
    known_on: str
    through: str
    relationship: str
    sources: list[Stated]


class FindingsOut(BaseModel):
    """The inventory held against the catalogues."""

    assets: list[AssetOut]
    findings: list[Finding]
    open: int
    outside: list[Outside]
    reached_by: list[ReachedBy]
    over: int
    not_affected_by_version: int


class InventoryOut(BaseModel):
    """The inventory as it is stored."""

    assets: list[dict[str, Any]]


class FileOut(BaseModel):
    """What a file holds, and what adding it does."""

    read: int
    added: int
    there_already: int
    applied: bool


def _who(request: Request) -> str:
    """The signed-in user's id, for the record of who did it; ``operator`` when sign-in is off."""
    from podcast_scraper.server import app_sessions

    secret = getattr(request.app.state, "session_secret", "") or ""
    cookie = request.cookies.get(app_sessions.SESSION_COOKIE)
    payload = app_sessions.verify(cookie, secret) if secret and cookie else None
    return str((payload or {}).get("user_id") or "operator")


def _asset(id: str) -> int:
    """The asset a path names. Anything that is not an asset's number names none."""
    if not (id.isascii() and id.isdigit()) or len(id) > 18:
        raise HTTPException(status_code=404, detail="no such asset")
    return int(id)


def _refused(exc: Exception) -> HTTPException:
    """What the inventory does not take as given: the request was read, and is not acceptable.
    (422 is left to mean that a request could not be read at all.)"""
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/assets", response_model=InventoryOut)
def list_assets() -> dict[str, Any]:
    """The inventory, by name."""
    from podcast_scraper.assets import store
    from podcast_scraper.db.engines import rw_engine

    with rw_engine().connect() as conn:
        return {"assets": store.listed(conn)}


@router.post("/assets", response_model=dict[str, int])
def add_asset(asset: AssetIn, request: Request) -> dict[str, int]:
    """Add one asset."""
    from podcast_scraper.assets import store
    from podcast_scraper.db.engines import rw_engine

    try:
        with rw_engine().begin() as conn:
            return {"id": store.add(conn, asset.model_dump(), by=_who(request))}
    except store.Refused as exc:
        raise _refused(exc) from exc


@router.delete("/assets/{id}", status_code=204)
def remove_asset(id: str) -> None:
    """Take an asset out, with its answers."""
    from podcast_scraper.assets import store
    from podcast_scraper.db.engines import rw_engine

    with rw_engine().begin() as conn:
        if not store.remove(conn, _asset(id)):
            raise HTTPException(status_code=404, detail="no such asset")


@router.post("/assets/import", response_model=FileOut)
def import_assets(file: FileIn, request: Request) -> dict[str, Any]:
    """What a file would add to the inventory; with ``apply``, add it."""
    from podcast_scraper.assets import store
    from podcast_scraper.db.engines import rw_engine

    try:
        rows = store.read_file(file.text)
        with rw_engine().connect() as conn:
            done = store.add_all(conn, rows, by=_who(request))
            if file.apply:
                conn.commit()
            else:
                conn.rollback()
    except store.Refused as exc:
        raise _refused(exc) from exc
    return {**done, "applied": file.apply}


@router.put("/assets/{id}/match", response_model=dict[str, bool])
def match_asset(id: str, match: EntryChoice, request: Request) -> dict[str, bool]:
    """Say which catalogue entry an asset means: one that a shown catalogue states."""
    from podcast_scraper.assets import store
    from podcast_scraper.db import knowledge
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection, rw_engine

    if match.entity_id is not None:
        with read_connection(corpus_ro_engine()) as corpus:
            entry = knowledge.named(corpus, [match.entity_id]).get(match.entity_id)
        if entry is None:
            raise HTTPException(
                status_code=400, detail="no catalogue that is shown states this entry"
            )
        if entry["entity_type"] not in store.MATCHED_TYPES:
            raise HTTPException(status_code=400, detail="an asset is matched to a product")
    with rw_engine().begin() as conn:
        if not store.match(conn, _asset(id), match.entity_id, by=_who(request)):
            raise HTTPException(status_code=404, detail="no such asset")
    return {"matched": match.entity_id is not None}


@router.get("/assets/findings", response_model=FindingsOut)
def list_findings() -> dict[str, Any]:
    """The inventory held against the catalogues."""
    from podcast_scraper.assets import findings
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection, rw_engine

    with rw_engine().connect() as app, read_connection(corpus_ro_engine()) as corpus:
        return findings.findings(app, corpus)


class OnMap(BaseModel):
    """An event whose source gives a point, for a map."""

    id: str
    label: str
    entity_type: str
    known_on: str
    lat: float
    lon: float
    # Its source says it no longer matters.
    over: bool


class MapOut(BaseModel):
    """What a map of the inventory is drawn from, beside the findings: every event that gives a
    point, and the distance within which a point counts as near a place."""

    events: list[OnMap]
    watch_km: int


@router.get("/assets/map", response_model=MapOut)
def asset_map() -> dict[str, Any]:
    """The events that give a point, for the map of the inventory."""
    from podcast_scraper.assets import findings
    from podcast_scraper.db.engines import corpus_ro_engine, read_connection

    with read_connection(corpus_ro_engine()) as corpus:
        return findings.on_map(corpus)


@router.get("/assets/outlines", response_class=Response)
def country_outlines(request: Request) -> Response:
    """The outlines of countries that the platform holds, for a map drawn here: no map service
    is asked, so nobody learns which part of the world is looked at. The same for everybody. A
    browser keeps its copy and asks each time whether it still holds: the list changes when
    somebody loads a version of it."""
    import hashlib

    from podcast_scraper import outlines

    held = outlines.document()
    tag = '"' + hashlib.sha256(held).hexdigest()[:32] + '"'
    headers = {"Cache-Control": "private, no-cache", "ETag": tag}
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers=headers)
    return Response(content=held, media_type="application/json", headers=headers)


@router.put("/assets/findings/status", response_model=dict[str, Optional[str]])
def set_status(said: StatusIn, request: Request) -> dict[str, Optional[str]]:
    """Record a person's answer to a finding, or take it back."""
    from podcast_scraper.assets import store
    from podcast_scraper.db.engines import rw_engine

    try:
        with rw_engine().begin() as conn:
            there = store.answer(
                conn,
                said.asset_id,
                said.subject_id,
                said.status,
                justification=said.justification,
                by=_who(request),
            )
    except store.Refused as exc:
        raise _refused(exc) from exc
    if not there:
        raise HTTPException(status_code=404, detail="no such asset")
    return {"status": said.status}
