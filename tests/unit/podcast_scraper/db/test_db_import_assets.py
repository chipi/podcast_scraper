"""The corpus's binaries copied to the assets root and registered as ``corpus.assets`` rows
(db.importers.corpus_assets, plan row 14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import pytest
from sqlalchemy import insert, select, text
from sqlalchemy.engine import Connection

from podcast_scraper.db import intents
from podcast_scraper.db.corpus_entities import entity_row
from podcast_scraper.db.importers.corpus_assets import (
    asset_file,
    asset_path,
    AssetsRootUnset,
    audioref_path,
    import_assets,
    register_stored_file,
    write_audioref,
)
from podcast_scraper.db.importers.corpus_items import import_corpus
from podcast_scraper.db.schema import content_items, entities, sources
from podcast_scraper.publishers import Registry
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_corpus import conn as _conn  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_intents import _statements

FEED_ART = ".podcast_scraper/corpus-art/sha256/aa/bb/" + "a" * 64 + ".jpg"
EPISODE_ART = ".podcast_scraper/corpus-art/sha256/cc/dd/" + "c" * 64 + ".png"
THUMB = ".podcast_scraper/corpus-art/derived/thumb/" + "a" * 64 + ".jpg"


@pytest.fixture
def conn(_conn: Connection) -> Iterator[Connection]:  # noqa: F811
    yield _conn
    _conn.rollback()


def _file(root: Path, relpath: str, body: bytes) -> None:
    path = root / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


def _corpus(tmp_path: Path, conn: Connection) -> Path:
    root = tmp_path / "corpus"
    doc: dict[str, Any] = _episode(image_local_relpath=EPISODE_ART)
    doc["feed"]["image_local_relpath"] = FEED_ART
    run = root / "feeds" / "rss_example" / "run_20261101-000000" / "metadata"
    run.mkdir(parents=True)
    (run / "0001 - One.metadata.json").write_text(json.dumps(doc), "utf-8")
    _file(root, FEED_ART, b"feed art")
    _file(root, EPISODE_ART, b"episode art")
    _file(root, THUMB, b"thumb")
    _file(root, "enrichments/person_images/ann.png", b"ann")
    _file(root, "enrichments/person_images/ann.image.json", b'{"ext": "png", "artist": "A"}')
    _file(root, "enrichments/org_logos/acme.svg", b"<svg/>")
    _file(root, "enrichments/org_logos/acme.meta.json", b'{"ext": "svg", "license": "PD"}')
    report = import_corpus(conn, root, registry=Registry(publishers=()), unlisted="review")
    assert report.refused == []
    conn.execute(insert(entities).values([entity_row("person:ann", "Ann")]))
    conn.execute(insert(entities).values([entity_row("org:acme", "Acme")]))
    return root


def _rows(conn: Connection) -> dict[tuple[str, str], tuple[str, str, dict[str, Any]]]:
    found = conn.execute(
        text("SELECT owner_kind, role, path, content_type, attrs FROM corpus.assets")
    ).all()
    return {(r.owner_kind, r.role): (r.path, r.content_type, r.attrs) for r in found}


def test_the_binaries_are_copied_and_each_owner_gets_its_row(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    assets = tmp_path / "assets"
    written = import_assets(conn, root, assets)
    assert (written.copied, written.present, written.rows, written.refused) == (5, 0, 4, [])
    assert (written.sources_linked, written.items_linked) == (1, 1)
    assert _rows(conn) == {
        ("source", "artwork"): (asset_path(FEED_ART), "image/jpeg", {}),
        ("item", "artwork"): (asset_path(EPISODE_ART), "image/png", {}),
        ("entity", "photo"): ("person_images/ann.png", "image/png", {"ext": "png", "artist": "A"}),
        ("entity", "logo"): (
            "org_logos/acme.svg",
            "image/svg+xml",
            {"ext": "svg", "license": "PD"},
        ),
    }
    assert (assets / str(asset_path(FEED_ART))).read_bytes() == b"feed art"
    assert (assets / "corpus-art/derived/thumb" / ("a" * 64 + ".jpg")).read_bytes() == b"thumb"
    # The sidecars are rows, not files; the corpus keeps every source file.
    assert sorted(p.name for p in (assets / "person_images").iterdir()) == ["ann.png"]
    assert (root / FEED_ART).read_bytes() == b"feed art"
    linked = conn.execute(select(sources.c.artwork_asset_id)).scalar_one()
    assert (
        linked
        == conn.execute(
            text("SELECT asset_id FROM corpus.assets WHERE owner_kind = 'source'")
        ).scalar_one()
    )


def test_a_second_import_copies_nothing_and_keeps_the_rows(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    assets = tmp_path / "assets"
    import_assets(conn, root, assets)
    before = conn.execute(text("SELECT asset_id, path FROM corpus.assets ORDER BY 1")).all()
    again = import_assets(conn, root, assets)
    assert (again.copied, again.present, again.rows, again.refused) == (0, 5, 4, [])
    assert conn.execute(text("SELECT asset_id, path FROM corpus.assets ORDER BY 1")).all() == before


def test_a_different_file_at_the_destination_is_refused_not_overwritten(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    assets = tmp_path / "assets"
    # The size of b"ann": only the sha256 tells them apart.
    _file(assets, "person_images/ann.png", b"bob")
    written = import_assets(conn, root, assets)
    assert written.refused == [
        (
            "enrichments/person_images/ann.png",
            f"{assets}/person_images/ann.png exists with other content",
        ),
        ("enrichments/person_images/ann.png", "person_images/ann.png is not copied"),
    ]
    assert (assets / "person_images/ann.png").read_bytes() == b"bob"
    assert ("entity", "photo") not in _rows(conn)


def test_what_cannot_be_registered_is_refused_and_listed(conn: Connection, tmp_path: Path) -> None:
    root = _corpus(tmp_path, conn)
    (root / EPISODE_ART).unlink()
    _file(root, "enrichments/person_images/nobody.jpg", b"x")
    _file(root, "enrichments/person_images/two.jpg", b"x")
    _file(root, "enrichments/person_images/two.png", b"y")
    # Two binaries, and the sidecar names one: that one is the slug's.
    _file(root, "enrichments/person_images/bob.jpg", b"x")
    _file(root, "enrichments/person_images/bob.webp", b"y")
    _file(root, "enrichments/person_images/bob.image.json", b'{"ext": "webp"}')
    _file(root, "enrichments/org_logos/acme.meta.json", b"[not an object]")
    written = import_assets(conn, root, tmp_path / "assets")
    item_id = conn.execute(text("SELECT item_id FROM corpus.content_items")).scalar_one()
    assert sorted(written.refused) == sorted(
        [
            (f"item:{item_id}", f"{asset_path(EPISODE_ART)} is not copied"),
            ("enrichments/person_images/two", "2 binaries and no sidecar naming one"),
            ("enrichments/org_logos/acme.svg", "acme.meta.json is not a JSON object"),
        ]
    )
    # No owner, so no surface can show them: listed, not refused.
    assert written.skipped == [
        ("enrichments/person_images/bob.webp", "no entity person:bob"),
        ("enrichments/person_images/nobody.jpg", "no entity person:nobody"),
    ]
    assert set(_rows(conn)) == {("source", "artwork"), ("entity", "photo")}


def _merge(conn: Connection, a: str, b: str, action: str = "merge") -> None:
    """A decision of the published build (one at most: identity_builds_one_published_idx)."""
    build_id = conn.execute(
        text("SELECT build_id FROM corpus.identity_builds WHERE state = 'published'")
    ).scalar_one_or_none()
    if build_id is None:
        build_id = conn.execute(
            text(
                "INSERT INTO corpus.identity_builds (rule_version, state) VALUES ('t', 'published')"
                " RETURNING build_id"
            )
        ).scalar_one()
    scope = {"person": "person", "org": "organisation"}[a.split(":")[0]]
    conn.execute(
        text(
            "INSERT INTO corpus.identity_changes (build_id, scope, action, subject_a, subject_b,"
            " basis, decided_by, decided_at) VALUES (:b, :s, :a, :x, :y, 'rule', 't', now())"
        ),
        {"b": build_id, "s": scope, "a": action, "x": a, "y": b},
    )


def test_a_slug_with_no_entity_takes_the_one_entity_of_its_kind_it_was_merged_into(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    conn.execute(insert(entities).values([entity_row("person:cy", "Cy")]))
    conn.execute(insert(entities).values([entity_row("person:dee", "Dee")]))
    conn.execute(insert(entities).values([entity_row("person:fair", "Fair")]))
    conn.execute(insert(entities).values([entity_row("person:cee", "Cee")]))
    conn.execute(insert(entities).values([entity_row("person:eve", "Eve")]))
    conn.execute(insert(entities).values([entity_row("person:eva", "Eva")]))
    conn.execute(
        text(
            "UPDATE corpus.entities SET canonical_id = (SELECT entity_id FROM corpus.entities"
            " WHERE natural_id = 'person:eve') WHERE natural_id = 'person:eva'"
        )
    )
    # The photo is the alias's own: the canonical, asked for, finds it through its group.
    _file(root, "enrichments/person_images/eva.jpg", b"eva")
    conn.execute(
        text(
            "UPDATE corpus.entities SET canonical_id = (SELECT entity_id FROM corpus.entities"
            " WHERE natural_id = 'person:cy') WHERE natural_id = 'person:cee'"
        )
    )
    # Merged with cee (the slug on either side of the decision), an alias of cy: the photo is
    # the canonical's, and cy has none of its own.
    _file(root, "enrichments/person_images/cyrus.jpg", b"cyrus")
    _merge(conn, "person:cee", "person:cyrus")
    # Merged into ann, who has her own photo: hers wins.
    _file(root, "enrichments/person_images/annie.jpg", b"annie")
    _merge(conn, "person:annie", "person:ann")
    # Merged into two people: no guess.
    _file(root, "enrichments/person_images/twin.jpg", b"twin")
    _merge(conn, "person:twin", "person:dee")
    _merge(conn, "person:twin", "person:cy")
    # A rejected merge is no merge.
    _file(root, "enrichments/person_images/rex.jpg", b"rex")
    _merge(conn, "person:rex", "person:dee", action="reject")
    # Never across kinds: an org's logo is not a person's photo.
    _file(root, "enrichments/org_logos/fair.png", b"fair")
    _merge(conn, "org:fair", "person:fair")
    written = import_assets(conn, root, tmp_path / "assets")
    assert (written.merged, written.refused) == (1, [])
    assert written.skipped == [
        (
            "enrichments/person_images/annie.jpg",
            "no entity person:annie; the entity it was merged into has its own photo",
        ),
        ("enrichments/person_images/rex.jpg", "no entity person:rex"),
        ("enrichments/person_images/twin.jpg", "no entity person:twin; its merges name 2 entities"),
        ("enrichments/org_logos/fair.png", "no entity org:fair"),
    ]
    photos = intents.entity_assets(conn, "photo", ["person:cy", "person:ann", "person:fair"])
    assert {k: v["path"] for k, v in photos.items()} == {
        "person:cy": "person_images/cyrus.jpg",
        "person:ann": "person_images/ann.png",
    }
    # Plan row 22: an id finds its group's photo, its own first, then the canonical's, then a
    # member's; keyed by the id asked for.
    grouped = intents.entity_assets(conn, "photo", ["person:cee", "person:eve", "person:eva"])
    assert {k: v["path"] for k, v in grouped.items()} == {
        "person:cee": "person_images/cyrus.jpg",
        "person:eve": "person_images/eva.jpg",
        "person:eva": "person_images/eva.jpg",
    }


def _retired_merge(conn: Connection, a: str, b: str) -> None:
    build_id = conn.execute(
        text(
            "INSERT INTO corpus.identity_builds (rule_version, state) VALUES ('old', 'retired') "
            "RETURNING build_id"
        )
    ).scalar_one()
    conn.execute(
        text(
            "INSERT INTO corpus.identity_changes (build_id, scope, action, subject_a, subject_b,"
            " basis, decided_by, decided_at) VALUES (:b, 'person', 'merge', :x, :y, 'rule', 't',"
            " now())"
        ),
        {"b": build_id, "x": a, "y": b},
    )


def test_a_merge_only_a_retired_build_made_steers_no_image(
    conn: Connection, tmp_path: Path
) -> None:
    """A retired build's merges are ones the identity rule has since cut (batch 5 row 0k): only
    the published build's merges name where an image with no entity belongs."""
    root = _corpus(tmp_path, conn)
    conn.execute(insert(entities).values([entity_row("person:holly", "Holly")]))
    conn.execute(insert(entities).values([entity_row("person:paula", "Paula")]))
    _file(root, "enrichments/person_images/bolly.jpg", b"bolly")
    _retired_merge(conn, "person:bolly", "person:holly")
    _file(root, "enrichments/person_images/pauly.jpg", b"pauly")
    _retired_merge(conn, "person:pauly", "person:holly")
    _merge(conn, "person:pauly", "person:paula")
    written = import_assets(conn, root, tmp_path / "assets")
    assert written.merged == 1
    assert ("enrichments/person_images/bolly.jpg", "no entity person:bolly") in written.skipped
    photos = intents.entity_assets(conn, "photo", ["person:holly", "person:paula"])
    assert {k: v["path"] for k, v in photos.items()} == {"person:paula": "person_images/pauly.jpg"}


def test_a_dry_run_copies_nothing_and_registers_what_the_copy_would_allow(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    assets = tmp_path / "assets"
    written = import_assets(conn, root, assets, dry_run=True)
    assert (written.copied, written.rows, written.refused) == (5, 4, [])
    assert not assets.exists()


def test_the_readers_get_an_owners_asset_in_one_statement(conn: Connection, tmp_path: Path) -> None:
    import_assets(conn, _corpus(tmp_path, conn), tmp_path / "assets")
    source_id = conn.execute(select(sources.c.source_id)).scalar_one()
    with _statements(conn) as seen:
        art = intents.owner_assets(conn, "source", "artwork", [source_id, source_id + 1])
    assert len(seen) == 1
    assert art == {
        source_id: {"path": asset_path(FEED_ART), "content_type": "image/jpeg", "attrs": {}}
    }
    assert intents.owner_assets(conn, "item", "artwork", [source_id + 1]) == {}
    with _statements(conn) as seen:
        photos = intents.entity_assets(conn, "photo", ["person:ann", "person:nobody", "org:acme"])
    assert len(seen) == 1
    assert photos == {
        "person:ann": {
            "path": "person_images/ann.png",
            "content_type": "image/png",
            "attrs": {"ext": "png", "artist": "A"},
        }
    }
    assert set(intents.entity_assets(conn, "logo", ["org:acme"])) == {"org:acme"}
    assert intents.owner_assets(conn, "source", "artwork", []) == {}
    assert intents.entity_assets(conn, "photo", []) == {}


@pytest.mark.parametrize(
    ("relpath", "expected"),
    [
        (FEED_ART, "corpus-art/sha256/aa/bb/" + "a" * 64 + ".jpg"),
        ("/" + FEED_ART, "corpus-art/sha256/aa/bb/" + "a" * 64 + ".jpg"),
        ("enrichments/org_logos/acme.svg", "org_logos/acme.svg"),
        (".podcast_scraper/corpus-art/../secrets", None),
        (".podcast_scraper/corpus-artwork/x.jpg", None),
        ("feeds/x.jpg", None),
    ],
)
def test_only_a_path_inside_a_store_has_an_asset_path(relpath: str, expected: str | None) -> None:
    assert asset_path(relpath) == expected


def test_an_asset_path_names_its_file_in_the_assets_root_or_the_corpus_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plan row 22 (Player row 23): a ``corpus.assets`` path is a store path; the file is under
    the assets root once set, else in the corpus subtree the store was copied from. Nothing
    outside the store is named: no ``..``, no absolute path, no symlink out of it."""
    corpus = tmp_path / "corpus"
    images = corpus / "enrichments" / "person_images"
    images.mkdir(parents=True)
    (images / "maya.png").write_bytes(b"png")
    (tmp_path / "secret").write_text("no", encoding="utf-8")
    (images / "out.png").symlink_to(tmp_path / "secret")
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    assert asset_file(corpus, "person_images/maya.png") == str((images / "maya.png").resolve())
    assert asset_file(corpus, "person_images/out.png") is None
    assert asset_file(corpus, "person_images/../../secret") is None
    assert asset_file(corpus, "/etc/passwd") is None
    assert asset_file(corpus, "elsewhere/maya.png") is None
    assert asset_file(corpus, "corpus-art/sha256/ab.jpg") == str(
        (corpus / ".podcast_scraper" / "corpus-art" / "sha256" / "ab.jpg").resolve()
    )
    placed = tmp_path / "assets"
    (placed / "org_logos").mkdir(parents=True)
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(placed))
    assert asset_file(corpus, "org_logos/acme.png") == str((placed / "org_logos" / "acme.png"))
    assert asset_file(corpus, "org_logos/../../secret") is None
    assert asset_file(corpus, "elsewhere/acme.png") is None


TRANSCRIPTS = "feeds/rss_example/run_20261101-000000/transcripts"
REF = {"checkpoints": [{"t": 0.0, "fp": "ab"}], "guid": "guid-1"}


def _item(conn: Connection) -> tuple[int, str]:
    found = conn.execute(select(content_items.c.item_id, content_items.c.natural_id)).one()
    return int(found.item_id), str(found.natural_id)


def test_an_episodes_audio_reference_is_copied_and_registered_as_its_item_asset(
    conn: Connection, tmp_path: Path
) -> None:
    """Plan row 24 (5): ``<transcript>.audioref.json`` beside the episode's transcript leaves the
    corpus for the assets root, an ``item``/``audioref`` row named by the item's natural key; a
    file beside no item's transcript is listed, never registered."""
    root = _corpus(tmp_path, conn)
    _file(root, f"{TRANSCRIPTS}/0001 - One.audioref.json", json.dumps(REF).encode())
    _file(root, f"{TRANSCRIPTS}/0009 - Gone.audioref.json", b"{}")
    assets = tmp_path / "assets"
    written = import_assets(conn, root, assets)
    item_id, natural_id = _item(conn)
    path = audioref_path(natural_id)
    assert path.startswith("audioref/") and path.endswith(".audioref.json")
    assert (written.audiorefs, written.copied, written.rows, written.refused) == (1, 6, 5, [])
    assert written.skipped == [
        (f"{TRANSCRIPTS}/0009 - Gone.audioref.json", "beside no item's transcript")
    ]
    assert _rows(conn)[("item", "audioref")] == (path, "application/json", {})
    owner = conn.execute(
        text("SELECT owner_id FROM corpus.assets WHERE role = 'audioref'")
    ).scalar_one()
    assert owner == item_id
    assert json.loads((assets / path).read_text("utf-8")) == REF
    again = import_assets(conn, root, assets)
    assert (again.audiorefs, again.copied, again.present, again.refused) == (1, 0, 6, [])


def test_an_audio_reference_that_differs_at_the_destination_is_refused(
    conn: Connection, tmp_path: Path
) -> None:
    root = _corpus(tmp_path, conn)
    _file(root, f"{TRANSCRIPTS}/0001 - One.audioref.json", json.dumps(REF).encode())
    assets = tmp_path / "assets"
    path = audioref_path(_item(conn)[1])
    _file(assets, path, b"other")
    written = import_assets(conn, root, assets)
    assert written.refused == [
        (f"{TRANSCRIPTS}/0001 - One.audioref.json", f"{assets / path} exists with other content")
    ]
    assert (assets / path).read_bytes() == b"other"
    assert ("item", "audioref") not in _rows(conn)


def test_audio_references_wait_for_the_assets_root(conn: Connection, tmp_path: Path) -> None:
    """With no assets root the corpus's binaries register where they are; an audio reference's
    store exists only under the assets root, so none registers."""
    root = _corpus(tmp_path, conn)
    _file(root, f"{TRANSCRIPTS}/0001 - One.audioref.json", json.dumps(REF).encode())
    written = import_assets(conn, root, None)
    assert written.audiorefs == 0 and ("item", "audioref") not in _rows(conn)


def test_the_writer_stores_an_items_audio_reference_in_the_assets_root(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The asset write API Common's writer calls: the body goes to the assets root atomically and
    the item's row points at it; a rebuilt reference replaces both."""
    root = _corpus(tmp_path, conn)
    item_id, natural_id = _item(conn)
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    with pytest.raises(AssetsRootUnset):
        write_audioref(conn, item_id, REF)
    assets = tmp_path / "assets"
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(assets))
    path = write_audioref(conn, item_id, REF)
    assert path == audioref_path(natural_id)
    assert json.loads((assets / path).read_text("utf-8")) == REF
    first = _rows(conn)[("item", "audioref")]
    rebuilt = {**REF, "checkpoints": []}
    assert write_audioref(conn, item_id, rebuilt) == path
    assert json.loads((assets / path).read_text("utf-8")) == rebuilt
    assert _rows(conn)[("item", "audioref")] == first == (path, "application/json", {})
    assert sorted(p.name for p in (assets / path).parent.iterdir()) == [Path(path).name]
    assert asset_file(root, path) == str(assets / path)
    with pytest.raises(LookupError):
        write_audioref(conn, item_id + 999, REF)


def test_an_audio_reference_path_names_a_file_only_under_the_assets_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = audioref_path("guid-1")
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    assert asset_file(tmp_path / "corpus", path) is None
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(tmp_path / "assets"))
    assert asset_file(tmp_path / "corpus", path) == str(tmp_path / "assets" / path)
    assert asset_file(tmp_path / "corpus", "audioref/../secret") is None


def test_a_stored_file_registers_as_its_owners_asset_by_the_owners_natural_key(
    conn: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The public registration (plan row 24, item 7): a file already under the assets root, its
    owner named by its natural key; the audio reference import is one of its callers."""
    _corpus(tmp_path, conn)
    assets = tmp_path / "assets"
    monkeypatch.delenv("PODCAST_ASSETS_ROOT", raising=False)
    with pytest.raises(AssetsRootUnset):
        register_stored_file(conn, "entity", "person:ann", "photo", "person_images/ann.png")
    monkeypatch.setenv("PODCAST_ASSETS_ROOT", str(assets))
    with pytest.raises(FileNotFoundError):
        register_stored_file(conn, "entity", "person:ann", "photo", "person_images/ann.png")
    _file(assets, "person_images/ann.png", b"ann")
    for unsafe in ("../ann.png", "/person_images/ann.png", "nostore/ann.png"):
        with pytest.raises(ValueError):
            register_stored_file(conn, "entity", "person:ann", "photo", unsafe)
    with pytest.raises(LookupError):
        register_stored_file(conn, "entity", "person:nobody", "photo", "person_images/ann.png")
    asset_id = register_stored_file(
        conn, "entity", "person:ann", "photo", "person_images/ann.png", {"artist": "A"}
    )
    assert _rows(conn) == {
        ("entity", "photo"): ("person_images/ann.png", "image/png", {"artist": "A"})
    }
    _file(assets, "org_logos/acme.svg", b"<svg/>")
    register_stored_file(conn, "entity", "org:acme", "logo", "org_logos/acme.svg")
    item_id, natural_id = _item(conn)
    _file(assets, audioref_path(natural_id), b"{}")
    register_stored_file(conn, "item", natural_id, "audioref", audioref_path(natural_id))
    assert _rows(conn)[("item", "audioref")] == (audioref_path(natural_id), "application/json", {})
    # Registered again: the same row, as the import's re-run keeps it.
    again = register_stored_file(conn, "entity", "person:ann", "photo", "person_images/ann.png")
    assert again == asset_id
