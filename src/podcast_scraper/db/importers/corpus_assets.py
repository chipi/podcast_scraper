"""The corpus's binaries copied to the assets root and registered as ``corpus.assets`` rows (plan
row 14): feed and episode artwork, person images and org logos leave the corpus dir.

The copy never moves or deletes a source file. A file already at its destination with the same
size and sha256 is left; one that differs is refused and listed, never overwritten. A path is
relative to the assets root (:func:`podcast_scraper.db.settings.assets_root`), in the corpus's own
layout under three stores: ``corpus-art/`` (content-addressed, its ``derived/`` thumbnails
included), ``person_images/`` and ``org_logos/``.

Rows, one per owner and role: ``source``/``artwork`` and ``item``/``artwork`` (each also its
owner's ``artwork_asset_id``) from the feed and episode ``*_image_local_relpath`` the corpus
rows hold;
``entity``/``photo`` for ``person:<slug>`` and ``entity``/``logo`` for ``org:<slug>``, resolved
through ``entities.natural_id``. A slug with no entity of its own takes the canonical entity
its merge decisions (``identity_changes``) name, of its own kind only, when they name exactly
one that has no image of its own; otherwise it is skipped and listed (no surface can show an
image with no owner). A reference to a missing file and an unreadable sidecar are refused and
listed. A person image's or org logo's sidecar (licence, artist) is stored in ``attrs``, not
copied: the corpus dir's files are not served after the cut-over.

An episode's audio reference (``<transcript>.audioref.json`` beside its transcript, plan row 24)
is ``item``/``audioref``, in the ``audioref/`` store, named by the item's natural key
(:func:`audioref_path`) so two imports of one corpus name it alike. That store exists only under
the assets root: with none set, no reference registers. A reference beside no item's transcript is
skipped and listed. :func:`write_audioref` is the write API a run's writer calls instead of
writing the file into the corpus.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from sqlalchemy import delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import (
    assets,
    content_items,
    entities,
    identity_builds,
    identity_changes,
    sources,
)
from podcast_scraper.db.settings import assets_root
from podcast_scraper.utils.corpus_artwork import (
    art_file,
    ASSETS_ART_DIR,
    CORPUS_ART_REL_PREFIX,
)
from podcast_scraper.utils.corpus_walk import corpus_rglob
from podcast_scraper.utils.path_validation import (
    resolves_under_root,
    safe_relpath_under_corpus_root,
)

#: Corpus subtree -> its store under the assets root.
STORES = {
    CORPUS_ART_REL_PREFIX: ASSETS_ART_DIR,
    "enrichments/person_images": "person_images",
    "enrichments/org_logos": "org_logos",
}
#: A person image's and an org logo's sidecar suffix, and the entity they belong to.
_ENTITY_STORES = (
    ("enrichments/person_images", ".image.json", "person", "photo"),
    ("enrichments/org_logos", ".meta.json", "org", "logo"),
)
#: The audio references' store under the assets root, and their suffix in the corpus.
AUDIOREF_STORE = "audioref"
AUDIOREF_SUFFIX = ".audioref.json"
_ART_ATTRS = (
    ("source", sources, "feed_image_local_relpath"),
    ("item", content_items, "episode_image_local_relpath"),
)


@dataclass
class AssetsWritten:
    """What :func:`import_assets` copied, registered, skipped and refused. ``merged`` counts
    the rows registered to the entity a slug was merged into."""

    copied: int = 0
    present: int = 0
    rows: int = 0
    sources_linked: int = 0
    items_linked: int = 0
    merged: int = 0
    audiorefs: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_file(a: Path, b: Path) -> bool:
    return a.stat().st_size == b.stat().st_size and _sha256(a) == _sha256(b)


def asset_path(corpus_relpath: str) -> Optional[str]:
    """The assets-root path of a corpus-relative binary path, or ``None`` outside the stores."""
    norm = corpus_relpath.strip().replace("\\", "/").lstrip("/")
    for prefix, store in STORES.items():
        if norm.startswith(prefix + "/") and ".." not in norm.split("/"):
            return store + norm[len(prefix) :]
    return None


def asset_file(corpus_root: Path, path: str) -> Optional[str]:
    """The file an ``assets.path`` names: under :func:`assets_root` once it is set, else in the
    corpus subtree :data:`STORES` copies that store from; ``None`` for a path outside the stores
    (``..``, absolute, or a symlink inside the store that resolves out of it). Whether the file
    exists is the caller's question."""
    norm = (path or "").strip().replace("\\", "/")
    if norm.startswith("/"):
        return None
    store, _, rest = norm.partition("/")
    placed = assets_root()
    if store == AUDIOREF_STORE:
        if placed is None or not rest:
            return None
        base = placed / store
        target = safe_relpath_under_corpus_root(base, rest)
        return target if target and resolves_under_root(target, base) else None
    corpus_prefix = next((k for k, v in STORES.items() if v == store), None)
    if corpus_prefix is None or not rest:
        return None
    base = placed / store if placed is not None else Path(corpus_root) / corpus_prefix
    target = safe_relpath_under_corpus_root(base, rest)
    if not target or not resolves_under_root(target, base):
        return None
    return target


def _binaries(corpus_root: Path) -> Iterator[Path]:
    for prefix in STORES:
        base = corpus_root / prefix
        if base.is_dir():
            yield from sorted(
                p for p in corpus_rglob(base, "*") if p.is_file() and not p.name.endswith(".json")
            )


class AssetsRootUnset(RuntimeError):
    """An asset that lives only under the assets root was written with none set."""


class AudiorefMissing(FileNotFoundError):
    """An item has an `item`/`audioref` row whose file is not under the assets root: the reference
    was registered and then lost, which a backfill must not take for an item without one."""


def audioref_path(natural_id: str) -> str:
    """The assets-root path of the audio reference of the item ``natural_id``: its sha256, so any
    natural id (a URL, a guid with slashes) names one file, the same in every database."""
    digest = hashlib.sha256(natural_id.encode("utf-8")).hexdigest()
    return f"{AUDIOREF_STORE}/{digest[:2]}/{digest}{AUDIOREF_SUFFIX}"


def _place(src_bytes: bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(f".{dst.name}.partial")
    partial.write_bytes(src_bytes)
    os.replace(partial, dst)


def copy_binaries(
    corpus_root: Path, assets_root: Path, written: AssetsWritten, *, dry_run: bool = False
) -> set[str]:
    """Copy every binary under the stores to ``assets_root``; ``dry_run`` copies nothing.
    Returns the assets-root paths that hold (or, in a dry run, would hold) the corpus's
    file."""
    held: set[str] = set()
    for src in _binaries(corpus_root):
        relpath = src.relative_to(corpus_root).as_posix()
        path = str(asset_path(relpath))
        dst = assets_root / path
        if dst.exists():
            if _same_file(src, dst):
                written.present += 1
                held.add(path)
            else:
                written.refused.append((relpath, f"{dst} exists with other content"))
            continue
        written.copied += 1
        held.add(path)
        if dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        partial = dst.with_name(f".{dst.name}.partial")
        shutil.copyfile(src, partial)
        os.replace(partial, dst)
    return held


def _content_type(path: str) -> str:
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream"


def _register(
    conn: Connection, owner_kind: str, owner_id: int, role: str, path: str, attrs: dict[str, Any]
) -> int:
    values = {"path": path, "content_type": _content_type(path), "attrs": attrs}
    asset_id = conn.execute(
        insert(assets)
        .values(owner_kind=owner_kind, owner_id=owner_id, role=role, **values)
        .on_conflict_do_update(index_elements=["owner_kind", "owner_id", "role"], set_=values)
        .returning(assets.c.asset_id)
    ).scalar_one()
    return int(asset_id)


#: An owner kind's table, its id column and its natural key column.
_OWNERS = {
    "source": (sources, sources.c.source_id, sources.c.natural_id),
    "item": (content_items, content_items.c.item_id, content_items.c.natural_id),
    "entity": (entities, entities.c.entity_id, entities.c.natural_id),
}


def register_stored_file(
    conn: Connection,
    owner_kind: str,
    owner: str,
    role: str,
    path: str,
    attrs: Optional[dict[str, Any]] = None,
    *,
    dry_run: bool = False,
    root: Optional[Path] = None,
) -> int:
    """Register a file already stored under the assets root as the ``corpus.assets`` row of
    ``(owner_kind, owner, role)``, ``owner`` being the owner's natural key, in ``conn``'s
    transaction; a second registration replaces the row's path and attrs. Returns its id (plan
    row 24, item 7: a run's writer stores the file and calls this). ``path`` is relative to the
    assets root, in one of its stores. Raises :class:`AssetsRootUnset` with no
    ``PODCAST_ASSETS_ROOT``, :class:`ValueError` for a path outside the stores,
    :class:`FileNotFoundError` when no file is stored there (not checked in a ``dry_run``, which
    stores nothing) and :class:`LookupError` for an owner with no row. ``root`` is the assets
    root when it is not the configured one (an import's)."""
    placed = root if root is not None else assets_root()
    if placed is None:
        raise AssetsRootUnset("a stored file is under PODCAST_ASSETS_ROOT; it is unset")
    norm = (path or "").strip()
    store, _, rest = norm.partition("/")
    stores = set(STORES.values()) | {AUDIOREF_STORE}
    if norm.startswith("/") or store not in stores or not rest or ".." in norm.split("/"):
        raise ValueError(f"{path!r} is in no store under the assets root")
    target = safe_relpath_under_corpus_root(placed / store, rest)
    if not target or not resolves_under_root(target, placed / store):
        raise ValueError(f"{path!r} resolves outside its store")
    if not dry_run and not os.path.isfile(target):
        raise FileNotFoundError(f"no file stored at {path}")
    if owner_kind not in _OWNERS:
        raise ValueError(f"no owner kind {owner_kind!r}")
    _table, id_col, key_col = _OWNERS[owner_kind]
    owner_id = conn.execute(select(id_col).where(key_col == owner)).scalar_one_or_none()
    if owner_id is None:
        raise LookupError(f"no {owner_kind} {owner}")
    return _register(conn, owner_kind, int(owner_id), role, norm, dict(attrs or {}))


def deregister_stored_file(conn: Connection, owner_kind: str, owner: str, role: str) -> int:
    """Delete the ``corpus.assets`` row of ``(owner_kind, owner, role)``, ``owner`` being the
    owner's natural key, in ``conn``'s transaction; returns how many rows went (0 or 1). A refresh
    that turns a person photo or an org logo into a skip lists it (plan row 24, item 7). The file
    stays under the assets root: nothing serves an unreferenced file. No row, or no owner row, is
    a no-op (the image may never have been registered). Raises :class:`ValueError` for an
    unknown owner kind."""
    if owner_kind not in _OWNERS:
        raise ValueError(f"no owner kind {owner_kind!r}")
    _table, id_col, key_col = _OWNERS[owner_kind]
    return int(
        conn.execute(
            delete(assets).where(
                assets.c.owner_kind == owner_kind,
                assets.c.owner_id == select(id_col).where(key_col == owner).scalar_subquery(),
                assets.c.role == role,
            )
        ).rowcount
    )


def _link_artwork(conn: Connection, owner_kind: str, owner_id: int, path: str) -> None:
    """Register ``path`` as the owner's (a source's or an item's) artwork and point the owner's
    ``artwork_asset_id`` at it."""
    owners = sources if owner_kind == "source" else content_items
    id_col = owners.c.source_id if owners is sources else owners.c.item_id
    asset_id = _register(conn, owner_kind, owner_id, "artwork", path, {})
    conn.execute(update(owners).where(id_col == owner_id).values(artwork_asset_id=asset_id))


def _register_artwork(conn: Connection, held: set[str], written: AssetsWritten) -> None:
    for owner_kind, owners, key in _ART_ATTRS:
        id_col = owners.c.source_id if owners is sources else owners.c.item_id
        rows = conn.execute(
            select(id_col, owners.c.type_attrs[key].astext)
            .where(owners.c.type_attrs.has_key(key))
            .order_by(id_col)
        ).all()
        for owner_id, relpath in rows:
            path = asset_path(relpath or "")
            if path is None:
                written.refused.append((f"{owner_kind}:{owner_id}", f"{relpath!r} is no store's"))
                continue
            if path not in held:
                written.refused.append((f"{owner_kind}:{owner_id}", f"{path} is not copied"))
                continue
            _link_artwork(conn, owner_kind, owner_id, path)
            written.rows += 1
            if owners is sources:
                written.sources_linked += 1
            else:
                written.items_linked += 1


def register_stored_artwork(
    conn: Connection, corpus_root: Path, owners: Sequence[tuple[str, int, Optional[str]]]
) -> int:
    """The writer's registration (``corpus_writer.sync_rows``, plan row 14): each ``(owner_kind,
    owner_id, ref)`` whose art ref names a file in the art store (``art_file``: the corpus's, or
    the assets root's) becomes that owner's registered artwork, so art a run downloads shows
    without re-running ``db import-assets``. A ref with no stored file registers nothing (the
    download failed or never ran). Returns how many it registered."""
    registered = 0
    for owner_kind, owner_id, ref in owners:
        path = asset_path(ref or "")
        target = art_file(corpus_root, ref or "")
        if path is None or target is None or not os.path.isfile(target):
            continue
        _link_artwork(conn, owner_kind, owner_id, path)
        registered += 1
    return registered


def _entity_files(corpus_root: Path, prefix: str, suffix: str) -> Iterator[tuple[str, list[Path]]]:
    """Each slug in the store and its binary (a one-item list): the sidecar's ``ext`` names it
    when there is a sidecar, else the store holds exactly one file of that stem. More than one
    candidate is returned as found, for the caller to refuse."""
    base = corpus_root / prefix
    if not base.is_dir():
        return
    by_slug: dict[str, list[Path]] = {}
    for path in sorted(base.iterdir()):
        if path.is_file() and not path.name.endswith(".json"):
            by_slug.setdefault(path.stem, []).append(path)
    for slug, files in sorted(by_slug.items()):
        sidecar = base / f"{slug}{suffix}"
        if sidecar.is_file():
            try:
                ext = json.loads(sidecar.read_text(encoding="utf-8")).get("ext")
            except (OSError, ValueError, AttributeError):
                ext = None
            named = [f for f in files if f.suffix == f".{ext}"]
            if len(named) == 1:
                files = named
        yield slug, files


def _sidecar(path: Path) -> Optional[dict[str, Any]]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _merged_into(conn: Connection, kind: str, natural_ids: list[str]) -> dict[str, set[int]]:
    """Each of ``natural_ids`` (written ids with no entity) to the canonical entities of ``kind``
    the published identity build's merge decisions name. A retired build's merges are ones the
    identity rule has since cut (batch 5 row 0k), so they steer nothing. A decision's direction is
    not fixed (either subject can be the one kept), so the other subject of each is taken, and then
    its canonical, kept only when it is of ``kind``: an org's logo never becomes a person's photo.
    """
    if not natural_ids:
        return {}
    wanted = set(natural_ids)
    decisions = conn.execute(
        select(identity_changes.c.subject_a, identity_changes.c.subject_b)
        .join(identity_builds, identity_builds.c.build_id == identity_changes.c.build_id)
        .where(
            identity_builds.c.state == "published",
            identity_changes.c.action == "merge",
            or_(
                identity_changes.c.subject_a.in_(natural_ids),
                identity_changes.c.subject_b.in_(natural_ids),
            ),
        )
    ).all()
    others: dict[str, set[str]] = {}
    for a, b in decisions:
        for subject, other in ((a, b), (b, a)):
            if subject in wanted and other:
                others.setdefault(subject, set()).add(other)
    canonical = entities.alias("canonical")
    canon = dict(
        conn.execute(
            select(entities.c.natural_id, canonical.c.entity_id)
            .join(canonical, canonical.c.entity_id == entities.c.canonical_id)
            .where(
                entities.c.natural_id.in_(sorted(set().union(*others.values()))),
                canonical.c.type == kind,
            )
        ).all()
    )
    return {n: {canon[o] for o in found if o in canon} for n, found in others.items()}


def _register_entity_images(
    conn: Connection, corpus_root: Path, held: set[str], written: AssetsWritten
) -> None:
    for prefix, suffix, kind, role in _ENTITY_STORES:
        found = list(_entity_files(corpus_root, prefix, suffix))
        ids = dict(
            conn.execute(
                select(entities.c.natural_id, entities.c.entity_id).where(
                    entities.c.natural_id.in_([f"{kind}:{slug}" for slug, _ in found])
                )
            ).all()
        )
        registered: set[int] = set()
        unowned: list[tuple[str, str, str, dict[str, Any]]] = []
        for slug, files in found:
            if len(files) != 1:
                written.refused.append(
                    (f"{prefix}/{slug}", f"{len(files)} binaries and no sidecar naming one")
                )
                continue
            (binary,) = files
            relpath = binary.relative_to(corpus_root).as_posix()
            path = str(asset_path(relpath))
            if path not in held:
                written.refused.append((relpath, f"{path} is not copied"))
                continue
            sidecar_path = binary.parent / f"{slug}{suffix}"
            attrs: Optional[dict[str, Any]] = {}
            if sidecar_path.is_file():
                attrs = _sidecar(sidecar_path)
            if attrs is None:
                written.refused.append((relpath, f"{sidecar_path.name} is not a JSON object"))
                continue
            entity_id = ids.get(f"{kind}:{slug}")
            if entity_id is None:
                unowned.append((f"{kind}:{slug}", relpath, path, attrs))
                continue
            _register(conn, "entity", entity_id, role, path, attrs)
            registered.add(entity_id)
            written.rows += 1
        # After every slug with its own entity: an image of its own wins over a merged one's.
        merged = _merged_into(conn, kind, [natural_id for natural_id, *_ in unowned])
        for natural_id, relpath, path, attrs in unowned:
            targets = merged.get(natural_id, set())
            if len(targets) == 1 and not targets & registered:
                (entity_id,) = targets
                _register(conn, "entity", entity_id, role, path, attrs)
                registered.add(entity_id)
                written.rows += 1
                written.merged += 1
                continue
            reason = f"no entity {natural_id}"
            if len(targets) > 1:
                reason += f"; its merges name {len(targets)} entities"
            elif targets:
                reason += f"; the entity it was merged into has its own {role}"
            written.skipped.append((relpath, reason))


def import_assets(
    conn: Connection,
    corpus_root: Path,
    assets_root: Optional[Path],
    *,
    dry_run: bool = False,
) -> AssetsWritten:
    """Copy the corpus's binaries to ``assets_root`` and register them in ``conn``'s transaction.

    ``dry_run`` copies nothing and registers the rows the copy would allow (the caller rolls
    them back). A row is registered only for a file the copy holds at the assets root.
    ``assets_root`` ``None`` (no ``PODCAST_ASSETS_ROOT``: the art store is the corpus's own,
    ``art_store_dir``) registers the corpus's binaries where they are and copies nothing: the
    rows a corpus import serves before its binaries move."""
    written = AssetsWritten()
    if assets_root is None:
        held = {
            str(asset_path(p.relative_to(corpus_root).as_posix())) for p in _binaries(corpus_root)
        }
    else:
        held = copy_binaries(corpus_root, assets_root, written, dry_run=dry_run)
    _register_artwork(conn, held, written)
    _register_entity_images(conn, corpus_root, held, written)
    if assets_root is not None:
        _import_audiorefs(conn, corpus_root, assets_root, written, dry_run=dry_run)
    return written


def _audioref_owners(conn: Connection, corpus_root: Path) -> dict[Path, tuple[int, str]]:
    """Each item's audio reference file, where its transcript is (import-corpus's own
    resolution, ``_transcripts_of``), to the item's id and natural id. An item whose metadata
    cannot be read or whose transcript path is refused has none."""
    from podcast_scraper.db.corpus_keys import is_news
    from podcast_scraper.db.importers.corpus_documents import DocumentRefused
    from podcast_scraper.db.importers.corpus_items import _Member, _transcripts_of

    owners: dict[Path, tuple[int, str]] = {}
    rows = conn.execute(
        select(
            content_items.c.item_id,
            content_items.c.natural_id,
            content_items.c.type_attrs["metadata_relative_path"].astext,
        ).order_by(content_items.c.item_id)
    ).all()
    for item_id, natural_id, relpath in rows:
        target = safe_relpath_under_corpus_root(corpus_root, relpath or "")
        if not target:
            continue
        try:
            doc = json.loads(Path(target).read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or is_news(doc):
                continue
            directory, base = _transcripts_of(_Member(relpath, Path(target), doc))
        except (OSError, ValueError, DocumentRefused):
            continue
        ref = directory / (base.removesuffix(".adfree") + AUDIOREF_SUFFIX)
        owners[Path(os.path.normpath(ref))] = (int(item_id), str(natural_id))
    return owners


def _import_audiorefs(
    conn: Connection,
    corpus_root: Path,
    placed: Path,
    written: AssetsWritten,
    *,
    dry_run: bool,
) -> None:
    owners = _audioref_owners(conn, corpus_root)
    for src in sorted(corpus_rglob(corpus_root, f"*{AUDIOREF_SUFFIX}")):
        relpath = src.relative_to(corpus_root).as_posix()
        owner = owners.get(Path(os.path.normpath(src)))
        if owner is None:
            written.skipped.append((relpath, "beside no item's transcript"))
            continue
        _item_id, natural_id = owner
        path = audioref_path(natural_id)
        dst = placed / path
        if dst.exists():
            if not _same_file(src, dst):
                written.refused.append((relpath, f"{dst} exists with other content"))
                continue
            written.present += 1
        else:
            written.copied += 1
            if not dry_run:
                _place(src.read_bytes(), dst)
        register_stored_file(
            conn, "item", natural_id, "audioref", path, dry_run=dry_run, root=placed
        )
        written.rows += 1
        written.audiorefs += 1


def write_audioref(conn: Connection, item_id: int, body: Any) -> str:
    """Store ``body`` (the reference's JSON) as the item's audio reference: the file under the
    assets root, replaced atomically, and its ``item``/``audioref`` row in ``conn``'s transaction.
    Returns the asset path. Raises :class:`AssetsRootUnset` with no ``PODCAST_ASSETS_ROOT`` and
    :class:`LookupError` for an item that does not exist."""
    placed = assets_root()
    if placed is None:
        raise AssetsRootUnset("an audio reference is stored under PODCAST_ASSETS_ROOT; it is unset")
    natural_id = conn.execute(
        select(content_items.c.natural_id).where(content_items.c.item_id == item_id)
    ).scalar_one_or_none()
    if natural_id is None:
        raise LookupError(f"no item {item_id}")
    path = audioref_path(str(natural_id))
    _place(json.dumps(body).encode("utf-8"), placed / path)
    _register(conn, "item", item_id, "audioref", path, {})
    return path


def read_audioref(conn: Connection, item_id: int) -> Any:
    """The item's stored audio reference (:func:`write_audioref`'s body), or ``None`` when it has
    no ``item``/``audioref`` row. Raises :class:`AssetsRootUnset` with no ``PODCAST_ASSETS_ROOT``
    and :class:`AudiorefMissing` when the row's file is not there: a registered reference that
    is lost is a fault, not an episode without one."""
    path = conn.execute(
        select(assets.c.path).where(
            assets.c.owner_kind == "item",
            assets.c.owner_id == item_id,
            assets.c.role == "audioref",
        )
    ).scalar_one_or_none()
    if path is None:
        return None
    placed = assets_root()
    if placed is None:
        raise AssetsRootUnset("an audio reference is stored under PODCAST_ASSETS_ROOT; it is unset")
    file = placed / str(path)
    if not file.is_file() or not resolves_under_root(file, placed):
        raise AudiorefMissing(
            f"item {item_id}'s audio reference {path!r} is registered but not on disk"
        )
    return json.loads(file.read_text(encoding="utf-8"))
