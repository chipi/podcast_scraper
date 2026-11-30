"""The corpus's binaries copied to the assets root and registered as ``corpus.assets`` rows (plan
row 14): feed and episode artwork, person images and org logos leave the corpus dir.

The copy never moves or deletes a source file. A file already at its destination with the same
size and sha256 is left; one that differs is refused and listed, never overwritten. A path is
relative to the assets root (:func:`podcast_scraper.db.settings.assets_root`), in the corpus's own
layout under three stores: ``corpus-art/`` (content-addressed, its ``derived/`` thumbnails
included), ``person_images/`` and ``org_logos/``.

Rows, one per owner and role: ``source``/``artwork`` (also ``sources.artwork_asset_id``) and
``item``/``artwork`` from the feed and episode ``*_image_local_relpath`` the corpus rows hold;
``entity``/``photo`` for ``person:<slug>`` and ``entity``/``logo`` for ``org:<slug>``, resolved
through ``entities.natural_id``. A slug with no entity of its own takes the canonical entity
its merge decisions (``identity_changes``) name, of its own kind only, when they name exactly
one that has no image of its own; otherwise it is skipped and listed (no surface can show an
image with no owner). A reference to a missing file and an unreadable sidecar are refused and
listed. A person image's or org logo's sidecar (licence,
artist) is stored in ``attrs``, not copied: the corpus dir's files are not served after the
cut-over.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import column, or_, select, table, update
from sqlalchemy.dialects.postgresql import insert, JSONB
from sqlalchemy.engine import Connection

from podcast_scraper.db.schema import (
    content_items,
    CORPUS_SCHEMA,
    entities,
    identity_changes,
    sources,
)
from podcast_scraper.utils.corpus_artwork import CORPUS_ART_REL_PREFIX

#: Corpus subtree -> its store under the assets root.
STORES = {
    CORPUS_ART_REL_PREFIX: "corpus-art",
    "enrichments/person_images": "person_images",
    "enrichments/org_logos": "org_logos",
}
#: A person image's and an org logo's sidecar suffix, and the entity they belong to.
_ENTITY_STORES = (
    ("enrichments/person_images", ".image.json", "person", "photo"),
    ("enrichments/org_logos", ".meta.json", "org", "logo"),
)
_ART_ATTRS = (
    ("source", sources, "feed_image_local_relpath"),
    ("item", content_items, "episode_image_local_relpath"),
)

# ROW15-SHIM: corpus_0027 (plan row 15) adds ``attrs``; until ``schema.assets`` has it, the rows
# are written and read (``intents.owner_assets``) through this lightweight table.
assets_table = table(
    "assets",
    column("asset_id"),
    column("owner_kind"),
    column("owner_id"),
    column("role"),
    column("path"),
    column("content_type"),
    column("attrs", JSONB),
    schema=CORPUS_SCHEMA,
)


@dataclass
class AssetsWritten:
    """What :func:`import_assets` copied, registered, skipped and refused. ``merged`` counts
    the rows registered to the entity a slug was merged into."""

    copied: int = 0
    present: int = 0
    rows: int = 0
    sources_linked: int = 0
    merged: int = 0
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


def _binaries(corpus_root: Path) -> Iterator[Path]:
    for prefix in STORES:
        base = corpus_root / prefix
        if base.is_dir():
            yield from sorted(
                p for p in base.rglob("*") if p.is_file() and not p.name.endswith(".json")
            )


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
        insert(assets_table)
        .values(owner_kind=owner_kind, owner_id=owner_id, role=role, **values)
        .on_conflict_do_update(index_elements=["owner_kind", "owner_id", "role"], set_=values)
        .returning(assets_table.c.asset_id)
    ).scalar_one()
    return int(asset_id)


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
            asset_id = _register(conn, owner_kind, owner_id, "artwork", path, {})
            written.rows += 1
            if owners is sources:
                conn.execute(
                    update(sources)
                    .where(sources.c.source_id == owner_id)
                    .values(artwork_asset_id=asset_id)
                )
                written.sources_linked += 1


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
    its merge decisions name. A decision's direction is not fixed (either subject can be the one
    kept), so the other subject of each is taken, and then its canonical, kept only when it is of
    ``kind``: an org's logo never becomes a person's photo."""
    if not natural_ids:
        return {}
    wanted = set(natural_ids)
    decisions = conn.execute(
        select(identity_changes.c.subject_a, identity_changes.c.subject_b).where(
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
    conn: Connection, corpus_root: Path, assets_root: Path, *, dry_run: bool = False
) -> AssetsWritten:
    """Copy the corpus's binaries to ``assets_root`` and register them in ``conn``'s transaction.

    ``dry_run`` copies nothing and registers the rows the copy would allow (the caller rolls
    them back). A row is registered only for a file the copy holds at the assets root."""
    written = AssetsWritten()
    held = copy_binaries(corpus_root, assets_root, written, dry_run=dry_run)
    _register_artwork(conn, held, written)
    _register_entity_images(conn, corpus_root, held, written)
    return written
