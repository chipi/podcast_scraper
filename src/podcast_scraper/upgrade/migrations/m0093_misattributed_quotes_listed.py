"""0093 — misattributed quotes, their voices and the episode's people, corrected by a list (rows).

In three served items a voice carries the wrong person's name: the guest's voice took the host's
name (two items), or the host's quote took the guest's credit (one). A reader confirmed each item
and judged each quote of the voice. The change is the shipped list
(``upgrade/lists/0093_misattributed_quotes_listed.json``, by natural id): each judged quote with
its stored credit and its person (none for a quote that spans both speakers), each item's voice
with its label, role and person before and after, and the KG rows the item's roster gives
(``person_roles`` and the ``contributes_to`` edges, as the KG builder writes them).

The rules, every one checked for every entry before the first write; any failure refuses the whole
run, naming the item and why:

1. the item exists and is served; each listed quote exists in it with the listed stored credit;
2. each person the list writes is a ``person`` and its own canonical;
3. each listed quote's span lies wholly in its item's listed voice;
4. the voice has one label, role and person today, the listed ones, and no segment of it carries
   a ``voice_type``;
5. the KG rows are the listed before-state: the ``person_roles`` row to replace exists and the one
   to write does not; an edge to add does not exist and an edge to change holds the listed
   ``edge_props``; and an edge to add is to one of the item's KG nodes, or to the person of a
   listed voice of the item, whose node the write adds;
6. the list file is the shipped list: its counts and sha256 are :data:`EXPECTED_COUNTS` and
   :data:`EXPECTED_SHA256`.

The write, each row through ``ctx.rows`` (a receipt, so undo restores it): each quote's
``speaker_id``; the voice's segments in every document (label, role and person); the voice's
turns in the ``turns`` sidecar (label and role); the items' ``search_chunks.speakers`` with the
chunk writer's ``range_speakers``, where they differ; the items' ``insight_attribution`` by the
readers' rule (``first_speakers``), row by row; the ``person_roles`` rows (a role is part of the
key, so a changed role is a delete and an insert); the ``contributes_to`` edges, each added one
after its person's ``item_nodes`` row when the item has none (the next position, labelled with the
listed voice's label, as 0072 writes a node: every reader names an edge from the item's nodes,
``artifacts_from_rows``); and each item stamped. Record:
``docs/changes/0093_misattributed_quotes_listed.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from sqlalchemy import func, select, text
from sqlalchemy.engine import Connection

from ...db.graph import _served, first_speakers
from ...db.schema import (
    content_items,
    corpus_migrations,
    entities,
    evidence,
    insight_attribution,
    insights,
    item_entities,
    item_nodes,
    item_sidecars,
    migration_receipts,
    person_roles,
    search_chunks,
    segments,
)
from ...db.search_chunks_writer import range_speakers
from ...db.viewer import Viewer
from ..rows import RowContext, RowMigration, RowResult, RowsRefused

MIGRATION_ID = "0093_misattributed_quotes_listed"
LIST_FILE = Path(__file__).resolve().parents[1] / "lists" / f"{MIGRATION_ID}.json"

#: What apply and verify hold the list file to: the record's entries, measured on
#: rhx_clone_rebuild4, by count and the sha256 of :func:`listed_sha256`.
EXPECTED_COUNTS = {
    "quotes": 129,
    "uncredits": 3,
    "voices": 3,
    "person_roles": 3,
    "contributes_to": 5,
}
EXPECTED_SHA256 = "27c809b6a95843e6d4b7925ee413c327b4315e488464f41f5ef8b826942ea8eb"
EDGE = "contributes_to"
_WRITTEN = {
    "item_nodes",
    "evidence",
    "segments",
    "item_sidecars",
    "search_chunks",
    "insight_attribution",
    "person_roles",
    "item_entities",
    "content_items",
}


class Quote(NamedTuple):
    """A listed quote: its stored credit and the person it takes (``None``: uncredited)."""

    item: str
    quote: str
    credited: str
    person: Optional[str]


class Voice(NamedTuple):
    """A listed voice: its label, role and person before and after."""

    item: str
    voice: str
    label_before: str
    label: str
    role_before: Optional[str]
    role: str
    bound_before: Optional[str]
    person: str


class Role(NamedTuple):
    """A ``person_roles`` row: the role it holds (``None``: no row) and the one it takes."""

    item: str
    person: str
    before: Optional[str]
    after: str


class Edge(NamedTuple):
    """A ``contributes_to`` edge: its ``edge_props`` (``None``: no row) and the ones it takes."""

    item: str
    entity: str
    before: Optional[List[Dict[str, Any]]]
    after: List[Dict[str, Any]]


class Listed(NamedTuple):
    quotes: List[Quote]
    voices: List[Voice]
    roles: List[Role]
    edges: List[Edge]


def load_list(path: Path = LIST_FILE) -> Listed:
    """The shipped list."""
    return parse_list(path.read_bytes())


def parse_list(raw: bytes) -> Listed:
    """The list from the file's bytes; a quote, a voice's item, a role or an edge listed twice
    refuses."""
    data = json.loads(raw.decode("utf-8"))
    quotes = [
        Quote(str(q["item"]), str(q["quote"]), str(q["credited"]), q["person"])
        for q in data["quotes"]
    ]
    voices = [
        Voice(
            str(v["item"]),
            str(v["voice"]),
            str(v["label_before"]),
            str(v["label"]),
            v["role_before"],
            str(v["role"]),
            v["bound_before"],
            str(v["person"]),
        )
        for v in data["voices"]
    ]
    roles = [
        Role(str(r["item"]), str(r["person"]), r["before"], str(r["after"]))
        for r in data["person_roles"]
    ]
    edges = [
        Edge(str(e["item"]), str(e["entity"]), e["before"], list(e["after"]))
        for e in data["contributes_to"]
    ]
    keyed: Tuple[Tuple[str, List[Tuple[str, ...]]], ...] = (
        ("quote", [(q.item, q.quote) for q in quotes]),
        ("voice of item", [(v.item,) for v in voices]),
        ("person_roles row", [(r.item, r.person) for r in roles]),
        ("edge", [(e.item, e.entity) for e in edges]),
    )
    for what, keys in keyed:
        twice = sorted({k for k in keys if keys.count(k) > 1})
        if twice:
            raise RowsRefused(f"{MIGRATION_ID}: a {what} is listed twice: {twice}")
    return Listed(quotes, voices, roles, edges)


def counts_of(listed: Listed) -> Dict[str, int]:
    """The list's counts, as :data:`EXPECTED_COUNTS` holds them."""
    return {
        "quotes": len(listed.quotes),
        "uncredits": sum(1 for q in listed.quotes if q.person is None),
        "voices": len(listed.voices),
        "person_roles": len(listed.roles),
        "contributes_to": len(listed.edges),
    }


def _props(value: Optional[List[Dict[str, Any]]]) -> str:
    return "" if value is None else json.dumps(value, sort_keys=True)


def listed_sha256(listed: Listed) -> str:
    """The sha256 of the sorted entries, one tab-separated line each (the kind first), joined by
    newlines."""
    lines = (
        [f"quote\t{q.item}\t{q.quote}\t{q.credited}\t{q.person or ''}" for q in listed.quotes]
        + [
            "\t".join(
                ["voice", v.item, v.voice, v.label_before, v.label, v.role_before or "", v.role]
                + [v.bound_before or "", v.person]
            )
            for v in listed.voices
        ]
        + [f"role\t{r.item}\t{r.person}\t{r.before or ''}\t{r.after}" for r in listed.roles]
        + [
            f"edge\t{e.item}\t{e.entity}\t{_props(e.before)}\t{_props(e.after)}"
            for e in listed.edges
        ]
    )
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()


def chunk_speakers(by_seq: Dict[int, Optional[int]], start: int, end: int) -> List[int]:
    """The speakers of a chunk over ``start..end``, as the chunk writer derives them."""
    return range_speakers(by_seq, start, end)


def _items(listed: Listed) -> List[str]:
    return sorted(
        {q.item for q in listed.quotes}
        | {v.item for v in listed.voices}
        | {r.item for r in listed.roles}
        | {e.item for e in listed.edges}
    )


class _Person(NamedTuple):
    entity_id: int
    type: str
    canonical_id: int


def _person(conn: Connection, natural_id: str) -> Optional[_Person]:
    found = conn.execute(
        select(entities.c.entity_id, entities.c.type, entities.c.canonical_id).where(
            entities.c.natural_id == natural_id
        )
    ).one_or_none()
    return None if found is None else _Person(int(found[0]), str(found[1]), int(found[2]))


def _entity_id(conn: Connection, natural_id: Optional[str]) -> Optional[int]:
    if natural_id is None:
        return None
    found = _person(conn, natural_id)
    return None if found is None else found.entity_id


def _item(conn: Connection, natural_id: str) -> Optional[Tuple[int, bool]]:
    """``(item_id, served)`` of the item, or ``None``. Served is the visibility rule's, for the
    admin viewer: rule 1 asks whether the item is served, whatever its audience."""
    found = conn.execute(
        select(content_items.c.item_id, _served(content_items, Viewer.ADMIN)).where(
            content_items.c.natural_id == natural_id
        )
    ).one_or_none()
    return None if found is None else (int(found[0]), bool(found[1]))


def _quotes(conn: Connection, item: int) -> Dict[str, Tuple[int, int, int, int, Optional[int]]]:
    """``{natural id: (evidence_id, document_id, start_seq, end_seq, speaker_id)}``."""
    rows = conn.execute(
        select(
            evidence.c.natural_id,
            evidence.c.evidence_id,
            evidence.c.document_id,
            evidence.c.start_seq,
            evidence.c.end_seq,
            evidence.c.speaker_id,
        ).where(evidence.c.item_id == item)
    ).all()
    return {
        str(r[0]): (int(r[1]), int(r[2]), int(r[3]), int(r[4]), None if r[5] is None else int(r[5]))
        for r in rows
    }


def _voice_states(conn: Connection, item: int, voice: str) -> Set[Tuple[Any, Any, Any]]:
    """The distinct ``(speaker_label, speaker_role, speaker_id)`` of the voice's segments."""
    return {
        (r[0], r[1], None if r[2] is None else int(r[2]))
        for r in conn.execute(
            select(segments.c.speaker_label, segments.c.speaker_role, segments.c.speaker_id)
            .where(segments.c.item_id == item, segments.c.voice_id == voice)
            .distinct()
        ).all()
    }


def _role_held(conn: Connection, item: int, person: int, role: str) -> bool:
    return (
        conn.execute(
            select(person_roles.c.role).where(
                person_roles.c.item_id == item,
                person_roles.c.person_id == person,
                person_roles.c.role == role,
            )
        ).one_or_none()
        is not None
    )


def _edge_props(conn: Connection, item: int, entity: int) -> Optional[List[Dict[str, Any]]]:
    found = conn.execute(
        select(item_entities.c.edge_props).where(
            item_entities.c.item_id == item,
            item_entities.c.entity_id == entity,
            item_entities.c.role == EDGE,
        )
    ).one_or_none()
    return None if found is None else list(found[0] or [])


def _why_not(conn: Connection, listed: Listed) -> List[str]:
    """Why the list fails rules 1 to 5 (``[]`` when they hold), one line per failure."""
    why: List[str] = []
    found: Dict[str, int] = {}
    for natural_id in _items(listed):
        got = _item(conn, natural_id)
        if got is None:
            why.append(f"{natural_id}: no such item")
            continue
        found[natural_id] = got[0]
        if not got[1]:
            why.append(f"{natural_id}: is not served")
    return (
        why
        + _people_why(conn, listed)
        + _voices_why(conn, listed, found)
        + _quotes_why(conn, listed, found)
        + _kg_why(conn, listed, found)
    )


def _people_why(conn: Connection, listed: Listed) -> List[str]:
    """Rule 2 for every person the list writes."""
    why: List[str] = []
    targets = (
        [(q.item, q.person) for q in listed.quotes if q.person is not None]
        + [(v.item, v.person) for v in listed.voices]
        + [(r.item, r.person) for r in listed.roles]
        + [(e.item, e.entity) for e in listed.edges if e.before is None]
    )
    for natural_id, person in sorted(set(targets)):
        p = _person(conn, person)
        if p is None:
            why.append(f"{natural_id}: no entity {person}")
        elif p.type != "person":
            why.append(f"{natural_id}: {person} is not a person ({p.type})")
        elif p.canonical_id != p.entity_id:
            why.append(f"{natural_id}: {person} is not its own canonical")
    return why


def _voices_why(conn: Connection, listed: Listed, found: Dict[str, int]) -> List[str]:
    """Rule 4 for each listed voice."""
    why: List[str] = []
    for v in listed.voices:
        item = found.get(v.item)
        if item is None:
            continue
        at = f"{v.item} {v.voice}"
        state = _voice_states(conn, item, v.voice)
        want = (v.label_before, v.role_before, _entity_id(conn, v.bound_before))
        if state != {want}:
            why.append(
                f"{at}: its label, role or person is not the listed one ({len(state)} found)"
            )
        typed = conn.execute(
            select(func.count()).where(
                segments.c.item_id == item,
                segments.c.voice_id == v.voice,
                segments.c.voice_type.is_not(None),
            )
        ).scalar_one()
        if typed:
            why.append(f"{at}: {typed} segment(s) carry a voice_type")
    return why


def _quotes_why(conn: Connection, listed: Listed, found: Dict[str, int]) -> List[str]:
    """Rules 1 (the stored credit) and 3 for each listed quote."""
    why: List[str] = []
    voices = {v.item: v for v in listed.voices}
    quotes: Dict[int, Dict[str, Tuple[int, int, int, int, Optional[int]]]] = {}
    for q in sorted(listed.quotes):
        item = found.get(q.item)
        if item is None:
            continue
        at = f"{q.item} {q.quote}"
        if item not in quotes:
            quotes[item] = _quotes(conn, item)
        stored = quotes[item].get(q.quote)
        if stored is None:
            why.append(f"{at}: no such quote in the item")
            continue
        _eid, doc, start, end, speaker = stored
        if speaker is None or speaker != _entity_id(conn, q.credited):
            why.append(f"{at}: is not credited to {q.credited} (credited to {speaker})")
        voice = voices.get(q.item)
        if voice is None:
            why.append(f"{at}: its item lists no voice")
            continue
        span = {
            r[0]
            for r in conn.execute(
                select(segments.c.voice_id).where(
                    segments.c.item_id == item,
                    segments.c.document_id == doc,
                    segments.c.seq.between(start, end),
                )
            ).all()
        }
        if span != {voice.voice}:
            why.append(f"{at}: its span does not lie in {voice.voice} ({sorted(map(str, span))})")
    return why


def _kg_why(conn: Connection, listed: Listed, found: Dict[str, int]) -> List[str]:
    """Rule 5 for the listed ``person_roles`` rows and edges."""
    why: List[str] = []
    for r in listed.roles:
        item, pid = found.get(r.item), _entity_id(conn, r.person)
        if item is None or pid is None:
            continue
        at = f"{r.item} {r.person}"
        if r.before is not None and not _role_held(conn, item, pid, r.before):
            why.append(f"{at}: person_roles holds no {r.before!r}")
        if _role_held(conn, item, pid, r.after):
            why.append(f"{at}: person_roles already holds {r.after!r}")
    for e in listed.edges:
        item, eid = found.get(e.item), _entity_id(conn, e.entity)
        if item is None or eid is None:
            if item is not None:
                why.append(f"{e.item}: no entity {e.entity}")
            continue
        at = f"{e.item} {e.entity}"
        props = _edge_props(conn, item, eid)
        if e.before is None and props is not None:
            why.append(f"{at}: already has a contributes_to row")
        elif e.before is not None and props != e.before:
            why.append(f"{at}: contributes_to edge_props are {props}, not the listed {e.before}")
        if (
            e.before is None
            and not _has_node(conn, item, eid)
            and _voice_label(listed, e.item, e.entity) is None
        ):
            why.append(f"{at}: has no node in the item and no listed voice to name one")
    return why


def _has_node(conn: Connection, item: int, entity: int) -> bool:
    return (
        conn.execute(
            select(item_nodes.c.entity_id).where(
                item_nodes.c.item_id == item, item_nodes.c.entity_id == entity
            )
        ).first()
        is not None
    )


def _voice_label(listed: Listed, item: str, person: str) -> Optional[str]:
    """The label a listed voice of ``item`` gives ``person``, or ``None``."""
    return next((v.label for v in listed.voices if v.item == item and v.person == person), None)


def _write_voice(ctx: RowContext, item: int, v: Voice, person: int) -> int:
    """The voice's segments in every document take its label, role and person."""
    keys = ctx.conn.execute(
        select(segments.c.document_id, segments.c.seq)
        .where(segments.c.item_id == item, segments.c.voice_id == v.voice)
        .order_by(segments.c.document_id, segments.c.seq)
    ).all()
    written = 0
    for doc, seq in keys:
        if ctx.rows.update(
            "segments",
            {"item_id": item, "document_id": int(doc), "seq": int(seq)},
            {"speaker_label": v.label, "speaker_role": v.role, "speaker_id": person},
        ):
            written += 1
    return written


def _write_turns(ctx: RowContext, item: int, v: Voice) -> int:
    """The voice's turns in the ``turns`` sidecar take its label and role; returns the turns
    changed."""
    body = ctx.conn.execute(
        select(item_sidecars.c.body).where(
            item_sidecars.c.item_id == item, item_sidecars.c.kind == "turns"
        )
    ).scalar_one_or_none()
    if body is None:
        return 0
    after = copy.deepcopy(body)
    changed = 0
    for turn in after.get("turns") or []:
        if turn.get("speaker") != v.voice:
            continue
        if (turn.get("speaker_label"), turn.get("speaker_role")) != (v.label, v.role):
            turn["speaker_label"], turn["speaker_role"] = v.label, v.role
            changed += 1
    if changed:
        ctx.rows.update(
            "item_sidecars",
            {"item_id": item, "kind": "turns"},
            {"body": after, "updated_at": func.now()},
        )
    return changed


def _write_chunks(ctx: RowContext, item: int) -> int:
    """Rewrite ``speakers`` of the item's chunks where the segments now say otherwise."""
    chunks = ctx.conn.execute(
        select(
            search_chunks.c.chunk_id,
            search_chunks.c.document_id,
            search_chunks.c.start_seq,
            search_chunks.c.end_seq,
            search_chunks.c.speakers,
        )
        .where(search_chunks.c.item_id == item)
        .order_by(search_chunks.c.chunk_id)
    ).all()
    by_doc: Dict[int, Dict[int, Optional[int]]] = {}
    changed = 0
    for chunk_id, doc, start, end, stored in chunks:
        if int(doc) not in by_doc:
            by_doc[int(doc)] = dict(
                ctx.conn.execute(
                    select(segments.c.seq, segments.c.speaker_id).where(
                        segments.c.item_id == item, segments.c.document_id == doc
                    )
                ).all()
            )
        want = chunk_speakers(by_doc[int(doc)], int(start), int(end))
        if want != sorted(stored or []) and ctx.rows.update(
            "search_chunks", {"chunk_id": int(chunk_id)}, {"speakers": want}
        ):
            changed += 1
    return changed


def _derived_attribution(conn: Connection, item: int) -> Dict[int, int]:
    fs = first_speakers()
    return {
        int(iid): int(pid)
        for iid, pid in conn.execute(
            select(fs.c.insight_id, fs.c.person_id)
            .select_from(fs.join(insights, insights.c.insight_id == fs.c.insight_id))
            .where(insights.c.item_id == item)
        ).all()
    }


def _stored_attribution(conn: Connection, item: int) -> Dict[int, int]:
    return {
        int(r[0]): int(r[1])
        for r in conn.execute(
            select(insight_attribution.c.insight_id, insight_attribution.c.person_id).where(
                insight_attribution.c.item_id == item
            )
        ).all()
    }


def _write_attribution(ctx: RowContext, item: int, counts: Dict[str, int]) -> int:
    """Rewrite the item's ``insight_attribution`` where the readers' rule now says otherwise."""
    found, stored = _derived_attribution(ctx.conn, item), _stored_attribution(ctx.conn, item)
    written = 0
    for iid in sorted(set(found) | set(stored)):
        before, after = stored.get(iid), found.get(iid)
        if before == after:
            continue
        if before is not None:
            ctx.rows.delete(
                "insight_attribution", {"insight_id": iid, "person_id": before}, item=item
            )
        if after is not None:
            ctx.rows.insert(
                "insight_attribution", {"insight_id": iid, "person_id": after, "item_id": item}
            )
        kind = "removed" if after is None else "added" if before is None else "changed"
        counts[f"attribution_{kind}"] += 1
        written += 1
    return written


def _write_kg(ctx: RowContext, listed: Listed, ids: Dict[str, int], counts: Dict[str, int]) -> int:
    """The listed ``person_roles`` rows and ``contributes_to`` edges; an edge added carries its
    item's ``published_at`` and ``content_type``, as the KG import writes it."""
    written = 0
    for r in listed.roles:
        item, pid = ids[r.item], _entity_id(ctx.conn, r.person)
        if r.before is not None:
            ctx.rows.delete("person_roles", {"item_id": item, "person_id": pid, "role": r.before})
        ctx.rows.insert("person_roles", {"item_id": item, "person_id": pid, "role": r.after})
        counts["person_roles"] += 1
        written += 1
    for e in listed.edges:
        item, eid = ids[e.item], _entity_id(ctx.conn, e.entity)
        assert eid is not None  # rule 2: every person the list writes is a person
        key = {"item_id": item, "entity_id": eid, "role": EDGE}
        if e.before is None and not _has_node(ctx.conn, item, eid):
            position = ctx.conn.execute(
                select(func.coalesce(func.max(item_nodes.c.position), -1) + 1).where(
                    item_nodes.c.item_id == item
                )
            ).scalar_one()
            ctx.rows.insert(
                "item_nodes",
                {
                    "item_id": item,
                    "entity_id": eid,
                    "position": int(position),
                    "props": {"label": _voice_label(listed, e.item, e.entity)},
                },
            )
            counts["kg_persons_added"] += 1
            written += 1
        if e.before is None:
            published_at, content_type = ctx.conn.execute(
                select(content_items.c.published_at, content_items.c.content_type).where(
                    content_items.c.item_id == item
                )
            ).one()
            ctx.rows.insert(
                "item_entities",
                key
                | {
                    "published_at": published_at,
                    "content_type": content_type,
                    "edge_props": e.after,
                },
            )
        else:
            ctx.rows.update("item_entities", key, {"edge_props": e.after})
        counts["edges"] += 1
        written += 1
    return written


_CHUNK_DRIFT = text("""
    SELECT c.chunk_id FROM corpus.search_chunks c
    WHERE c.item_id = ANY(:items)
      AND c.speakers IS DISTINCT FROM COALESCE((
        SELECT array_agg(DISTINCT s.speaker_id ORDER BY s.speaker_id) FROM corpus.segments s
        WHERE s.item_id = c.item_id AND s.document_id = c.document_id
          AND s.seq BETWEEN c.start_seq AND c.end_seq AND s.speaker_id IS NOT NULL
      ), '{}'::bigint[])
    ORDER BY c.chunk_id
    """)


class MisattributedQuotesListedMigration(RowMigration):
    """0093: the listed quotes, voices and KG rows take their person, and the derived rows
    follow."""

    id = MIGRATION_ID
    # 2.8.(number - 50), as 0051 to 0092.
    to_version = "2.8.43"
    description = "Correct three items' misattributed quotes, voices and people, by a list"

    list_file: Path = LIST_FILE
    expected_counts: Dict[str, int] = EXPECTED_COUNTS
    expected_sha256: str = EXPECTED_SHA256

    def _held(self, listed: Listed) -> Optional[str]:
        """Why the list is not the expected one (rule 6), or ``None``."""
        counts, digest = counts_of(listed), listed_sha256(listed)
        if counts != self.expected_counts or digest != self.expected_sha256:
            return (
                f"the entries are not the shipped list (counts {counts}, {self.expected_counts} "
                f"expected; sha256 {digest}, {self.expected_sha256} expected)"
            )
        return None

    def apply_rows(self, ctx: RowContext) -> RowResult:
        """Correct the listed rows and bring the derived rows along; refused, with nothing
        written, unless the list is the shipped one and every entry holds rules 1 to 5."""
        listed = parse_list(self.list_file.read_bytes())
        held = self._held(listed)
        if held:
            raise RowsRefused(f"{self.id}: {held}")
        refusals = _why_not(ctx.conn, listed)
        if refusals:
            raise RowsRefused(
                f"{self.id}: {len(refusals)} refusal(s), nothing written: " + "; ".join(refusals)
            )
        counts = {
            "quotes": 0,
            "uncredited": 0,
            "segments": 0,
            "turns": 0,
            "chunks": 0,
            "attribution_added": 0,
            "attribution_removed": 0,
            "attribution_changed": 0,
            "person_roles": 0,
            "edges": 0,
            "kg_persons_added": 0,
            "refused": 0,
        }
        ids: Dict[str, int] = {}
        for natural_id in _items(listed):
            got = _item(ctx.conn, natural_id)
            if got is None:
                raise RowsRefused(f"{self.id}: {natural_id} has no row")
            ids[natural_id] = got[0]
        for q in sorted(listed.quotes):
            stored = _quotes(ctx.conn, ids[q.item])[q.quote]
            if ctx.rows.update(
                "evidence",
                {"evidence_id": stored[0]},
                {"speaker_id": _entity_id(ctx.conn, q.person)},
            ):
                counts["quotes" if q.person else "uncredited"] += 1
        for v in listed.voices:
            person = _entity_id(ctx.conn, v.person)
            assert person is not None
            counts["segments"] += _write_voice(ctx, ids[v.item], v, person)
            counts["turns"] += _write_turns(ctx, ids[v.item], v)
        _write_kg(ctx, listed, ids, counts)
        for natural_id in sorted(ids):
            item = ids[natural_id]
            counts["chunks"] += _write_chunks(ctx, item)
            _write_attribution(ctx, item, counts)
            # The stamp ``corpus_writer.stamp_item`` writes, through ``ctx.rows``, as 0083 stamps.
            ctx.rows.update("content_items", {"item_id": item}, {"updated_at": func.now()})
        return RowResult(
            item_ids=set(ids.values()),
            message=(
                f"{counts['quotes']} quote(s) re-credited and {counts['uncredited']} uncredited "
                f"in {len(ids)} item(s); {counts['segments']} segment(s), {counts['turns']} "
                f"turn(s), {counts['chunks']} chunk(s), {counts['person_roles']} role(s) and "
                f"{counts['edges']} edge(s) written, as listed in {self.list_file.name} "
                f"(sha256 {listed_sha256(listed)})"
            ),
            counts=counts,
        )

    def verify_rows(self, conn: Connection) -> Tuple[bool, str]:
        """In the apply's transaction, from the rows, this run's receipts and the list file held to
        :data:`EXPECTED_COUNTS` and :data:`EXPECTED_SHA256`: every listed quote carries its person
        or none; each voice's segments carry its label, role and person, and its turns its label
        and role; the KG rows are the listed after-state; each item's ``insight_attribution`` is
        the readers' rule; no chunk of the items is off its segments (in SQL, not with the
        apply's function); and the receipts are only of the rows the list names."""
        listed = parse_list(self.list_file.read_bytes())
        held = self._held(listed)
        if held:
            return False, f"the list file's counts or sha256 are not the expected ones: {held}"
        ids: Dict[str, int] = {}
        for natural_id in _items(listed):
            got = _item(conn, natural_id)
            if got is None:
                return False, f"{natural_id} has no row"
            ids[natural_id] = got[0]
        for q in listed.quotes:
            stored = _quotes(conn, ids[q.item]).get(q.quote)
            if stored is None or stored[4] != _entity_id(conn, q.person):
                return False, f"{q.item} {q.quote} does not carry {q.person or 'no speaker'}"
        for v in listed.voices:
            item = ids[v.item]
            want = (v.label, v.role, _entity_id(conn, v.person))
            if _voice_states(conn, item, v.voice) != {want}:
                return False, f"{v.item} {v.voice}: the voice's segments are not {want}"
            body = conn.execute(
                select(item_sidecars.c.body).where(
                    item_sidecars.c.item_id == item, item_sidecars.c.kind == "turns"
                )
            ).scalar_one_or_none()
            off = [
                t.get("turn_id")
                for t in (body or {}).get("turns") or []
                if t.get("speaker") == v.voice
                and (t.get("speaker_label"), t.get("speaker_role")) != (v.label, v.role)
            ]
            if off:
                return False, f"{v.item} {v.voice}: {len(off)} turn(s) not the voice's {off[:3]}"
        for r in listed.roles:
            item, pid = ids[r.item], _entity_id(conn, r.person)
            assert pid is not None
            if not _role_held(conn, item, pid, r.after) or (
                r.before is not None and _role_held(conn, item, pid, r.before)
            ):
                return False, f"{r.item} {r.person}: person_roles are not the listed {r.after!r}"
        for e in listed.edges:
            eid = _entity_id(conn, e.entity)
            assert eid is not None
            if _edge_props(conn, ids[e.item], eid) != e.after:
                return False, f"{e.item} {e.entity}: contributes_to edge_props are not {e.after}"
            if not _has_node(conn, ids[e.item], eid):
                return False, f"{e.item} {e.entity}: the edge's person has no item_nodes row"
        for natural_id, item in sorted(ids.items()):
            if _derived_attribution(conn, item) != _stored_attribution(conn, item):
                return False, f"{natural_id}: insight_attribution is not the readers' rule"
        drift = [int(r[0]) for r in conn.execute(_CHUNK_DRIFT, {"items": sorted(ids.values())})]
        if drift:
            return False, f"{len(drift)} chunk(s) differ from their segments (e.g. {drift[:3]})"
        return self._receipts_hold(conn, listed, ids)

    def _receipts_hold(
        self, conn: Connection, listed: Listed, ids: Dict[str, int]
    ) -> Tuple[bool, str]:
        receipts = _this_run(conn)
        tables = {r[0] for r in receipts}
        if not tables <= _WRITTEN:
            return False, f"receipts on other tables: {sorted(tables - _WRITTEN)}"
        items = set(ids.values())
        stamped = {int(r[1]["item_id"]) for r in receipts if r[0] == "content_items"}
        if stamped != items:
            return False, f"receipts stamp {sorted(stamped)}, the list {sorted(items)}"
        quotes = {(ids[q.item], q.quote) for q in listed.quotes}
        voices = {(ids[v.item], v.voice) for v in listed.voices}
        people: Set[Tuple[int, Optional[int]]] = {
            (ids[r.item], _entity_id(conn, r.person)) for r in listed.roles
        } | {(ids[e.item], _entity_id(conn, e.entity)) for e in listed.edges}
        for table, before, after in receipts:
            state = before or after
            item = int(state.get("item_id") or 0)
            if table == "evidence" and (item, state.get("natural_id")) not in quotes:
                return False, f"an evidence receipt that is not a listed quote's: {state}"
            if table == "segments" and (item, state.get("voice_id")) not in voices:
                return False, f"a segment receipt that is not a listed voice's: {state}"
            if table == "item_sidecars" and (item not in items or state.get("kind") != "turns"):
                return False, f"a sidecar receipt that is not a listed item's turns: {state}"
            if table in ("search_chunks", "insight_attribution") and item not in items:
                return False, f"a receipt of an item the list does not name: {state}"
            if table in ("person_roles", "item_entities", "item_nodes"):
                who = state.get("person_id", state.get("entity_id"))
                if (item, None if who is None else int(who)) not in people:
                    return False, f"a {table} receipt the list does not name: {state}"
        counted = {t: sum(1 for r in receipts if r[0] == t) for t in sorted(tables)}
        return True, (
            f"{len(listed.quotes)} listed quote(s), {len(listed.voices)} voice(s) and the KG rows "
            f"of {len(ids)} item(s) are as listed; attribution and chunks follow their rows; "
            f"receipts {counted}"
        )


def _this_run(conn: Connection) -> List[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """``[(table, before-image, after-image)]`` of this migration's latest run."""
    mid = conn.execute(
        select(corpus_migrations.c.migration_id).where(
            corpus_migrations.c.natural_id == MIGRATION_ID
        )
    ).scalar_one_or_none()
    if mid is None:
        return []
    run = conn.execute(
        select(func.max(migration_receipts.c.run_id)).where(
            migration_receipts.c.migration_id == mid
        )
    ).scalar_one_or_none()
    rows = conn.execute(
        select(
            migration_receipts.c.target_table,
            migration_receipts.c.before,
            migration_receipts.c.after,
        ).where(migration_receipts.c.migration_id == mid, migration_receipts.c.run_id == run)
    ).all()
    return [(str(r[0]), dict(r[1] or {}), dict(r[2] or {})) for r in rows]
