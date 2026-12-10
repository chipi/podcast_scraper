"""``insight_attribution``: the speaker of the insight's first supporting quote that names one,
canonicalised (CRFC-004 §1; plan row 22 H1, the one attribution rule, ``graph.first_speaker``)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Optional

import pytest
from sqlalchemy import create_engine, insert, literal, select, Table, Text, update
from sqlalchemy.engine import Connection

from podcast_scraper.db.corpus_attribution import derive_attribution
from podcast_scraper.db.graph import first_speaker, first_speakers, raw_speaker_label
from podcast_scraper.db.schema import (
    content_items,
    documents,
    entities,
    evidence,
    insight_attribution,
    insight_support,
    insights,
    sources,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.graph_id_utils import is_raw_speaker_label
from tests._database import worker_database_url

pytestmark = pytest.mark.integration


@pytest.fixture
def conn() -> Iterator[Connection]:
    url = worker_database_url()
    assert url, "set PODCAST_TEST_DATABASE_URL (make test-db-up)"
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


def _one(conn: Connection, table: Table, **values: object) -> int:
    key = next(iter(table.primary_key.columns))
    found: int = conn.execute(insert(table).values(values).returning(key)).scalar_one()
    return found


#: Labels other than the written id: a diarization voice's raw label, and a role word, which
#: ``entity_row`` flags ``placeholder`` but which names a speaker (``intents._attribute``).
LABELS = {"person:speaker-07": "SPEAKER_07", "person:host": "Host"}


class Corpus:
    def __init__(self, conn: Connection) -> None:
        self.conn = conn
        self.source = _one(
            conn, sources, natural_id="source:a", content_type="podcast_episode", title="A"
        )
        self.people: dict[str, int] = {}
        self._n = 0

    def item(self, n: str) -> tuple[int, int]:
        item = _one(
            self.conn,
            content_items,
            natural_id=f"item:{n}",
            slug=f"slug-{n}",
            source_id=self.source,
            external_item_id=f"ext-{n}",
            content_type="podcast_episode",
            title=n,
        )
        document = _one(self.conn, documents, item_id=item, kind="transcript", variant="adfree")
        return item, document

    def entity(self, natural_id: str) -> int:
        if natural_id not in self.people:
            kind = natural_id.split(":", 1)[0]
            self.people[natural_id] = _one(
                self.conn,
                entities,
                natural_id=natural_id,
                type=kind,
                label=LABELS.get(natural_id, natural_id),
                normalized_label=natural_id,
                placeholder=natural_id in LABELS,
            )
        return self.people[natural_id]

    def insight(self, doc: tuple[int, int], speakers: list[Optional[str]]) -> int:
        item, document = doc
        self._n += 1
        insight = _one(
            self.conn,
            insights,
            natural_id=f"insight:{self._n}",
            item_id=item,
            document_id=document,
            insight_type="claim",
            rank=self._n,
            routing_tag="surface",
            text_origin="authored",
            text="t",
        )
        for ord_, who in enumerate(speakers):
            quote = _one(
                self.conn,
                evidence,
                natural_id=f"quote:{self._n}.{ord_}",
                item_id=item,
                document_id=document,
                speaker_id=self.entity(who) if who else None,
                start_seq=0,
                start_offset=0,
                end_seq=0,
                end_offset=1,
                text="q",
            )
            self.conn.execute(
                insert(insight_support).values(insight_id=insight, evidence_id=quote, ord=ord_)
            )
        return insight


def _rows(conn: Connection) -> set[tuple[int, int, int]]:
    return {
        (r.insight_id, r.person_id, r.item_id)
        for r in conn.execute(select(insight_attribution)).all()
    }


@pytest.mark.parametrize(
    "speakers,who",
    [
        (["person:a"], "person:a"),
        # Plan row 22, H1 (row 16's decision): the first quote's speaker, not a majority.
        (["person:a", "person:b", "person:b"], "person:a"),
        (["person:a", "person:b"], "person:a"),
        (["person:a", None, None], "person:a"),
        # A quote that names no person is passed over, as Common's insights_from_gi counts only a
        # named speaker: the first quote that names one decides.
        ([None, "person:a", "person:b"], "person:a"),
        (["org:x", "person:a"], "person:a"),  # only a person is a speaker
        (["person:speaker-07", "person:b"], "person:b"),  # a raw label is no person
        (["person:speaker-07"], None),
        (["person:speaker-07", "person:host"], "person:host"),  # a role word is a name
        ([None], None),
        ([], None),
    ],
)
def test_the_first_supporting_quotes_speaker(
    conn: Connection, speakers: list[Optional[str]], who: Optional[str]
) -> None:
    c = Corpus(conn)
    doc = c.item("1")
    insight = c.insight(doc, speakers)
    assert derive_attribution(conn, [doc[0]]) == (1 if who else 0)
    assert _rows(conn) == ({(insight, c.people[who], doc[0])} if who else set())


def test_the_first_quote_is_the_first_current_one_by_ord(conn: Connection) -> None:
    c = Corpus(conn)
    doc = c.item("1")
    insight = c.insight(doc, ["person:a", "person:b"])
    newer = _one(
        conn,
        documents,
        item_id=doc[0],
        kind="transcript",
        variant="adfree",
        version=2,
        supersedes_id=doc[1],
    )
    conn.execute(
        update(evidence).where(evidence.c.natural_id == f"quote:{c._n}.1").values(document_id=newer)
    )
    # quote 0 is on a superseded document: the first current quote is b's.
    assert derive_attribution(conn) == 1
    assert _rows(conn) == {(insight, c.people["person:b"], doc[0])}


def test_speakers_count_by_canonical_id_after_a_join(conn: Connection) -> None:
    c = Corpus(conn)
    doc = c.item("1")
    insight = c.insight(doc, ["person:a2", "person:b", "person:b"])
    derive_attribution(conn)
    assert _rows(conn) == {(insight, c.people["person:a2"], doc[0])}
    conn.execute(
        update(entities)
        .where(entities.c.entity_id == c.people["person:a2"])
        .values(canonical_id=c.entity("person:a"))
    )
    assert derive_attribution(conn) == 1
    assert _rows(conn) == {(insight, c.people["person:a"], doc[0])}


def test_an_item_scope_rewrites_only_that_item(conn: Connection) -> None:
    c = Corpus(conn)
    one, two = c.item("1"), c.item("2")
    first = c.insight(one, ["person:a"])
    second = c.insight(two, ["person:b"])
    derive_attribution(conn)
    conn.execute(
        update(evidence).where(evidence.c.item_id.in_([one[0], two[0]])).values(speaker_id=None)
    )
    assert derive_attribution(conn, [one[0]]) == 0
    assert _rows(conn) == {(second, c.people["person:b"], two[0])}
    assert first not in {r[0] for r in _rows(conn)}
    assert derive_attribution(conn, []) == 0
    assert _rows(conn) == {(second, c.people["person:b"], two[0])}


@pytest.mark.parametrize(
    "label",
    [
        "SPEAKER_07",
        "speaker 3",
        " Speaker-12 ",
        "unknown_guest_1",
        "Unknown Guest 2",
        "Host",
        "Speaker",
        "Ada Lovelace",
        "speaker_07 Smith",
        "unknown_guest",
        "",
    ],
)
def test_the_sql_raw_label_test_is_is_raw_speaker_label(conn: Connection, label: str) -> None:
    got = conn.execute(select(raw_speaker_label(literal(label, Text)))).scalar_one()
    assert got is is_raw_speaker_label(label)


def test_the_whole_corpus_form_is_the_per_insight_rule(conn: Connection) -> None:
    """``first_speakers`` (check-corpus's one-pass read, batch 3 item 22) gives every insight the
    person ``first_speaker`` gives it: each case above in one corpus, a superseded first quote and
    a merged canonical among them."""
    c = Corpus(conn)
    doc = c.item("1")
    cases: list[list[Optional[str]]] = [
        ["person:a"],
        ["person:a", "person:b", "person:b"],
        [None, "person:a", "person:b"],
        ["org:x", "person:a"],
        ["person:speaker-07", "person:b"],
        ["person:speaker-07"],
        ["person:speaker-07", "person:host"],
        ["person:a2", "person:b"],
        ["person:b", "person:a"],
        [None],
        [],
    ]
    made = [c.insight(doc, s) for s in cases]
    newer = _one(
        conn,
        documents,
        item_id=doc[0],
        kind="transcript",
        variant="adfree",
        version=2,
        supersedes_id=doc[1],
    )
    # Every quote moves to the served document but case 2's first, left on the superseded one.
    conn.execute(
        update(evidence)
        .where(evidence.c.item_id == doc[0], evidence.c.natural_id != "quote:2.0")
        .values(document_id=newer)
    )
    conn.execute(
        update(entities)
        .where(entities.c.entity_id == c.people["person:a2"])
        .values(canonical_id=c.entity("person:a"))
    )
    per_insight = {
        r.insight_id: r.person_id
        for r in conn.execute(
            select(insights.c.insight_id, first_speaker(insights).label("person_id"))
        )
    }
    f = first_speakers()
    at_once = {r.insight_id: r.person_id for r in conn.execute(select(f))}
    a, b, host = (c.people[n] for n in ("person:a", "person:b", "person:host"))
    expected = [a, b, a, a, b, None, host, a, b, None, None]
    assert per_insight == dict(zip(made, expected))
    assert at_once == {i: p for i, p in zip(made, expected) if p is not None}
