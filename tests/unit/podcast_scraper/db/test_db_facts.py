"""Facts read from an item's text, on the test database (corpus_0049, RFC-150 §3 to §5). Every test
rolls its transaction back."""

from __future__ import annotations

import hashlib
import importlib
from collections import Counter
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, func, insert, select, text, update
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError

from podcast_scraper.db import corpus_writer, facts
from podcast_scraper.db.schema import (
    content_items,
    documents,
    fact_decisions,
    item_facts,
    item_readings,
    segments,
)
from podcast_scraper.db.settings import normalize_url
from podcast_scraper.db.viewer import Viewer
from podcast_scraper.facts.reading import Fact, Reading
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: F401
from tests.unit.podcast_scraper.db.test_db_graph import Corpus

pytestmark = pytest.mark.unit

PARTS = ("The mill needs the river. ", "Bread is nice. The bakery", " needs the mill, and sleeps.")
BODY = "".join(PARTS)
ADMIN = {"viewer": Viewer.ADMIN}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _fact(a: str, b: str, quote: str, verdict: str = "right") -> Fact:
    at = BODY.index(quote)
    return Fact("p001", a, b, quote, at, at + len(quote), verdict)


RIVER = _fact("The mill", "the river", "The mill needs the river")
BAKERY = _fact("bakery", "the mill", "The bakery needs the mill")
SLEEP = _fact("bakery", "sleep", "needs the mill, and sleeps", "wrong")


def _reading(*found: Fact) -> Reading:
    return Reading(list(found), Counter(found=len(found)))


@pytest.fixture
def conn(url: str) -> Iterator[Connection]:  # noqa: F811
    engine = create_engine(normalize_url(url))
    with engine.connect() as connection:
        yield connection
        connection.rollback()
    engine.dispose()


@pytest.fixture
def item(conn: Connection) -> SimpleNamespace:
    """A served item whose ad-free transcript stands in three segments, by two speakers."""
    corpus = Corpus(conn)
    item_id, document_id = corpus.items["2"]
    conn.execute(delete_segments(item_id))
    for seq, part in enumerate(PARTS):
        conn.execute(
            insert(segments).values(
                item_id=item_id,
                document_id=document_id,
                seq=seq,
                text=part,
                start_ms=seq * 1000,
                end_ms=seq * 1000 + 900,
                speaker_id=corpus.e["person:ann" if seq < 2 else "person:bob"],
            )
        )
    conn.execute(
        update(documents)
        .where(documents.c.document_id == document_id)
        .values(body_sha256=_sha(BODY), variant="adfree")
    )
    return SimpleNamespace(id=item_id, document=document_id, corpus=corpus)


def delete_segments(item_id: int) -> Any:
    return segments.delete().where(segments.c.item_id == item_id)


def _body(conn: Connection, item: SimpleNamespace) -> facts.Body:
    body = facts.load_body(conn, item.id)
    assert body is not None
    return body


def _names(conn: Connection, state: str = "shown", **kw: Any) -> list[tuple[str, str]]:
    got = facts.list_facts(conn, state=state, **{**ADMIN, **kw})
    assert got["total"] >= len(got["facts"])
    return [(f["from"], f["to"]) for f in got["facts"]]


def _id(conn: Connection, state: str, name: str) -> int:
    (found,) = (
        f["id"] for f in facts.list_facts(conn, state=state, **ADMIN)["facts"] if f["to"] == name
    )
    return int(found)


def _count(conn: Connection, table: Any) -> int:
    return int(conn.execute(select(func.count()).select_from(table)).scalar_one())


def test_the_body_read_is_the_stored_text(conn: Connection, item: SimpleNamespace) -> None:
    body = _body(conn, item)
    assert (body.text, body.show, body.document_id) == (BODY, "The Show", item.document)


def test_an_item_that_is_not_served_or_has_no_hash_is_not_read(
    conn: Connection, item: SimpleNamespace
) -> None:
    assert facts.load_body(conn, item.corpus.items["3"][0]) is None
    assert facts.load_body(conn, -1) is None
    conn.execute(update(documents).where(documents.c.item_id == item.id).values(body_sha256=None))
    assert facts.load_body(conn, item.id) is None


def test_a_fact_is_served_with_its_words_speakers_and_moment(
    conn: Connection, item: SimpleNamespace
) -> None:
    body = _body(conn, item)
    assert facts.write_reading(conn, body, "speech-1", _reading(RIVER, BAKERY, SLEEP)) == 3
    assert _names(conn) == [("The mill", "the river"), ("bakery", "the mill")]
    river, bakery = facts.list_facts(conn, **ADMIN)["facts"]
    assert (river["speakers"], river["start_ms"]) == (["Person:Ann"], 0)
    # Its words run from one speaker's segment into the next one's.
    assert (bakery["speakers"], bakery["start_ms"]) == (["Person:Ann", "Person:Bob"], 1000)
    assert bakery["quote"] == "The bakery needs the mill" and bakery["quote"] in BODY
    assert (bakery["before"], bakery["after"]) == (f"{PARTS[0]}Bread is nice. ", ", and sleeps.")
    row = conn.execute(select(item_facts).where(item_facts.c.to_text == "the mill")).one()
    assert (row.start_seq, row.start_offset, row.end_seq, row.end_offset) == (1, 15, 2, 15)
    assert (row.from_key, row.to_key, row.held) == ("bakery", "mill", None)


def test_a_document_read_and_empty_is_not_one_unread(
    conn: Connection, item: SimpleNamespace
) -> None:
    body = _body(conn, item)
    assert not facts.is_read(conn, body, "speech-1")
    facts.write_reading(conn, body, "speech-1", _reading())
    assert facts.is_read(conn, body, "speech-1") and not facts.is_read(conn, body, "speech-2")
    assert not facts.is_read(conn, body._replace(body_sha256=_sha("else")), "speech-1")


def test_a_second_reading_takes_the_place_of_the_first(
    conn: Connection, item: SimpleNamespace
) -> None:
    body = _body(conn, item)
    facts.write_reading(conn, body, "speech-1", _reading(RIVER, SLEEP))
    facts.write_reading(conn, body, "speech-2", _reading(BAKERY))
    assert _names(conn) == [("bakery", "the mill")] and _names(conn, "refused") == []
    assert _count(conn, item_readings) == 1


def test_a_text_that_changed_while_it_was_read_is_refused(
    conn: Connection, item: SimpleNamespace
) -> None:
    body = _body(conn, item)
    conn.execute(
        update(documents).where(documents.c.item_id == item.id).values(body_sha256=_sha("new"))
    )
    with pytest.raises(facts.BodyChanged):
        facts.write_reading(conn, body, "speech-1", _reading(RIVER))
    assert _count(conn, item_readings) == 0


def test_an_unchecked_fact_is_not_stored(conn: Connection, item: SimpleNamespace) -> None:
    unchecked = Fact("p001", "a", "b", "x", 0, 5)
    with pytest.raises(ValueError, match="without a verdict"):
        facts.write_reading(conn, _body(conn, item), "speech-1", _reading(unchecked))


def test_a_transcript_cleaned_again_takes_its_facts_and_keeps_the_word(
    conn: Connection, item: SimpleNamespace
) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    facts.decide(conn, _id(conn, "shown", "the river"), "wrong", by="ann", **ADMIN)
    corpus_writer._clear_cut_rows(conn, item.id, item.document)
    assert _count(conn, item_facts) == 0 and _count(conn, item_readings) == 0
    assert _count(conn, fact_decisions) == 1


def test_a_persons_word_hides_shows_and_holds_over_a_new_reading(
    conn: Connection, item: SimpleNamespace
) -> None:
    body = _body(conn, item)
    facts.write_reading(conn, body, "speech-1", _reading(RIVER, SLEEP))
    facts.decide(conn, _id(conn, "new", "the river"), "wrong", by="ann", reason=" no ", **ADMIN)
    facts.decide(conn, _id(conn, "refused", "sleep"), "right", by="ann", **ADMIN)
    assert _names(conn) == [("bakery", "sleep")]
    (hidden,) = facts.list_facts(conn, state="wrong", **ADMIN)["facts"]
    assert (hidden["decided"], hidden["reviewer"], hidden["reason"]) == ("wrong", "ann", "no")
    # The next method writes the name in another way and takes other words of the sentence.
    again = _fact("the  Mill", "River", "mill needs the river")
    facts.write_reading(conn, body, "speech-2", _reading(again))
    assert _names(conn) == [] and _names(conn, "wrong") == [("the  Mill", "River")]


def test_what_a_method_only_proposes_is_shown_when_a_person_says_so(
    conn: Connection, item: SimpleNamespace
) -> None:
    """The free method says yes too easily: its facts wait for a person."""
    body = _body(conn, item)
    reading = _reading(RIVER, BAKERY, SLEEP).proposed()
    facts.write_reading(conn, body, "local-1", reading)
    assert _names(conn) == [] and facts.shown_words(conn, Viewer.ADMIN) == []
    assert _names(conn, "new") == [("The mill", "the river"), ("bakery", "the mill")]
    assert _names(conn, "refused") == [("bakery", "sleep")]
    facts.decide(conn, _id(conn, "new", "the river"), "right", by="ann", **ADMIN)
    assert _names(conn) == [("The mill", "the river")]
    assert [w.to_text for w in facts.shown_words(conn, Viewer.ADMIN)] == ["the river"]
    assert _names(conn, "new") == [("bakery", "the mill")]
    # A later reading proposes the same two names from other words. Nobody saw those: the earlier
    # "right" does not show them. A "wrong" still holds.
    facts.decide(conn, _id(conn, "new", "the mill"), "wrong", by="ann", **ADMIN)
    other = _fact("the mill", "The River", "needs the mill, and sleeps")
    again = _fact("Bakery", "the  mill", "Bread is nice. The bakery")
    facts.write_reading(conn, body, "local-2", _reading(other, again).proposed())
    conn.execute(update(item_readings).values(read_at=func.now() + text("interval '1 minute'")))
    assert _names(conn) == [] and facts.shown_words(conn, Viewer.ADMIN) == []
    assert _names(conn, "right") == [] and _names(conn, "new") == [("the mill", "The River")]
    assert _names(conn, "wrong") == [("Bakery", "the  mill")]
    facts.decide(conn, _id(conn, "new", "The River"), "right", by="bob", **ADMIN)
    assert _names(conn) == []  # the test's clock: the word and the reading are of one moment
    conn.execute(update(item_readings).values(read_at=func.now() - text("interval '1 minute'")))
    assert _names(conn) == [("the mill", "The River")]


def test_a_word_is_changed_and_taken_back_and_each_is_kept(
    conn: Connection, item: SimpleNamespace
) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    fact = _id(conn, "new", "the river")
    for kind, state in (("wrong", "wrong"), ("right", "right"), (None, "new")):
        facts.decide(conn, fact, kind, by="bob", **ADMIN)
        assert _names(conn, state) == [("The mill", "the river")]
    rows = conn.execute(select(fact_decisions).order_by(fact_decisions.c.decision_id)).all()
    assert [(r.kind, r.withdrawn_by) for r in rows] == [("wrong", "bob"), ("right", "bob")]


def test_what_a_decision_needs(conn: Connection, item: SimpleNamespace) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    fact = _id(conn, "new", "the river")
    with pytest.raises(ValueError):
        facts.decide(conn, fact, "maybe", by="ann", **ADMIN)
    with pytest.raises(ValueError):
        facts.decide(conn, fact, "wrong", by=" ", **ADMIN)
    with pytest.raises(facts.NoSuchFact):
        facts.decide(conn, -1, "wrong", by="ann", **ADMIN)


def test_only_what_a_viewer_may_see_is_listed_or_judged(
    conn: Connection, item: SimpleNamespace
) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    fact = _id(conn, "new", "the river")
    assert len(_names(conn, viewer=Viewer.PUBLIC)) == 1
    of = content_items.c.item_id == item.id
    conn.execute(update(content_items).where(of).values(audience="review"))
    assert _names(conn, viewer=Viewer.PUBLIC) == [] and len(_names(conn)) == 1
    with pytest.raises(facts.NoSuchFact):
        facts.decide(conn, fact, "wrong", by="ann", viewer=Viewer.PUBLIC)
    conn.execute(update(content_items).where(of).values(served=0, withheld=True))
    assert _names(conn) == []


def test_facts_of_a_document_that_was_superseded_are_not_served(
    conn: Connection, item: SimpleNamespace
) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    conn.execute(
        insert(documents).values(
            item_id=item.id,
            kind="transcript",
            variant="adfree",
            version=2,
            supersedes_id=item.document,
        )
    )
    assert _names(conn) == []


def test_the_list_is_narrowed_and_paged(conn: Connection, item: SimpleNamespace) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER, BAKERY))
    assert _names(conn, q="RIVER") == [("The mill", "the river")]
    assert _names(conn, q="100%") == [] and _names(conn, source="podcast:other") == []
    assert len(_names(conn, source="podcast:s", item="episode:2")) == 2
    page = facts.list_facts(conn, limit=1, offset=1, **ADMIN)
    assert page["total"] == 2 and [f["to"] for f in page["facts"]] == ["the mill"]
    with pytest.raises(ValueError):
        facts.list_facts(conn, state="all", **ADMIN)


def test_the_text_around_a_quote_is_cut_at_words() -> None:
    assert facts._tail("short") == "short"
    cut = facts._tail("word " * 200)
    assert len(cut) <= facts.AROUND_CHARS and set(cut.split()) == {"word"}


@pytest.mark.parametrize(
    "name, key",
    [
        ("The  Mill", "mill"),
        ("an apple.", "apple"),
        ("The", "the"),
        ("Theatre", "theatre"),
        ("A", "a"),
        ("People\u2019s Bank", "people's bank"),
    ],
)
def test_names_as_a_decision_compares_them(name: str, key: str) -> None:
    assert facts.name_key(name) == key


def test_one_word_at_a_time_stands_on_a_fact(conn: Connection, item: SimpleNamespace) -> None:
    row = dict(item_id=item.id, type="needs", from_key="a", to_key="b", kind="right", reviewer="x")
    conn.execute(insert(fact_decisions).values(row))
    with pytest.raises(IntegrityError, match="fact_decisions_standing_idx"):
        conn.execute(insert(fact_decisions).values(row))


def test_the_downgrade_refuses_to_lose_a_word(
    conn: Connection, item: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts.write_reading(conn, _body(conn, item), "speech-1", _reading(RIVER))
    module = importlib.import_module(
        "podcast_scraper.db.migrations_corpus.versions.corpus_0049_item_facts"
    )
    config = SimpleNamespace(attributes={"plane": "corpus"})
    monkeypatch.setattr(module, "context", SimpleNamespace(config=config))
    monkeypatch.setattr(module, "op", SimpleNamespace(get_bind=lambda: conn))
    with pytest.raises(RuntimeError, match="item_readings holds 1"):
        module.downgrade()
