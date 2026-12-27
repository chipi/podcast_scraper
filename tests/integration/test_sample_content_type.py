"""A content type an extension adds, end to end through Public (docs/guides/ADDING_A_CONTENT_TYPE.md):
the sample memo type (tests/_sample_content_type.py) is installed, a memo is imported from files
beside a podcast episode, and each surface the declaration drives is read back: the registry, the
documents and their cut, the writers' kind rule, the corpus check, the index and its search hit
with attribution, and the prompt profile. The podcast episode beside it keeps its own path.

Not covered here: a memo through an ordinary pipeline run to insights (Common #220), and any app
or player surface.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from sqlalchemy import select
from sqlalchemy.engine import Engine

pytestmark = [pytest.mark.integration]

pytest.importorskip("lancedb")

from podcast_scraper import content_types as ct  # noqa: E402
from podcast_scraper.db.corpus_checks import CHECKS, run_check  # noqa: E402
from podcast_scraper.db.corpus_writer import sync_documents  # noqa: E402
from podcast_scraper.db.importers.corpus_documents import (  # noqa: E402
    DocumentRefused,
    TranscriptFile,
)
from podcast_scraper.db.importers.corpus_items import import_corpus  # noqa: E402
from podcast_scraper.db.schema import content_items, documents, segments  # noqa: E402
from podcast_scraper.db.viewer import Viewer  # noqa: E402
from podcast_scraper.prompts import store  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.search.two_tier_rows import build_two_tier_index_from_rows  # noqa: E402
from podcast_scraper.server.routes import search as search_route  # noqa: E402
from tests._sample_content_type import (  # noqa: E402
    APPENDIX,
    installed,
    ISSUER,
    MEMO,
    memo_type,
    OVERRIDE,
    PRIMARY,
    PROFILE,
    PROMPT,
    prompt_dir,
)
from tests.integration.search.test_written_index import _Embed, engine  # noqa: E402,F401
from tests.integration.search.test_written_search import MODEL, served_from  # noqa: E402,F401
from tests.unit.podcast_scraper.db.test_corpus_rows import _episode  # noqa: E402
from tests.unit.podcast_scraper.db.test_db_corpus import url  # noqa: E402,F401
from tests.unit.podcast_scraper.db.test_db_import_corpus import _REGISTRY, _write  # noqa: E402

RUN = "run_20261101-000000"
MEMO_BASE, EPISODE_BASE = "0002 - Memo", "0001 - One"
MEMO_BODY = "A memo opens.\n\nIt names interest rates.\n\nIt closes.\n"
APPENDIX_BODY = "An appendix lists energy prices.\n"


def _memo_kg(item_id: str) -> Dict[str, Any]:
    return {
        "schema_version": "3.0",
        "item_id": item_id,
        "content_type": MEMO,
        "nodes": [
            {"id": f"episode:{item_id}", "type": "ContentItem", "properties": {"title": "Memo"}},
            {"id": ISSUER, "type": "Organization", "properties": {"name": "The issuer"}},
            {"id": "topic:rates", "type": "Topic", "properties": {"label": "Interest rates"}},
        ],
        "edges": [
            {"type": "MENTIONS", "from": n, "to": f"episode:{item_id}", "properties": {}}
            for n in (ISSUER, "topic:rates")
        ],
    }


def _corpus(root: Path) -> None:
    _write(root, RUN, EPISODE_BASE, _episode(), "Hello.\nWorld.\n")
    memo = dict(
        _episode(episode_id="memo-1", guid="memo-guid-1", title="Memo 1"), content_type=MEMO
    )
    _write(root, RUN, MEMO_BASE, memo, MEMO_BODY)
    kg = root / "feeds" / "rss_example" / RUN / "metadata" / f"{MEMO_BASE}.kg.json"
    kg.write_text(json.dumps(_memo_kg("memo-1")), encoding="utf-8")


def _imported(engine: Engine, root: Path) -> Dict[str, int]:  # noqa: F811
    _corpus(root)
    with engine.begin() as conn:
        report = import_corpus(conn, root, registry=_REGISTRY, unlisted="review")
        assert report.refused == []
        ids = {
            str(t): int(i)
            for t, i in conn.execute(select(content_items.c.content_type, content_items.c.item_id))
        }
        appendix = root / "memo-appendix.txt"
        appendix.write_text(APPENDIX_BODY, encoding="utf-8")
        sync_documents(
            conn,
            ids[MEMO],
            [TranscriptFile(path=appendix, variant="raw", segments_path=None)],
            change_kind="updated",
            kind=APPENDIX,
        )
    return ids


def _kinds(engine: Engine) -> List[tuple[str, str]]:  # noqa: F811
    with engine.connect() as conn:
        rows = conn.execute(
            select(content_items.c.content_type, documents.c.kind)
            .join(content_items, content_items.c.item_id == documents.c.item_id)
            .order_by(content_items.c.content_type, documents.c.kind)
        ).all()
    return [(str(t), str(k)) for t, k in rows]


def _check(engine: Engine) -> Any:  # noqa: F811
    check = next(c for c in CHECKS if c.name == "document_kinds_declared")
    with engine.connect() as conn:
        return run_check(conn, check)


def _hits(root: Path, q: str) -> List[Any]:
    return list(search_route._written_hits(root, q, MEMO, 5, None, MODEL, viewer=Viewer.ADMIN))


def test_the_memo_is_registered_with_what_it_declares() -> None:
    with installed() as ctype:
        assert ct.content_type(MEMO) is ctype
        assert {PRIMARY, APPENDIX} <= ct.document_kinds()
        assert ct.registry()[0][ct.PODCAST_EPISODE].text_shape == ct.TIMED
    assert MEMO not in ct.registry()[0]


@pytest.mark.parametrize(
    "overrides, refused",
    [
        (dict(text_shape=ct.TIMED), "attribution"),
        (dict(document_kinds=(PRIMARY, PRIMARY)), "named twice"),
        (dict(index_spec=ct.IndexSpec(document_kinds=("other",))), "index_spec"),
        (dict(text_shape="", document_kinds=()), "attribution"),
    ],
    ids=["timed-with-attribution", "kind-twice", "index-undeclared-kind", "no-shape"],
)
def test_a_declaration_that_contradicts_itself_is_refused(overrides: Any, refused: str) -> None:
    with pytest.raises(ct.RegistryError, match=refused):
        memo_type(**overrides)


def test_a_memo_and_a_podcast_episode_import_each_by_its_declaration(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    with installed():
        ids = _imported(served_from, tmp_path / "corpus")
    assert _kinds(served_from) == [
        (ct.PODCAST_EPISODE, ct.TRANSCRIPT),
        (MEMO, APPENDIX),
        (MEMO, PRIMARY),
    ]
    with served_from.connect() as conn:
        memo_text = (
            conn.execute(
                select(segments.c.text)
                .join(documents, documents.c.document_id == segments.c.document_id)
                .where(documents.c.item_id == ids[MEMO], documents.c.kind == PRIMARY)
                .order_by(segments.c.seq)
            )
            .scalars()
            .all()
        )
    # Written text, cut into paragraphs; the episode's transcript keeps its own timed cut.
    assert memo_text == ["A memo opens.\n\n", "It names interest rates.\n\n", "It closes.\n"]


def test_the_writers_refuse_a_kind_the_memo_does_not_declare(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    with installed():
        ids = _imported(served_from, tmp_path / "corpus")
        stray = tmp_path / "stray.txt"
        stray.write_text("Not a memo's.\n", encoding="utf-8")
        with served_from.begin() as conn, pytest.raises(DocumentRefused, match="declares no"):
            sync_documents(
                conn,
                ids[MEMO],
                [TranscriptFile(path=stray, variant="raw", segments_path=None)],
                change_kind="updated",
                kind="exhibit",
            )


def test_the_corpus_check_passes_with_the_memo_installed_and_names_it_when_not(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    with installed():
        _imported(served_from, tmp_path / "corpus")
        assert _check(served_from).count == 0
    # Without the extension, the memo's documents are kinds no installed type declares.
    missing = _check(served_from)
    assert missing.count == 2
    assert all(f" {MEMO} " in example for example in missing.examples)


def test_the_memo_is_a_search_hit_by_its_primary_kind_and_names_its_issuer(
    served_from: Engine, tmp_path: Path  # noqa: F811
) -> None:
    root = tmp_path / "corpus"
    with installed():
        _imported(served_from, root)
        build_two_tier_index_from_rows(
            root, lance_index_dir(root), engine=served_from, embed=_Embed()
        )
        hits = _hits(root, "It names interest rates.")
        # The appendix is a declared kind the index spec leaves out: its text finds nothing.
        appendix_hits = _hits(root, APPENDIX_BODY.strip())
    assert [h.content_type for h in hits] == [MEMO]
    attributed = hits[0].written_item.attributed_to
    assert attributed is not None and attributed.entity_id == ISSUER
    assert all("appendix" not in str(h.metadata) for h in appendix_hits)


def test_the_memo_profile_picks_its_own_prompt_and_a_podcast_keeps_the_packaged_one(
    tmp_path: Path,
) -> None:
    packaged = store.get_prompt_source(PROMPT)
    store.clear_cache()
    try:
        with installed(prompt_dir(tmp_path)) as ctype:
            assert ctype.prompt_profile == PROFILE
            assert store.render_prompt(PROMPT, ctype.prompt_profile) == OVERRIDE.strip()
            assert store.get_prompt_metadata(PROMPT, profile=PROFILE)["name"] == (
                f"{PROFILE}/{PROMPT}"
            )
            podcast = ct.content_type(ct.PODCAST_EPISODE).prompt_profile
            assert store.get_prompt_source(PROMPT, profile=podcast) == packaged
    finally:
        store.clear_cache()
