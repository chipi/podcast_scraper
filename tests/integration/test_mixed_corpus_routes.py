"""Every GET route of the API answers the same over a mixed corpus as over its podcasts alone
(core release §3; ontology v3 "Validation": a mixed corpus read by every route that reads the
graph).

The mixed corpus is the guards' (``test_mixed_corpus_guards.corpora``: the podcast validation
corpus plus a text batch in ``sources/`` naming a podcast guest, a person only it names and a
podcast topic). The baseline is the same tree with ``sources/`` removed, so both carry the root
stamps the batch wrote (manifest, run summary, produced-by) and differ only in the other type's
items. Each corpus builds a search index (the real indexer, a fake embedder); the two must hold
the same rows, and then share one (see ``baseline_and_mixed``). Each route the app registers is
called on both, signed in, with the parameters a route requires filled from ids both hold (about
130 answer 200). The answers are compared with the corpus path and ISO times masked.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest

pytest.importorskip("fastapi")

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from podcast_scraper.server import app_sessions
from podcast_scraper.server.app import create_app
from podcast_scraper.server.app_access import AccessPolicy
from podcast_scraper.server.app_user_store import get_or_create_user
from tests._corpus_rows import import_corpus
from tests.integration.test_mixed_corpus_guards import corpora  # noqa: F401 - the fixture

pytestmark = [pytest.mark.integration]

_RUN = "feeds/p01/run_20260101-000000"

#: Values for the path and required query parameters: ids both corpora hold (the validation
#: corpus's p01_e01 and its guest). ``slug`` is added at run time from the app's own episode list.
#: ``ref`` is added at run time too (an artwork ref the app hands out); ``path`` is each side's own
#: corpus root. Left out, as they read no corpus, so those routes answer 422 on both sides: auth
#: and OAuth flow parameters, an unsubscribe token, the outbox ``channel``.
_PARAMS: Dict[str, str] = {
    "q": "trail building",
    "query": "trail building",
    "topic": "topic:trail-building",
    "topic_id": "topic:trail-building",
    "subject": "topic:trail-building",
    "person": "person:liam-verbeek",
    "person_id": "person:liam-verbeek",
    "entity": "person:liam-verbeek",
    "entity_id": "person:liam-verbeek",
    "id": "person:liam-verbeek",
    "node_id": "person:liam-verbeek",
    "kind": "person",
    "feed_id": "p01",
    "podcast": "p01",
    "episode": "ep-db8f44d2e07a22bd",
    "insight": "insight:242fc362f7d9d309",
    "metadata_relpath": f"{_RUN}/metadata/p01_e01.metadata.json",
    "relpath": f"{_RUN}/transcripts/p01_e01.txt",
    "enricher_id": "insight_sentiment",
    "path": "{CORPUS}",
}

# /api/health's corpus_revision counts the imports into the database, and both copies import into
# the one worker database (each read of the other copy re-imports): it says how often the harness
# imported, not what a corpus holds, and the health route holds a value read earlier (``null``
# before the first import). Not comparable between the copies.
_CORPUS_REVISION = re.compile(r'"corpus_revision":(?:null|\d+)')
_ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")


_EMBED_DIM = 8


def _fake_encode(text: Any, *_args: Any, **_kwargs: Any) -> Any:
    """A fixed, model-free embedding (no download): the same text gives the same vector. A list
    gets one vector per text, as ``embedding_loader.encode`` returns (the news tables encode in
    batches)."""
    if isinstance(text, list):
        return [_fake_encode(t) for t in text]
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return [b / 255.0 for b in digest[:_EMBED_DIM]]


def _index_rows(root: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    """Every row of the corpus's search index, by tier and id, without its vector."""
    from podcast_scraper.search.backends.lancedb_backend import LanceDBBackend

    backend = LanceDBBackend(str(root / "search" / "lance_index"))
    rows: Dict[Tuple[str, str], Dict[str, str]] = {}
    for tier in backend.TABLES:
        table = backend._open_if_exists(tier)
        if table is None:
            continue
        # Arrow, not pandas: public's CI installs no pandas (lancedb's to_pandas imports it).
        arrow = table.to_arrow()
        cols = [c for c in arrow.column_names if c not in ("vector", "embedding")]
        for rec in arrow.select(cols).to_pylist():
            rows[(tier, str(rec.get("id")))] = {k: str(v) for k, v in rec.items()}
    return rows


@pytest.fixture(scope="module")
def baseline_and_mixed(
    corpora: Tuple[Path, Path],  # noqa: F811
) -> Iterator[Tuple[Path, Path]]:
    """The two corpora with a search index, built by the real indexer over a fake embedder
    (patched for the whole module, so search queries embed the same way).

    Two builds over identical rows still rank ties differently (shown with two podcast-only
    copies, 2026-11-12), so the index is checked at build time and shared at query time: each
    corpus builds its own and the two must hold the same rows; then the mixed corpus serves the
    baseline's, so the routes compare what the corpus adds at query time, on one index.
    """
    from podcast_scraper.providers.ml import embedding_loader
    from podcast_scraper.search.two_tier_indexer import build_two_tier_index

    _podcast, mixed = corpora
    baseline = mixed.parent / "baseline"
    # A rerun reuses the module's corpora; without this its setup failed on the earlier attempt's
    # copy (FileExistsError) and hid that attempt's own error (CI run 43949561223).
    shutil.rmtree(baseline, ignore_errors=True)
    shutil.copytree(mixed, baseline, dirs_exist_ok=False)
    # Only the test type's batch: the fixture's news items stay in both, so the two corpora
    # differ only in that batch's items.
    shutil.rmtree(baseline / "sources" / "test_text_item")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(embedding_loader, "encode", _fake_encode)
        for root in (baseline, mixed):
            stats = build_two_tier_index(root, root / "search" / "lance_index", drop_existing=True)
            assert stats.episodes > 50, stats
        built = _index_rows(baseline)
        assert len(built) > 1000, len(built)
        assert _index_rows(mixed) == built, "the mixed corpus's index holds other rows"
        shutil.rmtree(mixed / "search" / "lance_index")
        shutil.copytree(baseline / "search" / "lance_index", mixed / "search" / "lance_index")
        yield baseline, mixed


def _client(root: Path, data: Path) -> TestClient:
    app = create_app(root, static_dir=False)
    app.state.session_secret = "test-secret"
    app.state.app_data_dir = data
    app.state.access_policy = AccessPolicy("open", frozenset(), frozenset())
    user = get_or_create_user(data, provider="stub", subject="s", email="u@x.com", name="U")
    client = TestClient(app)
    token = app_sessions.sign({"user_id": user.user_id, "iat": int(time.time())}, "test-secret")
    client.cookies.set(app_sessions.SESSION_COOKIE, token)
    return client


def _iter_routes(routes: Any, prefix: str = "") -> Iterator[Tuple[str, APIRoute]]:
    """``(full path, route)`` for every route, walking into included routers: ``app.routes`` holds
    ``_IncludedRouter`` wrappers, not the routes (see ``test_login_first_matrix._iter_routes``)."""
    for route in routes:
        included = getattr(route, "original_router", None)
        if included is not None:
            ctx = getattr(route, "include_context", None)
            yield from _iter_routes(included.routes, prefix + (getattr(ctx, "prefix", "") or ""))
        elif isinstance(route, APIRoute):
            yield prefix + route.path, route


def _get_routes(root: Path) -> List[Tuple[str, APIRoute]]:
    app = create_app(root, static_dir=False)
    return sorted(
        ((p, r) for p, r in _iter_routes(app.routes) if "GET" in (r.methods or set())),
        key=lambda pr: pr[0],
    )


def _url(path: str, route: APIRoute, params: Dict[str, str]) -> Optional[str]:
    for name in re.findall(r"{(\w+)(?::path)?}", path):
        if name not in params:
            return None
        path = re.sub(r"{%s(?::path)?}" % name, params[name], path)
    query = [
        f"{p.name}={params[p.name]}"
        for p in route.dependant.query_params
        if p.field_info.is_required() and p.name in params
    ]
    return path + ("?" + "&".join(query) if query else "")


def _app_items(client: TestClient, path: str) -> Optional[List[Dict[str, Any]]]:
    """The ``items`` of an app list route, or ``None`` when no installed extension serves it.

    The ``/api/app`` lists are the Player extension's; a public-only install (deploy gate c) has
    none, and its routes are then compared as they answer there (404 on both sides).
    """
    resp = client.get(path)
    if resp.status_code == 404:
        return None
    items = resp.json()["items"]
    assert items, f"{path} is empty"
    return list(items)


def _slug(client: TestClient) -> Optional[str]:
    """A podcast episode's slug, from the app's own episode list (its first entry)."""
    items = _app_items(client, "/api/app/episodes")
    return None if items is None else str(items[0]["slug"])


def _artwork_ref(client: TestClient) -> Optional[str]:
    """An artwork ``ref`` the app itself hands out, from its podcast list."""
    from urllib.parse import parse_qs, urlsplit

    items = _app_items(client, "/api/app/podcasts")
    if items is None:
        return None
    for item in items:
        url = str(item.get("artwork_url") or "")
        ref = parse_qs(urlsplit(url).query).get("ref")
        if ref:
            return ref[0]
    raise AssertionError("no podcast has an artwork ref")


def _masked(resp: Any, roots: Tuple[Path, ...]) -> Tuple[int, str]:
    # Both roots: the baseline is a copy of the mixed tree, so its stored documents (the manifest,
    # the run summary) name the mixed corpus's path.
    body = resp.text
    for root in roots:
        body = body.replace(str(root.resolve()), "<ROOT>").replace(str(root), "<ROOT>")
    return resp.status_code, _ISO_TIME.sub(
        "<TIME>", _CORPUS_REVISION.sub('"corpus_revision":<N>', body)
    )


def test_every_get_route_answers_the_same(
    baseline_and_mixed: Tuple[Path, Path], tmp_path: Path
) -> None:
    """With whatever extensions are installed (the Player's ``/api/app`` routes, when it is)."""
    _compare_every_get_route(baseline_and_mixed, tmp_path)


def test_every_public_route_answers_the_same_with_no_extension(
    baseline_and_mixed: Tuple[Path, Path], tmp_path: Path
) -> None:
    """A public-only install (deploy gate c): no extension routes, the same comparison."""
    from podcast_scraper.extensions import use_extensions

    with use_extensions([]):
        _compare_every_get_route(baseline_and_mixed, tmp_path)


def _clear_query_log() -> None:
    from sqlalchemy import create_engine, delete

    from podcast_scraper.db.schema import search_queries
    from tests._database import worker_database_url

    url = worker_database_url()
    assert url, "the rows harness needs a test database"
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(delete(search_queries))
    finally:
        engine.dispose()


def _compare_every_get_route(baseline_and_mixed: Tuple[Path, Path], tmp_path: Path) -> None:
    baseline, mixed = baseline_and_mixed
    clients = {
        "baseline": _client(baseline, tmp_path / "baseline-data"),
        "mixed": _client(mixed, tmp_path / "mixed-data"),
    }
    # The app's own slug and artwork ref; ``ref`` here is an artwork's (``collections/containing``
    # takes a person id with ``kind=person``, and gets the same value only by name).
    slug, ref = _slug(clients["baseline"]), _artwork_ref(clients["baseline"])
    with_app = slug is not None
    params = dict(_PARAMS)
    params.update({k: v for k, v in (("slug", slug), ("ref", ref)) if v is not None})
    urls = [u for p, r in _get_routes(baseline) if (u := _url(p, r, params)) is not None]
    # Every route of one side, then every route of the other: the rows harness holds one corpus
    # root at a time, so alternating the two re-imported a corpus on each route that reads rows
    # (72 imports in one test, 124 s; 18 on main 62656d6c5, 2027-01-01).
    # Each pass starts from its own corpus: a route that reads rows without naming a root
    # (/api/version's manifest row) reads the rows as they are, and /api/search's query log is a
    # table every import keeps. Alternating, each side read what the route before had left.
    answers: Dict[str, List[Tuple[int, str]]] = {}
    for side, root in (("baseline", baseline), ("mixed", mixed)):
        import_corpus(root)
        _clear_query_log()
        # ``path`` is the corpus root itself (``/api/artifacts``): each side is asked for its own.
        answers[side] = [
            _masked(clients[side].get(url.replace("{CORPUS}", str(root))), (baseline, mixed))
            for url in urls
        ]
    compared: List[str] = []
    differ: List[str] = []
    for url, b, m in zip(urls, answers["baseline"], answers["mixed"]):
        compared.append(f"{b[0]} {url}")
        if b != m:
            at = next(
                (i for i, (x, y) in enumerate(zip(b[1], m[1])) if x != y), min(len(b[1]), len(m[1]))
            )
            lo = max(0, at - 150)
            differ.append(
                f"{url} (status {b[0]}/{m[0]}, first difference at {at}):\n"
                f"   baseline …{b[1][lo:at + 250]!r}\n   mixed    …{m[1][lo:at + 250]!r}"
            )
    print("\n".join(compared))
    assert not differ, "\n".join(differ)
    ok = [c for c in compared if c.startswith("200 ")]
    # 136 with the Player extension installed; public alone 52 today, fewer once E04 arc 2 moves the
    # CIL, explore and corpus-person routes to Common. The floor only proves the run is not vacuous.
    floor = 130 if with_app else 30
    assert len(ok) > floor, f"only {len(ok)} routes answered 200: {compared}"
