"""No route serves a news body (RFC-134 §10), checked across every read route, not only the news ones.

Every article body in the app validation corpus holds ``NEWS-BODY-MARKER-<n>``. Every GET route in
the app's OpenAPI schema is called with each required parameter filled from :data:`_VALUES` (news
item ids, news file paths, the topic and person news shares with the podcasts, queries that match
the body text and the marker itself), plus once with ``content_types=news_article`` where a route
takes it; the read-only POST routes are called with news-shaped bodies. No response may contain the
marker, nor the withheld item's title.

A route whose required parameter has no entry in :data:`_VALUES` fails the test, so a new route
cannot escape the guard. With Common and the Player installed, their routes are in the app and in
the guard too. The routes that change state are called by a second test, with an operator key,
which also checks no news file is gone; only the two whole-corpus rebuilds are left out
(:data:`_NOT_CALLED`). Public has no MCP server; Common's MCP tools have their own guard there
(``tests/integration/test_mcp_never_serves_news_text.py``).
"""

from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("lancedb")

from fastapi.testclient import TestClient  # noqa: E402

from podcast_scraper.db import graph  # noqa: E402
from podcast_scraper.search import two_tier_indexer as tti  # noqa: E402
from podcast_scraper.search.hybrid_search import lance_index_dir  # noqa: E402
from podcast_scraper.server.app import create_app  # noqa: E402
from tests.integration.conftest import requires  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus"
_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_MARKER = "NEWS-BODY-MARKER"
_WITHHELD = "WITHHELD-ITEM-TITLE"
_UNUSABLE = "UNUSABLE-ITEM-TITLE"
_TOPIC = "topic:management-risk"
_PERSON = "person:skanda-amarnath"
_SOURCE = "source:125361805bbcfcb84b90"
_ITEM = "item:news_article:a8d6e89ce92ef7521ed5"
_WITHHELD_ITEM = "item:news_article:2043d8230c86beddfb95"
_UNUSABLE_ITEM = "item:news_article:772f365b10f0cb5aeae2"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("guard") / "corpus"
    shutil.copytree(_FIXTURE / "v3", root, ignore=shutil.ignore_patterns("lance_index"))
    tti.build_two_tier_index(root, lance_index_dir(root), model_id=_MODEL, limit_episodes=2)
    return root


@pytest.fixture()
def client(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(_FIXTURE / "publishers.fixture.yaml"))
    return TestClient(create_app(corpus, static_dir=False))


def _news_files(root: Path) -> List[str]:
    return sorted(
        p.relative_to(root).as_posix()
        for p in (root / "sources" / "news_article").rglob("*")
        if p.is_file()
    )


def _values(root: Path) -> Dict[str, List[Any]]:
    files = _news_files(root)
    metas = [f for f in files if f.endswith(".metadata.json")]
    queries = ["Risk desks learn to sit still", f"{_MARKER}-1", "first paragraph of the article"]
    nodes = [_TOPIC, _PERSON, _SOURCE, _ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM, "org:daily-example"]
    return {
        "path": [str(root)],
        # News files (each must be refused) and one podcast file of each kind (so the route is
        # shown to read the corpus at all).
        "relpath": files + [_POD_TRANSCRIPT, _POD_ARTWORK],
        "artifact_path": files,
        "metadata_relpath": metas + [_POD_META],
        "episode_ids": [[_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM, "ep-db8f44d2e07a22bd"]],
        # The shown labels of ids (GET /api/graph/labels): a label, never an item's text.
        "ids": [[_TOPIC, _PERSON, "org:daily-example"]],
        "email": ["guard@example.test"],
        "item_id": [_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM],
        "q": queries,
        "topic": [_TOPIC],
        "person": [_PERSON],
        "entity": [_PERSON, "org:daily-example"],
        "insight": ["insight:242fc362f7d9d309"],
        # No canonical is built on this fixture: the route answers 404 and is still checked.
        "canonical_id": ["019ad2c4-7f1e-7c3a-9b2e-5d4f6a8b0c11"],
        "episode": [_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM, "ep-db8f44d2e07a22bd"],
        "podcast": [_SOURCE, "p01"],
        # No fact is stored on this fixture: the route answers and is still checked.
        "fact_id": ["1"],
        "target": ["thing:x"],
        "feed_id": [_SOURCE, "p01"],
        "kind": ["topic", "person", "organization", "theme", "storyline", "episode"],
        "id": nodes,
        "ident": [_TOPIC, _PERSON, "tc:risk-management", "thc:managing-risk", _ITEM],
        "route": ["topic", "person", "theme", "storyline", "episode"],
        "enricher_id": [
            "topic_theme_clusters",
            "news_connection",
            "temporal_velocity",
            "insight_density",
        ],
        # The installed extensions' routes (Common's and the Player's app plane; values from the
        # database session's run of this guard with both installed, 2026-11-18).
        "topic_id": [
            _TOPIC,
            "topic:desk-trading",
            "topic:reliability",
            "topic:erosion-soil",
            "topic:building-trail",
        ],
        "person_id": [
            "person:ana-example",
            "person:bo-example",
            "person:cy-example",
            "person:dora-ejemplo",
            _PERSON,
        ],
        "org_id": ["org:daily-example"],
        "theme_id": ["tc:risk-management", "tc:reliability", "tc:soil-erosion"],
        "storyline_id": _storyline_ids(root),
        "subject_id": [_TOPIC, "tc:risk-management", "thc:managing-risk"],
        "subject": [_TOPIC, "tc:risk-management", "thc:managing-risk"],
        "slug": [_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM, _podcast_slug(root)],
        "ref": [_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM],
        "index": ["0"],
        # The graph API's presets (ADR-183), each with no parameters: its defaults.
        "name": sorted(graph.PRESETS),
        "rail": ["trending", "for-you"],
        "collection_id": ["x"],
        "highlight_id": ["x"],
        # The corpus deletes, given news ids only: a podcast id would delete from the corpus copy
        # the read guard shares.
        "episode_id": [_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM, "risk-desks"],
        "run_id": sorted({p.split("/")[3] for p in files}),
        "envelope_id": ["x"],
        # The Player's per-user write routes (board progress, MCP tokens, notes, notifications):
        # plain ids no news value reaches; none exists in the fixture.
        "board": ["x"],
        "token_id": ["x"],
        "note_id": ["x"],
        "notif_id": ["x"],
        # Auth, outbox and per-user routes: no corpus text behind them, called so the coverage
        # check holds; any value answers with a status.
        "code": ["x"],
        "state": ["x"],
        "token": ["x"],
        "channel": ["email"],
        "session_id": ["x"],
        "user_id": ["x"],
        "client_id": ["x"],
        "redirect_uri": ["http://localhost/cb"],
        "code_challenge": ["x"],
    }


def _storyline_ids(root: Path) -> List[str]:
    doc = json.loads(
        (root / "enrichments" / "topic_theme_clusters.json").read_text(encoding="utf-8")
    )
    return sorted({str(c["graph_compound_parent_id"]) for c in doc["data"]["clusters"]})


def _podcast_slug(root: Path) -> str:
    from podcast_scraper.server.catalog_cache import current_catalog
    from podcast_scraper.server.slugs import slug_for_row

    return slug_for_row(current_catalog(root, viewer=Viewer.ADMIN)[0])


def _get_calls(client: TestClient, values: Dict[str, List[str]]) -> Iterator[Tuple[str, str, Dict]]:
    schema = client.app.openapi()  # type: ignore[attr-defined]
    for template, ops in schema["paths"].items():
        op = ops.get("get")
        if op is None:
            continue
        params = op.get("parameters", [])
        required = [p for p in params if p.get("required")]
        missing = [p["name"] for p in required if p["name"] not in values]
        assert not missing, f"GET {template}: no guard values for {missing}"
        names = [p["name"] for p in required]
        for combo in itertools.product(*(values[n] for n in names)):
            args = dict(zip(names, combo))
            url = template
            query: Dict[str, Any] = {}
            for p in required:
                if p["in"] == "path":
                    url = url.replace("{" + p["name"] + "}", args[p["name"]])
                else:
                    query[p["name"]] = args[p["name"]]
            yield template, url, query
            if any(p["name"] == "content_types" for p in params):
                yield template, url, {**query, "content_types": "news_article"}
            # Theme and storyline cards carry their articles only when asked (piece F).
            if any(p["name"] == "news" for p in params):
                yield template, url, {**query, "news": "1"}


#: Routes that read the corpus: each must answer 200 for at least one guard value.
_CORPUS_ROUTES = ("/api/corpus/", "/api/search", "/api/artifacts")
#: Corpus routes that cannot answer 200 on this fixture, and why (still called, still checked).
_NO_FIXTURE_DATA = {
    "/api/corpus/media": "the fixture holds no audio (its README: media is not in the tree)",
    "/api/corpus/documents/run-summary": "returns corpus_run_summary.json, which the fixture lacks",
    "/api/corpus/items/document": "reads a catalogued extension type's items only, and the fixture "
    "registers none; also called below with every news item's path and id, each refused",
}
_POD_META = "feeds/p01/run_20260101-000000/metadata/p01_e01.metadata.json"
_POD_TRANSCRIPT = "feeds/p01/run_20260101-000000/transcripts/p01_e01.txt"
_POD_ARTWORK = ".podcast_scraper/corpus-art/p01.webp"


def _schema_value(spec: Dict[str, Any], name: str, values: Dict[str, List[str]], doc: Dict) -> Any:
    """A value for one body field: a guard value by name (news-shaped where one exists), else the
    simplest value of the field's type."""
    if "$ref" in spec:
        spec = doc["components"]["schemas"][spec["$ref"].split("/")[-1]]
    for option in spec.get("anyOf") or []:
        if option.get("type") != "null":
            spec = option
            break
    known = values.get(name)
    if "enum" in spec and (known is None or known[0] not in spec["enum"]):
        return spec["enum"][0]
    if known is not None:
        return known[0]
    kind = spec.get("type")
    if kind == "object" or "properties" in spec:
        return _fill(spec, values, doc)
    if kind == "array":
        # ``topic_ids`` takes the ``topic_id`` guard value; a route that needs one item gets one.
        item = _schema_value(
            spec.get("items") or {}, name[:-1] if name.endswith("s") else name, values, doc
        )
        return [item] * int(spec.get("minItems") or 0)
    return {"integer": 1, "number": 1, "boolean": False}.get(str(kind), "x")


def _fill(schema: Dict[str, Any], values: Dict[str, List[str]], doc: Dict) -> Dict[str, Any]:
    props = schema.get("properties", {})
    return {
        k: _schema_value(props[k], k, values, doc) for k in schema.get("required", []) if k in props
    }


#: The request body encodings the guard can fill, and the client argument each is sent as.
_ENCODINGS = {"application/json": "json", "application/x-www-form-urlencoded": "data"}


def _body(doc: Dict, op: Dict, values: Dict[str, List[str]]) -> Dict[str, Any]:
    """A request body that satisfies the route's schema, so its handler runs, as the client's
    keyword argument: JSON, or form fields (Common's MCP OAuth routes). No body: ``{}``."""
    contents = (op.get("requestBody") or {}).get("content", {})
    for media, arg in _ENCODINGS.items():
        if media in contents:
            schema = contents[media]["schema"]
            if "$ref" in schema:
                schema = doc["components"]["schemas"][schema["$ref"].split("/")[-1]]
            return {arg: _fill(schema, values, doc)}
    return {}


def _served(text: str, sent: Any) -> bool:
    """Whether *text* holds a body marker or the withheld title, beyond echoes of what was sent
    (a search response repeats its query, which may be the marker itself)."""
    for value in sent:
        if isinstance(value, str) and value:
            text = text.replace(value, "")
    return _MARKER in text or _WITHHELD in text or _UNUSABLE in text


@requires("sentence_transformers")
def test_no_read_route_serves_a_news_body(client: TestClient, corpus: Path) -> None:
    values = _values(corpus)
    seen: List[str] = []
    leaks: List[str] = []
    answered: Dict[str, bool] = {}
    for template, url, query in _get_calls(client, values):
        res = client.get(url, params=query)
        seen.append(url)
        answered[template] = answered.get(template, False) or res.status_code == 200
        if _served(res.text, query.values()):
            leaks.append(f"GET {url} {query} -> {res.status_code}")
    # A corpus route that never answered 200 never read the corpus, so it proves nothing.
    silent = [
        t
        for t, ok in answered.items()
        if not ok and t.startswith(_CORPUS_ROUTES) and t not in _NO_FIXTURE_DATA
    ]
    assert not silent, f"corpus routes that never answered 200: {silent}"
    # The document route takes its item by an optional path or id, which the loop above leaves
    # out: asked here for each news item, it must refuse every one.
    asked = [{"metadata_relpath": m} for m in values["metadata_relpath"] if m != _POD_META]
    asked += [{"item_id": i} for i in (_ITEM, _WITHHELD_ITEM, _UNUSABLE_ITEM)]
    assert len(asked) > 3
    for query in asked:
        res = client.get("/api/corpus/items/document", params={"path": str(corpus), **query})
        assert res.status_code == 404, f"{query}: {res.status_code} {res.text[:200]}"
        assert not _served(res.text, query.values())
    posts: List[Tuple[str, Dict[str, Any]]] = [
        ("/api/corpus/node-episodes", {"node_id": n, "content_types": ["news_article"]})
        for n in values["id"] + ["tc:risk-management", "thc:managing-risk"]
    ]
    posts += [
        ("/api/corpus/resolve-episode-artifacts", {"episode_ids": values["episode"]}),
        (
            "/api/search/compare",
            {
                "subject_a": {"kind": "topic", "id": _TOPIC},
                "subject_b": {"kind": "person", "id": _PERSON},
                "q": values["q"][1],
            },
        ),
    ]
    # The graph presets over a JSON body (ADR-183), with the news items and nodes as their seeds.
    posts += [
        ("/api/graph/presets/slice.recent", {"window": "all", "exclude_items": [_ITEM]}),
        ("/api/graph/presets/slice.items", {"items": values["item_id"]}),
        ("/api/graph/presets/slice.neighbourhood", {"node": _TOPIC, "path": "node.items"}),
        ("/api/graph/presets/slice.group", {"group": "tc:risk-management"}),
        ("/api/graph/presets/groups.summary", {"kind": "theme"}),
    ]
    for url, body in posts:
        res = client.post(url, json=body)
        seen.append(url)
        assert res.status_code == 200, f"POST {url} {res.status_code}: {res.text[:200]}"
        # Only search/compare repeats what it was sent (its query, the marker itself).
        sent = [values["q"][1]] if url.endswith("/compare") else []
        if _served(res.text, sent):
            leaks.append(f"POST {url} {body} -> {res.status_code}")
    assert "/api/corpus/text-file" in seen and "/api/search" in seen
    assert not leaks, "news body or withheld item served:\n" + "\n".join(leaks)


#: State-changing routes the guard leaves out: each starts a background rebuild over the whole
#: corpus and answers with a job status.
_NOT_CALLED = {"/api/index/rebuild", "/api/corpus/topic-clusters/rebuild"}
#: POST routes that only read, called with news-shaped bodies by the read test instead.
_READS = {"/api/graph/presets/{name}"}


def test_no_state_changing_route_serves_news_or_deletes_it(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every POST, PUT, PATCH and DELETE route except the two rebuilds (:data:`_NOT_CALLED`),
    called with an operator key and news-shaped values: no response carries a body marker or the
    withheld title, and no news file is gone afterwards (the corpus deletes find podcast episodes
    and runs only)."""
    monkeypatch.setenv("PODCAST_PUBLISHERS_FILE", str(_FIXTURE / "publishers.fixture.yaml"))
    app = create_app(corpus, static_dir=False)
    app.state.operator_api_key = "guard-key"
    client = TestClient(app)
    client.headers["X-Operator-Key"] = "guard-key"
    values = _values(corpus)
    before = _news_files(corpus)
    leaks: List[str] = []
    refused: List[str] = []
    called = 0
    for template, ops in app.openapi()["paths"].items():
        if template in _NOT_CALLED or template in _READS:
            continue
        for method in ("post", "put", "patch", "delete"):
            op = ops.get(method)
            if op is None:
                continue
            required = [p for p in op.get("parameters", []) if p.get("required")]
            missing = [p["name"] for p in required if p["name"] not in values]
            assert not missing, f"{method.upper()} {template}: no guard values for {missing}"
            names = [p["name"] for p in required]
            for combo in itertools.product(*(values[n] for n in names)):
                url, query = template, {"path": str(corpus)}
                for p, value in zip(required, combo):
                    if p["in"] == "path":
                        url = url.replace("{" + p["name"] + "}", value)
                    else:
                        query[p["name"]] = value
                body = _body(app.openapi(), op, values)
                res = client.request(method.upper(), url, params=query, **body)
                if res.status_code == 422:
                    refused.append(f"{method.upper()} {url}: {res.text[:160]}")
                called += 1
                if _served(res.text, list(query.values())):
                    leaks.append(f"{method.upper()} {url} -> {res.status_code}")
    assert called > 0
    assert (
        not refused
    ), "write routes refused the guard's body (their handler never ran):\n" + "\n".join(refused)
    assert not leaks, "news body or withheld item served:\n" + "\n".join(leaks)
    assert _news_files(corpus) == before
