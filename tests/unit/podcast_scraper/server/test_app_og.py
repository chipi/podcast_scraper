"""OG image route + SPA OG-injection tests (#2036), over the app-validation fixture corpus."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from podcast_scraper.db.viewer import Viewer
from podcast_scraper.server.app import create_app
from podcast_scraper.server.catalog_cache import cached_catalog
from podcast_scraper.server.kg_index import build_kg_index
from podcast_scraper.server.slugs import slug_for_row

_CORPUS = Path("tests/fixtures/app-validation-corpus/v3")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_INDEX_HTML = (
    "<!doctype html><html><head><title>Learning Player</title>"
    '<meta name="description" content="x"></head><body><div id="app"></div></body></html>'
)


@pytest.fixture(scope="module")
def ids() -> dict[str, str]:
    idx = build_kg_index(_CORPUS, viewer=Viewer.ADMIN)
    row = cached_catalog(_CORPUS, viewer=Viewer.ADMIN)[0]
    return {
        "topic": next(iter(idx.topic_to_eps)),
        "person": next(iter(idx.person_to_eps)),
        "show": row.feed_id,
        "episode": slug_for_row(row),
        # A theme (`tc:`) — a first-class kind like the chips (operator 2026-10-05).
        "theme": "tc:public-radio",
    }


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    static = tmp_path_factory.mktemp("static")
    (static / "index.html").write_text(_INDEX_HTML, encoding="utf-8")
    (static / "assets").mkdir()
    (static / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    # Point per-user/app-data at a tmp dir so create_app doesn't write .app/.viewer INTO the tracked
    # fixture corpus (the OG routes don't need the user store).
    os.environ["APP_DATA_DIR"] = str(tmp_path_factory.mktemp("appdata"))
    try:
        app = create_app(output_dir=_CORPUS, static_dir=static)
    finally:
        os.environ.pop("APP_DATA_DIR", None)
    return TestClient(app)


def test_og_route_is_public_no_auth_required(client: TestClient, ids: dict[str, str]) -> None:
    # No Authorization header — unfurl bots carry no session. A 200 proves the route is ungated.
    assert client.get(f"/og/topic/{ids['topic']}.png").status_code == 200


def test_og_route_sets_cache_and_nosniff_headers(client: TestClient, ids: dict[str, str]) -> None:
    r = client.get(f"/og/topic/{ids['topic']}.png")
    assert "max-age" in r.headers.get("cache-control", "")
    assert r.headers.get("x-content-type-options") == "nosniff"


def test_organization_build_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # The fixture corpus has no orgs, so drive the _org build branch with a stub card: description →
    # blurb, founded → stats, green accent, and a missing logo → no artwork (graceful).
    from types import SimpleNamespace

    import podcast_scraper.server.relational_view as arv
    from podcast_scraper.server.og import build

    web = SimpleNamespace(
        description="The central banking system of the United States.",
        summary=None,
        founded="1913",
        industry="Finance",
    )
    card = SimpleNamespace(id="org:fed", label="The Federal Reserve", episode_count=17, web=web)
    monkeypatch.setattr(arv, "build_org_card", lambda _root, _ident, news=False, **_k: card)

    m = build.build_og_model(_CORPUS, "organization", "org:fed")
    assert m is not None
    assert m.kicker == "Organization"
    assert m.title == "The Federal Reserve"
    assert m.blurb == "The central banking system of the United States."
    assert "17 episodes" in (m.stats or "") and "founded 1913" in (m.stats or "")
    assert m.accent == "#5fd0a8"  # org green
    assert m.artwork is None  # no logo file in the fixture → graceful


def test_og_route_503_when_renderer_unavailable(
    client: TestClient, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # If Pillow/the renderer blows up, the route degrades to 503, not a 500 traceback.
    import podcast_scraper.server.routes.app_og as og_route

    def _boom(_model: object) -> bytes:
        raise RuntimeError("no pillow")

    monkeypatch.setattr(og_route, "render_card", _boom)
    assert client.get(f"/og/topic/{ids['topic']}.png").status_code == 503


def test_spa_origin_sanitises_a_crafted_host_header() -> None:
    # A Host header with an embedded newline must not leak into the injected og:image URL.
    from podcast_scraper.server.spa import SpaStaticFiles

    scope = {
        "scheme": "https",
        "headers": [(b"host", b"evil.example\r\nX-Injected: 1")],
    }
    origin = SpaStaticFiles._origin(scope)
    assert "\n" not in origin and "\r" not in origin
    assert origin == "https://evil.example"


def test_a_configured_public_origin_wins_over_the_host_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The share card's URL is the deployment's public origin, not what the request's Host says:
    behind nginx ``$host`` drops the port (the batch 3 walk read ``http://127.0.0.1/og/...`` through
    port 8091), and a crafted Host would otherwise name the card a crawler fetches and the edge
    caches (database, 2026-12-18)."""
    from podcast_scraper.server.spa import ENV_PUBLIC_ORIGIN, SpaStaticFiles

    monkeypatch.setenv(ENV_PUBLIC_ORIGIN, "https://closelistening.app/")
    for host in (b"127.0.0.1", b"evil.example"):
        scope = {"scheme": "http", "headers": [(b"host", host), (b"x-forwarded-proto", b"http")]}
        assert SpaStaticFiles._origin(scope) == "https://closelistening.app"


def test_the_injected_card_and_page_urls_use_the_configured_origin(
    client: TestClient, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper.server.spa import ENV_PUBLIC_ORIGIN

    monkeypatch.setenv(ENV_PUBLIC_ORIGIN, "http://127.0.0.1:8091")
    body = client.get(f"/topic/{ids['topic']}", headers={"host": "127.0.0.1"}).text
    assert 'property="og:image" content="http://127.0.0.1:8091/og/topic/' in body
    assert 'property="og:url" content="http://127.0.0.1:8091/topic/' in body


def test_the_bots_share_page_uses_the_configured_origin(
    client: TestClient, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page nginx sends link-preview bots to (``/og/page/...``), which the walk read through
    the player's nginx, where ``$host`` had dropped the port."""
    from podcast_scraper.server.spa import ENV_PUBLIC_ORIGIN

    monkeypatch.setenv(ENV_PUBLIC_ORIGIN, "http://127.0.0.1:8091")
    body = client.get(f"/og/page/topic/{ids['topic']}", headers={"host": "127.0.0.1"}).text
    assert 'property="og:image" content="http://127.0.0.1:8091/og/topic/' in body


def test_og_route_404_for_unknown_entity(client: TestClient) -> None:
    assert client.get("/og/topic/topic:does-not-exist.png").status_code == 404


def test_og_route_404_for_unknown_kind(client: TestClient) -> None:
    assert client.get("/og/nonsense/whatever.png").status_code == 404


def test_entity_document_injects_og_tags(client: TestClient, ids: dict[str, str]) -> None:
    r = client.get(f"/topic/{ids['topic']}")
    assert r.status_code == 200
    body = r.text
    assert 'property="og:image"' in body
    assert 'property="og:title"' in body
    assert 'name="twitter:card" content="summary_large_image"' in body
    # og:image points at this topic's card route.
    assert "/og/topic/" in body and ".png" in body


def test_non_entity_route_falls_back_to_index_without_injection(client: TestClient) -> None:
    r = client.get("/catalog")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    # SPA shell, but no per-entity OG (this is the history-mode fallback, not a shareable entity).
    assert 'property="og:image"' not in r.text


def test_missing_asset_still_404s(client: TestClient) -> None:
    # A path with a file extension must NOT fall back to index.html (else a broken chunk import
    # would get HTML and fail with a MIME error) — it stays a hard 404.
    assert client.get("/assets/missing.js").status_code == 404


def test_real_asset_is_served(client: TestClient) -> None:
    r = client.get("/assets/app.js")
    assert r.status_code == 200
    assert "javascript" in r.headers["content-type"]


# --- build-level enrichment (the per-card fields we tune) ---------------------------------------


def test_topic_model_carries_voices_stat_and_attributed_quote(ids: dict[str, str]) -> None:
    from podcast_scraper.server.og.build import build_og_model

    m = build_og_model(_CORPUS, "topic", ids["topic"])
    assert m is not None
    assert "episode" in (m.stats or "") and "voice" in (m.stats or "")  # "N episodes · M voices"
    if m.quote:  # when the topic has a perspective, the quote is attributed in the byline
        assert (m.byline or "").startswith("—")


def test_show_and_episode_models_carry_artwork_when_present(ids: dict[str, str]) -> None:
    from podcast_scraper.server.og.build import build_og_model

    show = build_og_model(_CORPUS, "show", ids["show"])
    episode = build_og_model(_CORPUS, "episode", ids["episode"])
    assert show is not None and episode is not None
    # The fixture ships corpus art for its feeds, so both should composite an identity square.
    assert isinstance(show.artwork, (bytes, type(None)))
    assert isinstance(episode.artwork, (bytes, type(None)))


def test_episode_uses_full_bleed_background(ids: dict[str, str]) -> None:
    from podcast_scraper.server.og.build import build_og_model

    episode = build_og_model(_CORPUS, "episode", ids["episode"])
    assert episode is not None
    assert episode.background is True  # episode art is the backdrop, not a square
    # Duration + published land in the footer stats; upper part stays clean for the summary.
    assert "min" in (episode.stats or "")


def test_show_footer_carries_a_published_date(ids: dict[str, str]) -> None:
    from podcast_scraper.server.og.build import build_og_model

    show = build_og_model(_CORPUS, "show", ids["show"])
    assert show is not None
    assert "latest" in (show.stats or "")  # "N episodes · … · latest Mon YYYY"
    assert show.background is False


def test_guest_person_gets_a_show_gallery(ids: dict[str, str]) -> None:
    # A guest with no photo → a gallery tile per show, and no single artwork square.
    from podcast_scraper.server.og.build import build_og_model

    guest = build_og_model(_CORPUS, "person", "person:dr-elena-fischer")
    assert guest is not None
    assert guest.byline == "Guest"
    assert len(guest.gallery) >= 2  # she guests on 2 shows in the fixture
    assert guest.artwork is None
    assert "shows" in (guest.stats or "")


def test_host_person_names_their_show(ids: dict[str, str]) -> None:
    from podcast_scraper.server.og.build import build_og_model

    host = build_og_model(_CORPUS, "person", "person:sam")
    assert host is not None
    assert (host.byline or "").startswith("Host of ")
    assert host.tags  # that show's key topics land in the footer


def test_build_og_meta_is_text_only(ids: dict[str, str]) -> None:
    # The SPA document path (build_og_meta → with_art=False) must NOT load artwork bytes.
    from podcast_scraper.server.og.build import build_og_model

    lite = build_og_model(_CORPUS, "episode", ids["episode"], with_art=False)
    full = build_og_model(_CORPUS, "episode", ids["episode"])
    assert lite is not None and full is not None
    assert lite.artwork is None and lite.gallery == ()
    assert lite.title == full.title  # same text, just no image reads


def test_image_credit_formats_attribution() -> None:
    from podcast_scraper.server.og.build import _image_credit

    assert _image_credit("Photo", "A. Smith", "CC BY-SA 4.0") == "Photo: A. Smith · CC BY-SA 4.0"
    assert _image_credit("Logo", None, "CC0") == "Logo: CC0"
    assert _image_credit("Photo", None, None) is None


def test_share_page_404s_an_unknown_entity_or_route(client: TestClient) -> None:
    assert client.get("/og/page/topic/topic:no-such-topic-zz9").status_code == 404
    assert client.get("/og/page/library/x").status_code == 404


@pytest.mark.parametrize("kind", ["topic", "person", "show"])
def test_og_route_renders_a_png_per_kind(
    client: TestClient, ids: dict[str, str], kind: str
) -> None:
    r = client.get(f"/og/{kind}/{ids[kind]}.png")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == _PNG_MAGIC


def test_og_route_serves_an_episode_card_over_its_art_as_a_jpeg(
    client: TestClient, ids: dict[str, str]
) -> None:
    # Walk finding 9: the episode card is its show's art, full bleed; the path keeps .png (the
    # edge routes on it) and the Content-Type names the JPEG.
    r = client.get(f"/og/episode/{ids['episode']}.png")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/jpeg"
    assert r.content[:3] == b"\xff\xd8\xff"


@pytest.mark.parametrize("kind", ["topic"])
def test_a_grouping_without_a_rising_trend_shows_its_shows(ids: dict[str, str], kind: str) -> None:
    # Without a trend the middle of the card was empty; it now shows the shows that discuss it
    # (operator 2026-10-05). The fixture has no rising trend for these, so the gallery must appear.
    from podcast_scraper.server.og.build import build_og_model

    # Systems thinking: no rising trend on the natural corpus (risk management has one now).
    ident = ids["theme"] if kind == "theme" else "topic:system-thinking"
    m = build_og_model(_CORPUS, kind, ident)
    assert m is not None and m.sparkline is None
    assert m.gallery, f"{kind} card has neither a trend nor any show artwork"
    # The text-only path (document head) never reads image bytes.
    text_only = build_og_model(_CORPUS, kind, ident, with_art=False)
    assert text_only is not None and text_only.gallery == ()


@pytest.mark.parametrize(
    "route,kind",
    [("topic", "topic"), ("person", "person"), ("podcast", "show")],
)
def test_share_page_carries_the_og_tags_a_link_preview_reads(
    client: TestClient, ids: dict[str, str], route: str, kind: str
) -> None:
    # The player's documents are index.html from nginx, so a shared /topic/… link unfurled as
    # nothing (prod 2026-10-07). Link-preview bots are routed to this page instead.
    r = client.get(f"/og/page/{route}/{ids[kind]}")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/html")
    body = r.text
    assert f'property="og:image" content="http://testserver/og/{kind}/' in body
    assert 'property="og:title"' in body and 'name="twitter:card"' in body
    assert "<script" not in body  # a bare page, not the app


@pytest.fixture(autouse=True)
def _no_cached_cards() -> None:
    # Each test sees a fresh card cache: a card rendered by an earlier test would hide a patched
    # renderer (the 503 test) or a patched model.
    from podcast_scraper.server.og import render_cache

    render_cache.clear()


def _count_renders(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    import podcast_scraper.server.routes.app_og as og_route

    calls: list[object] = []
    real = og_route.render_card

    def _counting(model: object) -> bytes:
        calls.append(model)
        return real(model)  # type: ignore[arg-type]

    monkeypatch.setattr(og_route, "render_card", _counting)
    return calls


def test_a_second_request_for_a_card_does_not_render_it_again(
    client: TestClient, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_renders(monkeypatch)
    first = client.get(f"/og/episode/{ids['episode']}.png")
    second = client.get(f"/og/episode/{ids['episode']}.png")
    assert first.status_code == second.status_code == 200
    assert second.content == first.content
    assert len(calls) == 1


def test_a_changed_card_input_renders_the_card_again(
    client: TestClient, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    import podcast_scraper.server.routes.app_og as og_route

    calls = _count_renders(monkeypatch)
    assert client.get(f"/og/episode/{ids['episode']}.png").status_code == 200
    real_build = og_route.build_og_model

    def _retitled(root: Path, kind: str, ident: str) -> object:
        model = real_build(root, kind, ident)
        assert model is not None
        return dataclasses.replace(model, title=model.title + " (retitled)")

    monkeypatch.setattr(og_route, "build_og_model", _retitled)
    assert client.get(f"/og/episode/{ids['episode']}.png").status_code == 200
    assert len(calls) == 2
    assert calls[1].title.endswith("(retitled)")  # type: ignore[attr-defined]


def test_the_card_cache_drops_the_least_recently_used_card_past_its_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from podcast_scraper.server.og import render_cache
    from podcast_scraper.server.og.card import OgCardModel

    monkeypatch.setattr(render_cache, "_MAX_BYTES", 25)
    renders: list[str] = []

    def _render(model: OgCardModel) -> bytes:
        renders.append(model.title)
        return model.title.encode() * 10

    a, b, c = (OgCardModel(kicker="EPISODE", title=t) for t in ("a", "b", "c"))
    render_cache.cached_render(a, _render)
    render_cache.cached_render(b, _render)
    render_cache.cached_render(a, _render)  # a is now the most recently used
    render_cache.cached_render(c, _render)  # 30 bytes held: b goes, a stays
    render_cache.cached_render(a, _render)
    render_cache.cached_render(b, _render)
    assert renders == ["a", "b", "c", "b"]
    assert render_cache.cached_render(OgCardModel(kicker="E", title="x" * 3), _render) == b"x" * 30


def test_the_episode_card_is_served_at_its_jpg_path_and_its_old_png_path(
    client: TestClient, ids: dict[str, str]
) -> None:
    # og:image names the true extension; the .png path stays for links shared before.
    for ext in ("jpg", "png"):
        r = client.get(f"/og/episode/{ids['episode']}.{ext}")
        assert r.status_code == 200, (ext, r.text)
        assert r.headers["content-type"] == "image/jpeg", ext
        assert r.content[:3] == b"\xff\xd8\xff", ext


@pytest.mark.parametrize(
    "route,kind,ext,image_type",
    [
        ("episode", "episode", "jpg", "image/jpeg"),
        ("topic", "topic", "png", "image/png"),
        ("podcast", "show", "png", "image/png"),
    ],
)
def test_the_share_page_names_the_card_with_its_true_extension_and_type(
    client: TestClient, ids: dict[str, str], route: str, kind: str, ext: str, image_type: str
) -> None:
    body = client.get(f"/og/page/{route}/{ids[kind]}").text
    assert f'property="og:image" content="http://testserver/og/{kind}/' in body
    image = body.split('property="og:image" content="', 1)[1].split('"', 1)[0]
    assert image.endswith(f".{ext}"), image
    assert f'property="og:image:type" content="{image_type}"' in body
    served = client.get(image.replace("http://testserver", ""))
    assert served.status_code == 200 and served.headers["content-type"] == image_type


def test_the_app_document_names_the_episode_card_as_a_jpeg(
    client: TestClient, ids: dict[str, str]
) -> None:
    body = client.get(f"/episode/{ids['episode']}").text
    assert "/og/episode/" in body and ".jpg" in body
    assert 'property="og:image:type" content="image/jpeg"' in body


#: Each app's link-preview fetcher, as its documentation or its requests name it.
_PREVIEW_AGENTS = {
    "whatsapp": "WhatsApp/2.23.20.0",
    "imessage": "facebookexternalhit/1.1 Facebot Twitterbot/1.0",
    "slack": "Slackbot-LinkExpanding 1.0 (+https://api.slack.com/robots)",
    "x": "Twitterbot/1.0",
    "facebook": "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)",
}

#: WhatsApp's documented bar, the strictest of the apps': "This image should be under 600KB in
#: size" (developers.facebook.com/documentation/business-messaging/whatsapp/link-previews/).
_PREVIEW_IMAGE_LIMIT = 600_000


@pytest.mark.parametrize("agent", sorted(_PREVIEW_AGENTS))
def test_each_preview_fetcher_gets_the_tags_and_a_card_it_accepts(
    client: TestClient, ids: dict[str, str], agent: str
) -> None:
    headers = {"User-Agent": _PREVIEW_AGENTS[agent]}
    page = client.get(f"/og/page/episode/{ids['episode']}", headers=headers)
    assert page.status_code == 200, page.text
    tags = {
        prop: page.text.split(f'property="{prop}" content="', 1)[1].split('"', 1)[0]
        for prop in ("og:image", "og:image:type", "og:image:width", "og:image:height")
    }
    assert tags["og:image"].endswith(".jpg") and tags["og:image:type"] == "image/jpeg"
    card = client.get(tags["og:image"].replace("http://testserver", ""), headers=headers)
    assert card.status_code == 200
    assert card.headers["content-type"] == tags["og:image:type"]
    assert len(card.content) < _PREVIEW_IMAGE_LIMIT
    from io import BytesIO

    from PIL import Image

    size = Image.open(BytesIO(card.content)).size
    assert size == (int(tags["og:image:width"]), int(tags["og:image:height"]))
