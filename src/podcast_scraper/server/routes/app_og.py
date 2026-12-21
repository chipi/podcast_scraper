"""Public OG-card image route (#2036) — ``GET /og/{kind}/{ident}.png`` and ``.jpg``.

Renders the shareable card for an entity so a shared LINK unfurls as the card (this is the URL the
SPA head's ``og:image`` points at): a JPEG for an episode, a PNG for every other kind.
UNAUTHENTICATED by design: unfurl bots (iMessage, Slack, X, WhatsApp) carry no session. It exposes
only transcript-derived text + KG metadata already public on the card — no audio, no private data.
Mounted at ``/og`` (outside ``/api/app``); the ``.png`` and ``.jpg`` suffixes let the edge's static
rule route it to the backend without the coming-soon gate.
"""

from __future__ import annotations

import asyncio
import html
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import HTMLResponse

from podcast_scraper.server.corpus_access import corpus_root_or_503
from podcast_scraper.server.og.build import build_og_model, OG_KINDS
from podcast_scraper.server.og.card import card_extension, card_media_type, render_card
from podcast_scraper.server.og.render_cache import cached_render

router = APIRouter(tags=["og"])


@router.get("/og/{kind}/{ident}.png")
@router.get("/og/{kind}/{ident}.jpg")
async def og_card_image(request: Request, kind: str, ident: str) -> Response:
    """Render ``(kind, ident)`` to a card. 404 when the entity can't be resolved.

    ``og:image`` names the card with its true extension (``card_extension``). Either path serves
    the same card with the Content-Type of its bytes: an episode's ``.png`` path stays, for links
    shared before its card became a JPEG."""
    if kind not in OG_KINDS:
        raise HTTPException(status_code=404, detail="Unknown card kind.")
    root = corpus_root_or_503(request)
    # Off the event loop — the build walks KG projections and the render is CPU-bound.
    model = await asyncio.to_thread(build_og_model, root, kind, ident.strip())
    if model is None:
        raise HTTPException(status_code=404, detail="Nothing to render for this entity.")
    try:
        card = await asyncio.to_thread(cached_render, model, render_card)
    except Exception as exc:  # noqa: BLE001 - Pillow missing / font load failure → degrade, not 500
        raise HTTPException(status_code=503, detail="Card renderer unavailable.") from exc
    return Response(
        content=card,
        media_type=card_media_type(card),
        headers={
            # Cards are cheap to regenerate and change only when the corpus does — an hour of
            # edge/CDN caching keeps unfurl bots off the render path without pinning stale cards.
            "Cache-Control": "public, max-age=3600",
            "X-Content-Type-Options": "nosniff",
        },
    )


_SHARE_PAGE = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    "<title>{title}</title></head><body>"
    '<p><a href="{url}">{title}</a></p></body></html>'
)


@router.get("/og/page/{route}/{ident}")
async def og_share_page(request: Request, route: str, ident: str) -> Response:
    """The og/twitter tags for one shareable document, for a link-preview bot.

    The player's documents are ``index.html`` straight from nginx, so the head ``SpaStaticFiles``
    injects never reached a shared ``/topic/…`` link: it unfurled as nothing (prod 2026-10-07). The
    player's nginx (and, pre-launch, the edge gate) sends ONLY link-preview bots on entity paths
    here; people keep getting the app. Same tags ``SpaStaticFiles`` would inject, on a minimal page.
    """
    from podcast_scraper.server.og.build import build_og_meta
    from podcast_scraper.server.spa import SpaStaticFiles

    target = SpaStaticFiles._entity_target(f"/{route}/{ident}")
    if target is None:
        raise HTTPException(status_code=404, detail="Not a shareable page.")
    kind, entity = target
    root = corpus_root_or_503(request)
    meta = await asyncio.to_thread(build_og_meta, root, kind, entity)
    if meta is None:
        raise HTTPException(status_code=404, detail="Nothing to share for this entity.")
    origin = SpaStaticFiles._origin(request.scope)
    page_url = f"{origin}/{route}/{quote(ident, safe=':')}"
    image = f"{origin}/og/{kind}/{quote(entity, safe='')}.{card_extension(kind)}"
    shell = _SHARE_PAGE.format(
        title=html.escape(meta.title, quote=True), url=html.escape(page_url, quote=True)
    )
    return HTMLResponse(
        SpaStaticFiles._inject(shell, meta.title, meta.description, image, page_url, kind),
        headers={"Cache-Control": "public, max-age=3600"},
    )
