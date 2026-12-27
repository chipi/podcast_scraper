"""SPA static serving with per-entity OG-tag injection (#2036).

Replaces the bare ``StaticFiles(html=True)`` catch-all with three behaviours:

  1. Real files (JS/CSS/fonts/icons/…) serve exactly as before.
  2. A client-routed document that maps to no file falls back to ``index.html`` — the SPA
     history-mode fallback the bare mount lacked (a hard refresh on ``/topic/x`` used to 404 at the
     backend), so deep links now load.
  3. For a shareable ENTITY document (``/topic|/person|/episode|/podcast|/storyline/{id}``), the
     ``index.html`` is served with ``og:*`` / ``twitter:*`` tags injected into the head, pointing
     ``og:image`` at the ``/og/{kind}/{id}.png`` card — so a shared LINK unfurls as the card.

A genuinely missing ASSET (a path whose last segment has a file extension) still 404s — only
extension-less document routes fall back, so a broken ``/assets/x.js`` never masquerades as HTML.

Caching is nginx's (docker/workbench/default.conf.template), for a server with nothing in front:
Vite's content-hashed ``/assets/`` are immutable for a year; the shell and every other file are
``no-cache``, revalidated by ETag, so a deploy shows on the next load.
"""

from __future__ import annotations

import asyncio
import html
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from podcast_scraper.server import conditional_get
from podcast_scraper.server.files_listener_guard import refuses_listeners

# Paths that must hard-404 rather than fall back to the SPA shell — a mistyped API/internal/OG path
# returning 200 HTML would mask the error at the client's JSON parse.
_NON_SPA_PREFIXES = ("/api/", "/internal/", "/og/")

#: The deployment's public origin (``https://closelistening.app``): when set, the injected card and
#: page URLs use it and never the request's Host header.
ENV_PUBLIC_ORIGIN = "PODCAST_PUBLIC_ORIGIN"

# SPA document route prefix → OG card kind. Organization is intentionally absent — it has no
# standalone page in the player (overlay-only), so there is no org link to unfurl.
_PATH_KIND = {
    "topic": "topic",
    "person": "person",
    "episode": "episode",
    "podcast": "show",
    "storyline": "storyline",
    "theme": "theme",
}

_HASHED_PREFIX = "/assets/"
CACHE_HASHED = "public, max-age=31536000, immutable"
CACHE_REVALIDATE = "no-cache"


class SpaStaticFiles(StaticFiles):
    """Static files + SPA fallback + OG injection for entity documents."""

    def __init__(self, *args: Any, inject_corpus_path: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._index_cache: str | None = None
        # Only for the operator's own server: a public surface must not publish its corpus path.
        self._inject_corpus_path = inject_corpus_path

    def _index_html(self) -> str | None:
        if self._index_cache is None:
            directory = self.directory
            if directory is None:
                return None
            try:
                self._index_cache = (Path(directory) / "index.html").read_text(encoding="utf-8")
            except OSError:
                return None  # missing index (misdeploy) → caller 404s rather than 500s
        return self._index_cache

    async def get_response(self, path: str, scope: Any) -> Response:
        """Serve *path*, falling back to the SPA index so client-side routes resolve."""
        req_path = scope.get("path", "/")
        if req_path in ("/", "/index.html"):
            # The shell itself goes through _document_for too, so it carries the corpus path.
            index = self._index_html()
            if index is not None:
                return self._document(await self._document_for(index, req_path, scope), scope)
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            response = None
        if response is not None and response.status_code != 404:
            # StaticFiles has already answered If-None-Match / If-Modified-Since (a 304 here).
            hashed = req_path.startswith(_HASHED_PREFIX)
            response.headers["Cache-Control"] = CACHE_HASHED if hashed else CACHE_REVALIDATE
            return response

        # API / internal / OG paths hard-404 (never the SPA shell); a missing asset (has a file
        # extension) also stays a 404 — only extension-less document routes fall back.
        if req_path.startswith(_NON_SPA_PREFIXES) or "." in req_path.rsplit("/", 1)[-1]:
            raise StarletteHTTPException(status_code=404)
        index = self._index_html()
        if index is None:
            raise StarletteHTTPException(status_code=404)
        return self._document(await self._document_for(index, req_path, scope), scope)

    @staticmethod
    def _document(document: str, scope: Any) -> Response:
        """The shell as served: tagged by its body (it differs per entity path and corpus), a 304
        when the client holds it, and revalidated on every load."""
        return conditional_get.respond(
            Headers(scope=scope).get("if-none-match", ""),
            document.encode("utf-8"),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": CACHE_REVALIDATE},
        )

    async def _document_for(self, index: str, req_path: str, scope: Any) -> str:
        """index.html with the server's corpus path, plus OG tags for a shareable entity path."""
        document = await self._og_document(index, req_path, scope)
        return self._with_default_corpus(document, scope) if self._inject_corpus_path else document

    @classmethod
    def _with_default_corpus(cls, document: str, scope: Any) -> str:
        """What nginx injects for the deployed SPA (docker/workbench/default.conf.template): seed
        the saved corpus path when none is saved, and set ``__PODCAST_DEFAULT_CORPUS_PATH__``.
        Without it a server started with ``--output-dir`` opened on an empty corpus path."""
        root = cls._corpus_root(scope)
        if root is None or "</head>" not in document:
            return document
        # JSON with "<" escaped: a path cannot end the script element.
        value = json.dumps(str(root.resolve())).replace("<", "\\u003c")
        script = (
            '<script>(function(){try{var k="ps_corpus_path";'
            f"if(localStorage.getItem(k)==null)localStorage.setItem(k,{value});"
            f"}}catch(e){{}}}})();window.__PODCAST_DEFAULT_CORPUS_PATH__={value};</script>"
        )
        return document.replace("</head>", f"{script}</head>", 1)

    async def _og_document(self, index: str, req_path: str, scope: Any) -> str:
        """index.html, with OG tags injected for a shareable entity path (else the shell as-is)."""
        target = self._entity_target(req_path)
        if target is None:
            return index
        kind, ident = target
        root = self._corpus_root(scope)
        if root is None or refuses_listeners(scope.get("app")):
            return index
        from podcast_scraper.server.og.build import build_og_meta

        try:
            # Off the event loop — the meta build reads KG artifacts (same reason the /og route uses
            # a thread); text-only (build_og_meta skips artwork bytes) so it stays cheap.
            meta = await asyncio.to_thread(build_og_meta, root, kind, ident)
        except Exception:  # noqa: BLE001 - never break the document on a corpus quirk
            meta = None
        if meta is None:
            return index
        origin = self._origin(scope)
        from podcast_scraper.server.og.card import card_extension

        image = f"{origin}/og/{kind}/{quote(ident, safe='')}.{card_extension(kind)}"
        return self._inject(index, meta.title, meta.description, image, f"{origin}{req_path}", kind)

    @staticmethod
    def _entity_target(req_path: str) -> tuple[str, str] | None:
        # scope["path"] is already percent-decoded by the ASGI server — do NOT unquote again.
        parts = req_path.strip("/").split("/")
        if len(parts) != 2 or parts[0] not in _PATH_KIND:
            return None
        ident = parts[1].strip()
        return (_PATH_KIND[parts[0]], ident) if ident else None

    @staticmethod
    def _corpus_root(scope: Any) -> Path | None:
        app = scope.get("app")
        anchor = getattr(getattr(app, "state", None), "output_dir", None)
        return Path(anchor) if anchor else None

    @staticmethod
    def _origin(scope: Any) -> str:
        configured = os.environ.get(ENV_PUBLIC_ORIGIN, "").strip().rstrip("/")
        if configured:
            return configured
        # Unset (a dev or test serve): the request's own host, as the browser asked for it.
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        host = headers.get(b"host", b"").decode() or "closelistening.app"
        proto = headers.get(b"x-forwarded-proto", b"").decode() or scope.get("scheme", "https")
        # Defend the injected og:image URL against a crafted Host/proto (CR/LF, stray whitespace) —
        # take only the first token before any newline.
        host = host.splitlines()[0].strip() or "closelistening.app"
        proto = (proto.splitlines()[0].strip() or "https") if proto else "https"
        return f"{proto}://{host}"

    @staticmethod
    def _inject(
        index: str, title: str, description: str, image: str, page_url: str, kind: str
    ) -> str:
        from podcast_scraper.server.og.card import card_extension

        image_type = "image/jpeg" if card_extension(kind) == "jpg" else "image/png"
        t = html.escape(title, quote=True)
        d = html.escape(description, quote=True)
        i = html.escape(image, quote=True)
        u = html.escape(page_url, quote=True)
        tags = (
            f'<meta property="og:type" content="article">'
            f'<meta property="og:title" content="{t}">'
            f'<meta property="og:description" content="{d}">'
            f'<meta property="og:image" content="{i}">'
            f'<meta property="og:image:type" content="{image_type}">'
            f'<meta property="og:image:width" content="1080">'
            f'<meta property="og:image:height" content="1440">'
            f'<meta property="og:url" content="{u}">'
            f'<meta name="twitter:card" content="summary_large_image">'
            f'<meta name="twitter:title" content="{t}">'
            f'<meta name="twitter:description" content="{d}">'
            f'<meta name="twitter:image" content="{i}">'
        )
        if "</head>" in index:
            return index.replace("</head>", tags + "</head>", 1)
        return tags + index
