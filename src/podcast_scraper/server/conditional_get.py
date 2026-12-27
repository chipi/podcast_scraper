"""Conditional GET (RFC 9110 §13): a response names its body with an ETag, and a client that
sends that tag back in ``If-None-Match`` gets a 304 with no body.

The routes that compute their own tag (a graph preset's ``"<revision>:<hash>"``) use
:func:`none_match`; a response whose body is the only thing that names it uses :func:`respond`.
"""

from __future__ import annotations

import hashlib
from typing import Mapping, Optional

from starlette.responses import Response


def none_match(header: str, etag: str) -> bool:
    """``If-None-Match`` names ``etag``: compared weakly (RFC 9110 §13.1.2), ``*`` matches."""
    tags = [t.strip() for t in header.split(",") if t.strip()]
    return "*" in tags or etag in [t[2:] if t.startswith("W/") else t for t in tags]


def body_etag(body: bytes) -> str:
    """A strong ETag for ``body``: its sha256, so equal bodies share a tag across processes."""
    return f'"{hashlib.sha256(body).hexdigest()[:32]}"'


def respond(
    if_none_match: str,
    body: bytes,
    *,
    media_type: str,
    headers: Optional[Mapping[str, str]] = None,
    etag: Optional[str] = None,
) -> Response:
    """``body`` with its ETag (``etag``, else :func:`body_etag`), or a 304 when ``if_none_match``
    names it. The 304 carries ``headers`` too: RFC 9110 §15.4.5 has it send the Cache-Control a
    200 would."""
    tag = etag or body_etag(body)
    out = {**(headers or {}), "ETag": tag}
    if none_match(if_none_match, tag):
        return Response(status_code=304, headers=out)
    return Response(content=body, media_type=media_type, headers=out)
