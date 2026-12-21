"""Rendered OG card bytes, kept in process (walk finding 9, database's ruling 2026-12-12).

An episode card composites its full-bleed artwork on every request, a megabyte-scale PNG at a
fraction of a second each, so repeat unfurls of one card were paying it again. The key is a digest
of every field of the card model, artwork bytes included, so a card whose inputs change gets a new
key and is rendered again; nothing has to invalidate it.
The cache is bounded by the total bytes it holds and drops the least recently used card first.
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading
from collections import OrderedDict
from typing import Callable

from podcast_scraper.server.og.card import OgCardModel

_MAX_BYTES = 64 * 1024 * 1024

_rendered_cache: OrderedDict[str, bytes] = OrderedDict()
_lock = threading.Lock()
_held = 0


def model_digest(model: OgCardModel) -> str:
    """A digest of every field of ``model``; any changed input changes it."""
    h = hashlib.sha256()
    for field in dataclasses.fields(model):
        value = getattr(model, field.name)
        h.update(field.name.encode())
        if isinstance(value, bytes):
            h.update(b"b" + hashlib.sha256(value).digest())
        elif isinstance(value, tuple) and value and isinstance(value[0], bytes):
            h.update(b"g" + b"".join(hashlib.sha256(v).digest() for v in value))
        else:
            # By repr: right for the str, number and None fields the model holds today. A field
            # whose repr omits what it renders (an object with a default repr, a dict whose order
            # varies) would serve a stale card: digest it explicitly when one is added.
            h.update(b"r" + repr(value).encode())
        h.update(b"\0")
    return h.hexdigest()


def cached_render(model: OgCardModel, render: Callable[[OgCardModel], bytes]) -> bytes:
    """``render(model)``, or the bytes it returned last time for a model with the same digest."""
    global _held
    key = model_digest(model)
    with _lock:
        png = _rendered_cache.get(key)
        if png is not None:
            _rendered_cache.move_to_end(key)
            return png
    # Rendered outside the lock: two first requests for one card may both render, which only
    # costs the duplicate render; holding the lock would queue every other card behind it.
    png = render(model)
    if len(png) > _MAX_BYTES:
        return png
    with _lock:
        if key not in _rendered_cache:
            _rendered_cache[key] = png
            _held += len(png)
            while _held > _MAX_BYTES:
                _, dropped = _rendered_cache.popitem(last=False)
                _held -= len(dropped)
    return png


def clear() -> None:
    """Drop every cached card (tests)."""
    global _held
    with _lock:
        _rendered_cache.clear()
        _held = 0
