"""Server-side shareable OG cards (#2036).

THE share card, for every kind: the image the player's Share menu shares, and the ``og:image`` a
shared LINK unfurls as. An episode card is a JPEG at ``/og/episode/{id}.jpg``, every other kind a
PNG at ``/og/{kind}/{id}.png``; the ``.png`` path also serves an episode, for links shared before.
The one
renderer since 2026-10-05 — the player's own canvas twin was deleted. Bridge-only:
a card carries transcript-derived text + KG metadata
only, never source audio.
"""

from podcast_scraper.server.og.card import (
    accent_for_kind,
    card_extension,
    card_media_type,
    OgCardModel,
    render_card,
    render_card_png,
)

__all__ = [
    "OgCardModel",
    "accent_for_kind",
    "card_extension",
    "card_media_type",
    "render_card",
    "render_card_png",
]
