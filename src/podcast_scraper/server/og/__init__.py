"""Server-side shareable OG cards (#2036).

THE share card, for every kind: the image the player's Share menu shares (it fetches
``/og/{kind}/{id}.png``; an episode card over its art is a JPEG, the rest PNG), and the
``og:image`` a shared LINK unfurls as. The one
renderer since 2026-10-05 — the player's own canvas twin was deleted. Bridge-only:
a card carries transcript-derived text + KG metadata
only, never source audio.
"""

from podcast_scraper.server.og.card import (
    accent_for_kind,
    OgCardModel,
    render_card,
)

__all__ = ["OgCardModel", "accent_for_kind", "render_card"]
