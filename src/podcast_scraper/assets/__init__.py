"""The asset inventory: what an installation records as its own, and what concerns it.

An in-tree extension. Its tables are app state of a plane, with a migration history of their
own; its routes are the operator's. The catalogues it holds the inventory against are reference
knowledge in the corpus, which it only reads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from podcast_scraper.assets.tables import metadata
from podcast_scraper.extensions import DbModule, Extension, RouterMount

name = "assets"


def _routers() -> Sequence[RouterMount]:
    from podcast_scraper.assets.routes import router

    return (RouterMount(router=router, plane="operator"),)


EXTENSION = Extension(
    name=name,
    database=DbModule(name=name, scripts=Path(__file__).with_name("history"), metadata=metadata),
    routers=_routers,
    settings=(Path(__file__).with_name("settings.yaml"),),
)
