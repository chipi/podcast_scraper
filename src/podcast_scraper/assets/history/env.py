"""The asset inventory's Alembic environment: the kernel's runner with this module's metadata."""

from podcast_scraper.assets.tables import metadata
from podcast_scraper.db.migrations._env import run

run(metadata)
