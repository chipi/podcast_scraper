"""rehearse.py with only podcast items scoped: news declares no join scope (ADR-187's path)."""

import runpy
import sys

from podcast_scraper import content_types as ct

_orig = ct.join_scope


def _podcast_only(kg):
    return _orig(kg) if ct.item_content_type(kg) == ct.PODCAST_EPISODE else None


ct.join_scope = _podcast_only
sys.argv = [sys.argv[0].replace("_noscope", "")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
