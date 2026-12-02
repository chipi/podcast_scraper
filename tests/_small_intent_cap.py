"""``PODCAST_TEST_INTENT_CAP``: run the suite with ``db.intents``' by-key cap set small (row 31).

The fixture corpora hold a few items, so a caller that hands an intent every id it has (the
served catalog, a library page, every whole news text) never meets the 500 cap in a test and only
fails in production. With the cap at 2 every such caller fails here.

Only callers count: a test that calls an intent itself with more keys keeps the real cap, so the
intents' own tests (and a test computing its expected value with one call) still run as written.
A raise whose first frame outside ``intents.py`` is in ``src`` fails the test even when a route
turns it into a 500 the test does not check.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import FrameType
from typing import Any, Iterator, List, Optional, Sequence

import pytest

ENV = "PODCAST_TEST_INTENT_CAP"
_TESTS = Path(__file__).resolve().parent


def small_cap() -> Optional[int]:
    raw = os.environ.get(ENV, "").strip()
    return int(raw) if raw else None


def _caller_is_a_test() -> bool:
    from podcast_scraper.db import intents

    own = Path(intents.__file__).resolve()
    frame: Optional[FrameType] = sys._getframe(2)
    while frame is not None:
        path = Path(frame.f_code.co_filename).resolve()
        if path != own:
            return _TESTS in path.parents
        frame = frame.f_back
    return False


def small_intent_cap_fixture(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    limit = small_cap()
    if limit is None:
        yield
        return
    from podcast_scraper.db import intents

    real_cap = intents.MAX_KEYS
    raised: List[str] = []

    def keys(values: Sequence[Any], what: str) -> list[Any]:
        found = list(dict.fromkeys(values))
        from_test = _caller_is_a_test()
        cap = real_cap if from_test else limit
        if len(found) > cap:
            if not from_test:
                raised.append(f"{len(found)} {what}")
            raise ValueError(f"{len(found)} {what} is more than {cap}")
        return found

    keys.real = (intents._keys, real_cap)  # type: ignore[attr-defined]
    monkeypatch.setattr(intents, "MAX_KEYS", limit)
    monkeypatch.setattr(intents, "_keys", keys)
    yield
    if raised:
        pytest.fail(
            f"{ENV}={limit}: a src caller passed an intent more keys than one call takes: "
            + ", ".join(raised)
        )


def at_the_real_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the small cap for one test: a test counting statements counts chunks of the real cap,
    and src callers then pass up to it."""
    from podcast_scraper.db import intents

    real = getattr(intents._keys, "real", None)
    if real is not None:
        monkeypatch.setattr(intents, "_keys", real[0])
        monkeypatch.setattr(intents, "MAX_KEYS", real[1])
