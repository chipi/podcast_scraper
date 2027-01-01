"""Every release a shipped reader makes in a test is held to the reader's mapping.

A test module of the readers imports :func:`held_to_mapping`; it then runs for each of its tests.
The readers' own tests call ``read_*`` directly, so without this nothing would notice a reader
that states a type its mapping does not declare until a real file is refused.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from podcast_scraper import knowledge_mappings
from podcast_scraper.db.knowledge_store import undeclared_properties
from podcast_scraper.knowledge_types import registry
from podcast_scraper.modules.event import readers as event_knowledge
from podcast_scraper.modules.security import (
    libraries as report_knowledge,
    readers as security_knowledge,
)


@pytest.fixture(autouse=True)
def held_to_mapping(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for module in (security_knowledge, event_knowledge, report_knowledge):
        for kind, reader in module.dataset_readers.items():
            name, mapping = reader.read.__name__, reader.mapping or kind
            real = getattr(module, name)
            if getattr(real, "held", False):
                continue

            def checked(raw: bytes, _real: Any = real, _mapping: str = mapping) -> Any:
                release = _real(raw)
                knowledge_mappings.check(
                    knowledge_mappings.of(_mapping),
                    [e.entity_type for e in release.entities],
                    [r.type for r in release.relationships],
                )
                # Every property a reader states is one its type declares, and of the declared
                # kind: what is not declared is shown nowhere.
                undeclared, unfit = undeclared_properties(release, registry())
                assert (
                    not undeclared
                ), f"{_real.__name__} states what no type declares: {undeclared}"
                assert not unfit, f"{_real.__name__} states values not of their kind: {unfit}"
                return release

            checked.held = True  # type: ignore[attr-defined]
            monkeypatch.setattr(module, name, checked)
    yield
