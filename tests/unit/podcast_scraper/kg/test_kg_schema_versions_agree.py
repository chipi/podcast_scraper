"""The KG 2.x JSON schema accepts exactly the 2.x versions the validator does (batch 4 item 81).

``kg/schema.py`` refuses 1.0, 1.1 and 1.2 (ADR-101) and accepts 2.0, 2.1 and 3.0, with 3.0 on its
own ``kg.v3.schema.json``. ``kg.schema.json``'s ``schema_version`` pattern still accepted 1.0 to
1.2, so the file a reader takes as the contract described artifacts the code refuses.
"""

from __future__ import annotations

import re

import pytest

from podcast_scraper.kg import schema

pytestmark = pytest.mark.unit

_ALL = ("1.0", "1.1", "1.2", "2.0", "2.1", "3.0")


def _accepted_by(loaded: dict) -> set[str]:
    rule = loaded["properties"]["schema_version"]
    if "const" in rule:
        return {v for v in _ALL if v == rule["const"]}
    pattern = re.compile(rule["pattern"])
    return {v for v in _ALL if pattern.search(v)}


def test_the_2x_schema_accepts_the_2x_versions_the_validator_accepts() -> None:
    loaded = schema.load_schema()
    assert loaded is not None
    code_2x = {v for v in schema._ACCEPTED_SCHEMA_VERSIONS if v != schema._V3}
    assert _accepted_by(loaded) == code_2x == {"2.0", "2.1"}


def test_the_v3_schema_accepts_3_0_only() -> None:
    loaded = schema.load_v3_schema()
    assert loaded is not None
    assert _accepted_by(loaded) == {"3.0"}
