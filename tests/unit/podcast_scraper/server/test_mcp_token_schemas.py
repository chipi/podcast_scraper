"""The MCP token schemas carry a scope and an expiry (RFC-143 §4.1); a body or a row that has
neither reads as read-only, as every token before them was."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from podcast_scraper.server.schemas import McpTokenCreate, McpTokenMeta


def test_a_create_body_with_only_a_label_is_read_only_for_90_days() -> None:
    body = McpTokenCreate(label="agent")
    assert (body.scope, body.expires_in_days) == ("mcp:read", 90)


def test_a_create_body_takes_read_and_write_and_a_lifetime_within_a_year() -> None:
    body = McpTokenCreate(label="agent", scope="mcp:read mcp:write", expires_in_days=365)
    assert (body.scope, body.expires_in_days) == ("mcp:read mcp:write", 365)


@pytest.mark.parametrize(
    "fields",
    [{"scope": "mcp:write"}, {"scope": "admin"}, {"expires_in_days": 0}, {"expires_in_days": 366}],
    ids=["write-alone", "unknown-scope", "zero-days", "over-a-year"],
)
def test_a_create_body_outside_the_contract_is_refused(fields: dict) -> None:
    with pytest.raises(ValidationError):
        McpTokenCreate(label="agent", **fields)


def test_token_metadata_without_the_new_fields_reads_as_read_only_with_no_expiry() -> None:
    meta = McpTokenMeta(id="t", label="agent", created_at=1)
    assert (meta.scope, meta.expires_at) == ("mcp:read", None)
