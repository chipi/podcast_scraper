"""A sample content type that an extension adds (docs/guides/ADDING_A_CONTENT_TYPE.md): a written
memo with two document kinds, an issuer it is attributed to, its own search part and its own
prompt profile. Tests install it with :func:`installed`; nothing registers it otherwise.

It declares what a written type in Public can declare. It runs no GI stage: GI for written
items is Common's (#220), and its pass mark is unset (CRFC-006 Part A).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from sqlalchemy import select

from podcast_scraper import content_types as ct
from podcast_scraper.db.schema import content_items
from podcast_scraper.extensions import Extension, use_extensions

MEMO = "test_memo"
PRIMARY, APPENDIX = "memo", "appendix"
PROFILE = "memo"
#: The entity every memo is attributed to; the memo's KG names it, so its row exists.
ISSUER = "org:memo-issuer"
#: A packaged prompt the memo profile overrides, and the override's text.
PROMPT = "shared/summarization/bullet_rule_v1"
OVERRIDE = "A memo's own rule.\n"
TRANSPORT = ct.Transport(name="test_memo_api", list_items=lambda source, cursor: ([], cursor))


def _issuer(conn: Any, item_id: int) -> Optional[str]:
    """Every memo is the issuer's; an item that is not a memo has none."""
    content_type = conn.execute(
        select(content_items.c.content_type).where(content_items.c.item_id == item_id)
    ).scalar_one_or_none()
    return ISSUER if content_type == MEMO else None


def memo_type(**overrides: Any) -> ct.ContentType:
    """The memo type; ``overrides`` replace any of its fields (a refused declaration's test)."""
    fields: dict[str, Any] = dict(
        name=MEMO,
        id_scheme="item",
        stage_profile=ct.StageProfile(name="memo", stages=frozenset({"summary", "kg"})),
        default_transport=TRANSPORT.name,
        prompt_profile=PROFILE,
        source_kind="report",
        text_shape=ct.WRITTEN,
        document_kinds=(PRIMARY, APPENDIX),
        keeps_versions=False,
        attribution=_issuer,
        index_spec=ct.IndexSpec(
            document_kinds=(PRIMARY,), searchable=True, part=ct.written_index_part
        ),
    )
    fields.update(overrides)
    return ct.ContentType(**fields)


def prompt_dir(root: Path) -> Path:
    """The extension's prompt directory: the memo profile's override of :data:`PROMPT`."""
    path = root / "memo-prompts" / PROFILE / f"{PROMPT}.j2"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(OVERRIDE, encoding="utf-8")
    return root / "memo-prompts"


@contextmanager
def installed(prompts: Optional[Path] = None) -> Iterator[ct.ContentType]:
    """The memo type installed as an extension adds it, with its prompt directory if given."""
    ctype = memo_type()
    extension = Extension(
        name="memos",
        content_types=lambda: [ctype],
        transports=lambda: [TRANSPORT],
        prompt_dirs=lambda: [prompts] if prompts else [],
    )
    with use_extensions([extension]):
        yield ctype
