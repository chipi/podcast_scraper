"""The security vertical: threats, the vulnerabilities they use, and what is written about them.

Data, loaded into the database: the module ``security`` of the ontology, the mappings of its
readers, its sources, and the answers it is expected to give. Code: the readers of its sources'
file formats, and the content type of a threat analysis with its transport.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from podcast_scraper.extensions import Extension

name = "security"
_HERE = Path(__file__).parent


def _readers() -> dict[str, Any]:
    from podcast_scraper.modules.security import libraries, readers

    return {**readers.dataset_readers, **libraries.dataset_readers}


def _content_types() -> Sequence[Any]:
    from podcast_scraper.modules.security import analyses

    return analyses.TYPES


def _transports() -> Sequence[Any]:
    from podcast_scraper.modules.security import analyses

    return analyses.TRANSPORTS


EXTENSION = Extension(
    name=name,
    ontology=(_HERE / "ontology.yaml",),
    mappings=(_HERE / "mappings.yaml",),
    sources=(_HERE / "sources.yaml",),
    reference_lists={"expected-security": ("expected", _HERE / "expected.yaml")},
    dataset_readers=_readers(),
    content_types=_content_types,
    transports=_transports,
)
