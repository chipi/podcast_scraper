"""The vertical of events other than attacks: disasters, trade rules and shortages.

Data, loaded into the database: the module ``event`` of the ontology, the mappings of its readers
and its sources. Code: the readers of its sources' file formats.
"""

from __future__ import annotations

from pathlib import Path

from podcast_scraper.extensions import Extension
from podcast_scraper.modules.event import readers

name = "event"
_HERE = Path(__file__).parent

EXTENSION = Extension(
    name=name,
    ontology=(_HERE / "ontology.yaml",),
    mappings=(_HERE / "mappings.yaml",),
    sources=(_HERE / "sources.yaml",),
    dataset_readers=readers.dataset_readers,
)
