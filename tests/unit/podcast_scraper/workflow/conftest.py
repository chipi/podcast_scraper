"""These tests enqueue jobs or read the job registry, which is the ``corpus.jobs`` table."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _jobs_database(job_store_db: None) -> None:
    """Every test here gets the registry's database (``tests/conftest.py::job_store_db``)."""
