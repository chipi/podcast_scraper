"""The fixture search index's stamp names the extensions it was built with.

The index is built in-process by whichever test run needs it first and kept in the fixture tree,
so a checkout that runs the suite with extensions installed and then without (or the other way)
served the first run's index to the second: the stamp hashed the corpus inputs only, and an
installed extension's stages change what the index holds.
"""

from __future__ import annotations

import pytest

from podcast_scraper.extensions import Extension, use_extensions
from tests.integration.conftest import _app_validation_inputs_digest

pytestmark = [pytest.mark.integration]


def test_an_index_built_with_an_extension_is_not_fresh_without_it() -> None:
    with use_extensions([Extension(name="stand-in")]):
        built_with = _app_validation_inputs_digest()
    with use_extensions([]):
        read_without = _app_validation_inputs_digest()
    assert built_with != read_without


def test_the_stamp_is_one_value_for_one_extension_set() -> None:
    with use_extensions([Extension(name="b"), Extension(name="a")]):
        first = _app_validation_inputs_digest()
    with use_extensions([Extension(name="a"), Extension(name="b")]):
        assert _app_validation_inputs_digest() == first
