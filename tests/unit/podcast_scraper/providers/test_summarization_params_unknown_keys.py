"""``SummarizationParams`` refuses a key it doesn't have, by name (batch 4 item 64 commit 6).

f8e8b9a77 removed the summarize params that chose a prompt (``prompt``, ``user_prompt``,
``system_prompt``); its message says the old keys fail loudly, but ``SummarizationParams``
ignored unknown keys, so a caller that still passed one had it dropped with no error.
"""

from __future__ import annotations

from typing import Any, Dict

import pytest
from pydantic import ValidationError

from podcast_scraper.providers.params import SummarizationParams

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("key", ["prompt", "user_prompt", "system_prompt", "not_a_param"])
def test_a_key_it_does_not_have_fails_by_name(key: str) -> None:
    extra: Dict[str, Any] = {key: "x"}
    with pytest.raises(ValidationError) as caught:
        SummarizationParams(model_name="facebook/bart-large-cnn", **extra)
    assert key in str(caught.value)


def test_its_own_keys_still_pass() -> None:
    params = SummarizationParams(model_name="facebook/bart-large-cnn", max_length=150)
    assert params.max_length == 150
