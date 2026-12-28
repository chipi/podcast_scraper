"""A method behind the failover wrapper keeps its own signature.

A caller that chooses what to pass by ``inspect.signature`` (a value gate passing
``pipeline_metrics`` only to a rater that takes it) saw the wrapper's ``(*args, **kwargs)``, so a
rater behind the wrapper never got the run's metrics and its re-rolls went uncounted.
"""

from __future__ import annotations

import inspect
from typing import Any, cast, Dict, List, Optional

import pytest

from podcast_scraper.summarization.fallback import FallbackAwareSummarizationProvider

pytestmark = pytest.mark.unit


class _Cfg:
    """Only what the wrapper reads."""

    def __init__(self, chain: List[str]) -> None:
        self.summary_provider = "litellm"
        self.speaker_detector_provider = "litellm"
        self.summary_fallback_providers = list(chain)
        self.degradation_policy: Dict[str, Any] = {}


class _Rater:
    def classify_insights(
        self, insights: List[str], *, pipeline_metrics: Optional[Any] = None
    ) -> List[str]:
        """Rate each insight."""
        return list(insights)


def _wrapped() -> Any:
    return FallbackAwareSummarizationProvider(_Rater(), ["deepseek"], cast(Any, _Cfg(["deepseek"])))


def test_a_wrapped_method_names_the_primarys_parameters() -> None:
    params = inspect.signature(_wrapped().classify_insights).parameters
    assert list(params) == ["insights", "pipeline_metrics"]


def test_a_wrapped_method_keeps_the_primarys_name_and_doc() -> None:
    method = _wrapped().classify_insights
    assert method.__name__ == "classify_insights"
    assert method.__doc__ == "Rate each insight."


def test_a_wrapped_method_still_calls_the_primary() -> None:
    assert _wrapped().classify_insights(["a"], pipeline_metrics=object()) == ["a"]
