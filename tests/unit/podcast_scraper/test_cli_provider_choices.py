#!/usr/bin/env python3
"""CLI provider flags offer exactly the values Config accepts (batch 4)."""

from __future__ import annotations

import argparse
import typing

import pytest

from podcast_scraper import cli
from podcast_scraper.config import Config

pytestmark = [pytest.mark.unit]

FLAGS = {
    "--transcription-provider": "transcription_provider",
    "--speaker-detector-provider": "speaker_detector_provider",
    "--summary-provider": "summary_provider",
    "--kg-extraction-provider": "kg_extraction_provider",
    "--quote-extraction-provider": "quote_extraction_provider",
    "--entailment-provider": "entailment_provider",
}


def _config_values(field: str) -> set[str]:
    ann = Config.model_fields[field].annotation
    if typing.get_origin(ann) is typing.Union:
        (ann,) = [a for a in typing.get_args(ann) if a is not type(None)]
    return set(typing.get_args(ann))


def _cli_choices(flag: str) -> set[str]:
    parser = argparse.ArgumentParser()
    cli._add_transcription_arguments(parser)
    cli._add_metadata_arguments(parser)
    cli._add_speaker_detection_arguments(parser)
    cli._add_summarization_arguments(parser)
    for action in parser._actions:
        if flag in action.option_strings:
            assert action.choices is not None, flag
            return {str(c) for c in action.choices}
    raise AssertionError(f"{flag} not on the parser")


@pytest.mark.parametrize("flag,field", sorted(FLAGS.items()))
def test_cli_choices_equal_config_values(flag: str, field: str) -> None:
    config_values = _config_values(field)
    assert config_values, field
    choices = _cli_choices(flag)
    assert config_values - choices == set(), f"Config accepts, CLI rejects: {flag}"
    assert choices - config_values == set(), f"CLI offers, Config rejects: {flag}"
