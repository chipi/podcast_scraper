"""Unit tests for podcast_scraper.workflow.orchestration module.

Tests for parallelism logging and configuration.
"""

import os
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest.mock import ANY, MagicMock, Mock, patch

import pytest

from podcast_scraper import config
from podcast_scraper.workflow import orchestration


@pytest.mark.unit
class TestLogParallelismConfiguration(unittest.TestCase):
    """Tests for log_parallelism_configuration function."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,  # Required when generate_summaries=True
            summary_provider="transformers",
        )

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_with_cpu_device(self, mock_logger):
        """Test parallelism logging with CPU device."""
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "cpu"

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify log was called with CPU device
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        cpu_log_found = any("device=cpu" in str(call) for call in log_calls)
        self.assertTrue(cpu_log_found, "Should log CPU device")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_with_mps_device(self, mock_logger):
        """Test parallelism logging with MPS device."""
        # Config is frozen, so create new one with mps_exclusive
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            summary_provider="transformers",
            mps_exclusive=True,
        )
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "mps"
        summary_provider._map_model._summarize_lock = MagicMock()

        orchestration._log_effective_parallelism(cfg, summary_provider)

        # Verify log was called with MPS device and serialization
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        mps_log_found = any("device=mps" in str(call) for call in log_calls)
        serialized_log_found = any("serialized" in str(call) for call in log_calls)
        self.assertTrue(mps_log_found, "Should log MPS device")
        self.assertTrue(serialized_log_found, "Should log serialization status")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_with_cuda_device(self, mock_logger):
        """Test parallelism logging with CUDA device."""
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "cuda"
        summary_provider._map_model._summarize_lock = MagicMock()

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify log was called with CUDA device
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        cuda_log_found = any("device=cuda" in str(call) for call in log_calls)
        self.assertTrue(cuda_log_found, "Should log CUDA device")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_with_mps_exclusive_serialization(self, mock_logger):
        """Test parallelism logging includes mps_exclusive in serialization reasons."""
        # Config is frozen, so create new one with mps_exclusive
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            summary_provider="transformers",
            mps_exclusive=True,
        )
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "mps"
        summary_provider._map_model._summarize_lock = MagicMock()

        orchestration._log_effective_parallelism(cfg, summary_provider)

        # Verify serialization includes mps_exclusive
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        serialized_log = next((str(call) for call in log_calls if "serialized" in str(call)), None)
        self.assertIsNotNone(serialized_log, "Should have serialization log")
        self.assertIn("mps_exclusive", serialized_log, "Should include mps_exclusive")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_with_tokenizer_lock_serialization(self, mock_logger):
        """Test parallelism logging includes tokenizer_lock in serialization reasons."""
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "mps"
        summary_provider._map_model._summarize_lock = MagicMock()

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify serialization includes tokenizer_lock
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        serialized_log = next((str(call) for call in log_calls if "serialized" in str(call)), None)
        self.assertIsNotNone(serialized_log, "Should have serialization log")
        self.assertIn("tokenizer_lock", serialized_log, "Should include tokenizer_lock")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_fallback_to_reduce_model(self, mock_logger):
        """Test parallelism logging falls back to _reduce_model when _map_model not available."""
        summary_provider = Mock()
        summary_provider._map_model = None
        summary_provider._reduce_model = Mock()
        summary_provider._reduce_model.device = "cpu"

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify log was called
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        cpu_log_found = any("device=cpu" in str(call) for call in log_calls)
        self.assertTrue(cpu_log_found, "Should log CPU device from reduce model")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_fallback_to_config_device(self, mock_logger):
        """Test parallelism logging falls back to config.summary_device."""
        summary_provider = Mock()
        summary_provider._map_model = None
        summary_provider._reduce_model = None
        # Config is frozen, so create new one with summary_device
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            summary_provider="transformers",
            summary_device="mps",
        )

        orchestration._log_effective_parallelism(cfg, summary_provider)

        # Verify log was called with device from config
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        mps_log_found = any("device=mps" in str(call) for call in log_calls)
        self.assertTrue(mps_log_found, "Should log device from config")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_fallback_to_provider_device(self, mock_logger):
        """Test parallelism logging falls back to provider.device attribute."""
        summary_provider = Mock()
        summary_provider._map_model = None
        summary_provider._reduce_model = None
        summary_provider.device = "cpu"

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify log was called
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        cpu_log_found = any("device=cpu" in str(call) for call in log_calls)
        self.assertTrue(cpu_log_found, "Should log device from provider attribute")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_summarization_disabled(self, mock_logger):
        """Test parallelism logging when summarization is disabled."""
        # Config is frozen, so create new one without summarization
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=False,
        )

        orchestration._log_effective_parallelism(cfg, None)

        # Verify log shows N/A
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        na_log_found = any("N/A" in str(call) and "disabled" in str(call) for call in log_calls)
        self.assertTrue(na_log_found, "Should log N/A when summarization disabled")

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_parallelism_no_serialization_reasons(self, mock_logger):
        """Test parallelism logging with no serialization reasons."""
        summary_provider = Mock()
        summary_provider._map_model = Mock()
        summary_provider._map_model.device = "cpu"
        # No mps_exclusive, no _summarize_lock

        orchestration._log_effective_parallelism(self.cfg, summary_provider)

        # Verify no serialization status in log
        log_calls = [str(call) for call in mock_logger.info.call_args_list]
        serialized_log = next((str(call) for call in log_calls if "serialized" in str(call)), None)
        self.assertIsNone(serialized_log, "Should not have serialization log for CPU")


@pytest.mark.unit
class TestEpisodeMetricsInitialization(unittest.TestCase):
    """Tests for episode metrics initialization in run_pipeline."""

    def test_episode_metrics_initialized_before_update(self):
        """Test that episode metrics can be initialized before update to prevent warnings."""
        from podcast_scraper.workflow import metrics

        pipeline_metrics = metrics.Metrics()
        episode_id = "test_episode_123"
        episode_number = 1

        # Initialize metrics upfront (like run_pipeline does)
        pipeline_metrics.get_or_create_episode_metrics(
            episode_id=episode_id, episode_number=episode_number
        )

        # Now update metrics - should not trigger warning
        with patch("podcast_scraper.workflow.metrics.logger") as mock_logger:
            pipeline_metrics.update_episode_metrics(
                episode_id=episode_id, audio_sec=100.0, transcribe_sec=5.0
            )
            # Verify no debug log about creating new entry (metrics should exist)
            debug_calls = [
                str(call)
                for call in mock_logger.debug.call_args_list
                if "creating new entry" in str(call)
            ]
            self.assertEqual(len(debug_calls), 0, "Should not log debug message when metrics exist")

    def test_lookup_episode_metrics_missing_returns_none(self):
        """lookup_episode_metrics returns None when no row exists."""
        from podcast_scraper.workflow import metrics

        pipeline_metrics = metrics.Metrics()
        self.assertIsNone(pipeline_metrics.lookup_episode_metrics("unknown_episode"))


@pytest.mark.unit
class TestLogEpisodeMetricsMerged(unittest.TestCase):
    """episode_metrics log line reflects merged per-episode row (e.g. after cache + summary)."""

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_log_episode_metrics_uses_merged_row(self, mock_logger):
        """After cache sets audio/transcribe, summary log shows those fields too."""
        from podcast_scraper.workflow import metrics

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            summary_provider="transformers",
        )
        pipeline_metrics = metrics.Metrics()
        episode_id = "ep_cache_then_summary"
        pipeline_metrics.get_or_create_episode_metrics(episode_id, 1)
        pipeline_metrics.update_episode_metrics(
            episode_id=episode_id,
            audio_sec=900.0,
            transcribe_sec=0.0,
        )

        orchestration._log_episode_metrics(
            episode_id=episode_id,
            episode_number=1,
            pipeline_metrics=pipeline_metrics,
            cfg=cfg,
            summary_sec=6.5,
            retries=0,
            prompt_tokens=10,
            completion_tokens=20,
            estimated_cost=0.0001,
        )

        log_msg = mock_logger.info.call_args[0][0]
        self.assertIn("audio_sec=900.0", log_msg)
        self.assertIn("transcribe_sec=0.0", log_msg)
        self.assertIn("summary_sec=6.5", log_msg)
        self.assertIn("prompt_tokens=10", log_msg)


@pytest.mark.unit
class TestGetFactoryFunction(unittest.TestCase):
    """Tests for _get_factory_function helper function."""

    @patch("sys.modules")
    def test_get_factory_function_returns_default(self, mock_modules):
        """Test that default factory is returned when no mock is found."""
        mock_workflow = Mock()
        mock_modules.get.return_value = mock_workflow
        del mock_workflow.create_transcription_provider  # Attribute doesn't exist

        default_factory = Mock()
        result = orchestration._get_factory_function(
            "create_transcription_provider", default_factory
        )

        self.assertEqual(result, default_factory)

    @patch("sys.modules")
    def test_get_factory_function_returns_mock(self, mock_modules):
        """Test that mock factory is returned when mock is found."""
        mock_factory = Mock()
        mock_workflow = Mock()
        mock_workflow.create_transcription_provider = mock_factory
        mock_modules.get.return_value = mock_workflow

        default_factory = Mock()
        result = orchestration._get_factory_function(
            "create_transcription_provider", default_factory
        )

        self.assertEqual(result, mock_factory)

    @patch("sys.modules")
    def test_get_factory_function_returns_non_default(self, mock_modules):
        """Test that non-default factory is returned when different factory is found."""
        other_factory = Mock()
        mock_workflow = Mock()
        mock_workflow.create_transcription_provider = other_factory
        mock_modules.get.return_value = mock_workflow

        default_factory = Mock()
        result = orchestration._get_factory_function(
            "create_transcription_provider", default_factory
        )

        self.assertEqual(result, other_factory)
        self.assertNotEqual(result, default_factory)


@pytest.mark.unit
class TestCreateTranscriptionProvider(unittest.TestCase):
    """Tests for _create_transcription_provider helper function."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=True,
            dry_run=False,
        )

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_transcription_provider_success(self, mock_logger, mock_get_factory):
        """Test successful transcription provider creation."""
        mock_provider = Mock()
        mock_provider.initialize = Mock()
        mock_factory = Mock(return_value=mock_provider)
        mock_get_factory.return_value = mock_factory

        result = orchestration._create_transcription_provider(self.cfg)

        self.assertEqual(result, mock_provider)
        mock_provider.initialize.assert_called_once()

    def test_create_transcription_provider_disabled(self):
        """Test that None is returned when transcription is disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=False,
        )

        result = orchestration._create_transcription_provider(cfg)

        self.assertIsNone(result)

    def test_create_transcription_provider_dry_run(self):
        """Test that None is returned in dry-run mode."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=True,
            dry_run=True,
        )

        result = orchestration._create_transcription_provider(cfg)

        self.assertIsNone(result)

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_transcription_provider_initialization_failure(
        self, mock_logger, mock_get_factory
    ):
        """Test that exception is raised when provider initialization fails."""
        mock_provider = Mock()
        mock_provider.initialize = Mock(side_effect=RuntimeError("Init failed"))
        mock_factory = Mock(return_value=mock_provider)
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(RuntimeError):
            orchestration._create_transcription_provider(self.cfg)


@pytest.mark.unit
class TestCreateSpeakerDetector(unittest.TestCase):
    """Tests for _create_speaker_detector helper function."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            auto_speakers=True,
            dry_run=False,
        )

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_speaker_detector_success(self, mock_logger, mock_get_factory):
        """Test successful speaker detector creation."""
        mock_detector = Mock()
        mock_detector.initialize = Mock()
        mock_factory = Mock(return_value=mock_detector)
        mock_get_factory.return_value = mock_factory

        result = orchestration._create_speaker_detector(self.cfg)

        self.assertEqual(result, mock_detector)
        mock_detector.initialize.assert_called_once()

    def test_create_speaker_detector_disabled(self):
        """Test that None is returned when auto_speakers is disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            auto_speakers=False,
        )

        result = orchestration._create_speaker_detector(cfg)

        self.assertIsNone(result)

    def test_create_speaker_detector_dry_run(self):
        """Test that None is returned in dry-run mode."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            auto_speakers=True,
            dry_run=True,
        )

        result = orchestration._create_speaker_detector(cfg)

        self.assertIsNone(result)

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_speaker_detector_with_warmup(self, mock_logger, mock_get_factory):
        """Test speaker detector creation with warmup method."""
        mock_detector = Mock()
        mock_detector.initialize = Mock()
        mock_detector.warmup = Mock()
        mock_factory = Mock(return_value=mock_detector)
        mock_get_factory.return_value = mock_factory

        result = orchestration._create_speaker_detector(self.cfg)

        self.assertEqual(result, mock_detector)
        mock_detector.warmup.assert_called_once_with(timeout_s=600)


@pytest.mark.unit
class TestCreateSummarizationProvider(unittest.TestCase):
    """Tests for _create_summarization_provider helper function."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            dry_run=False,
        )

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_summarization_provider_success(self, mock_logger, mock_get_factory):
        """Test successful summarization provider creation."""
        mock_provider = Mock()
        mock_provider.initialize = Mock()
        mock_factory = Mock(return_value=mock_provider)
        mock_get_factory.return_value = mock_factory

        result = orchestration._create_summarization_provider(self.cfg)

        self.assertEqual(result, mock_provider)
        mock_provider.initialize.assert_called_once()

    def test_create_summarization_provider_disabled(self):
        """Test that None is returned when generate_summaries is disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=False,
        )

        result = orchestration._create_summarization_provider(cfg)

        self.assertIsNone(result)

    def test_create_summarization_provider_dry_run(self):
        """Test that None is returned in dry-run mode."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            dry_run=True,
        )

        result = orchestration._create_summarization_provider(cfg)

        self.assertIsNone(result)

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_summarization_provider_import_error(self, mock_logger, mock_get_factory):
        """Test that RuntimeError is raised on ImportError."""
        mock_get_factory.side_effect = ImportError("Missing dependency")

        with self.assertRaises(RuntimeError) as context:
            orchestration._create_summarization_provider(self.cfg)

        self.assertIn("dependencies not available", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_no_fallback_wrap_when_policy_absent(self, mock_get_factory):
        """RFC-089 (not in this repository) #5: no wrapping if
        degradation_policy.fallback_provider_on_failure is unset."""
        mock_provider = Mock()
        mock_provider.initialize = Mock()
        mock_get_factory.return_value = Mock(return_value=mock_provider)

        result = orchestration._create_summarization_provider(self.cfg)
        # Returned object IS the primary, not a wrapper.
        from podcast_scraper.summarization.fallback import (
            FallbackAwareSummarizationProvider,
        )

        self.assertIs(result, mock_provider)
        self.assertNotIsInstance(result, FallbackAwareSummarizationProvider)

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_fallback_wraps_when_policy_set(self, mock_get_factory):
        """RFC-089 (not in this repository) #5: wrap with FallbackAwareSummarizationProvider when
        configured."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,
            dry_run=False,
            summary_provider="ollama",
            degradation_policy={"fallback_provider_on_failure": "gemini"},
        )
        mock_provider = Mock()
        mock_provider.initialize = Mock()
        mock_get_factory.return_value = Mock(return_value=mock_provider)

        result = orchestration._create_summarization_provider(cfg)
        from podcast_scraper.summarization.fallback import (
            FallbackAwareSummarizationProvider,
        )

        self.assertIsInstance(result, FallbackAwareSummarizationProvider)


@pytest.mark.unit
class TestCreateAllProviders(unittest.TestCase):
    """Tests for _create_all_providers helper function."""

    @patch("podcast_scraper.workflow.orchestration._create_summarization_provider")
    @patch("podcast_scraper.workflow.orchestration._create_speaker_detector")
    @patch("podcast_scraper.workflow.orchestration._create_transcription_provider")
    def test_create_all_providers_all_enabled(
        self, mock_create_trans, mock_create_speaker, mock_create_summary
    ):
        """Test creating all providers when all are enabled."""
        mock_trans = Mock()
        mock_speaker = Mock()
        mock_summary = Mock()
        mock_create_trans.return_value = mock_trans
        mock_create_speaker.return_value = mock_speaker
        mock_create_summary.return_value = mock_summary

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=True,
            auto_speakers=True,
            generate_summaries=True,
            generate_metadata=True,
            dry_run=False,
        )

        trans, speaker, summary = orchestration._create_all_providers(cfg)

        self.assertEqual(trans, mock_trans)
        self.assertEqual(speaker, mock_speaker)
        self.assertEqual(summary, mock_summary)

    @patch("podcast_scraper.workflow.orchestration._create_summarization_provider")
    @patch("podcast_scraper.workflow.orchestration._create_speaker_detector")
    @patch("podcast_scraper.workflow.orchestration._create_transcription_provider")
    def test_create_all_providers_all_disabled(
        self, mock_create_trans, mock_create_speaker, mock_create_summary
    ):
        """Test creating all providers when all are disabled."""
        mock_create_trans.return_value = None
        mock_create_speaker.return_value = None
        mock_create_summary.return_value = None

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=False,
            auto_speakers=False,
            generate_summaries=False,
        )

        trans, speaker, summary = orchestration._create_all_providers(cfg)

        self.assertIsNone(trans)
        self.assertIsNone(speaker)
        self.assertIsNone(summary)


@pytest.mark.unit
class TestSetupJsonlEmitter(unittest.TestCase):
    """Tests for _setup_jsonl_emitter helper function."""

    def setUp(self):
        """Set up test fixtures."""
        from podcast_scraper.workflow import metrics

        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            jsonl_metrics_enabled=True,
            run_id="test-run",
        )
        self.pipeline_metrics = metrics.Metrics()
        self.output_dir = "/tmp/test_output"

    def test_setup_jsonl_emitter_disabled(self):
        """Test that None is returned when JSONL metrics are disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            jsonl_metrics_enabled=False,
        )

        result = orchestration._setup_jsonl_emitter(cfg, self.output_dir, self.pipeline_metrics)

        self.assertIsNone(result)

    @patch("podcast_scraper.workflow.jsonl_emitter.JSONLEmitter")
    def test_setup_jsonl_emitter_enabled(self, mock_emitter_class):
        """Test JSONL emitter setup when enabled."""
        mock_emitter = Mock()
        mock_emitter.__enter__ = Mock(return_value=mock_emitter)
        mock_emitter_class.return_value = mock_emitter

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            jsonl_metrics_enabled=True,
        )

        result = orchestration._setup_jsonl_emitter(cfg, self.output_dir, self.pipeline_metrics)

        self.assertEqual(result, mock_emitter)
        mock_emitter.__enter__.assert_called_once()
        mock_emitter.emit_run_started.assert_called_once()

    @patch("podcast_scraper.workflow.jsonl_emitter.JSONLEmitter")
    def test_setup_jsonl_emitter_custom_path(self, mock_emitter_class):
        """Test JSONL emitter setup with custom path."""
        mock_emitter = Mock()
        mock_emitter.__enter__ = Mock(return_value=mock_emitter)
        mock_emitter_class.return_value = mock_emitter

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            jsonl_metrics_enabled=True,
            jsonl_metrics_path="/custom/path.jsonl",
            run_id="test-run",
        )

        result = orchestration._setup_jsonl_emitter(cfg, self.output_dir, self.pipeline_metrics)

        self.assertEqual(result, mock_emitter)
        mock_emitter_class.assert_called_once_with(
            self.pipeline_metrics,
            "/custom/path.jsonl",
            echo_stdout=cfg.jsonl_metrics_echo_stdout,
        )


@pytest.mark.unit
class TestSetupLoggingAndDevices(unittest.TestCase):
    """Tests for _setup_logging_and_devices helper function."""

    def setUp(self):
        """Set up test fixtures."""
        from podcast_scraper.workflow import metrics

        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcription_device="cpu",
            summary_device="cpu",
            generate_summaries=True,  # Required for summarization device to be recorded
            generate_metadata=True,  # Required when generate_summaries=True
        )
        self.pipeline_metrics = metrics.Metrics()

    @patch("podcast_scraper.workflow.orchestration._log_effective_parallelism")
    @patch("podcast_scraper.workflow.orchestration._log_provider_ownership")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_setup_logging_and_devices_with_providers(
        self, mock_logger, mock_log_ownership, mock_log_parallelism
    ):
        """Test setup logging with all providers."""
        mock_transcription = Mock()
        mock_transcription._detect_whisper_device = Mock(return_value="cpu")
        mock_speaker = Mock()
        mock_summary = Mock()
        mock_summary._map_model = Mock()
        mock_summary._map_model.device = "cpu"

        orchestration._setup_logging_and_devices(
            self.cfg,
            mock_transcription,
            mock_speaker,
            mock_summary,
            self.pipeline_metrics,
        )

        mock_log_parallelism.assert_called_once()
        mock_log_ownership.assert_called_once()
        # Verify that devices were recorded (single string values, not lists)
        self.assertEqual(self.pipeline_metrics.transcription_device, "cpu")
        self.assertEqual(self.pipeline_metrics.summarization_device, "cpu")

    @patch("podcast_scraper.workflow.orchestration._log_effective_parallelism")
    @patch("podcast_scraper.workflow.orchestration._log_provider_ownership")
    def test_setup_logging_and_devices_without_providers(
        self, mock_log_ownership, mock_log_parallelism
    ):
        """Test setup logging without providers."""
        orchestration._setup_logging_and_devices(self.cfg, None, None, None, self.pipeline_metrics)

        mock_log_parallelism.assert_called_once()
        mock_log_ownership.assert_called_once()


@pytest.mark.unit
class TestCreateRunManifest(unittest.TestCase):
    """Tests for _create_run_manifest helper function."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
        )
        self.output_dir = "/tmp/test_output"

    def test_create_run_manifest_dry_run(self):
        """Test that None is returned in dry-run mode."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=True,
            run_id="test-run",
        )

        result = orchestration._create_run_manifest(cfg, self.output_dir)

        self.assertIsNone(result)

    @patch("podcast_scraper.workflow.run_manifest.create_run_manifest")
    @patch("podcast_scraper.workflow.orchestration.logger")
    @patch("os.path.join")
    @patch("builtins.open", create=True)
    def test_create_run_manifest_success(
        self, mock_open, mock_join, mock_logger, mock_create_manifest
    ):
        """Test successful run manifest creation."""
        mock_manifest = Mock()
        mock_manifest.save_to_file = Mock()
        mock_create_manifest.return_value = mock_manifest
        mock_join.return_value = "/tmp/test_output/run_manifest.json"

        result = orchestration._create_run_manifest(self.cfg, self.output_dir)

        self.assertEqual(result, mock_manifest)
        mock_create_manifest.assert_called_once()
        mock_manifest.save_to_file.assert_called_once()

    @patch("podcast_scraper.workflow.run_manifest.create_run_manifest")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_create_run_manifest_handles_exception(self, mock_logger, mock_create_manifest):
        """Test that exception during manifest creation is handled."""
        mock_create_manifest.side_effect = RuntimeError("Manifest creation failed")

        result = orchestration._create_run_manifest(self.cfg, self.output_dir)

        self.assertIsNone(result)
        mock_logger.warning.assert_called()


@pytest.mark.unit
class TestFetchAndPrepareEpisodes(unittest.TestCase):
    """Tests for _fetch_and_prepare_episodes helper function."""

    def setUp(self):
        """Set up test fixtures."""
        from podcast_scraper.workflow import metrics

        self.cfg = config.Config(rss_url="https://example.com/feed.xml")
        self.pipeline_metrics = metrics.Metrics()

    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.prepare_episodes_from_feed"  # noqa: E501
    )
    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.extract_feed_metadata_for_generation"  # noqa: E501
    )
    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.fetch_and_parse_feed"  # noqa: E501
    )
    @patch("podcast_scraper.workflow.orchestration.time.time")
    def test_fetch_and_prepare_episodes_success(
        self, mock_time, mock_fetch, mock_extract_metadata, mock_prepare
    ):
        """Test successful fetch and prepare episodes."""
        mock_feed = Mock()
        mock_rss_bytes = b"<rss>...</rss>"
        mock_feed_metadata = Mock()
        mock_episodes = [Mock(), Mock()]
        mock_episodes[0].idx = 1
        mock_episodes[0].title = "Episode 1"
        mock_episodes[0].item = None
        mock_episodes[1].idx = 2
        mock_episodes[1].title = "Episode 2"
        mock_episodes[1].item = None

        mock_fetch.return_value = (mock_feed, mock_rss_bytes)
        mock_extract_metadata.return_value = mock_feed_metadata
        mock_prepare.return_value = mock_episodes
        mock_time.side_effect = [
            0.0,
            1.0,
            1.0,
            2.0,
        ]  # scraping_start, scraping_end, parsing_start, parsing_end

        feed, rss_bytes, feed_metadata, episodes = orchestration._fetch_and_prepare_episodes(
            self.cfg, self.pipeline_metrics
        )

        self.assertEqual(feed, mock_feed)
        self.assertEqual(rss_bytes, mock_rss_bytes)
        self.assertEqual(feed_metadata, mock_feed_metadata)
        self.assertEqual(episodes, mock_episodes)
        self.assertEqual(self.pipeline_metrics.episodes_scraped_total, 2)

    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.prepare_episodes_from_feed"  # noqa: E501
    )
    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.extract_feed_metadata_for_generation"  # noqa: E501
    )
    @patch(
        "podcast_scraper.workflow.orchestration.wf_stages.scraping.fetch_and_parse_feed"  # noqa: E501
    )
    @patch("podcast_scraper.workflow.orchestration.time.time")
    @patch("podcast_scraper.workflow.metadata_generation.generate_episode_id")
    def test_fetch_and_prepare_episodes_initializes_statuses(
        self, mock_generate_id, mock_time, mock_fetch, mock_extract_metadata, mock_prepare
    ):
        """Test that episode statuses are initialized."""
        import xml.etree.ElementTree as ET

        mock_feed = Mock()
        mock_rss_bytes = b"<rss>...</rss>"
        mock_feed_metadata = Mock()
        item = ET.Element("item")
        ET.SubElement(item, "guid").text = "ep1"
        episode = Mock()
        episode.idx = 1
        episode.title = "Episode 1"
        episode.item = item
        episode.number = None

        mock_fetch.return_value = (mock_feed, mock_rss_bytes)
        mock_extract_metadata.return_value = mock_feed_metadata
        mock_prepare.return_value = [episode]
        mock_generate_id.return_value = "episode-id-1"
        mock_time.side_effect = [0.0, 1.0, 1.0, 2.0]

        orchestration._fetch_and_prepare_episodes(self.cfg, self.pipeline_metrics)

        # Verify episode status and metrics were initialized
        # episode_statuses is a list of EpisodeStatus objects
        episode_ids = [status.episode_id for status in self.pipeline_metrics.episode_statuses]
        self.assertIn("episode-id-1", episode_ids)


@pytest.mark.unit
class TestCleanupProviders(unittest.TestCase):
    """Tests for _cleanup_providers helper function."""

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_cleanup_providers_with_transcription_provider(self, mock_logger):
        """Test cleanup with transcription provider."""
        mock_provider = Mock()
        mock_provider.cleanup = Mock()
        mock_resources = Mock()
        mock_resources.transcription_provider = mock_provider

        orchestration._cleanup_providers(mock_resources, None)

        mock_provider.cleanup.assert_called_once()
        mock_logger.debug.assert_called()

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_cleanup_providers_with_summary_provider(self, mock_logger):
        """Test cleanup with summary provider."""
        mock_provider = Mock()
        mock_provider.cleanup = Mock()

        orchestration._cleanup_providers(None, mock_provider)

        mock_provider.cleanup.assert_called_once()
        mock_logger.debug.assert_called()

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_cleanup_providers_handles_exception(self, mock_logger):
        """Test that exceptions during cleanup are handled."""
        mock_provider = Mock()
        mock_provider.cleanup = Mock(side_effect=RuntimeError("Cleanup failed"))
        mock_resources = Mock()
        mock_resources.transcription_provider = mock_provider

        # Should not raise
        orchestration._cleanup_providers(mock_resources, None)

        mock_logger.warning.assert_called()

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_cleanup_providers_with_preloaded_ml_provider(self, mock_logger):
        """Test cleanup with preloaded ML provider."""
        mock_ml_provider = Mock()
        mock_ml_provider.cleanup = Mock()

        # Patch the global variable
        with patch(
            "podcast_scraper.workflow.orchestration._preloaded_ml_provider", mock_ml_provider
        ):
            orchestration._cleanup_providers(None, None)

            mock_ml_provider.cleanup.assert_called_once()


@pytest.mark.unit
class TestInterimCheckpointManager(unittest.TestCase):
    """Tests for asynchronous interim index checkpoint scheduling."""

    def setUp(self):
        from podcast_scraper.workflow import metrics

        self.pipeline_metrics = metrics.Metrics()
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            vector_search=True,
        )

    def test_the_index_default_is_25_when_unset(self):
        mgr = orchestration._InterimCheckpointManager(self.cfg, "/tmp/out", self.pipeline_metrics)
        self.assertEqual(mgr._index_interval, 25)

    def _run_past_every_interval(self, cfg) -> tuple:
        # No cooldown, and the worker left to finish: the index and cluster requests both land
        # before the first worker reads them.
        with (
            patch.object(orchestration, "_INTERIM_CHECKPOINT_COOLDOWN_SECONDS", 0.0),
            patch("podcast_scraper.search.indexer.maybe_index_corpus") as index,
            patch(
                "podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index"
            ) as themes,
        ):
            mgr = orchestration._InterimCheckpointManager(cfg, "/tmp/out", self.pipeline_metrics)
            mgr.start()
            self.pipeline_metrics.transcripts_downloaded = 250
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not (
                index.called
                and not (mgr._index_thread is not None and mgr._index_thread.is_alive())
            ):
                time.sleep(0.05)
            mgr.stop()
        self.assertTrue(index.called)
        return index, themes

    def test_a_run_past_every_interval_builds_no_themes_before_finalize(self):
        # The themes build of a large corpus needs the memory the nightly chain gives its derive
        # link (ing39 Night B, 2026-12-29: one component of 10,607 topics). In a checkpoint it
        # runs inside the pipeline process, beside the run's models, so a run that crosses the
        # interval indexes and leaves themes to the finalize or the chain's derive link.
        index, themes = self._run_past_every_interval(self.cfg)
        index.assert_called_with("/tmp/out", self.cfg)
        themes.assert_not_called()
        self.assertEqual(self.pipeline_metrics.interim_topic_cluster_checkpoint_attempts, 0)

    def test_the_cluster_setting_no_longer_starts_a_themes_build(self):
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            vector_search=True,
            interim_index_checkpoint_every_episodes=1,
            interim_topic_cluster_checkpoint_every_episodes=1,
        )
        _, themes = self._run_past_every_interval(cfg)
        themes.assert_not_called()

    def test_zero_disables_checkpoints(self):
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            vector_search=True,
            interim_index_checkpoint_every_episodes=0,
        )
        mgr = orchestration._InterimCheckpointManager(cfg, "/tmp/out", self.pipeline_metrics)
        self.assertFalse(mgr.is_enabled())

    @patch.object(orchestration._InterimCheckpointManager, "_enqueue_index")
    def test_cadence_triggers_at_threshold_boundaries(self, mock_enqueue):
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            vector_search=True,
            interim_index_checkpoint_every_episodes=2,
        )
        mgr = orchestration._InterimCheckpointManager(cfg, "/tmp/out", self.pipeline_metrics)
        mgr._maybe_schedule_for_success_count(1)
        mock_enqueue.assert_not_called()
        mgr._maybe_schedule_for_success_count(2)
        mgr._maybe_schedule_for_success_count(3)
        mgr._maybe_schedule_for_success_count(4)
        self.assertEqual(mock_enqueue.call_count, 2)

    def test_enqueue_coalesces_when_index_worker_running(self):
        mgr = orchestration._InterimCheckpointManager(self.cfg, "/tmp/out", self.pipeline_metrics)
        running_thread = Mock()
        running_thread.is_alive.return_value = True
        mgr._index_thread = running_thread

        mgr._enqueue_index()

        self.assertTrue(mgr._index_pending)

    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    def test_index_worker_indexes(self, mock_maybe_index):
        mgr = orchestration._InterimCheckpointManager(self.cfg, "/tmp/out", self.pipeline_metrics)
        mgr._run_index_worker()

        mock_maybe_index.assert_called_once_with("/tmp/out", self.cfg)
        self.assertEqual(self.pipeline_metrics.interim_index_checkpoint_attempts, 1)
        self.assertEqual(self.pipeline_metrics.interim_index_checkpoint_success, 1)

    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    def test_index_failure_is_best_effort(self, mock_maybe_index):
        mock_maybe_index.side_effect = RuntimeError("index fail")
        mgr = orchestration._InterimCheckpointManager(self.cfg, "/tmp/out", self.pipeline_metrics)
        mgr._run_index_worker()

        self.assertEqual(self.pipeline_metrics.interim_index_checkpoint_attempts, 1)
        self.assertEqual(self.pipeline_metrics.interim_index_checkpoint_failures, 1)

    def _coalesced_during_a_worker(self, cooldown: float) -> list:
        """Start the real watcher, hold the first index open, ask again meanwhile, release it, and
        return the start time of every index run once the manager is idle."""
        release = threading.Event()
        started: list = []

        def index(*_a, **_k):
            started.append(time.monotonic())
            if len(started) == 1:
                release.wait(10.0)

        with (
            patch.object(orchestration, "_INTERIM_CHECKPOINT_COOLDOWN_SECONDS", cooldown),
            patch("podcast_scraper.search.indexer.maybe_index_corpus", side_effect=index),
        ):
            mgr = orchestration._InterimCheckpointManager(
                self.cfg, "/tmp/out", self.pipeline_metrics
            )
            mgr.start()
            self.pipeline_metrics.transcripts_downloaded = 25
            deadline = time.monotonic() + 10.0
            while not started and time.monotonic() < deadline:
                time.sleep(0.02)
            mgr._enqueue_index()
            self.assertTrue(mgr._index_pending)
            release.set()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and (
                len(started) < 2
                or mgr._index_pending
                or (mgr._index_thread is not None and mgr._index_thread.is_alive())
            ):
                time.sleep(0.02)
            time.sleep(1.5)
            mgr.stop()
        return started

    def test_a_request_coalesced_during_a_worker_runs_once_after_it(self):
        started = self._coalesced_during_a_worker(cooldown=0.0)
        self.assertEqual(len(started), 2)

    def test_the_coalesced_run_waits_out_the_cooldown(self):
        started = self._coalesced_during_a_worker(cooldown=1.0)
        self.assertEqual(len(started), 2)
        self.assertGreaterEqual(started[1] - started[0], 1.0)


@pytest.mark.unit
class TestFinalizePipeline(unittest.TestCase):
    """Tests for _finalize_pipeline helper function."""

    def setUp(self):
        """Set up test fixtures."""
        from podcast_scraper.workflow import metrics

        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
        )
        self.pipeline_metrics = metrics.Metrics()
        self.transcription_resources = Mock()
        self.transcription_resources.temp_dir = "/tmp/test"
        self.output_dir = "/tmp/test_output"
        self.run_suffix = "testrun"
        self.episodes = [Mock()]

    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_finalize_pipeline_basic(
        self, mock_logger, mock_log_results, mock_cleanup, mock_generate_summary
    ):
        """Test basic pipeline finalization."""
        mock_generate_summary.return_value = (5, "Summary text")

        result = orchestration._finalize_pipeline(
            self.cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        self.assertEqual(result, (5, "Summary text"))
        mock_cleanup.assert_called_once()
        mock_log_results.assert_called_once()

    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_finalize_pipeline_saves_metrics(
        self, mock_logger, mock_log_results, mock_cleanup, mock_generate_summary
    ):
        """Test that metrics are saved when configured."""
        mock_generate_summary.return_value = (5, "Summary")

        with patch.object(self.pipeline_metrics, "save_to_file") as mock_save_metrics:
            orchestration._finalize_pipeline(
                self.cfg,
                5,
                self.transcription_resources,
                self.output_dir,
                self.run_suffix,
                self.pipeline_metrics,
                self.episodes,
                None,
                None,
                None,
                None,
            )

            # Should save to default location
            mock_save_metrics.assert_called()

    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    @patch("podcast_scraper.workflow.orchestration.logger")
    @patch("podcast_scraper.workflow.run_index.create_run_index")
    def test_finalize_pipeline_creates_run_index(
        self, mock_create_index, mock_logger, mock_log_results, mock_cleanup, mock_generate_summary
    ):
        """Test that run index is created."""
        mock_index = Mock()
        mock_index.save_to_file = Mock()
        mock_create_index.return_value = mock_index
        mock_generate_summary.return_value = (5, "Summary")

        orchestration._finalize_pipeline(
            self.cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        mock_create_index.assert_called_once()
        mock_index.save_to_file.assert_called_once()
        self.assertFalse(mock_create_index.call_args.kwargs.get("pipeline_append"))

    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    @patch("podcast_scraper.workflow.orchestration.logger")
    @patch("podcast_scraper.workflow.run_index.create_run_index")
    def test_finalize_pipeline_run_index_sets_pipeline_append_when_cfg_append(
        self, mock_create_index, mock_logger, mock_log_results, mock_cleanup, mock_generate_summary
    ):
        """GitHub #444: create_run_index receives pipeline_append when cfg.append is True."""
        mock_index = Mock()
        mock_index.save_to_file = Mock()
        mock_create_index.return_value = mock_index
        mock_generate_summary.return_value = (5, "Summary")

        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
            append=True,
        )

        orchestration._finalize_pipeline(
            cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        mock_create_index.assert_called_once()
        self.assertTrue(mock_create_index.call_args.kwargs.get("pipeline_append"))

    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_finalize_pipeline_dry_run_skips_index(
        self, mock_logger, mock_log_results, mock_cleanup, mock_generate_summary
    ):
        """Test that run index is skipped in dry-run mode."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=True,
            run_id="test-run",
        )
        mock_generate_summary.return_value = (5, "Summary")

        with patch("podcast_scraper.workflow.run_index.create_run_index") as mock_create_index:
            orchestration._finalize_pipeline(
                cfg,
                5,
                self.transcription_resources,
                self.output_dir,
                self.run_suffix,
                self.pipeline_metrics,
                self.episodes,
                None,
                None,
                None,
                None,
            )

            mock_create_index.assert_not_called()

    @patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index")
    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    def test_finalize_pipeline_runs_topic_clusters_after_index(
        self,
        _mock_log_results,
        _mock_cleanup,
        mock_generate_summary,
        mock_maybe_index_corpus,
        mock_topic_clusters,
    ):
        """Vector-search finalize runs topic-cluster build after indexing."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
            vector_search=True,
        )
        mock_generate_summary.return_value = (5, "Summary")

        orchestration._finalize_pipeline(
            cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        # RFC-118: the backbone delta scopes the index call; an empty corpus dir yields
        # an empty changed set (not None — the delta computed successfully).
        mock_maybe_index_corpus.assert_called_once_with(
            self.output_dir, cfg, backbone_changed_relpaths=[]
        )
        # The threshold kwarg flows from cfg.topic_cluster_threshold (#991); the delta
        # rides along so the cluster build can skip on an empty delta (RFC-118).
        mock_topic_clusters.assert_called_once_with(
            self.output_dir,
            self.pipeline_metrics,
            threshold=cfg.topic_cluster_threshold,
            delta=ANY,
        )

    @patch("podcast_scraper.corpus_delta.write_fingerprint_manifest")
    @patch("podcast_scraper.workflow.orchestration._compute_corpus_delta_safe")
    @patch("podcast_scraper.stage_hooks.corpus_indexed")
    @patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index")
    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    def test_a_single_feed_finalize_fires_corpus_indexed_only_after_a_completed_index(
        self,
        _mock_log_results,
        _mock_cleanup,
        mock_generate_summary,
        mock_maybe_index_corpus,
        _mock_topic_clusters,
        mock_corpus_indexed,
        mock_delta,
        _mock_manifest,
    ):
        """As the multi-feed batch does: the owners' index derivations (groupings) and the
        projections run after a single-feed run's index too; never after a failed index, nor
        when the run changed nothing (Common's insight-clusters rebuild costs 840 s a call)."""
        changed = MagicMock(is_empty=False)
        changed.changed_metadata_relpaths.return_value = ["a.metadata.json"]
        unchanged = MagicMock(is_empty=True)
        unchanged.changed_metadata_relpaths.return_value = []
        mock_delta.return_value = changed
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
            vector_search=True,
        )
        mock_generate_summary.return_value = (5, "Summary")
        args = (
            cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )
        mock_maybe_index_corpus.return_value = False
        orchestration._finalize_pipeline(*args)
        mock_corpus_indexed.assert_not_called()
        mock_maybe_index_corpus.return_value = True
        mock_delta.return_value = unchanged
        orchestration._finalize_pipeline(*args)
        mock_corpus_indexed.assert_not_called()
        mock_delta.return_value = changed
        orchestration._finalize_pipeline(*args)
        mock_corpus_indexed.assert_called_once_with(Path(self.output_dir))
        # A delta that could not be computed is not known to be empty.
        mock_delta.return_value = None
        orchestration._finalize_pipeline(*args)
        self.assertEqual(mock_corpus_indexed.call_count, 2)

    @patch("podcast_scraper.corpus_delta.write_fingerprint_manifest")
    @patch("podcast_scraper.workflow.orchestration._compute_corpus_delta_safe")
    @patch("podcast_scraper.stage_hooks.corpus_indexed")
    @patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index")
    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    def test_a_single_feed_finalize_advances_the_manifest_only_after_a_completed_index(
        self,
        _mock_log_results,
        _mock_cleanup,
        mock_generate_summary,
        mock_maybe_index_corpus,
        _mock_topic_clusters,
        _mock_corpus_indexed,
        mock_delta,
        mock_manifest,
    ):
        """As the multi-feed batch does (corpus_operations.py, ``index_ok`` and ``clusters_ok``):
        after a failed index the fingerprints stay where they were, so the next run sees the
        episodes as changed and re-derives. Advancing them made the next run's delta empty, and
        its themes skip-gate and its ``corpus_indexed`` skip kept a stale output (RFC-145 §2). A
        run that asks for no index (``skip_auto_vector_index``) still advances: nothing it would
        derive from an index can be stale."""
        changed = MagicMock(is_empty=False, fingerprints={"a": "1"})
        changed.changed_metadata_relpaths.return_value = ["a.metadata.json"]
        mock_delta.return_value = changed
        mock_generate_summary.return_value = (5, "Summary")

        def finalize(skip_auto_vector_index: bool = False) -> None:
            fields: Dict[str, Any] = {
                "rss_url": "https://example.com/feed.xml",
                "dry_run": False,
                "run_id": "test-run",
                "vector_search": True,
                "skip_auto_vector_index": skip_auto_vector_index,
            }
            cfg = config.Config(**fields)
            orchestration._finalize_pipeline(
                cfg,
                5,
                self.transcription_resources,
                self.output_dir,
                self.run_suffix,
                self.pipeline_metrics,
                self.episodes,
                None,
                None,
                None,
                None,
            )

        mock_maybe_index_corpus.return_value = False
        finalize()
        mock_manifest.assert_not_called()
        mock_maybe_index_corpus.return_value = True
        finalize()
        mock_manifest.assert_called_once_with(Path(self.output_dir), {"a": "1"})
        mock_maybe_index_corpus.return_value = False
        finalize(skip_auto_vector_index=True)
        self.assertEqual(mock_manifest.call_count, 2)

    @patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index")
    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    def test_finalize_pipeline_leaves_topic_clusters_to_the_multi_feed_batch(
        self,
        _mock_log_results,
        _mock_cleanup,
        mock_generate_summary,
        _mock_maybe_index_corpus,
        mock_topic_clusters,
    ):
        """One feed of a multi-feed batch: the batch finalize builds index AND clusters at the
        corpus parent, so the per-feed run must not look for an index in its run directory."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
            vector_search=True,
            skip_auto_vector_index=True,
        )
        mock_generate_summary.return_value = (5, "Summary")

        orchestration._finalize_pipeline(
            cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        mock_topic_clusters.assert_not_called()

    @patch("podcast_scraper.workflow.orchestration._finalize_enrich_edges")
    @patch("podcast_scraper.workflow.orchestration._maybe_build_topic_clusters_after_index")
    @patch("podcast_scraper.search.indexer.maybe_index_corpus")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.generate_pipeline_summary")
    @patch("podcast_scraper.workflow.orchestration.wf_helpers.cleanup_pipeline")
    @patch("podcast_scraper.workflow.orchestration._log_episode_results")
    def test_finalize_pipeline_skips_topic_clusters_when_vector_search_disabled(
        self,
        _mock_log_results,
        _mock_cleanup,
        mock_generate_summary,
        mock_maybe_index_corpus,
        mock_topic_clusters,
        mock_finalize_enrich_edges,
    ):
        """Vector-search disabled skips indexing, topic-cluster build, and enrich-edges."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            dry_run=False,
            run_id="test-run",
            vector_search=False,
        )
        mock_generate_summary.return_value = (5, "Summary")

        orchestration._finalize_pipeline(
            cfg,
            5,
            self.transcription_resources,
            self.output_dir,
            self.run_suffix,
            self.pipeline_metrics,
            self.episodes,
            None,
            None,
            None,
            None,
        )

        mock_maybe_index_corpus.assert_not_called()
        mock_topic_clusters.assert_not_called()
        mock_finalize_enrich_edges.assert_not_called()


@pytest.mark.unit
class TestOrchestrationErrorHandling(unittest.TestCase):
    """Tests for error handling in orchestration functions."""

    def setUp(self):
        """Set up test fixtures."""
        self.cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=True,
            auto_speakers=True,
            generate_summaries=True,
            generate_metadata=True,
        )

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_transcription_provider_initialization_error(self, mock_get_factory):
        """Test that transcription provider initialization errors are raised."""
        mock_provider = Mock()
        mock_provider.initialize.side_effect = Exception("Initialization failed")
        mock_factory = Mock(return_value=mock_provider)
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_transcription_provider(self.cfg)

        self.assertIn("Initialization failed", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_speaker_detector_initialization_error(self, mock_get_factory):
        """Test that speaker detector initialization errors are raised."""
        mock_detector = Mock()
        mock_detector.initialize.side_effect = Exception("Initialization failed")
        mock_factory = Mock(return_value=mock_detector)
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_speaker_detector(self.cfg)

        self.assertIn("Initialization failed", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_summarization_provider_initialization_error(self, mock_get_factory):
        """Test that summarization provider initialization errors are raised."""
        mock_provider = Mock()
        mock_provider.initialize.side_effect = Exception("Initialization failed")
        mock_factory = Mock(return_value=mock_provider)
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_summarization_provider(self.cfg)

        self.assertIn("Initialization failed", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_transcription_provider_factory_error(self, mock_get_factory):
        """Test that transcription provider factory errors are raised."""
        mock_factory = Mock(side_effect=Exception("Factory error"))
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_transcription_provider(self.cfg)

        self.assertIn("Factory error", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_speaker_detector_factory_error(self, mock_get_factory):
        """Test that speaker detector factory errors are raised."""
        mock_factory = Mock(side_effect=Exception("Factory error"))
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_speaker_detector(self.cfg)

        self.assertIn("Factory error", str(context.exception))

    @patch("podcast_scraper.workflow.orchestration._get_factory_function")
    def test_create_summarization_provider_factory_error(self, mock_get_factory):
        """Test that summarization provider factory errors are raised."""
        mock_factory = Mock(side_effect=Exception("Factory error"))
        mock_get_factory.return_value = mock_factory

        with self.assertRaises(Exception) as context:
            orchestration._create_summarization_provider(self.cfg)

        self.assertIn("Factory error", str(context.exception))

    def test_create_transcription_provider_disabled(self):
        """Test that transcription provider returns None when disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=False,
        )

        provider = orchestration._create_transcription_provider(cfg)

        self.assertIsNone(provider)

    def test_create_transcription_provider_dry_run(self):
        """Test that transcription provider returns None in dry run."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            transcribe_missing=True,
            dry_run=True,
        )

        provider = orchestration._create_transcription_provider(cfg)

        self.assertIsNone(provider)

    def test_create_speaker_detector_disabled(self):
        """Test that speaker detector returns None when disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            auto_speakers=False,
        )

        detector = orchestration._create_speaker_detector(cfg)

        self.assertIsNone(detector)

    def test_create_speaker_detector_dry_run(self):
        """Test that speaker detector returns None in dry run."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            auto_speakers=True,
            dry_run=True,
        )

        detector = orchestration._create_speaker_detector(cfg)

        self.assertIsNone(detector)

    def test_create_summarization_provider_disabled(self):
        """Test that summarization provider returns None when disabled."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=False,
        )

        provider = orchestration._create_summarization_provider(cfg)

        self.assertIsNone(provider)

    def test_create_summarization_provider_dry_run(self):
        """Test that summarization provider returns None in dry run."""
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            generate_summaries=True,
            generate_metadata=True,  # Required when generate_summaries=True
            dry_run=True,
        )

        provider = orchestration._create_summarization_provider(cfg)

        self.assertIsNone(provider)


@pytest.mark.unit
class TestFinalizeEmitAndSave(unittest.TestCase):
    """Cover JSONL / metrics finalize paths (orchestration hardening)."""

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_emit_run_finished_failure_logged(self, mock_logger):
        emitter = Mock()
        emitter.emit_run_finished = Mock(side_effect=RuntimeError("emit fail"))
        emitter.__exit__ = Mock(return_value=False)
        metrics = Mock()
        metrics.save_to_file = Mock()
        written = orchestration._finalize_emit_and_save(emitter, metrics, None)
        self.assertIsNone(written)
        mock_logger.warning.assert_called()
        emitter.__exit__.assert_called_once()

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_save_metrics_failure_logged(self, mock_logger):
        metrics = Mock()
        metrics.save_to_file = Mock(side_effect=OSError("disk full"))
        written = orchestration._finalize_emit_and_save(None, metrics, "/tmp/m.json")
        self.assertIsNone(written)
        mock_logger.warning.assert_called()

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_jsonl_exit_failure_logged(self, mock_logger):
        emitter = Mock()
        emitter.emit_run_finished = Mock()
        emitter.__exit__ = Mock(side_effect=RuntimeError("close fail"))
        metrics = Mock()
        metrics.save_to_file = Mock()
        written = orchestration._finalize_emit_and_save(emitter, metrics, "/tmp/m.json")
        self.assertIsNotNone(written)
        mock_logger.warning.assert_called()


@pytest.mark.unit
class TestResolveLogFilePath(unittest.TestCase):
    """resolve_log_file_path joins relative paths to output_dir."""

    def test_none_log_file(self):
        self.assertIsNone(orchestration.resolve_log_file_path(None, "/tmp/out"))

    def test_empty_log_file(self):
        self.assertEqual(orchestration.resolve_log_file_path("", "/tmp/out"), "")

    def test_absolute_unchanged(self):
        self.assertEqual(
            orchestration.resolve_log_file_path("/var/log/p.log", "/tmp/out"),
            "/var/log/p.log",
        )

    def test_relative_joins_output_dir(self):
        self.assertEqual(
            orchestration.resolve_log_file_path("pipeline.log", "/tmp/corpus"),
            os.path.normpath("/tmp/corpus/pipeline.log"),
        )

    def test_no_output_dir_unchanged(self):
        self.assertEqual(
            orchestration.resolve_log_file_path("pipeline.log", None),
            "pipeline.log",
        )

    def test_empty_output_dir_unchanged(self):
        self.assertEqual(
            orchestration.resolve_log_file_path("pipeline.log", "   "),
            "pipeline.log",
        )


@pytest.mark.unit
class TestCleanupProvidersPreloadedErrors(unittest.TestCase):
    """Preloaded ML cleanup exception uses format_exception path."""

    @patch("podcast_scraper.workflow.orchestration.logger")
    def test_preloaded_ml_cleanup_exception_warns(self, mock_logger):
        mock_ml = Mock()
        mock_ml.cleanup = Mock(side_effect=RuntimeError("unload failed"))
        with patch(
            "podcast_scraper.workflow.orchestration._preloaded_ml_provider",
            mock_ml,
        ):
            orchestration._cleanup_providers(None, None)
        mock_ml.cleanup.assert_called_once()
        mock_logger.warning.assert_called()


@pytest.mark.unit
class TestCostIncidentHelpers(unittest.TestCase):
    """Soft-cap incident path helpers (#804)."""

    def test_incident_log_path_explicit_cfg(self):
        cfg = config.Config(
            rss_url="https://example.com/feed.xml",
            incident_log_path="/tmp/custom_incidents.jsonl",
            openai_api_key="sk-test",
        )
        path = orchestration._incident_log_path_for_run(cfg, "/var/output/run")
        self.assertEqual(path, "/tmp/custom_incidents.jsonl")

    def test_incident_log_path_defaults_under_output_dir(self):
        cfg = config.Config(rss_url="https://example.com/feed.xml", openai_api_key="sk-test")
        path = orchestration._incident_log_path_for_run(cfg, "/var/output/run_001")
        self.assertTrue(path.endswith("corpus_incidents.jsonl"))
        self.assertIn("run_001", path)

    def test_feed_url_for_cost_incident_delegates(self):
        cfg = config.Config(rss_url="https://cfg.example/feed.xml", openai_api_key="sk-test")
        feed = type("Feed", (), {"link": "https://feed.example/rss.xml"})()
        url = orchestration._feed_url_for_cost_incident(feed, cfg)
        self.assertEqual(url, "https://feed.example/rss.xml")


def test_run_pipeline_missing_rss_url_fails_fast_before_processing(tmp_path) -> None:
    """#1454: a cfg with neither `rss_url` nor `rss_urls` must be rejected at the run_pipeline
    entry, BEFORE any processing — not reach `fetch_and_parse_feed` deep in the run and surface via
    the CLI catch-all as a generic "Unexpected failure".

    Genuine guard (not just "does it raise ValueError" — the deeper fetch raises the SAME message,
    so that would pass without the fix): patch the scraping stage to blow up, and assert the entry
    guard raises BEFORE it is ever reached. Without the fix, run_pipeline gets to the patched stage
    and raises RuntimeError instead — failing this test.
    """
    from podcast_scraper.workflow.stages import scraping

    cfg = config.Config(output_dir=str(tmp_path))  # no rss / rss_urls
    with patch.object(
        scraping, "fetch_and_parse_feed", side_effect=RuntimeError("REACHED_SCRAPING_STAGE")
    ) as mock_fetch:
        with pytest.raises(ValueError, match="RSS URL is required"):
            orchestration.run_pipeline(cfg)
        mock_fetch.assert_not_called()  # the entry guard fired before any processing
