#!/usr/bin/env python3
"""Tests for metrics collection functionality.

These tests verify the Metrics class that tracks pipeline performance
and execution statistics.
"""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

# Allow importing the package when tests run from within the package directory.
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJECT_ROOT = os.path.dirname(PACKAGE_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pytest

from podcast_scraper.workflow import metrics

pytestmark = [pytest.mark.unit, pytest.mark.module_workflow]


class TestMetricsInitialization(unittest.TestCase):
    """Test Metrics class initialization."""

    def test_default_values(self):
        """Test that all fields are initialized with correct default values."""
        m = metrics.Metrics()
        self.assertEqual(m.run_duration_seconds, 0.0)
        self.assertEqual(m.episodes_scraped_total, 0)
        self.assertEqual(m.episodes_skipped_total, 0)
        self.assertEqual(m.errors_total, 0)
        self.assertEqual(m.bytes_downloaded_total, 0)
        self.assertEqual(m.transcripts_downloaded, 0)
        self.assertEqual(m.transcripts_transcribed, 0)
        self.assertEqual(m.episodes_summarized, 0)
        self.assertEqual(m.metadata_files_generated, 0)
        self.assertEqual(m.time_scraping, 0.0)
        self.assertEqual(m.time_parsing, 0.0)
        self.assertEqual(m.time_normalizing, 0.0)
        self.assertEqual(m.time_writing_storage, 0.0)
        self.assertEqual(m.download_media_time_by_episode, {})
        self.assertEqual(m.transcribe_time_by_episode, {})
        self.assertEqual(m.extract_names_time_by_episode, {})
        self.assertEqual(m.summarize_time_by_episode, {})
        self.assertEqual(m.cleaning_time_by_episode, {})
        self.assertEqual(m.vector_index_seconds, 0.0)
        self.assertEqual(m.interim_index_checkpoint_attempts, 0)
        self.assertEqual(m.interim_index_checkpoint_success, 0)
        self.assertEqual(m.interim_index_checkpoint_failures, 0)
        self.assertEqual(m.interim_topic_cluster_checkpoint_attempts, 0)
        self.assertEqual(m.interim_topic_cluster_checkpoint_success, 0)
        self.assertEqual(m.interim_topic_cluster_checkpoint_failures, 0)

    def test_start_time_initialized(self):
        """Test that _start_time is initialized."""
        m = metrics.Metrics()
        self.assertIsNotNone(m._start_time)
        self.assertIsInstance(m._start_time, float)
        self.assertGreater(m._start_time, 0)


class TestRecordStage(unittest.TestCase):
    """Test record_stage method."""

    def test_record_scraping_stage(self):
        """Test recording scraping stage time."""
        m = metrics.Metrics()
        m.record_stage("scraping", 1.5)
        self.assertEqual(m.time_scraping, 1.5)
        m.record_stage("scraping", 2.0)
        self.assertEqual(m.time_scraping, 3.5)

    def test_record_parsing_stage(self):
        """Test recording parsing stage time."""
        m = metrics.Metrics()
        m.record_stage("parsing", 0.5)
        self.assertEqual(m.time_parsing, 0.5)
        m.record_stage("parsing", 1.0)
        self.assertEqual(m.time_parsing, 1.5)

    def test_record_normalizing_stage(self):
        """Test recording normalizing stage time."""
        m = metrics.Metrics()
        m.record_stage("normalizing", 2.0)
        self.assertEqual(m.time_normalizing, 2.0)
        m.record_stage("normalizing", 1.5)
        self.assertEqual(m.time_normalizing, 3.5)

    def test_record_writing_storage_stage(self):
        """Test recording writing_storage stage time."""
        m = metrics.Metrics()
        m.record_stage("writing_storage", 0.8)
        self.assertEqual(m.time_writing_storage, 0.8)
        m.record_stage("writing_storage", 0.2)
        self.assertEqual(m.time_writing_storage, 1.0)

    def test_record_invalid_stage(self):
        """Test that invalid stage name is ignored (no error)."""
        m = metrics.Metrics()
        # Should not raise an error
        m.record_stage("invalid_stage", 1.0)
        # All stage times should remain 0
        self.assertEqual(m.time_scraping, 0.0)
        self.assertEqual(m.time_parsing, 0.0)
        self.assertEqual(m.time_normalizing, 0.0)
        self.assertEqual(m.time_writing_storage, 0.0)

    def test_record_stage_accumulates(self):
        """Test that multiple calls to same stage accumulate."""
        m = metrics.Metrics()
        m.record_stage("scraping", 1.0)
        m.record_stage("scraping", 2.0)
        m.record_stage("scraping", 0.5)
        self.assertEqual(m.time_scraping, 3.5)

    def test_record_kg_artifact_stats(self):
        """KG node counts and extraction-mode tallies from one payload."""
        m = metrics.Metrics()
        payload = {
            "extraction": {"model_version": "provider:gpt-test"},
            "nodes": [
                {"type": "Episode"},
                {"type": "Topic"},
                {"type": "Entity"},
                {"type": "Entity"},
            ],
        }
        m.record_kg_artifact_stats(payload)
        self.assertEqual(m.kg_extractions_provider, 1)
        self.assertEqual(m.kg_episode_nodes_total, 1)
        self.assertEqual(m.kg_topic_nodes_total, 1)
        self.assertEqual(m.kg_entity_nodes_total, 2)


class TestRecordDownloadMediaTime(unittest.TestCase):
    """Test record_download_media_time method."""

    def test_record_single_download_time(self):
        """Test recording a single download time."""
        m = metrics.Metrics()
        m.record_download_media_time(1.5, 1)
        self.assertEqual(m.download_media_time_by_episode, {1: 1.5})

    def test_record_multiple_download_times(self):
        """Test recording multiple download times (per episode idx)."""
        m = metrics.Metrics()
        m.record_download_media_time(1.0, 1)
        m.record_download_media_time(2.0, 2)
        m.record_download_media_time(1.5, 3)
        self.assertEqual(m.download_media_time_by_episode, {1: 1.0, 2: 2.0, 3: 1.5})

    def test_record_zero_duration(self):
        """Test recording zero duration."""
        m = metrics.Metrics()
        m.record_download_media_time(0.0, 1)
        self.assertEqual(m.download_media_time_by_episode, {1: 0.0})

    def test_record_download_same_episode_overwrites(self):
        """Later record for same episode idx wins (parallel-safe last-write)."""
        m = metrics.Metrics()
        m.record_download_media_time(40.0, 1)
        m.record_download_media_time(0.0, 1)
        self.assertEqual(m.download_media_time_by_episode, {1: 0.0})


class TestRecordTranscribeTime(unittest.TestCase):
    """Test record_transcribe_time method."""

    def test_record_single_transcribe_time(self):
        """Test recording a single transcription time."""
        m = metrics.Metrics()
        m.record_transcribe_time(5.0, 1)
        self.assertEqual(m.transcribe_time_by_episode, {1: 5.0})

    def test_record_multiple_transcribe_times(self):
        """Test recording multiple transcription times."""
        m = metrics.Metrics()
        m.record_transcribe_time(5.0, 1)
        m.record_transcribe_time(10.0, 2)
        m.record_transcribe_time(7.5, 3)
        self.assertEqual(m.transcribe_time_by_episode, {1: 5.0, 2: 10.0, 3: 7.5})


class TestRecordExtractNamesTime(unittest.TestCase):
    """Test record_extract_names_time method."""

    def test_record_single_extract_names_time(self):
        """Test recording a single name extraction time."""
        m = metrics.Metrics()
        m.record_extract_names_time(0.5, 1)
        self.assertEqual(m.extract_names_time_by_episode, {1: 0.5})

    def test_record_multiple_extract_names_times(self):
        """Test recording multiple name extraction times."""
        m = metrics.Metrics()
        m.record_extract_names_time(0.5, 1)
        m.record_extract_names_time(1.0, 2)
        m.record_extract_names_time(0.75, 3)
        self.assertEqual(m.extract_names_time_by_episode, {1: 0.5, 2: 1.0, 3: 0.75})


class TestRecordSummarizeTime(unittest.TestCase):
    """Test record_summarize_time method."""

    def test_record_single_summarize_time(self):
        """Test recording a single summarization time."""
        m = metrics.Metrics()
        m.record_summarize_time(3.0, 1)
        self.assertEqual(m.summarize_time_by_episode, {1: 3.0})

    def test_record_multiple_summarize_times(self):
        """Test recording multiple summarization times."""
        m = metrics.Metrics()
        m.record_summarize_time(3.0, 1)
        m.record_summarize_time(5.0, 2)
        m.record_summarize_time(4.0, 3)
        self.assertEqual(m.summarize_time_by_episode, {1: 3.0, 2: 5.0, 3: 4.0})


class TestRecordCleaningTime(unittest.TestCase):
    """Test record_cleaning_time."""

    def test_record_cleaning_time(self):
        m = metrics.Metrics()
        m.record_cleaning_time(0.01, 1)
        m.record_cleaning_time(0.05, 2)
        self.assertEqual(m.cleaning_time_by_episode, {1: 0.01, 2: 0.05})


class TestFinish(unittest.TestCase):
    """Test finish method."""

    @patch("podcast_scraper.workflow.metrics.time.time")
    def test_finish_calculates_run_duration(self, mock_time):
        """Test that finish calculates run duration."""
        # Mock start time and end time
        mock_time.return_value = 105.5  # End time
        m = metrics.Metrics()
        # Re-initialize _start_time with start time
        m._start_time = 100.0
        result = m.finish()
        self.assertEqual(result["run_duration_seconds"], 5.5)
        self.assertEqual(m.run_duration_seconds, 5.5)

    @patch("podcast_scraper.workflow.metrics.time.time")
    def test_finish_rounds_duration(self, mock_time):
        """Test that finish rounds duration to 2 decimal places."""
        mock_time.return_value = 105.123456
        m = metrics.Metrics()
        m._start_time = 100.0
        result = m.finish()
        self.assertEqual(result["run_duration_seconds"], 5.12)

    def test_finish_calculates_averages_with_data(self):
        """Test that finish calculates averages when data exists."""
        m = metrics.Metrics()
        m.download_media_time_by_episode = {1: 1.0, 2: 2.0, 3: 3.0}
        m.transcribe_time_by_episode = {1: 5.0, 2: 10.0}
        m.extract_names_time_by_episode = {1: 0.5, 2: 1.0, 3: 1.5}
        m.summarize_time_by_episode = {1: 3.0, 2: 5.0, 3: 4.0, 4: 6.0}
        m.cleaning_time_by_episode = {1: 0.1, 2: 0.2, 3: 0.3, 4: 0.4}

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["avg_download_media_seconds"], 2.0)  # (1+2+3)/3
        self.assertEqual(result["avg_transcribe_seconds"], 7.5)  # (5+10)/2
        self.assertEqual(result["avg_extract_names_seconds"], 1.0)  # (0.5+1+1.5)/3
        self.assertEqual(result["avg_summarize_seconds"], 4.5)  # (3+5+4+6)/4
        self.assertEqual(result["avg_cleaning_seconds"], 0.25)  # (0.1+0.2+0.3+0.4)/4

    def test_finish_exports_per_episode_timing_dicts(self):
        """finish() includes per-episode stage seconds (string keys) for profile snapshots."""
        m = metrics.Metrics()
        m.download_media_time_by_episode = {1: 1.5, 10: 2.25}
        m.transcribe_time_by_episode = {1: 3.0}
        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()
        self.assertEqual(result["download_media_time_by_episode"], {"1": 1.5, "10": 2.25})
        self.assertEqual(result["transcribe_time_by_episode"], {"1": 3.0})
        self.assertEqual(result["extract_names_time_by_episode"], {})
        self.assertEqual(result["summarize_time_by_episode"], {})
        self.assertEqual(result["cleaning_time_by_episode"], {})

    @patch("podcast_scraper.rss.downloader.get_http_retry_event_count", return_value=7)
    def test_finish_includes_download_resilience_counters(self, _mock_http_retries):
        """finish() exports urllib3 retry events and app-level episode retry aggregates."""
        m = metrics.Metrics()
        m.record_episode_download_retry(2.5)
        m.record_episode_download_retry(0.5)
        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()
        self.assertEqual(result["http_urllib3_retry_events"], 7)
        # #1129/#1130 gap 5: canonical name is identical to the deprecated alias
        # today. Both must carry the same value while both keys coexist.
        self.assertEqual(result["http_retry_events"], 7)
        self.assertEqual(result["http_urllib3_retry_events"], result["http_retry_events"])
        self.assertEqual(result["episode_download_retries"], 2)
        self.assertEqual(result["episode_download_retry_sleep_seconds"], 3.0)

    def test_finish_handles_empty_lists(self):
        """Test that finish handles empty time lists."""
        m = metrics.Metrics()
        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["avg_download_media_seconds"], 0.0)
        self.assertEqual(result["avg_transcribe_seconds"], 0.0)
        self.assertEqual(result["avg_extract_names_seconds"], 0.0)
        self.assertEqual(result["avg_summarize_seconds"], 0.0)
        self.assertEqual(result["avg_cleaning_seconds"], 0.0)

    def test_finish_rounds_averages(self):
        """Test that finish rounds averages to 2 decimal places."""
        m = metrics.Metrics()
        m.download_media_time_by_episode = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}  # Avg 2.5
        m.transcribe_time_by_episode = {1: 1.0, 2: 2.0, 3: 3.0}  # Avg 2.0
        m.extract_names_time_by_episode = {1: 0.333, 2: 0.666}  # Avg 0.5
        m.summarize_time_by_episode = {1: 1.111, 2: 2.222}  # Avg 1.67

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["avg_download_media_seconds"], 2.5)
        self.assertEqual(result["avg_transcribe_seconds"], 2.0)
        self.assertEqual(result["avg_extract_names_seconds"], 0.5)
        self.assertEqual(result["avg_summarize_seconds"], 1.67)

    def test_finish_llm_token_averages_and_gi_kg_ratios(self):
        """finish() exposes per-call token averages and LLM calls per artifact."""
        m = metrics.Metrics()
        m.record_llm_speaker_detection_call(1000, 500)
        m.record_llm_speaker_detection_call(3000, 700)
        m.record_llm_summarization_call(10000, 2000)
        m.record_llm_cleaning_call(4000, 800)
        m.record_llm_gi_call(500, 100)
        m.record_llm_gi_call(500, 100)
        m.record_llm_kg_call(9000, 500)
        m.gi_artifacts_generated = 2
        m.kg_artifacts_generated = 1
        m.cleaning_time_by_episode = {1: 0.1, 2: 0.1}

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            r = m.finish()

        self.assertEqual(r["llm_speaker_detection_avg_input_tokens_per_call"], 2000.0)
        self.assertEqual(r["llm_speaker_detection_avg_output_tokens_per_call"], 600.0)
        self.assertEqual(r["llm_summarization_avg_input_tokens_per_call"], 10000.0)
        self.assertEqual(r["llm_summarization_avg_output_tokens_per_call"], 2000.0)
        self.assertEqual(r["llm_cleaning_avg_input_tokens_per_call"], 4000.0)
        self.assertEqual(r["llm_cleaning_avg_output_tokens_per_call"], 800.0)
        self.assertEqual(r["llm_gi_avg_input_tokens_per_call"], 500.0)
        self.assertEqual(r["llm_gi_avg_output_tokens_per_call"], 100.0)
        self.assertEqual(r["llm_kg_avg_input_tokens_per_call"], 9000.0)
        self.assertEqual(r["llm_kg_avg_output_tokens_per_call"], 500.0)
        self.assertEqual(r["llm_gi_calls_per_gi_artifact"], 1.0)
        self.assertEqual(r["llm_kg_calls_per_kg_artifact"], 1.0)
        self.assertEqual(r["llm_cleaning_calls_per_recorded_cleaning_episode"], 0.5)

    def test_finish_returns_all_metrics(self):
        """Test that finish returns all metrics in the result dict."""
        m = metrics.Metrics()
        m.episodes_scraped_total = 10
        m.episodes_skipped_total = 2
        m.errors_total = 1
        m.bytes_downloaded_total = 1000
        m.transcripts_downloaded = 5
        m.transcripts_transcribed = 3
        m.episodes_summarized = 2
        m.metadata_files_generated = 1
        m.record_stage("scraping", 1.0)
        m.record_stage("parsing", 0.5)
        m.record_stage("normalizing", 2.0)
        m.record_stage("writing_storage", 0.5)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check all expected keys are present
        expected_keys = {
            "run_duration_seconds",
            "episodes_scraped_total",
            "episodes_skipped_total",
            "errors_total",
            # Episodes that blew the summarization deadline but still COMPLETED. Deliberately
            # NOT folded into errors_total: they succeeded, and counting them as errors is what
            # made two fully-processed feeds read as failures (#1657 acceptance item 4).
            "summarization_deadline_overruns",
            "bytes_downloaded_total",
            # #1129/#1130 gap 5: both keys must be present while the alias is
            # still supported.
            "http_retry_events",
            "http_urllib3_retry_events",
            "host_throttle_wait_seconds",
            "host_throttle_events",
            "retry_after_events",
            "retry_after_total_sleep_seconds",
            "circuit_breaker_trips",
            "circuit_breaker_open_feeds",
            "rss_conditional_hit",
            "rss_conditional_miss",
            "episode_download_retries",
            "episode_download_retry_sleep_seconds",
            "audio_archive_upload_failures",
            "transcripts_downloaded",
            "transcripts_transcribed",
            "episodes_summarized",
            "metadata_files_generated",
            "time_scraping",
            "time_parsing",
            "time_normalizing",
            "time_io_and_waiting",
            "time_writing_storage",
            # #1180 parallelism observability keys — always present in the export
            "processing_overlap_ratio",
            "processing_thread_busy_ratio",
            "processing_thread_queue_idle_seconds",
            "inline_processed_episodes_count",
            "safety_net_processed_episodes_count",
            "handoff_latency_seconds_per_episode",
            "vector_index_seconds",
            "topic_clusters_built",
            "topic_cluster_count",
            "topic_cluster_topic_count",
            "topic_cluster_singletons",
            "topic_cluster_seconds",
            # RFC-118 corpus-delta backbone
            "corpus_delta_changed",
            "corpus_delta_removed",
            "corpus_delta_total",
            "corpus_delta_seconds",
            "topic_clusters_skipped_delta_empty",
            "interim_index_checkpoint_attempts",
            "interim_index_checkpoint_success",
            "interim_index_checkpoint_failures",
            "interim_index_checkpoint_seconds_total",
            "interim_topic_cluster_checkpoint_attempts",
            "interim_topic_cluster_checkpoint_success",
            "interim_topic_cluster_checkpoint_failures",
            "interim_topic_cluster_checkpoint_seconds_total",
            "avg_download_media_seconds",
            "avg_transcribe_seconds",
            "avg_extract_names_seconds",
            "avg_summarize_seconds",
            "avg_cleaning_seconds",
            "download_media_count",
            "download_media_attempts",
            "transcribe_count",
            "extract_names_count",
            "summarize_count",
            "cleaning_count",
            "gi_artifacts_generated",
            "gi_failures",
            # GI waste + gate counters. All of these were being bumped at their call sites
            # while absent from this set — which is the point: they were incrementing stray
            # attributes and never reached metrics.json. See
            # tests/unit/workflow/test_bumped_metrics_are_exported.py, which fails the build
            # for any bumped counter missing from the export.
            "gi_insight_overgeneration_events",
            "gi_insight_overgenerated_total",
            "gi_insight_overgeneration_severe_events",
            "gi_insight_salvage_events",
            "gi_insight_salvage_lines_recovered",
            "gi_insight_salvage_failed_events",
            # #193b: the cut replies that were a decoding loop, not a long list.
            "gi_insight_salvage_loop_events",
            "gi_insight_chunks",
            "gi_insights_deduped",
            "gi_value_gate_calls",
            "gi_insights_dropped_by_value_gate",
            "gi_value_gate_self_grade",
            "gi_value_gate_unsupported",
            "gi_value_gate_failures",
            "gi_value_gate_rejected_all",
            "gi_value_gate_rater_build_failures",
            # #1895 F2: the pre-gate set is unrecoverable without this — gi.json keeps
            # only survivors, so no rater comparison is possible on a finished episode.
            "gi_value_gate_dropped_insights",
            # Found by widening the export guard to see direct attribute writes
            # (`m.foo += 1`), not just the _bump_metric helpers. All eight were live code
            # paths writing to nowhere; two were guarded by `hasattr` against a field that did
            # not exist, so "this episode produced zero insights" had never been counted.
            "gi_evidence_extract_quotes_bundled_calls",
            "gi_evidence_extract_quotes_bundled_fallbacks",
            "gi_evidence_score_entailment_bundled_calls",
            "gi_evidence_score_entailment_bundled_fallbacks",
            "gi_artifact_degraded_count",
            "gi_empty_extraction_count",
            "llm_summary_repair_shipped",
            "edges_enriched",
            "selected_episodes_produced_no_jobs",
            "diarization_episodes",
            "diarization_speakers_total",
            "diarization_speech_seconds_total",
            "diarization_cost_usd",
            "kg_artifacts_generated",
            "kg_failures",
            "kg_provider_extractions",
            "kg_topic_nodes_total",
            "kg_entity_nodes_total",
            "kg_episode_nodes_total",
            "kg_extractions_no_llm",
            "kg_extractions_provider",
            "kg_avg_topics_per_artifact",
            "kg_avg_entities_per_artifact",
            "gi_evidence_stack_completed",
            "gi_evidence_path_provider",
            "gi_evidence_extract_quotes_calls",
            "gi_evidence_nli_candidates_queued",
            "gi_evidence_score_entailment_calls",
            "gi_episodes_zero_grounded_when_required",
            "gi_grounding_degraded",
            "gi_ad_quotes_refused",
            "gi_malformed_transcript_episodes",
            "gi_insights_total",
            "gi_quotes_total",
            "gi_insights_grounded",
            "gi_artifacts_with_insights_and_quotes",
            "gi_quotes_verbatim",
            "gi_quotes_checked",
            "gi_grounding_rate_pct",
            "gi_quote_validity_rate_pct",
            "gi_extraction_coverage_pct",
            "gi_avg_insights_per_episode",
            "gi_avg_quotes_per_episode",
            "avg_gi_seconds",
            "gi_count",
            "avg_kg_seconds",
            "kg_count",
            # LLM metrics
            "llm_transcription_calls",
            "llm_transcription_audio_minutes",
            "llm_transcription_cost_usd",
            "llm_speaker_detection_calls",
            "llm_speaker_detection_input_tokens",
            "llm_speaker_detection_output_tokens",
            "llm_speaker_detection_avg_input_tokens_per_call",
            "llm_speaker_detection_avg_output_tokens_per_call",
            "llm_speaker_detection_cost_usd",
            "llm_summarization_calls",
            # RFC-124 / S2.3: translation counts UNITS, not episodes, so this climbs far faster
            # than the other LLM counters. Cost is a measured zero (local GPU), which is why the
            # token totals are what S2.10 sizes capacity from.
            "llm_translation_calls",
            "llm_translation_input_tokens",
            "llm_translation_output_tokens",
            "llm_translation_cost_usd",
            "llm_summarization_input_tokens",
            "llm_summarization_output_tokens",
            "llm_summarization_avg_input_tokens_per_call",
            "llm_summarization_avg_output_tokens_per_call",
            "llm_summarization_cost_usd",
            "llm_cleaning_calls",
            "llm_cleaning_input_tokens",
            "llm_cleaning_output_tokens",
            "llm_cleaning_avg_input_tokens_per_call",
            "llm_cleaning_avg_output_tokens_per_call",
            "llm_cleaning_calls_per_recorded_cleaning_episode",
            "llm_cleaning_cost_usd",
            "llm_gi_calls",
            "llm_gi_input_tokens",
            "llm_gi_output_tokens",
            "llm_gi_avg_input_tokens_per_call",
            "llm_gi_avg_output_tokens_per_call",
            "llm_gi_calls_per_gi_artifact",
            "llm_gi_evidence_retries",
            "llm_gi_evidence_rate_limit_sleep_sec",
            "llm_gi_cost_usd",
            "llm_kg_calls",
            "llm_kg_input_tokens",
            "llm_kg_output_tokens",
            "llm_kg_avg_input_tokens_per_call",
            "llm_kg_avg_output_tokens_per_call",
            "llm_kg_calls_per_kg_artifact",
            "llm_kg_cost_usd",
            "llm_bundled_clean_summary_calls",
            "llm_bundled_clean_summary_input_tokens",
            "llm_bundled_clean_summary_output_tokens",
            "llm_bundled_clean_summary_avg_input_tokens_per_call",
            "llm_bundled_clean_summary_avg_output_tokens_per_call",
            "llm_bundled_clean_summary_cost_usd",
            "llm_bundled_fallback_to_staged_count",
            # RFC-089 (not in this repository) #5 — provider-swap fallback (#812)
            "llm_summary_fallback_active_count",
            "llm_summary_fallback_provider",
            # #652 Part C
            "ads_filtered_count",
            "dialogue_insights_dropped_count",
            "topics_normalized_count",
            "entity_kinds_repaired_count",
            # #656 Stage D / #663 pre-extraction ad-region excision
            "ad_chars_excised_preroll",
            "ad_chars_excised_postroll",
            "ad_episodes_with_excision_count",
            # #1981 — a truncated run must be distinguishable from a finished one.
            "pipeline_truncation_events",
            "pipeline_abandoned_in_flight",
            "pipeline_truncation_reasons",
            # #1982 — LLM cleaning returned a fragment; pattern-cleaned text kept instead.
            "llm_cleaning_rejected_events",
            "llm_cleaning_rejected_chars_lost",
            # #1970 — quote reply cut off mid-JSON; the measured cause of zero-quote
            # episodes, as against the invariant's old "disconnected OR transient".
            "gi_quote_extraction_truncated_events",
            # #193e: of those, the cuts that were a decoding loop, not a budget overrun.
            "gi_quote_extraction_loop_events",
            # Bumped by the caller holding the run's metrics: bundle splits, bundle replies that
            # are not JSON, salvaged bundles, backslash reads and structured re-rolls.
            "gi_evidence_extract_quotes_bundled_bisects",
            "gi_quote_bundle_json_invalid",
            "gi_entailment_bundle_json_invalid",
            "gi_quote_bundle_salvaged",
            "gi_entailment_bundle_salvaged",
            "llm_reply_backslashes_read",
            "llm_structured_rerolls",
            "total_episode_estimated_cost_usd",
            "total_stage_cost_usd",
            "total_episode_estimated_cost_usd_legacy",
            "total_episode_prompt_tokens",
            "total_episode_completion_tokens",
            "llm_token_totals_by_stage",
            # Preprocessing metrics
            "avg_preprocessing_seconds",
            "preprocessing_count",
            "preprocessing_attempts",
            "avg_preprocessing_size_reduction_percent",
            "preprocessing_cache_hits",
            "preprocessing_cache_misses",
            # New preprocessing metrics (Issue #387)
            "avg_preprocessing_wall_ms",
            "avg_preprocessing_cache_hit_ms",
            "avg_preprocessing_cache_miss_ms",
            "total_preprocessing_saved_bytes",
            "avg_preprocessing_saved_bytes",
            "preprocessing_audio_metadata",
            # IO/waiting metrics (Issue #391)
            "io_and_waiting_thread_sum_seconds",
            "io_and_waiting_wall_seconds",
            "time_io_and_waiting",  # Deprecated alias (export compat)
            # Sub-buckets for io_and_waiting (Issue #387)
            "time_download_wait_seconds",
            "time_transcription_wait_seconds",
            "time_summarization_wait_seconds",
            "time_thread_sync_seconds",
            "time_queue_wait_seconds",
            # Device usage per stage (Issue #387)
            "transcription_device",
            "summarization_device",
            "schema_version",
            "download_media_time_by_episode",
            "transcribe_time_by_episode",
            "extract_names_time_by_episode",
            "summarize_time_by_episode",
            "cleaning_time_by_episode",
            "episode_statuses",
            # #988 — per-stage retry-reason attribution
            "llm_retry_reasons",
            # #912 Path D — bundled JSON-parse failure counter
            "llm_bundled_parse_failures_total",
            "llm_bundled_parse_failures_by_kind",
        }
        self.assertEqual(set(result.keys()), expected_keys)

        # Check values
        self.assertEqual(result["episodes_scraped_total"], 10)
        self.assertEqual(result["episodes_skipped_total"], 2)
        self.assertEqual(result["errors_total"], 1)
        self.assertEqual(result["bytes_downloaded_total"], 1000)
        self.assertEqual(result["transcripts_downloaded"], 5)
        self.assertEqual(result["transcripts_transcribed"], 3)
        self.assertEqual(result["episodes_summarized"], 2)
        self.assertEqual(result["metadata_files_generated"], 1)
        self.assertEqual(result["time_scraping"], 1.0)
        self.assertEqual(result["time_parsing"], 0.5)
        self.assertEqual(result["time_normalizing"], 2.0)
        self.assertEqual(result["time_writing_storage"], 0.5)

    def test_finish_includes_interim_checkpoint_metrics(self):
        """finish() exports interim checkpoint counters and duration totals."""
        m = metrics.Metrics()
        m.interim_index_checkpoint_attempts = 2
        m.interim_index_checkpoint_success = 1
        m.interim_index_checkpoint_failures = 1
        m.interim_index_checkpoint_seconds_total = 3.4567
        m.interim_topic_cluster_checkpoint_attempts = 1
        m.interim_topic_cluster_checkpoint_success = 1
        m.interim_topic_cluster_checkpoint_failures = 0
        m.interim_topic_cluster_checkpoint_seconds_total = 1.2345

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["interim_index_checkpoint_attempts"], 2)
        self.assertEqual(result["interim_index_checkpoint_success"], 1)
        self.assertEqual(result["interim_index_checkpoint_failures"], 1)
        self.assertEqual(result["interim_index_checkpoint_seconds_total"], 3.4567)
        self.assertEqual(result["interim_topic_cluster_checkpoint_attempts"], 1)
        self.assertEqual(result["interim_topic_cluster_checkpoint_success"], 1)
        self.assertEqual(result["interim_topic_cluster_checkpoint_failures"], 0)
        self.assertEqual(result["interim_topic_cluster_checkpoint_seconds_total"], 1.2345)

    def test_finish_includes_operation_counts(self):
        """Test that finish includes operation counts."""
        m = metrics.Metrics()
        m.download_media_time_by_episode = {1: 1.0, 2: 2.0, 3: 3.0}
        m.transcribe_time_by_episode = {1: 5.0, 2: 10.0}
        m.extract_names_time_by_episode = {1: 0.5}
        m.summarize_time_by_episode = {}

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["download_media_count"], 3)
        self.assertEqual(result["transcribe_count"], 2)
        self.assertEqual(result["extract_names_count"], 1)
        self.assertEqual(result["summarize_count"], 0)

    def test_gi_evidence_path_provider_alias_matches_stack_completed(self):
        """gi_evidence_path_provider is a deprecated alias for gi_evidence_stack_completed."""
        m = metrics.Metrics()
        m.gi_evidence_path_provider = 3
        self.assertEqual(m.gi_evidence_stack_completed, 3)
        m.gi_evidence_stack_completed = 5
        self.assertEqual(m.gi_evidence_path_provider, 5)

    def test_record_llm_gi_evidence_call_metrics(self):
        """GIL evidence LLM call metrics accumulate retries and rate-limit sleep."""
        from podcast_scraper.utils.provider_metrics import ProviderCallMetrics

        m = metrics.Metrics()
        cm = ProviderCallMetrics()
        cm.record_retry(sleep_seconds=0.5, reason="429")
        cm.finalize()
        m.record_llm_gi_evidence_call_metrics(cm)
        self.assertEqual(m.llm_gi_evidence_retries, cm.retries)
        self.assertEqual(m.llm_gi_evidence_rate_limit_sleep_sec, cm.rate_limit_sleep_sec)

    def test_record_llm_gi_evidence_stage_call_extract_quotes(self):
        """``stage='extract_quotes'`` updates substage bucket AND parent aggregate (#698)."""
        m = metrics.Metrics()
        m.record_llm_gi_evidence_stage_call("extract_quotes", 1000, 200, cost_usd=0.0015)
        m.record_llm_gi_evidence_stage_call("extract_quotes", 800, 150, cost_usd=0.0011)
        self.assertEqual(m.llm_gi_extract_quotes_calls, 2)
        self.assertEqual(m.llm_gi_extract_quotes_input_tokens, 1800)
        self.assertEqual(m.llm_gi_extract_quotes_output_tokens, 350)
        self.assertAlmostEqual(m.llm_gi_extract_quotes_cost_usd, 0.0026, places=6)
        # Parent aggregate stays in sync.
        self.assertEqual(m.llm_gi_calls, 2)
        self.assertAlmostEqual(m.llm_gi_cost_usd, 0.0026, places=6)
        # The other substage stays empty.
        self.assertEqual(m.llm_gi_score_entailment_calls, 0)
        self.assertEqual(m.llm_gi_score_entailment_cost_usd, 0.0)

    def test_record_llm_gi_evidence_stage_call_score_entailment(self):
        """``stage='score_entailment'`` updates the NLI substage bucket only."""
        m = metrics.Metrics()
        m.record_llm_gi_evidence_stage_call("score_entailment", 500, 50, cost_usd=0.0005)
        m.record_llm_gi_evidence_stage_call("score_entailment", 600, 60, cost_usd=0.0006)
        self.assertEqual(m.llm_gi_score_entailment_calls, 2)
        self.assertEqual(m.llm_gi_score_entailment_input_tokens, 1100)
        self.assertEqual(m.llm_gi_score_entailment_output_tokens, 110)
        self.assertAlmostEqual(m.llm_gi_score_entailment_cost_usd, 0.0011, places=6)
        self.assertEqual(m.llm_gi_extract_quotes_calls, 0)

    def test_record_llm_gi_evidence_stage_call_mixed_substages(self):
        """Both substages aggregate into the same parent ``llm_gi_*`` totals."""
        m = metrics.Metrics()
        m.record_llm_gi_evidence_stage_call("extract_quotes", 1000, 200, cost_usd=0.0015)
        m.record_llm_gi_evidence_stage_call("score_entailment", 500, 50, cost_usd=0.0005)
        m.record_llm_gi_evidence_stage_call("score_entailment", 500, 50, cost_usd=0.0005)
        self.assertEqual(m.llm_gi_calls, 3)
        self.assertEqual(m.llm_gi_input_tokens, 2000)
        self.assertEqual(m.llm_gi_output_tokens, 300)
        self.assertAlmostEqual(m.llm_gi_cost_usd, 0.0025, places=6)
        # Substage sums equal parent (when only substage-attributed calls happen).
        substage_sum = m.llm_gi_extract_quotes_cost_usd + m.llm_gi_score_entailment_cost_usd
        self.assertAlmostEqual(substage_sum, m.llm_gi_cost_usd, places=6)

    def test_record_llm_gi_evidence_stage_call_unknown_stage_is_safe(self):
        """Unknown stage routes only to the parent aggregate (no exception)."""
        m = metrics.Metrics()
        m.record_llm_gi_evidence_stage_call(
            "unknown_stage",  # type: ignore[arg-type]
            100,
            10,
            cost_usd=0.0001,
        )
        self.assertEqual(m.llm_gi_calls, 1)
        self.assertEqual(m.llm_gi_extract_quotes_calls, 0)
        self.assertEqual(m.llm_gi_score_entailment_calls, 0)

    def test_record_gi_success_counts_and_derived_rates(self):
        """Test GIL success metrics accumulation and derived rates in finish()."""
        m = metrics.Metrics()
        m.gi_artifacts_generated = 2
        m.record_gi_success_counts(
            insights=3,
            quotes=5,
            grounded_insights=2,
            has_insights_and_quotes=True,
            quotes_verbatim=4,
            quotes_checked=5,
        )
        m.record_gi_success_counts(
            insights=2,
            quotes=3,
            grounded_insights=2,
            has_insights_and_quotes=True,
            quotes_verbatim=2,
            quotes_checked=3,
        )
        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()
        self.assertEqual(result["gi_insights_total"], 5)
        self.assertEqual(result["gi_quotes_total"], 8)
        self.assertEqual(result["gi_insights_grounded"], 4)
        self.assertEqual(result["gi_artifacts_with_insights_and_quotes"], 2)
        self.assertEqual(result["gi_quotes_verbatim"], 6)
        self.assertEqual(result["gi_quotes_checked"], 8)
        self.assertEqual(result["gi_grounding_rate_pct"], 80.0)  # 4/5 * 100
        self.assertEqual(result["gi_quote_validity_rate_pct"], 75.0)  # 6/8 * 100
        self.assertEqual(result["gi_extraction_coverage_pct"], 100.0)  # 2/2 * 100
        self.assertEqual(result["gi_avg_insights_per_episode"], 2.5)
        self.assertEqual(result["gi_avg_quotes_per_episode"], 4.0)


class TestPreprocessingMetrics(unittest.TestCase):
    """Test preprocessing metrics recording."""

    def test_record_preprocessing_time(self):
        """Test recording preprocessing time."""
        m = metrics.Metrics()
        m.record_preprocessing_time(1.5)
        self.assertEqual(m.preprocessing_times, [1.5])
        m.record_preprocessing_time(2.0)
        self.assertEqual(m.preprocessing_times, [1.5, 2.0])

    def test_record_preprocessing_size_reduction(self):
        """Test recording preprocessing size reduction."""
        m = metrics.Metrics()
        m.record_preprocessing_size_reduction(1000000, 500000)  # 1MB -> 0.5MB
        self.assertEqual(m.preprocessing_original_sizes, [1000000])
        self.assertEqual(m.preprocessing_preprocessed_sizes, [500000])
        m.record_preprocessing_size_reduction(2000000, 800000)  # 2MB -> 0.8MB
        self.assertEqual(m.preprocessing_original_sizes, [1000000, 2000000])
        self.assertEqual(m.preprocessing_preprocessed_sizes, [500000, 800000])

    def test_record_preprocessing_cache_hit(self):
        """Test recording preprocessing cache hit."""
        m = metrics.Metrics()
        m.record_preprocessing_cache_hit()
        self.assertEqual(m.preprocessing_cache_hits, 1)
        m.record_preprocessing_cache_hit()
        self.assertEqual(m.preprocessing_cache_hits, 2)

    def test_record_preprocessing_cache_miss(self):
        """Test recording preprocessing cache miss."""
        m = metrics.Metrics()
        m.record_preprocessing_cache_miss()
        self.assertEqual(m.preprocessing_cache_misses, 1)
        m.record_preprocessing_cache_miss()
        self.assertEqual(m.preprocessing_cache_misses, 2)

    def test_finish_includes_preprocessing_metrics(self):
        """Test that finish includes preprocessing metrics."""
        m = metrics.Metrics()
        m.record_preprocessing_time(1.5)
        m.record_preprocessing_time(2.5)
        m.record_preprocessing_size_reduction(1000000, 500000)  # 50% reduction
        m.record_preprocessing_size_reduction(2000000, 1000000)  # 50% reduction
        m.record_preprocessing_cache_hit()
        m.record_preprocessing_cache_miss()

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check preprocessing metrics are included
        self.assertEqual(result["avg_preprocessing_seconds"], 2.0)  # (1.5 + 2.5) / 2
        self.assertEqual(result["preprocessing_count"], 2)
        self.assertEqual(result["avg_preprocessing_size_reduction_percent"], 50.0)  # Average 50%
        self.assertEqual(result["preprocessing_cache_hits"], 1)
        self.assertEqual(result["preprocessing_cache_misses"], 1)

    def test_finish_preprocessing_metrics_with_no_data(self):
        """Test that finish handles preprocessing metrics with no data."""
        m = metrics.Metrics()

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check preprocessing metrics default to 0
        self.assertEqual(result["avg_preprocessing_seconds"], 0.0)
        self.assertEqual(result["preprocessing_count"], 0)
        self.assertEqual(result["avg_preprocessing_size_reduction_percent"], 0.0)
        self.assertEqual(result["preprocessing_cache_hits"], 0)
        self.assertEqual(result["preprocessing_cache_misses"], 0)

    def test_record_preprocessing_wall_time(self):
        """Test recording preprocessing wall time (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_wall_time(0.5)
        self.assertEqual(m.preprocessing_wall_times, [0.5])
        m.record_preprocessing_wall_time(1.0)
        self.assertEqual(m.preprocessing_wall_times, [0.5, 1.0])

    def test_record_preprocessing_cache_hit_time(self):
        """Test recording preprocessing cache hit time (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_cache_hit_time(0.01)
        self.assertEqual(m.preprocessing_cache_hit_times, [0.01])
        m.record_preprocessing_cache_hit_time(0.02)
        self.assertEqual(m.preprocessing_cache_hit_times, [0.01, 0.02])

    def test_record_preprocessing_cache_miss_time(self):
        """Test recording preprocessing cache miss time (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_cache_miss_time(2.5)
        self.assertEqual(m.preprocessing_cache_miss_times, [2.5])
        m.record_preprocessing_cache_miss_time(3.0)
        self.assertEqual(m.preprocessing_cache_miss_times, [2.5, 3.0])

    def test_record_preprocessing_cache_hit_flag(self):
        """Test recording preprocessing cache hit flag (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_cache_hit_flag(True)
        self.assertEqual(m.preprocessing_cache_hit_flags, [True])
        m.record_preprocessing_cache_hit_flag(False)
        self.assertEqual(m.preprocessing_cache_hit_flags, [True, False])

    def test_record_preprocessing_audio_metadata(self):
        """Test recording preprocessing audio metadata (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_audio_metadata(
            bitrate=128000, sample_rate=44100, codec="mp3", channels=2
        )
        self.assertEqual(len(m.preprocessing_audio_metadata), 1)
        self.assertEqual(m.preprocessing_audio_metadata[0]["bitrate"], 128000)
        self.assertEqual(m.preprocessing_audio_metadata[0]["sample_rate"], 44100)
        self.assertEqual(m.preprocessing_audio_metadata[0]["codec"], "mp3")
        self.assertEqual(m.preprocessing_audio_metadata[0]["channels"], 2)

        # Test partial metadata
        m.record_preprocessing_audio_metadata(bitrate=64000, sample_rate=16000)
        self.assertEqual(len(m.preprocessing_audio_metadata), 2)
        self.assertEqual(m.preprocessing_audio_metadata[1]["bitrate"], 64000)
        self.assertEqual(m.preprocessing_audio_metadata[1]["sample_rate"], 16000)
        self.assertNotIn("codec", m.preprocessing_audio_metadata[1])
        self.assertNotIn("channels", m.preprocessing_audio_metadata[1])

    def test_record_preprocessing_size_reduction_calculates_saved_bytes(self):
        """Test that record_preprocessing_size_reduction calculates saved bytes (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_size_reduction(1000000, 500000)  # 1MB -> 0.5MB
        self.assertEqual(m.preprocessing_original_sizes, [1000000])
        self.assertEqual(m.preprocessing_preprocessed_sizes, [500000])
        self.assertEqual(m.preprocessing_saved_bytes, [500000])  # 1MB - 0.5MB = 0.5MB saved

    def test_finish_includes_new_preprocessing_metrics(self):
        """Test that finish includes new preprocessing metrics (Issue #387)."""
        m = metrics.Metrics()
        m.record_preprocessing_wall_time(0.5)
        m.record_preprocessing_wall_time(1.0)
        m.record_preprocessing_cache_hit_time(0.01)
        m.record_preprocessing_cache_hit_time(0.02)
        m.record_preprocessing_cache_miss_time(2.5)
        m.record_preprocessing_size_reduction(1000000, 500000)
        m.record_preprocessing_size_reduction(2000000, 1000000)
        m.record_preprocessing_audio_metadata(bitrate=128000, codec="mp3")

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check new preprocessing metrics are included
        self.assertEqual(result["avg_preprocessing_wall_ms"], 750.0)  # (0.5 + 1.0) / 2 * 1000
        self.assertEqual(result["avg_preprocessing_cache_hit_ms"], 15.0)  # (0.01 + 0.02) / 2 * 1000
        self.assertEqual(result["avg_preprocessing_cache_miss_ms"], 2500.0)  # 2.5 * 1000
        self.assertEqual(result["total_preprocessing_saved_bytes"], 1500000)  # 500000 + 1000000
        self.assertEqual(
            result["avg_preprocessing_saved_bytes"], 750000.0
        )  # (500000 + 1000000) / 2
        self.assertEqual(len(result["preprocessing_audio_metadata"]), 1)


class TestIOAndWaitingSubBuckets(unittest.TestCase):
    """Tests for io_and_waiting sub-buckets (Issue #387)."""

    def test_record_download_wait_time(self):
        """Test recording download wait time."""
        m = metrics.Metrics()
        m.record_download_wait_time(5.0)
        self.assertEqual(m.time_download_wait_seconds, 5.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 5.0)  # Should also add to total
        m.record_download_wait_time(3.0)
        self.assertEqual(m.time_download_wait_seconds, 8.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 8.0)

    def test_record_transcription_wait_time(self):
        """Test recording transcription wait time."""
        m = metrics.Metrics()
        m.record_transcription_wait_time(10.0)
        self.assertEqual(m.time_transcription_wait_seconds, 10.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 10.0)  # Should also add to total
        m.record_transcription_wait_time(5.0)
        self.assertEqual(m.time_transcription_wait_seconds, 15.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 15.0)

    def test_record_summarization_wait_time(self):
        """Test recording summarization wait time."""
        m = metrics.Metrics()
        m.record_summarization_wait_time(2.0)
        self.assertEqual(m.time_summarization_wait_seconds, 2.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 2.0)  # Should also add to total
        m.record_summarization_wait_time(1.0)
        self.assertEqual(m.time_summarization_wait_seconds, 3.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 3.0)

    def test_record_thread_sync_time(self):
        """Test recording thread sync time."""
        m = metrics.Metrics()
        m.record_thread_sync_time(0.5)
        self.assertEqual(m.time_thread_sync_seconds, 0.5)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 0.5)  # Should also add to total
        m.record_thread_sync_time(0.3)
        self.assertEqual(m.time_thread_sync_seconds, 0.8)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 0.8)

    def test_record_queue_wait_time(self):
        """Test recording queue wait time."""
        m = metrics.Metrics()
        m.record_queue_wait_time(1.0)
        self.assertEqual(m.time_queue_wait_seconds, 1.0)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 1.0)  # Should also add to total
        m.record_queue_wait_time(0.5)
        self.assertEqual(m.time_queue_wait_seconds, 1.5)
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, 1.5)

    def test_sub_buckets_sum_to_io_and_waiting(self):
        """Test that sub-buckets sum to io_and_waiting total."""
        m = metrics.Metrics()
        m.record_download_wait_time(5.0)
        m.record_transcription_wait_time(10.0)
        m.record_summarization_wait_time(2.0)
        m.record_thread_sync_time(0.5)
        m.record_queue_wait_time(1.0)

        expected_total = 5.0 + 10.0 + 2.0 + 0.5 + 1.0
        self.assertEqual(m.io_and_waiting_thread_sum_seconds, expected_total)
        self.assertEqual(m.time_download_wait_seconds, 5.0)
        self.assertEqual(m.time_transcription_wait_seconds, 10.0)
        self.assertEqual(m.time_summarization_wait_seconds, 2.0)
        self.assertEqual(m.time_thread_sync_seconds, 0.5)
        self.assertEqual(m.time_queue_wait_seconds, 1.0)

    def test_finish_includes_sub_buckets(self):
        """Test that finish includes sub-buckets in output."""
        m = metrics.Metrics()
        m.record_download_wait_time(5.0)
        m.record_transcription_wait_time(10.0)
        m.record_summarization_wait_time(2.0)
        m.record_thread_sync_time(0.5)
        m.record_queue_wait_time(1.0)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check sub-buckets are included
        self.assertEqual(result["time_download_wait_seconds"], 5.0)
        self.assertEqual(result["time_transcription_wait_seconds"], 10.0)
        self.assertEqual(result["time_summarization_wait_seconds"], 2.0)
        self.assertEqual(result["time_thread_sync_seconds"], 0.5)
        self.assertEqual(result["time_queue_wait_seconds"], 1.0)
        # Check total is sum of sub-buckets
        self.assertEqual(result["time_io_and_waiting"], 18.5)


class TestDeviceTracking(unittest.TestCase):
    """Tests for device usage tracking per stage (Issue #387)."""

    def test_record_transcription_device(self):
        """Test recording transcription device."""
        m = metrics.Metrics()
        m.record_transcription_device("mps")
        self.assertEqual(m.transcription_device, "mps")
        m.record_transcription_device("cpu")
        self.assertEqual(m.transcription_device, "cpu")

    def test_record_summarization_device(self):
        """Test recording summarization device."""
        m = metrics.Metrics()
        m.record_summarization_device("cuda")
        self.assertEqual(m.summarization_device, "cuda")
        m.record_summarization_device("mps")
        self.assertEqual(m.summarization_device, "mps")

    def test_finish_includes_device_metrics(self):
        """Test that finish includes device metrics in output."""
        m = metrics.Metrics()
        m.record_transcription_device("mps")
        m.record_summarization_device("cpu")

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check device metrics are included
        self.assertEqual(result["transcription_device"], "mps")
        self.assertEqual(result["summarization_device"], "cpu")


class TestMetricsHygiene(unittest.TestCase):
    """Tests for metrics hygiene (validation and atomic writes) (Issue #387)."""

    def test_save_to_file_validates_metrics(self):
        """Test that save_to_file validates metrics before writing."""
        m = metrics.Metrics()
        # Create a metrics object that's missing required fields
        # We'll use a mock to bypass finish() validation
        with patch.object(m, "finish", return_value={"run_duration_seconds": 1.0}):
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
                temp_path = f.name
            try:
                with self.assertRaises(ValueError) as cm:
                    m.save_to_file(temp_path)
                self.assertIn("missing required keys", str(cm.exception))
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

    def test_save_to_file_atomic_write(self):
        """Test that save_to_file uses atomic write (temp file then rename)."""
        m = metrics.Metrics()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name
        try:
            # Save metrics
            m.save_to_file(temp_path)

            # Verify file exists and is valid JSON
            self.assertTrue(os.path.exists(temp_path))
            with open(temp_path, "r") as f:
                data = json.load(f)
                self.assertIn("run_duration_seconds", data)
                self.assertIn("schema_version", data)

            # Verify temp file was cleaned up
            temp_file = temp_path + ".tmp"
            self.assertFalse(os.path.exists(temp_file))
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_validate_metrics_missing_keys(self):
        """Test _validate_metrics raises error for missing required keys."""
        m = metrics.Metrics()
        incomplete_metrics = {"run_duration_seconds": 1.0}
        with self.assertRaises(ValueError) as cm:
            m._validate_metrics(incomplete_metrics)
        self.assertIn("missing required keys", str(cm.exception))

    def test_validate_metrics_missing_schema_version(self):
        """Test _validate_metrics raises error for missing schema_version."""
        m = metrics.Metrics()
        incomplete_metrics = {
            "run_duration_seconds": 1.0,
            "episodes_scraped_total": 0,
            "episodes_skipped_total": 0,
            "errors_total": 0,
            "time_scraping": 0.0,
            "time_parsing": 0.0,
            "time_normalizing": 0.0,
            "time_io_and_waiting": 0.0,
            "time_writing_storage": 0.0,
            "time_download_wait_seconds": 0.0,
            "time_transcription_wait_seconds": 0.0,
            "time_summarization_wait_seconds": 0.0,
            "time_thread_sync_seconds": 0.0,
            "time_queue_wait_seconds": 0.0,
            # #1180 parallelism observability keys (present so this test still
            # exercises the schema-version missing path, not the parallelism
            # keys missing path).
            "processing_overlap_ratio": None,
            "processing_thread_busy_ratio": None,
            "processing_thread_queue_idle_seconds": 0.0,
            "inline_processed_episodes_count": 0,
            "safety_net_processed_episodes_count": 0,
            "handoff_latency_seconds_per_episode": [],
        }
        with self.assertRaises(ValueError) as cm:
            m._validate_metrics(incomplete_metrics)
        self.assertIn("schema_version", str(cm.exception))

    def test_validate_metrics_none_numeric_fields(self):
        """Test _validate_metrics raises error for None numeric fields."""
        m = metrics.Metrics()
        invalid_metrics = {
            "run_duration_seconds": None,  # Should be numeric, not None
            "episodes_scraped_total": 0,
            "episodes_skipped_total": 0,
            "errors_total": 0,
            "time_scraping": 0.0,
            "time_parsing": 0.0,
            "time_normalizing": 0.0,
            "time_io_and_waiting": 0.0,
            "time_writing_storage": 0.0,
            "io_and_waiting_thread_sum_seconds": 0.0,
            "io_and_waiting_wall_seconds": 0.0,
            "time_io_and_waiting": 0.0,  # Deprecated alias (export compat)
            "time_download_wait_seconds": 0.0,
            "time_transcription_wait_seconds": 0.0,
            "time_summarization_wait_seconds": 0.0,
            "time_thread_sync_seconds": 0.0,
            "time_queue_wait_seconds": 0.0,
            # #1180 parallelism observability keys (default values).
            "processing_overlap_ratio": None,
            "processing_thread_busy_ratio": None,
            "processing_thread_queue_idle_seconds": 0.0,
            "inline_processed_episodes_count": 0,
            "safety_net_processed_episodes_count": 0,
            "handoff_latency_seconds_per_episode": [],
            "vector_index_seconds": 0.0,
            "schema_version": "3.0",
        }
        # Create a metrics dict with a None value to test validation
        invalid_metrics_with_none = invalid_metrics.copy()
        invalid_metrics_with_none["time_scraping"] = None
        with self.assertRaises(ValueError) as cm:
            m._validate_metrics(invalid_metrics_with_none)
        self.assertIn("is None", str(cm.exception))

    def test_validate_metrics_valid_metrics(self):
        """Test _validate_metrics passes for valid metrics."""
        m = metrics.Metrics()
        valid_metrics = m.finish()  # Get complete metrics
        # Should not raise
        m._validate_metrics(valid_metrics)

    def test_save_to_file_cleans_up_temp_on_error(self):
        """Test that save_to_file cleans up temp file on error."""
        m = metrics.Metrics()
        # Use a path that will cause an error (invalid path)
        invalid_path = "/nonexistent/directory/metrics.json"

        # Should raise OSError
        with self.assertRaises(OSError):
            m.save_to_file(invalid_path)

        # Verify temp file was cleaned up (if it was created)
        temp_file = invalid_path + ".tmp"
        self.assertFalse(os.path.exists(temp_file))

    def test_finish_updates_expected_keys_with_preprocessing(self):
        """Test that finish includes preprocessing keys in expected keys."""
        m = metrics.Metrics()
        m.record_preprocessing_time(1.0)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Check preprocessing keys are present
        self.assertIn("avg_preprocessing_seconds", result)
        self.assertIn("preprocessing_count", result)
        self.assertIn("avg_preprocessing_size_reduction_percent", result)
        self.assertIn("preprocessing_cache_hits", result)
        self.assertIn("preprocessing_cache_misses", result)


class TestLogMetrics(unittest.TestCase):
    """Test log_metrics method."""

    @patch("podcast_scraper.workflow.metrics.logger.debug")
    @patch("podcast_scraper.workflow.metrics.time.time")
    def test_log_metrics_calls_finish(self, mock_time, mock_log):
        """Test that log_metrics calls finish and logs the result."""
        mock_time.return_value = 100.0
        m = metrics.Metrics()
        m._start_time = 100.0
        m.episodes_scraped_total = 10

        m.log_metrics()

        # Should call finish (which calculates duration) and log at DEBUG level
        mock_log.assert_called_once()
        call_args = mock_log.call_args[0][0]
        self.assertIn("Pipeline finished", call_args)
        self.assertIn("Episodes Scraped Total: 10", call_args)

    @patch("podcast_scraper.workflow.metrics.logger.debug")
    @patch("podcast_scraper.workflow.metrics.time.time")
    def test_log_metrics_format(self, mock_time, mock_log):
        """Test that log_metrics formats output correctly."""
        mock_time.return_value = 100.0
        m = metrics.Metrics()
        m._start_time = 100.0
        m.episodes_scraped_total = 5
        m.transcripts_downloaded = 3

        m.log_metrics()

        call_args = mock_log.call_args[0][0]
        # Should have header
        self.assertIn("Pipeline finished", call_args)
        # Should have formatted keys (underscores replaced, title case)
        self.assertIn("Episodes Scraped Total", call_args)
        self.assertIn("Transcripts Downloaded", call_args)
        # Should have values
        self.assertIn(": 5", call_args)
        self.assertIn(": 3", call_args)

    @patch("podcast_scraper.workflow.metrics.logger.debug")
    @patch("podcast_scraper.workflow.metrics.time.time")
    def test_log_metrics_includes_all_metrics(self, mock_time, mock_log):
        """Test that log_metrics includes all metrics from finish()."""
        mock_time.return_value = 100.0
        m = metrics.Metrics()
        m._start_time = 100.0

        m.log_metrics()

        call_args = mock_log.call_args[0][0]
        # Should include all metrics from finish()
        self.assertIn("Run Duration Seconds", call_args)
        self.assertIn("Episodes Scraped Total", call_args)
        self.assertIn("Time Scraping", call_args)
        self.assertIn("Avg Download Media Seconds", call_args)


class TestRecordLLMTranscriptionCall(unittest.TestCase):
    """Test record_llm_transcription_call method."""

    def test_record_single_transcription_call(self):
        """Test recording a single transcription call."""
        m = metrics.Metrics()
        m.record_llm_transcription_call(5.5)  # 5.5 minutes
        self.assertEqual(m.llm_transcription_calls, 1)
        self.assertEqual(m.llm_transcription_audio_minutes, 5.5)

    def test_record_multiple_transcription_calls(self):
        """Test recording multiple transcription calls."""
        m = metrics.Metrics()
        m.record_llm_transcription_call(3.0)
        m.record_llm_transcription_call(5.5)
        m.record_llm_transcription_call(2.5)
        self.assertEqual(m.llm_transcription_calls, 3)
        self.assertEqual(m.llm_transcription_audio_minutes, 11.0)  # 3.0 + 5.5 + 2.5

    def test_record_zero_minutes(self):
        """Test recording zero minutes."""
        m = metrics.Metrics()
        m.record_llm_transcription_call(0.0)
        self.assertEqual(m.llm_transcription_calls, 1)
        self.assertEqual(m.llm_transcription_audio_minutes, 0.0)


class TestRecordLLMSpeakerDetectionCall(unittest.TestCase):
    """Test record_llm_speaker_detection_call method."""

    def test_record_single_speaker_detection_call(self):
        """Test recording a single speaker detection call."""
        m = metrics.Metrics()
        m.record_llm_speaker_detection_call(input_tokens=100, output_tokens=50)
        self.assertEqual(m.llm_speaker_detection_calls, 1)
        self.assertEqual(m.llm_speaker_detection_input_tokens, 100)
        self.assertEqual(m.llm_speaker_detection_output_tokens, 50)

    def test_record_multiple_speaker_detection_calls(self):
        """Test recording multiple speaker detection calls."""
        m = metrics.Metrics()
        m.record_llm_speaker_detection_call(input_tokens=100, output_tokens=50)
        m.record_llm_speaker_detection_call(input_tokens=200, output_tokens=75)
        m.record_llm_speaker_detection_call(input_tokens=150, output_tokens=60)
        self.assertEqual(m.llm_speaker_detection_calls, 3)
        self.assertEqual(m.llm_speaker_detection_input_tokens, 450)  # 100 + 200 + 150
        self.assertEqual(m.llm_speaker_detection_output_tokens, 185)  # 50 + 75 + 60

    def test_record_zero_tokens(self):
        """Test recording zero tokens."""
        m = metrics.Metrics()
        m.record_llm_speaker_detection_call(input_tokens=0, output_tokens=0)
        self.assertEqual(m.llm_speaker_detection_calls, 1)
        self.assertEqual(m.llm_speaker_detection_input_tokens, 0)
        self.assertEqual(m.llm_speaker_detection_output_tokens, 0)


class TestRecordLLMSummarizationCall(unittest.TestCase):
    """Test record_llm_summarization_call method."""

    def test_record_single_summarization_call(self):
        """Test recording a single summarization call."""
        m = metrics.Metrics()
        m.record_llm_summarization_call(input_tokens=1000, output_tokens=500)
        self.assertEqual(m.llm_summarization_calls, 1)
        self.assertEqual(m.llm_summarization_input_tokens, 1000)
        self.assertEqual(m.llm_summarization_output_tokens, 500)

    def test_record_multiple_summarization_calls(self):
        """Test recording multiple summarization calls."""
        m = metrics.Metrics()
        m.record_llm_summarization_call(input_tokens=1000, output_tokens=500)
        m.record_llm_summarization_call(input_tokens=2000, output_tokens=800)
        m.record_llm_summarization_call(input_tokens=1500, output_tokens=600)
        self.assertEqual(m.llm_summarization_calls, 3)
        self.assertEqual(m.llm_summarization_input_tokens, 4500)  # 1000 + 2000 + 1500
        self.assertEqual(m.llm_summarization_output_tokens, 1900)  # 500 + 800 + 600

    def test_record_zero_tokens(self):
        """Test recording zero tokens."""
        m = metrics.Metrics()
        m.record_llm_summarization_call(input_tokens=0, output_tokens=0)
        self.assertEqual(m.llm_summarization_calls, 1)
        self.assertEqual(m.llm_summarization_input_tokens, 0)
        self.assertEqual(m.llm_summarization_output_tokens, 0)


class TestRecordLlmCleaningGiKgCall(unittest.TestCase):
    """Test record_llm_cleaning_call / record_llm_gi_call / record_llm_kg_call."""

    def test_record_cleaning_accumulates(self):
        """Cleaning calls and tokens aggregate like other LLM stages."""
        m = metrics.Metrics()
        m.record_llm_cleaning_call(100, 50)
        m.record_llm_cleaning_call(200, 25)
        self.assertEqual(m.llm_cleaning_calls, 2)
        self.assertEqual(m.llm_cleaning_input_tokens, 300)
        self.assertEqual(m.llm_cleaning_output_tokens, 75)

    def test_record_gi_accumulates(self):
        """GIL LLM calls aggregate across insights/evidence API calls."""
        m = metrics.Metrics()
        m.record_llm_gi_call(1000, 100)
        m.record_llm_gi_call(500, 80)
        self.assertEqual(m.llm_gi_calls, 2)
        self.assertEqual(m.llm_gi_input_tokens, 1500)
        self.assertEqual(m.llm_gi_output_tokens, 180)

    def test_record_kg_accumulates(self):
        """KG extract_kg_graph calls aggregate."""
        m = metrics.Metrics()
        m.record_llm_kg_call(4000, 500)
        m.record_llm_kg_call(1000, 200)
        self.assertEqual(m.llm_kg_calls, 2)
        self.assertEqual(m.llm_kg_input_tokens, 5000)
        self.assertEqual(m.llm_kg_output_tokens, 700)


class TestFinishIncludesLLMMetrics(unittest.TestCase):
    """Test that finish() includes LLM metrics in the output."""

    def test_finish_includes_llm_transcription_metrics(self):
        """Test that finish includes LLM transcription metrics."""
        m = metrics.Metrics()
        m.record_llm_transcription_call(10.5)
        m.record_llm_transcription_call(5.0)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_transcription_calls"], 2)
        self.assertEqual(result["llm_transcription_audio_minutes"], 15.5)

    def test_finish_includes_llm_speaker_detection_metrics(self):
        """Test that finish includes LLM speaker detection metrics."""
        m = metrics.Metrics()
        m.record_llm_speaker_detection_call(input_tokens=100, output_tokens=50)
        m.record_llm_speaker_detection_call(input_tokens=200, output_tokens=75)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_speaker_detection_calls"], 2)
        self.assertEqual(result["llm_speaker_detection_input_tokens"], 300)
        self.assertEqual(result["llm_speaker_detection_output_tokens"], 125)

    def test_finish_includes_llm_summarization_metrics(self):
        """Test that finish includes LLM summarization metrics."""
        m = metrics.Metrics()
        m.record_llm_summarization_call(input_tokens=1000, output_tokens=500)
        m.record_llm_summarization_call(input_tokens=2000, output_tokens=800)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_summarization_calls"], 2)
        self.assertEqual(result["llm_summarization_input_tokens"], 3000)
        self.assertEqual(result["llm_summarization_output_tokens"], 1300)

    def test_finish_rounds_audio_minutes(self):
        """Test that finish rounds audio minutes to 2 decimal places."""
        m = metrics.Metrics()
        m.record_llm_transcription_call(10.123456)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_transcription_audio_minutes"], 10.12)

    def test_finish_includes_all_llm_metrics_when_empty(self):
        """Test that finish includes all LLM metrics even when zero."""
        m = metrics.Metrics()

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        # Should include all LLM metrics with zero values
        self.assertEqual(result["llm_transcription_calls"], 0)
        self.assertEqual(result["llm_transcription_audio_minutes"], 0.0)
        self.assertEqual(result["llm_speaker_detection_calls"], 0)
        self.assertEqual(result["llm_speaker_detection_input_tokens"], 0)
        self.assertEqual(result["llm_speaker_detection_output_tokens"], 0)
        self.assertEqual(result["llm_summarization_calls"], 0)
        self.assertEqual(result["llm_summarization_input_tokens"], 0)
        self.assertEqual(result["llm_summarization_output_tokens"], 0)
        self.assertEqual(result["llm_cleaning_calls"], 0)
        self.assertEqual(result["llm_cleaning_input_tokens"], 0)
        self.assertEqual(result["llm_cleaning_output_tokens"], 0)
        self.assertEqual(result["llm_gi_calls"], 0)
        self.assertEqual(result["llm_gi_input_tokens"], 0)
        self.assertEqual(result["llm_gi_output_tokens"], 0)
        self.assertEqual(result["llm_gi_evidence_retries"], 0)
        self.assertEqual(result["llm_gi_evidence_rate_limit_sleep_sec"], 0.0)
        self.assertEqual(result["llm_kg_calls"], 0)
        self.assertEqual(result["llm_kg_input_tokens"], 0)
        self.assertEqual(result["llm_kg_output_tokens"], 0)
        self.assertEqual(result["llm_bundled_clean_summary_calls"], 0)
        self.assertEqual(result["llm_bundled_clean_summary_input_tokens"], 0)
        self.assertEqual(result["llm_bundled_clean_summary_output_tokens"], 0)
        self.assertEqual(result["llm_bundled_fallback_to_staged_count"], 0)
        self.assertEqual(result["total_episode_estimated_cost_usd"], 0.0)
        self.assertEqual(result["total_episode_prompt_tokens"], 0)
        self.assertEqual(result["total_episode_completion_tokens"], 0)
        self.assertIn("bundled_clean_summary", result["llm_token_totals_by_stage"])

    def test_finish_bundled_and_episode_cost_rollups(self):
        """Issue #477: bundled LLM counters and per-episode cost sum in finish()."""
        m = metrics.Metrics()
        m.record_llm_bundled_clean_summary_call(5000, 2000)
        m.record_llm_bundled_fallback_to_staged()
        m.update_episode_metrics(
            "ep1",
            prompt_tokens=100,
            completion_tokens=50,
            estimated_cost=0.012,
        )

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_bundled_clean_summary_calls"], 1)
        self.assertEqual(result["llm_bundled_clean_summary_input_tokens"], 5000)
        self.assertEqual(result["llm_bundled_clean_summary_output_tokens"], 2000)
        self.assertEqual(result["llm_bundled_fallback_to_staged_count"], 1)
        self.assertEqual(result["total_episode_estimated_cost_usd"], 0.012)
        self.assertEqual(result["total_episode_prompt_tokens"], 100)
        self.assertEqual(result["total_episode_completion_tokens"], 50)
        b = result["llm_token_totals_by_stage"]["bundled_clean_summary"]
        self.assertEqual(b["input"], 5000)
        self.assertEqual(b["output"], 2000)
        self.assertEqual(b["calls"], 1)

    def test_finish_includes_cleaning_gi_kg_llm_metrics(self):
        """finish() exposes cleaning / GIL / KG LLM counters when set."""
        m = metrics.Metrics()
        m.record_llm_cleaning_call(10, 5)
        m.record_llm_gi_call(100, 20)
        m.record_llm_kg_call(1000, 300)

        with patch("podcast_scraper.workflow.metrics.time.time", return_value=100.0):
            m._start_time = 100.0
            result = m.finish()

        self.assertEqual(result["llm_cleaning_calls"], 1)
        self.assertEqual(result["llm_cleaning_input_tokens"], 10)
        self.assertEqual(result["llm_cleaning_output_tokens"], 5)
        self.assertEqual(result["llm_gi_calls"], 1)
        self.assertEqual(result["llm_gi_input_tokens"], 100)
        self.assertEqual(result["llm_gi_output_tokens"], 20)
        self.assertEqual(result["llm_kg_calls"], 1)
        self.assertEqual(result["llm_kg_input_tokens"], 1000)
        self.assertEqual(result["llm_kg_output_tokens"], 300)


class TestProviderRetryAttribution(unittest.TestCase):
    """#988: per-stage 503 attribution surfaced via metrics.json."""

    def test_record_provider_retry_aggregates_by_stage_and_reason(self):
        m = metrics.Metrics()
        m.record_provider_retry("summarization", "503")
        m.record_provider_retry("summarization", "503")
        m.record_provider_retry("summarization", "429")
        m.record_provider_retry("gi", "503")
        self.assertEqual(
            m.llm_retry_reasons,
            {"summarization": {"503": 2, "429": 1}, "gi": {"503": 1}},
        )

    def test_record_provider_retry_ignores_empty_inputs(self):
        m = metrics.Metrics()
        m.record_provider_retry("", "503")
        m.record_provider_retry("summarization", "")
        m.record_provider_retry(None, None)  # type: ignore[arg-type]
        self.assertEqual(m.llm_retry_reasons, {})

    def test_finish_includes_llm_retry_reasons(self):
        m = metrics.Metrics()
        m.record_provider_retry("summarization", "503")
        m.record_provider_retry("kg", "connection_reset")
        result = m.finish()
        self.assertIn("llm_retry_reasons", result)
        self.assertEqual(
            result["llm_retry_reasons"],
            {"summarization": {"503": 1}, "kg": {"connection_reset": 1}},
        )

    def test_finish_empty_when_no_retries_recorded(self):
        m = metrics.Metrics()
        result = m.finish()
        self.assertEqual(result["llm_retry_reasons"], {})

    def test_record_provider_retry_thread_safety(self):
        import threading as _threading

        m = metrics.Metrics()

        def worker():
            for _ in range(100):
                m.record_provider_retry("summarization", "503")

        threads = [_threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # 4 threads × 100 retries each
        self.assertEqual(m.llm_retry_reasons, {"summarization": {"503": 400}})


class TestDiarizationRollups(unittest.TestCase):
    """o11y P1: diarization is now visible in run-level metrics (was manifest-only)."""

    def test_record_diarization_accumulates_and_exports(self):
        m = metrics.Metrics()
        m.record_diarization(num_speakers=4, speech_seconds=1553.0, cost_usd=0.004)
        m.record_diarization(num_speakers=2, speech_seconds=600.0)  # local diarizer, no cost
        out = m.finish()
        self.assertEqual(out["diarization_episodes"], 2)
        self.assertEqual(out["diarization_speakers_total"], 6)
        self.assertEqual(out["diarization_speech_seconds_total"], 2153.0)
        self.assertAlmostEqual(out["diarization_cost_usd"], 0.004, places=6)

    def test_record_diarization_thread_safe(self):
        import threading

        m = metrics.Metrics()

        def worker():
            for _ in range(100):
                m.record_diarization(num_speakers=2, speech_seconds=1.0, cost_usd=0.001)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        out = m.finish()
        self.assertEqual(out["diarization_episodes"], 400)
        self.assertEqual(out["diarization_speakers_total"], 800)
        self.assertAlmostEqual(out["diarization_cost_usd"], 0.4, places=6)


class TestStageSummaryInfoLine(unittest.TestCase):
    """o11y P2: log_metrics emits a compact per-stage summary at INFO (detail stays DEBUG)."""

    def test_log_metrics_emits_info_stage_summary(self):
        m = metrics.Metrics()
        m.transcripts_transcribed = 3
        m.record_diarization(num_speakers=4, speech_seconds=100.0)
        m.gi_artifacts_generated = 2
        with self.assertLogs("podcast_scraper.workflow.metrics", level="INFO") as cm:
            m.log_metrics()
        info_lines = [r for r in cm.output if r.startswith("INFO")]
        self.assertTrue(any("Stage summary" in line for line in info_lines))
        self.assertTrue(any("ASR:3" in line for line in info_lines))
        self.assertTrue(any("diar:1ep/4spk" in line for line in info_lines))


class TestEpisodeCostReconciliation(unittest.TestCase):
    """o11y P1: GI/KG per-episode cost is folded back into EpisodeMetrics so the per-episode total
    stops undercounting (metadata-gen calls update_episode_metrics again with GI+KG cost)."""

    def test_second_update_accumulates_gi_kg_cost(self):
        m = metrics.Metrics()
        m.update_episode_metrics("ep1", estimated_cost=0.010)  # transcribe + summary
        m.update_episode_metrics("ep1", estimated_cost=0.005)  # GI/KG reconciliation (new)
        result = m.finish()
        # same episode, accumulated — not two separate rows, not overwritten
        self.assertEqual(result["total_episode_estimated_cost_usd"], 0.015)


if __name__ == "__main__":
    unittest.main()
