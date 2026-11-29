"""Unit tests for scripts/acceptance/run_acceptance_tests.py helpers."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from podcast_scraper.rss.feed_cache import ENV_RSS_CACHE_DIR

# Add scripts/acceptance to path so we can import run_acceptance_tests
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_SCRIPTS_ACCEPTANCE = _PROJECT_ROOT / "scripts" / "acceptance"
if str(_SCRIPTS_ACCEPTANCE) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_ACCEPTANCE))

from run_acceptance_tests import (  # noqa: E402
    _apply_per_run_wall_budget_failure,
    _assess_vector_index_run,
    _estimate_llm_cost_usd_from_stdout_log,
    _extract_provider_info,
    _line_is_debug_for_console_filter,
    _resolved_per_run_wall_seconds,
    _strict_vector_index_requested,
    apply_session_rss_cache_env,
    collect_logs_from_output,
    compute_walltime_vs_baseline_summary,
    EXIT_PER_RUN_WALL_BUDGET,
    filter_fast_configs,
    WALLTIME_REGRESSION_RATIO,
)


@pytest.mark.unit
class TestExtractProviderInfo:
    """Tests for _extract_provider_info."""

    def test_whisper_provider_missing_whisper_model_defaults_to_base_en(self):
        """When transcription_provider is whisper and whisper_model is missing, default is base.en.

        This matches Config default in config.py so acceptance reports reflect what the service
        actually used. Prevents reporting 'base' when the app used base.en.
        """
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("transcription_provider: whisper\n")
            config_path = Path(f.name)

        try:
            info = _extract_provider_info(config_path)
            assert info.get("transcription_provider") == "whisper"
            assert info.get("transcription_model") == "base.en"
        finally:
            config_path.unlink(missing_ok=True)

    def test_whisper_provider_explicit_whisper_model_preserved(self):
        """Explicit whisper_model in config is preserved."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("transcription_provider: whisper\nwhisper_model: tiny.en\n")
            config_path = Path(f.name)

        try:
            info = _extract_provider_info(config_path)
            assert info.get("transcription_model") == "tiny.en"
        finally:
            config_path.unlink(missing_ok=True)


@pytest.mark.unit
class TestLineIsDebugForConsoleFilter:
    """Tests for DEBUG line filtering when streaming to console."""

    def test_detects_levelname_debug(self):
        assert _line_is_debug_for_console_filter(
            "2026-01-01 12:00:00,000 - podcast_scraper - DEBUG - msg"
        )

    def test_detects_debug_prefix(self):
        assert _line_is_debug_for_console_filter("DEBUG root: something")

    def test_not_debug_for_info(self):
        assert not _line_is_debug_for_console_filter(
            "2026-01-01 12:00:00,000 INFO podcast_scraper.workflow: ok"
        )

    def test_not_debug_for_warning(self):
        assert not _line_is_debug_for_console_filter("WARNING: disk almost full")

    def test_empty_line_not_debug(self):
        assert not _line_is_debug_for_console_filter("")


@pytest.mark.unit
class TestFilterFastConfigs:
    """Tests for filter_fast_configs (--fast-only)."""

    def test_filter_keeps_only_stems_in_set(self):
        """Only configs whose stem is in fast_stems are kept."""
        fast_stems = {"fast_dev_single", "fast_cloud_balanced_multi"}
        configs = [
            Path("sessions/x/materialized/fast_dev_single.yaml"),
            Path("sessions/x/materialized/fast_cloud_balanced_single.yaml"),
            Path("sessions/x/materialized/fast_cloud_balanced_multi.yaml"),
        ]
        out = filter_fast_configs(configs, fast_stems)
        assert len(out) == 2
        assert out[0].stem == "fast_dev_single"
        assert out[1].stem == "fast_cloud_balanced_multi"

    def test_filter_empty_stems_returns_all(self):
        """When fast_stems is empty, all configs are returned."""
        configs = [Path("a/fast_cloud_balanced_single.yaml")]
        assert filter_fast_configs(configs, set()) == configs


@pytest.mark.unit
class TestApplySessionRssCacheEnv:
    """Tests for apply_session_rss_cache_env (acceptance session RSS feed cache)."""

    def test_creates_rss_cache_dir_and_sets_env(self, tmp_path, monkeypatch):
        """Session rss_cache exists and PODCAST_SCRAPER_RSS_CACHE_DIR points to it.

        setenv-then-delenv, not delenv alone: monkeypatch only restores what it RECORDED, and
        `delenv(..., raising=False)` on an already-absent name records nothing. The function under
        test then sets the variable process-wide and nothing ever unsets it, so every later test in
        the session reads a stale RSS cache dir — which silently changes what feed content they
        see. That leak made three integration tests fail whenever this file ran before them
        (wrong episode count, no hosts detected, a fetch failure that never raised because the
        cached copy was served instead of the mocked fetch).
        """
        monkeypatch.setenv(ENV_RSS_CACHE_DIR, "")  # recorded, so teardown restores the original
        monkeypatch.delenv(ENV_RSS_CACHE_DIR)
        session_dir = tmp_path / "sessions" / "session_abc"
        session_dir.mkdir(parents=True)

        rss_cache = apply_session_rss_cache_env(session_dir)

        expected = (session_dir / "rss_cache").resolve()
        assert rss_cache == expected
        assert rss_cache.is_dir()
        assert os.environ[ENV_RSS_CACHE_DIR] == str(rss_cache)


@pytest.mark.unit
class TestEstimateLlmCostAcceptance:
    """Regression: multi-feed cost from stdout when metrics are nested."""

    def test_stdout_log_sums_total_estimated_cost_lines(self, tmp_path):
        """Parses every 'Total estimated cost: $X' line (e.g. per-feed summaries)."""
        p = tmp_path / "stdout.log"
        p.write_text(
            "x\nTotal estimated cost: $0.01\ny\nTotal estimated cost: $0.02\n",
            encoding="utf-8",
        )
        assert _estimate_llm_cost_usd_from_stdout_log(p) == pytest.approx(0.03)

    def test_nested_metrics_summed_with_monkeypatch(self, tmp_path, monkeypatch):
        """rglob metrics.json under run dir each contribute to the total."""
        import run_acceptance_tests as rat

        (tmp_path / "config.original.yaml").write_text(
            "rss: https://example.com/feed.xml\noutput_dir: .\nmax_episodes: 1\n",
            encoding="utf-8",
        )
        (tmp_path / "feeds" / "a" / "run_x").mkdir(parents=True)
        (tmp_path / "feeds" / "b" / "run_y").mkdir(parents=True)
        (tmp_path / "feeds" / "a" / "run_x" / "metrics.json").write_text("{}", encoding="utf-8")
        (tmp_path / "feeds" / "b" / "run_y" / "metrics.json").write_text("{}", encoding="utf-8")

        def fake_est(_cfg, _d):
            return 0.04

        monkeypatch.setattr(rat, "estimated_llm_cost_usd_from_metrics_dict", fake_est)
        total = rat._estimate_llm_cost_usd_for_run_dir(tmp_path)
        assert total == pytest.approx(0.08)


@pytest.mark.unit
class TestAssessVectorIndexRun:
    """LanceDB search-index health flags for acceptance run_data / strict mode."""

    def test_missing_index_with_episodes_is_fail(self, tmp_path):
        from podcast_scraper.config import Config

        # vector_search on + episodes processed, but no LanceDB index on disk → fail.
        cfg = Config(rss="https://example.com/f.xml", output_dir=str(tmp_path), max_episodes=1)
        cfg = cfg.model_copy(update={"vector_search": True})
        ok, note = _assess_vector_index_run(tmp_path, cfg, episodes_processed=3, is_dry_run=False)
        assert ok is False
        assert note == "missing_lance_index"

    def test_empty_index_with_episodes_is_fail(self, tmp_path):
        from podcast_scraper.config import Config

        cfg = Config(rss="https://example.com/f.xml", output_dir=str(tmp_path), max_episodes=1)
        cfg = cfg.model_copy(update={"vector_search": True})
        # Index dir exists but has zero indexed rows → strict failure.
        with patch(
            "podcast_scraper.search.lance_index_stats.read_lance_index_stats",
            return_value=MagicMock(total_vectors=0),
        ):
            ok, note = _assess_vector_index_run(
                tmp_path, cfg, episodes_processed=3, is_dry_run=False
            )
        assert ok is False
        assert "empty" in note

    def test_indexed_with_episodes_ok(self, tmp_path):
        from podcast_scraper.config import Config

        cfg = Config(rss="https://example.com/f.xml", output_dir=str(tmp_path), max_episodes=1)
        cfg = cfg.model_copy(update={"vector_search": True})
        with patch(
            "podcast_scraper.search.lance_index_stats.read_lance_index_stats",
            return_value=MagicMock(total_vectors=12),
        ):
            ok, note = _assess_vector_index_run(
                tmp_path, cfg, episodes_processed=3, is_dry_run=False
            )
        assert ok is True
        assert note == "indexed"

    def test_vector_search_off_skips(self, tmp_path):
        from podcast_scraper.config import Config

        cfg = Config(rss="https://example.com/f.xml", output_dir=str(tmp_path), max_episodes=1)
        cfg = cfg.model_copy(update={"vector_search": False})
        ok, note = _assess_vector_index_run(tmp_path, cfg, episodes_processed=3, is_dry_run=False)
        assert ok is True
        assert note == "vector_search_off"


@pytest.mark.unit
class TestCollectLogsLineTotals:
    """Repeated WARNING lines contribute to warning_lines_total once per line."""

    def test_repeated_warnings_count_lines_and_distinct(self, tmp_path):
        p = tmp_path / "stderr.log"
        line = "2026-01-01 12:00:00,000 WARNING sentence_transformers.SentenceTransformer: spam\n"
        p.write_text(line * 4, encoding="utf-8")
        out = collect_logs_from_output(tmp_path)
        assert out["warning_lines_total"] == 4
        assert out["warning_count_distinct"] == 1
        assert len(out["warnings"]) == 1


@pytest.mark.unit
class TestStrictVectorIndexEnv:
    def test_strict_vector_index_env_truthy(self, monkeypatch):
        monkeypatch.setenv("STRICT_VECTOR_INDEX", "1")
        assert _strict_vector_index_requested() is True
        monkeypatch.setenv("STRICT_VECTOR_INDEX", "0")
        assert _strict_vector_index_requested() is False


@pytest.mark.unit
class TestPerRunWallBudgetResolution:
    """``ACCEPTANCE_PER_RUN_WALL_SECONDS`` / ``--per-run-wall-seconds`` resolution."""

    def test_default_600_without_env(self, monkeypatch):
        monkeypatch.delenv("ACCEPTANCE_PER_RUN_WALL_SECONDS", raising=False)
        assert _resolved_per_run_wall_seconds(None) == 600

    def test_cli_override(self, monkeypatch):
        monkeypatch.delenv("ACCEPTANCE_PER_RUN_WALL_SECONDS", raising=False)
        assert _resolved_per_run_wall_seconds(120) == 120

    def test_env_override_when_cli_none(self, monkeypatch):
        monkeypatch.setenv("ACCEPTANCE_PER_RUN_WALL_SECONDS", "42")
        assert _resolved_per_run_wall_seconds(None) == 42

    def test_zero_disables(self, monkeypatch):
        assert _resolved_per_run_wall_seconds(0) == 0


@pytest.mark.unit
class TestWalltimeVsBaselineSummary:
    """Baseline wall-clock comparison (≥25% slower)."""

    def test_flags_regression_at_exactly_threshold(self, tmp_path):
        bid = "b1"
        bdir = tmp_path / "baselines" / bid
        bdir.mkdir(parents=True)
        baseline = {"runs": [{"config_name": "cfg_a", "duration_seconds": 100.0}]}
        (bdir / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
        threshold_wall = 100.0 * WALLTIME_REGRESSION_RATIO
        summ = compute_walltime_vs_baseline_summary(
            [{"config_name": "cfg_a", "wall_clock_seconds": threshold_wall}],
            bid,
            tmp_path,
        )
        assert summ is not None
        assert len(summ["regressions_ge_threshold"]) == 1

    def test_no_flag_just_below_threshold(self, tmp_path):
        bid = "b1"
        bdir = tmp_path / "baselines" / bid
        bdir.mkdir(parents=True)
        baseline = {"runs": [{"config_name": "cfg_a", "duration_seconds": 100.0}]}
        (bdir / "baseline.json").write_text(json.dumps(baseline), encoding="utf-8")
        wall = 100.0 * WALLTIME_REGRESSION_RATIO - 0.02
        summ = compute_walltime_vs_baseline_summary(
            [{"config_name": "cfg_a", "wall_clock_seconds": wall}],
            bid,
            tmp_path,
        )
        assert summ is not None
        assert summ["regressions_ge_threshold"] == []


@pytest.mark.unit
class TestApplyPerRunWallBudgetFailure:
    """Post-run wall budget mutates ``run_data`` and rewrites ``run_data.json``."""

    def test_exceed_marks_failed_when_service_ok(self, tmp_path):
        rd = {
            "config_name": "x",
            "duration_seconds": 700.0,
            "wall_clock_seconds": 700.0,
            "exit_code": 0,
            "output_dir": str(tmp_path),
        }
        (tmp_path / "run_data.json").write_text("{}", encoding="utf-8")
        _apply_per_run_wall_budget_failure(rd, 600)
        assert rd["exit_code"] == EXIT_PER_RUN_WALL_BUDGET
        assert rd["per_run_wall_budget_exceeded"] is True
        data = json.loads((tmp_path / "run_data.json").read_text(encoding="utf-8"))
        assert data["exit_code"] == EXIT_PER_RUN_WALL_BUDGET

    def test_within_budget_unchanged(self, tmp_path):
        rd = {
            "config_name": "x",
            "duration_seconds": 10.0,
            "wall_clock_seconds": 10.0,
            "exit_code": 0,
            "output_dir": str(tmp_path),
        }
        _apply_per_run_wall_budget_failure(rd, 600)
        assert rd["exit_code"] == 0
        assert rd.get("per_run_wall_budget_exceeded") is False


@pytest.mark.unit
class TestRunDatabase:
    """Each acceptance run's pipeline gets a database of its own (the index is built from rows)."""

    def test_a_run_gets_a_database_named_for_it_and_its_child_gets_the_url(self, monkeypatch):
        import run_acceptance_tests as rat

        from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL

        monkeypatch.setenv(ENV_PIPELINE_RW_URL, "")
        monkeypatch.setenv("PODCAST_TEST_DATABASE_URL", "postgresql://u:p@h:5432/postgres")
        made = []

        def fake_create(server, name):
            made.append((server, name))
            return f"postgresql://u:p@h:5432/{name}"

        monkeypatch.setattr("podcast_scraper.db.migrate.create_database", fake_create)
        one = rat._run_database_url("fast_dev_single_session_1")
        two = rat._run_database_url("fast_dev_single_session_2")
        assert one != two
        assert [server for server, _ in made] == ["postgresql://u:p@h:5432/postgres"] * 2
        assert all(name.startswith("acceptance_") and len(name) <= 63 for _, name in made)
        assert rat._acceptance_subprocess_env(one)[ENV_PIPELINE_RW_URL] == one

    def test_an_explicit_pipeline_url_is_left_alone(self, monkeypatch):
        import run_acceptance_tests as rat

        from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL

        monkeypatch.setenv(ENV_PIPELINE_RW_URL, "postgresql://u:p@h:5432/mine")
        monkeypatch.setenv("PODCAST_TEST_DATABASE_URL", "postgresql://u:p@h:5432/postgres")
        monkeypatch.setattr(
            "podcast_scraper.db.migrate.create_database",
            MagicMock(side_effect=AssertionError("no database is made")),
        )
        assert rat._run_database_url("any") is None
        env = rat._acceptance_subprocess_env(None)
        assert env[ENV_PIPELINE_RW_URL] == "postgresql://u:p@h:5432/mine"

    def test_without_a_server_no_database_is_made(self, monkeypatch):
        import run_acceptance_tests as rat

        from podcast_scraper.db.settings import ENV_PIPELINE_RW_URL

        monkeypatch.setenv(ENV_PIPELINE_RW_URL, "")
        monkeypatch.setenv("PODCAST_TEST_DATABASE_URL", "")
        assert rat._run_database_url("any") is None
