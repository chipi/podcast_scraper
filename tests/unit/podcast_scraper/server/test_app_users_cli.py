"""Unit tests for the operator user-admin CLI (#1064)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest

from podcast_scraper.db import reset_engines
from podcast_scraper.extensions import Extension, PlanFeature, use_extensions
from podcast_scraper.server import app_plan_store, app_users_cli
from podcast_scraper.server.app_audit import read_audit
from podcast_scraper.server.app_user_store import get_or_create_user, get_user, User
from tests._database import worker_database_url


def _stored(root: Path, user_id: str) -> User:
    """The stored user, which the test has just written."""
    user = get_user(root, user_id)
    assert user is not None
    return user


def _seed(data_dir: Path) -> User:
    return get_or_create_user(
        data_dir, provider="google", subject="s1", email="a@x.com", name="Alice"
    )


def test_list(tmp_path: Path, capsys) -> None:
    _seed(tmp_path)
    assert app_users_cli.main(["--data-dir", str(tmp_path), "list"]) == 0
    assert "a@x.com" in capsys.readouterr().out


def test_disable_then_enable(tmp_path: Path) -> None:
    user = _seed(tmp_path)
    assert app_users_cli.main(["--data-dir", str(tmp_path), "disable", user.user_id]) == 0
    loaded = get_user(tmp_path, user.user_id)
    assert loaded is not None and loaded.disabled is True
    assert app_users_cli.main(["--data-dir", str(tmp_path), "enable", user.user_id]) == 0
    loaded = get_user(tmp_path, user.user_id)
    assert loaded is not None and loaded.disabled is False


def test_delete(tmp_path: Path) -> None:
    user = _seed(tmp_path)
    assert app_users_cli.main(["--data-dir", str(tmp_path), "delete", user.user_id]) == 0
    assert get_user(tmp_path, user.user_id) is None


def test_export(tmp_path: Path, capsys) -> None:
    user = _seed(tmp_path)
    assert app_users_cli.main(["--data-dir", str(tmp_path), "export", user.user_id]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["email"] == "a@x.com"
    assert data["user_id"] == user.user_id


def test_export_carries_the_plan(tmp_path: Path, capsys) -> None:
    user = _seed(tmp_path)
    assert app_users_cli.main(["--data-dir", str(tmp_path), "export", user.user_id]) == 0
    assert json.loads(capsys.readouterr().out)["plan"] == "premium"


def test_set_plan_writes_the_plan_and_audits_a_change_once(tmp_path: Path, capsys) -> None:
    user = _seed(tmp_path)
    args = ["--data-dir", str(tmp_path), "set-plan", user.user_id, "free"]

    assert app_users_cli.main(args) == 0
    assert app_users_cli.main(args) == 0  # unchanged: nothing more to record

    assert _stored(tmp_path, user.user_id).plan == "free"
    records = [
        r for r in read_audit(tmp_path / "audit.jsonl") if r.get("action") == "admin.user.plan"
    ]
    assert [(r["by"], r["user"], r["plan"]) for r in records] == [("cli", user.user_id, "free")]


def test_set_plan_on_an_unknown_user_exits_nonzero(tmp_path: Path, capsys) -> None:
    assert app_users_cli.main(["--data-dir", str(tmp_path), "set-plan", "u_nope", "free"]) == 1
    assert "unknown user u_nope" in capsys.readouterr().out


def test_list_marks_a_free_account_only(tmp_path: Path, capsys) -> None:
    free = _seed(tmp_path)
    paid = get_or_create_user(tmp_path, provider="google", subject="s2", email="b@x.com", name="Bo")
    assert app_users_cli.main(["--data-dir", str(tmp_path), "set-plan", free.user_id, "free"]) == 0
    capsys.readouterr()

    assert app_users_cli.main(["--data-dir", str(tmp_path), "list"]) == 0

    lines = {line.split("\t")[0]: line for line in capsys.readouterr().out.splitlines()}
    assert lines[free.user_id].endswith("Alice [free]")
    assert lines[paid.user_id].endswith("Bo")


def test_unknown_user_exits_nonzero(tmp_path: Path) -> None:
    assert app_users_cli.main(["--data-dir", str(tmp_path), "disable", "u_nope"]) == 1


def test_grant_mcp_all_grants_the_old_default_and_skips_a_deliberate_revoke(
    tmp_path, capsys
) -> None:
    """Profiles from before the default-on change (2026-10-16) hold mcp_access=false for everyone
    never granted. grant-mcp-all fixes those, but not a user an admin revoked on purpose: the
    audit log's latest admin.user.mcp_access entry decides. Dry run writes nothing."""

    from podcast_scraper.server.app_user_store import get_or_create_user, set_mcp_access
    from podcast_scraper.server.app_users_cli import main as cli_main

    old = get_or_create_user(tmp_path, provider="google", subject="old", email="o@x.com", name="O")
    revoked = get_or_create_user(
        tmp_path, provider="google", subject="rev", email="r@x.com", name="R"
    )
    has = get_or_create_user(tmp_path, provider="google", subject="has", email="h@x.com", name="H")
    set_mcp_access(tmp_path, old.user_id, False)  # as written by the old default
    set_mcp_access(tmp_path, revoked.user_id, False)
    audit: list[dict[str, object]] = [
        {
            "action": "admin.user.mcp_access",
            "by": "admin",
            "user": revoked.user_id,
            "mcp_access": True,
        },
        {
            "action": "admin.user.mcp_access",
            "by": "admin",
            "user": revoked.user_id,
            "mcp_access": False,
        },
        {"event": "mcp.token.issued", "user": old.user_id},
    ]
    from podcast_scraper.server.app_audit import append_audit

    for record in audit:
        append_audit(tmp_path / "audit.jsonl", record)

    assert cli_main(["--data-dir", str(tmp_path), "grant-mcp-all"]) == 0
    assert _stored(tmp_path, old.user_id).mcp_access is False  # dry run
    assert "would grant " + old.user_id in capsys.readouterr().out

    assert cli_main(["--data-dir", str(tmp_path), "grant-mcp-all", "--apply"]) == 0
    out = capsys.readouterr()
    assert _stored(tmp_path, old.user_id).mcp_access is True
    assert _stored(tmp_path, revoked.user_id).mcp_access is False
    assert _stored(tmp_path, has.user_id).mcp_access is True
    assert "skip    " + revoked.user_id in out.out
    assert "1 granted, 1 already had it, 1 skipped" in out.err


def test_main_drops_root_to_the_data_dir_owner(tmp_path: Path, monkeypatch) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(app_users_cli, "drop_root_to_owner", seen.append)
    app_users_cli.main(["--data-dir", str(tmp_path), "list"])
    assert seen == [tmp_path]


def _plan_policy(data_dir: Path, *args: str) -> int:
    return app_users_cli.main(["--data-dir", str(data_dir), "plan-policy", *args])


def _policy_records(data_dir: Path) -> list[tuple[object, ...]]:
    return [
        (r["by"], r["free_features"], r["default_plan"])
        for r in read_audit(data_dir / "audit.jsonl")
        if r.get("action") == "admin.plan_policy.replace"
    ]


_EMPTY = (
    "no feature catalogue: no extension is loaded in this process, "
    "so a free account gets nothing here"
)


def test_plan_policy_show_without_a_catalogue_prints_the_ids(tmp_path: Path, capsys) -> None:
    with use_extensions([]):
        assert _plan_policy(tmp_path, "show") == 0
        out = capsys.readouterr()
        assert out.out.splitlines() == [
            "plane: player",
            "default plan: premium",
            "free features: none",
            _EMPTY,
        ]
        assert "no policy saved" in out.err

        app_plan_store.save_policy(["b", "a"], "free")
        assert _plan_policy(tmp_path, "show") == 0
        out = capsys.readouterr()
        assert out.out.splitlines() == [
            "plane: player",
            "default plan: free",
            "free features: a, b",
            _EMPTY,
            "not in the catalogue (kept, not applied): a, b",
        ]
        assert out.err == ""


_CLI_CATALOGUE = (
    PlanFeature("insights", "Insights"),
    PlanFeature("moments", "Moments", requires=("insights",)),
    PlanFeature("trends", "Trends", requires=("moments",)),
)


@pytest.fixture
def catalogue() -> Iterator[None]:
    with use_extensions([Extension(name="fake", plan_features=lambda: _CLI_CATALOGUE)]):
        yield


def test_plan_policy_show_marks_the_catalogue(tmp_path: Path, capsys, catalogue: None) -> None:
    app_plan_store.save_policy(["insights", "trends", "ghost"], "premium")

    assert _plan_policy(tmp_path, "show") == 0

    assert capsys.readouterr().out.splitlines()[3:] == [
        "insights\tgranted\tInsights",
        "moments\tnot granted\tMoments (requires insights)",
        "trends\tgranted, off: needs moments\tTrends (requires moments)",
        "not in the catalogue (kept, not applied): ghost",
    ]


def test_plan_policy_show_names_every_missing_requirement(
    tmp_path: Path, capsys, catalogue: None
) -> None:
    app_plan_store.save_policy(["trends"], "premium")

    assert _plan_policy(tmp_path, "show") == 0

    assert "trends\tgranted, off: needs insights, moments\t" in capsys.readouterr().out


def test_plan_policy_grant_warns_about_an_id_outside_the_catalogue_and_keeps_it(
    tmp_path: Path, capsys, catalogue: None
) -> None:
    assert _plan_policy(tmp_path, "grant", "insights", "typo", "ghost") == 0

    assert capsys.readouterr().out.splitlines() == [
        "plane: player",
        "warning: not in the catalogue (kept, not applied): ghost, typo",
        "default plan: premium",
        "free features: ghost, insights, typo",
    ]
    assert app_plan_store.load_policy().free_features == ("ghost", "insights", "typo")


def test_plan_policy_grant_with_no_catalogue_says_so_once(tmp_path: Path, capsys) -> None:
    with use_extensions([]):
        assert _plan_policy(tmp_path, "grant", "b", "a") == 0

    assert capsys.readouterr().out.splitlines() == [
        "plane: player",
        _EMPTY,
        "default plan: premium",
        "free features: a, b",
    ]


@pytest.mark.parametrize(
    "args", [("show",), ("grant", "not ok"), ("revoke", "a"), ("default", "premium")]
)
def test_plan_policy_output_starts_with_the_plane_it_used(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch, args: tuple[str, ...]
) -> None:
    reset_engines()
    url = worker_database_url()
    assert url is not None
    monkeypatch.setenv("PODCAST_DATABASE_URL", url)
    monkeypatch.setenv("PODCAST_DB_PLANE", "operator")
    try:
        _plan_policy(tmp_path, *args)
        assert capsys.readouterr().out.splitlines()[0] == "plane: operator"
    finally:
        reset_engines()


def test_plan_policy_show_without_a_database_says_file_store(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_engines()
    monkeypatch.delenv("PODCAST_DATABASE_URL", raising=False)

    assert _plan_policy(tmp_path, "show") == 0

    assert capsys.readouterr().out.splitlines()[0] == "file store"


@pytest.mark.parametrize("saved_before", [False, True])
def test_two_grants_at_once_both_land(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_before: bool
) -> None:
    """The first grant is held between its read and its write while the second one runs."""
    if saved_before:
        app_plan_store.save_policy(["old"], "premium")
    read, release = threading.Event(), threading.Event()
    normalize = app_plan_store.normalize_feature_ids

    def held(ids: Iterable[str]) -> tuple[str, ...]:
        if not read.is_set():
            read.set()
            assert release.wait(10)
        return normalize(ids)

    monkeypatch.setattr(app_plan_store, "normalize_feature_ids", held)
    codes: list[int] = []

    def grant(feature_id: str) -> threading.Thread:
        thread = threading.Thread(
            target=lambda: codes.append(_plan_policy(tmp_path, "grant", feature_id))
        )
        thread.start()
        return thread

    first = grant("a")
    assert read.wait(10)
    second = grant("b")
    second.join(1)  # it finishes here, or it waits for the first one's row
    release.set()
    first.join(10)
    second.join(10)

    expected = ("a", "b", "old") if saved_before else ("a", "b")
    assert codes == [0, 0]
    assert app_plan_store.load_policy().free_features == expected


def test_plan_policy_grant_revoke_and_default_write_and_audit_each_change(
    tmp_path: Path, capsys
) -> None:
    assert _plan_policy(tmp_path, "grant", "b", "a") == 0
    assert _plan_policy(tmp_path, "grant", "a") == 0  # unchanged: nothing written
    assert _plan_policy(tmp_path, "default", "free") == 0
    assert _plan_policy(tmp_path, "revoke", "b", "never-granted") == 0

    assert app_plan_store.load_policy() == app_plan_store.PlanPolicy(("a",), "free", True)
    assert _policy_records(tmp_path) == [
        ("cli", ["a", "b"], "premium"),
        ("cli", ["a", "b"], "free"),
        ("cli", ["a"], "free"),
    ]
    assert capsys.readouterr().out.splitlines()[-1] == "free features: a"


def test_plan_policy_commands_that_change_nothing_write_no_row(tmp_path: Path) -> None:
    assert _plan_policy(tmp_path, "revoke", "a") == 0
    assert _plan_policy(tmp_path, "default", "premium") == 0
    assert app_plan_store.load_policy().persisted is False
    assert _policy_records(tmp_path) == []


def test_plan_policy_refuses_a_bad_id_and_a_bad_plan(tmp_path: Path, capsys) -> None:
    assert _plan_policy(tmp_path, "grant", "ok", "not ok") == 1
    assert "not a feature id: 'not ok'" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        _plan_policy(tmp_path, "default", "gold")
    assert exit_info.value.code == 2
    assert app_plan_store.load_policy().persisted is False


def test_plan_policy_audit_keeps_what_the_policy_was(tmp_path: Path) -> None:
    assert _plan_policy(tmp_path, "grant", "a") == 0
    assert _plan_policy(tmp_path, "default", "free") == 0

    assert [
        (r["previous_free_features"], r["previous_default_plan"])
        for r in read_audit(tmp_path / "audit.jsonl")
        if r.get("action") == "admin.plan_policy.replace"
    ] == [([], "premium"), (["a"], "premium")]
