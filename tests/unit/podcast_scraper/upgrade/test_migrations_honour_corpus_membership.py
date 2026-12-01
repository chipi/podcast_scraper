"""Migrations must touch only SERVED copies, and a mispaired episode must never demote silently.

Two defects found during the #2097 chain (2026-09-22), both filed and deferred at the time because
changing what three no-undo migrations select, days before running them irreversibly on prod, was
riskier than the defect. The migration has since run, so they are actionable.

DEFECT 1 — the migrations were the corpus's one consumer that ignored its own membership rule.
``search.corpus_scope.dedupe_metadata_paths_newest_run_per_episode`` is documented there as the
"Central corpus-membership rule"; the serving layer and the repair route both honour it; m0007 /
m0009 / m0010 globbed ``rglob`` and rewrote every run copy. Measured on prod: 2,312 globbed vs
2,002 served = 310 superseded copies that are never served, never searched, and cannot be repaired.

That is not merely wasted work. A superseded copy can hold a roster from before a repair, and on
one of them m0009 demoted Krishna Rao — a real guest — from guest to mentioned.

DEFECT 2 — the hand-read guard was blind to its own failure mode. m0009 flags a demotion for
hand-read when the node also carried a voice, but voices are read from the episode's GI/KG graph;
if the roster is wrong, that graph was built from ANOTHER episode's transcript, so the voices
belong to other people, the demoted person has none, and the guard says nothing. Krishna Rao
carried no ``[HAD A VOICE]`` marker and never reached the 59-entry hand-read list.
"""

from __future__ import annotations

import json
from pathlib import Path

from podcast_scraper.upgrade.corpus_selection import select_served_artifacts

FEED_ID = "sha256:feed-aaa"
EP_ID = "ep-krishna"


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _episode(corpus: Path, run: str, stem: str, *, transcript: str | None = None) -> Path:
    """Write a metadata + kg pair under ``feeds/f/<run>/`` and return the kg path."""
    base = corpus / "feeds" / "f" / run
    content = {"transcript_file_path": f"transcripts/{transcript}"} if transcript else {}
    _write(
        base / "metadata" / f"{stem}.metadata.json",
        {
            "episode": {"episode_id": EP_ID, "title": "Anthropic's CFO on Managing Compute"},
            "feed": {"feed_id": FEED_ID, "title": "Invest Like the Best"},
            "content": content,
        },
    )
    kg = base / "metadata" / f"{stem}.kg.json"
    _write(kg, {"nodes": []})
    return kg


# ---------------------------------------------------------------------------
# Defect 1
# ---------------------------------------------------------------------------


def test_only_the_newest_run_copy_of_an_episode_is_selected(tmp_path: Path):
    """The superseded copy — the one that carried the stale roster — is not selected at all."""
    corpus = tmp_path / "corpus"
    old = _episode(corpus, "run_20260818-000000", "0001 - Anthropic_20260818-000000")
    new = _episode(corpus, "run_20260826-000000", "0001 - Anthropic_20260826-000000")

    served, superseded = select_served_artifacts(corpus, ".kg.json")

    assert served == [new], f"served set is wrong: {served}"
    assert superseded == [old], f"superseded set is wrong: {superseded}"


def test_a_bare_rglob_would_have_returned_both(tmp_path: Path):
    """Pins the delta rather than trusting it: the old selection really did include the bad copy.

    Without this the test above could pass against a corpus where only one copy exists, proving
    nothing about the fix.
    """
    corpus = tmp_path / "corpus"
    _episode(corpus, "run_20260818-000000", "0001 - Anthropic_20260818-000000")
    _episode(corpus, "run_20260826-000000", "0001 - Anthropic_20260826-000000")

    assert len(sorted(corpus.rglob("*.kg.json"))) == 2
    assert len(select_served_artifacts(corpus, ".kg.json")[0]) == 1


def test_disjoint_episodes_across_runs_all_survive(tmp_path: Path):
    """The incremental-add case must not be mistaken for supersession.

    Dropping these would silently shrink what a migration covers — a worse failure than the one
    being fixed, and the reason this defers to the central rule instead of reimplementing it.
    """
    corpus = tmp_path / "corpus"
    a = _episode(corpus, "run_20260818-000000", "0001 - A_20260818-000000")
    base = corpus / "feeds" / "f" / "run_20260826-000000"
    _write(
        base / "metadata" / "0002 - B_20260826-000000.metadata.json",
        {
            "episode": {"episode_id": "ep-other", "title": "B"},
            "feed": {"feed_id": FEED_ID, "title": "Invest Like the Best"},
            "content": {},
        },
    )
    b = base / "metadata" / "0002 - B_20260826-000000.kg.json"
    _write(b, {"nodes": []})

    served, superseded = select_served_artifacts(corpus, ".kg.json")
    assert sorted(served) == sorted([a, b])
    assert superseded == []


def test_an_artifact_with_no_metadata_sibling_is_kept(tmp_path: Path):
    """Safe direction, stated explicitly: membership is unknowable, so do not silently drop it."""
    corpus = tmp_path / "corpus"
    orphan = corpus / "feeds" / "f" / "run_20260818-000000" / "metadata" / "0009 - Orphan.kg.json"
    _write(orphan, {"nodes": []})

    served, superseded = select_served_artifacts(corpus, ".kg.json")
    assert served == [orphan]
    assert superseded == []


# ---------------------------------------------------------------------------
# Defect 2
# ---------------------------------------------------------------------------


def test_a_backup_copy_is_never_served(tmp_path: Path) -> None:
    """An upgrade backup of a GI/KG file without its metadata sibling used to count as an orphan,
    so as SERVED: `upgrade verify` read 4,219 old ids from m0017's backups (prod, 2026-10-03)."""
    live = _episode(tmp_path, "run_2", "ep")
    backup = tmp_path / ".podcast_scraper" / "upgrade-backups" / "0017" / live.relative_to(tmp_path)
    _write(backup, {"nodes": [{"id": "person:dr-x"}]})
    trash = tmp_path / ".trash" / "20261003" / live.relative_to(tmp_path)
    _write(trash, {"nodes": []})
    served, superseded = select_served_artifacts(tmp_path, ".kg.json")
    assert served == [live]
    assert superseded == []


def test_the_default_selection_leaves_out_what_is_not_served_and_the_all_form_keeps_it(
    tmp_path: Path,
):
    """Plan row 22 (database, 2026-12-01): the default selection applies the served rule
    (``corpus_rows.served_for``) as ``discover_metadata_files`` does; ``include_unserved`` is the
    form every migration passes, so no measured plan moves. A superseded copy stays superseded."""
    corpus = tmp_path / "corpus"
    kept = _episode(corpus, "run_20260826-000000", "0001 - kept")
    refused_kg = corpus / "feeds" / "g" / "run_20260826-000000" / "metadata" / "0002.kg.json"
    _write(
        refused_kg.with_name("0002.metadata.json"),
        {
            "episode": {"episode_id": "refused", "unusable": True},
            "feed": {"feed_id": "g"},
        },
    )
    _write(refused_kg, {"nodes": []})

    assert select_served_artifacts(corpus, ".kg.json") == ([kept], [])
    assert select_served_artifacts(corpus, ".kg.json", include_unserved=True) == (
        sorted([kept, refused_kg]),
        [],
    )
