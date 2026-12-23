"""m0086: the provenance rows that record bytes the cold archive does not hold are marked.

Paths: the shipped list; a dry run writes nothing; apply marks exactly the listed rows and changes
no other line; a second apply writes nothing; undo restores the file byte for byte (and refuses a
file changed since); every refusal writes nothing, even for the entries that would have passed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from podcast_scraper.upgrade.migration import MigrationContext
from podcast_scraper.upgrade.migrations import m0086_audio_provenance_cold_mismatch as m86

pytestmark = [pytest.mark.unit]

K1 = "sha256/aa/bb/" + "a" * 64 + ".mp3"
K2 = "sha256/cc/dd/" + "c" * 64 + ".mp3"
K3 = "sha256/ee/ff/" + "e" * 64 + ".mp3"


class _Cold:
    def __init__(self, sizes: Dict[str, Optional[int]], raises: bool = False) -> None:
        self.sizes, self.raises = sizes, raises

    def size(self, key: str) -> Optional[int]:
        if self.raises:
            raise RuntimeError("backend down")
        return self.sizes.get(key)


def _harvest(key: str, nbytes: int, **extra: Any) -> Dict[str, Any]:
    return {
        "guid": "g-" + key[-8:],
        "rel_key": key,
        "source_path": "/x/media/a.mp3",
        "bytes": nbytes,
        "origin": "backfill_harvest_local",
        "byte_identical_to_transcribed_audio": True,
        "note": "Uploaded the original local copy — byte-identical",
        **extra,
    }


def _setup(tmp_path: Path, rows: List[Dict[str, Any]], entries: List[Dict[str, Any]]):
    root = tmp_path / "corpus"
    prov = root / ".podcast_scraper" / "audio-archive-provenance.jsonl"
    prov.parent.mkdir(parents=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    prov.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps({"migration": m86.MIGRATION_ID, "entries": entries}))
    mig = m86.AudioProvenanceColdMismatchMigration()
    mig.list_file = listing
    return root, prov, mig


def _entry(key: str, row_bytes: int, cold: int) -> Dict[str, Any]:
    return {"key": key, "row_bytes": row_bytes, "cold_bytes_expected": cold}


def _ctx(root: Path, backend: Any, dry_run: bool = False) -> MigrationContext:
    return MigrationContext(corpus_root=root, dry_run=dry_run, options={"backend": backend})


def _standard(tmp_path: Path):
    rows = [
        {"guid": "p", "rel_key": "sha256/zz/zz/p.mp3", "origin": "pipeline_download"},
        _harvest(K1, 100),
        _harvest(K2, 200),
        _harvest(K3, 300),  # a harvest row that is not listed
        {"guid": "q", "rel_key": K1, "origin": "backfill_refetch", "bytes": 5},
    ]
    entries = [_entry(K1, 100, 150), _entry(K2, 200, 120)]
    cold = _Cold({K1: 150, K2: 120, K3: 300})
    return (*_setup(tmp_path, rows, entries), cold)


def _read(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


class TestTheShippedList:
    def test_it_names_19_distinct_keys_and_no_guid(self) -> None:
        entries = m86.load_list()
        assert len(entries) == 19
        assert len({e["key"] for e in entries}) == 19
        for e in entries:
            assert set(e) == {"key", "row_bytes", "cold_bytes_expected"}
            assert re.fullmatch(r"sha256/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{64}\.mp3", e["key"])
            assert (
                e["key"].split("/")[3].startswith(e["key"].split("/")[1] + e["key"].split("/")[2])
            )
            assert e["row_bytes"] != e["cold_bytes_expected"]
        assert "guid" not in m86.LIST_FILE.read_text(encoding="utf-8")

    def test_it_is_not_registered(self) -> None:
        from podcast_scraper.upgrade.registry import get_migrations

        assert m86.MIGRATION_ID not in {m.id for m in get_migrations()}


class TestApply:
    def test_a_dry_run_writes_nothing(self, tmp_path: Path) -> None:
        root, prov, mig, cold = _standard(tmp_path)
        before = prov.read_bytes()
        result = mig.apply(_ctx(root, cold, dry_run=True))
        assert result.dry_run and result.applied is False and result.details["keys"] == [K1, K2]
        assert prov.read_bytes() == before
        assert not (root / ".podcast_scraper" / "upgrade-backups").exists()
        assert not (root / m86.RECEIPTS_FILE).exists()

    def test_apply_marks_exactly_the_listed_rows_and_no_other_line(self, tmp_path: Path) -> None:
        root, prov, mig, cold = _standard(tmp_path)
        before = prov.read_bytes().decode("utf-8").split("\n")
        result = mig.apply(_ctx(root, cold))
        assert result.applied and result.message == "2 row(s) marked"
        after = prov.read_bytes().decode("utf-8").split("\n")
        assert len(after) == len(before)
        changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        assert changed == [1, 2]
        rows = _read(prov)
        assert (rows[1]["cold_bytes"], rows[1]["mismatch"]) == (150, True)
        assert (rows[2]["cold_bytes"], rows[2]["mismatch"]) == (120, True)
        assert {k: v for k, v in rows[1].items() if k not in ("cold_bytes", "mismatch")} == (
            _harvest(K1, 100)
        )
        assert "mismatch" not in rows[3] and "cold_bytes" not in rows[3]
        assert len(rows) == 5

    def test_a_second_apply_writes_nothing(self, tmp_path: Path) -> None:
        root, prov, mig, cold = _standard(tmp_path)
        mig.apply(_ctx(root, cold))
        after_first = prov.read_bytes()
        receipts = (root / m86.RECEIPTS_FILE).read_bytes()
        again = mig.apply(_ctx(root, cold))
        assert again.message == "0 row(s) marked"
        assert prov.read_bytes() == after_first
        assert (root / m86.RECEIPTS_FILE).read_bytes() == receipts

    def test_verify_fails_before_and_passes_after(self, tmp_path: Path) -> None:
        root, _prov, mig, cold = _standard(tmp_path)
        assert mig.verify(_ctx(root, cold))[0] is False
        mig.apply(_ctx(root, cold))
        assert mig.verify(_ctx(root, cold)) == (True, "all 2 listed rows are marked")


class TestUndo:
    def test_undo_restores_the_file_byte_for_byte(self, tmp_path: Path) -> None:
        root, prov, mig, cold = _standard(tmp_path)
        before = prov.read_bytes()
        mig.apply(_ctx(root, cold))
        assert prov.read_bytes() != before
        assert m86.undo(root) == (1, [])
        assert prov.read_bytes() == before

    def test_undo_refuses_a_file_changed_since(self, tmp_path: Path) -> None:
        root, prov, mig, cold = _standard(tmp_path)
        mig.apply(_ctx(root, cold))
        with prov.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"guid": "later", "origin": "pipeline_download"}) + "\n")
        marked = prov.read_bytes()
        restored, refused = m86.undo(root)
        assert restored == 0 and len(refused) == 1 and "changed since" in refused[0]
        assert prov.read_bytes() == marked


class TestRefusals:
    def _refused(self, mig, root, cold, match: str) -> None:
        before = (root / m86.PROVENANCE_REL).read_bytes()
        with pytest.raises(m86.Refused, match=match):
            mig.apply(_ctx(root, cold))
        assert (root / m86.PROVENANCE_REL).read_bytes() == before
        assert not (root / m86.RECEIPTS_FILE).exists()

    def test_a_listed_key_with_no_harvest_row(self, tmp_path: Path) -> None:
        rows = [_harvest(K1, 100)]
        entries = [_entry(K1, 100, 150), _entry(K2, 200, 120)]
        root, _p, mig = _setup(tmp_path, rows, entries)
        self._refused(mig, root, _Cold({K1: 150, K2: 120}), f"{K2}: 0 backfill_harvest_local")

    def test_a_listed_key_with_two_harvest_rows(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(
            tmp_path, [_harvest(K1, 100), _harvest(K1, 100)], [_entry(K1, 100, 150)]
        )
        self._refused(mig, root, _Cold({K1: 150}), "2 backfill_harvest_local rows")

    def test_cold_size_equal_to_the_rows_bytes(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], [_entry(K1, 100, 100)])
        self._refused(mig, root, _Cold({K1: 100}), "equals the row's bytes")

    def test_cold_changed_since_the_audit(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], [_entry(K1, 100, 150)])
        self._refused(mig, root, _Cold({K1: 151}), "cold changed since the audit")

    def test_cold_size_unknown_or_unreadable(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], [_entry(K1, 100, 150)])
        self._refused(mig, root, _Cold({K1: None}), "cold's size is unknown")
        self._refused(mig, root, _Cold({}, raises=True), "cannot be read")

    def test_the_row_is_not_the_one_the_list_was_measured_on(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 101)], [_entry(K1, 100, 150)])
        self._refused(mig, root, _Cold({K1: 150}), "the row's bytes is 101, listed 100")

    def test_one_bad_entry_stops_the_good_ones_too(self, tmp_path: Path) -> None:
        rows = [_harvest(K1, 100), _harvest(K2, 200)]
        entries = [_entry(K1, 100, 150), _entry(K2, 200, 120)]
        root, _p, mig = _setup(tmp_path, rows, entries)
        self._refused(mig, root, _Cold({K1: 150, K2: 999}), "1 problem")

    def test_an_empty_list(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], [])
        self._refused(mig, root, _Cold({K1: 150}), "holds no entries")

    def test_a_key_named_twice(self, tmp_path: Path) -> None:
        entries = [_entry(K1, 100, 150), _entry(K1, 100, 150)]
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], entries)
        self._refused(mig, root, _Cold({K1: 150}), "twice")

    def test_a_row_already_carrying_another_mark(self, tmp_path: Path) -> None:
        row = _harvest(K1, 100, mismatch=True, cold_bytes=77)
        root, _p, mig = _setup(tmp_path, [row], [_entry(K1, 100, 150)])
        self._refused(mig, root, _Cold({K1: 150}), "different mismatch mark")

    def test_no_backend(self, tmp_path: Path) -> None:
        root, _p, mig = _setup(tmp_path, [_harvest(K1, 100)], [_entry(K1, 100, 150)])
        with pytest.raises(m86.Refused, match="no backend"):
            mig.apply(MigrationContext(corpus_root=root))

    def test_no_provenance_file(self, tmp_path: Path) -> None:
        root, prov, mig = _setup(tmp_path, [_harvest(K1, 100)], [_entry(K1, 100, 150)])
        prov.unlink()
        with pytest.raises(m86.Refused, match="does not exist"):
            mig.apply(_ctx(root, _Cold({K1: 150})))
