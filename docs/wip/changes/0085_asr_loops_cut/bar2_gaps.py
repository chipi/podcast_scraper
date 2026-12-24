"""Bar 2's two gaps from 0085's dry run on rhx_clone_rebuild4, rolled back (as gate85.py): the cut
rounds per item, and every chunk of the 134 items by what it is relative to the cut (over it,
after it, before it) against what the migration did to it (moved and changed, moved with no
change, rebounded, deleted). Ids and counts only.

    env PYTHONPATH=<public wt>/src TMPDIR=<scratch> python bar2_gaps.py PUBLIC_WT COMMON_WT
"""

import sys
from collections import Counter
from pathlib import Path

import gate85
from sqlalchemy import text


def main(public: Path, common: Path) -> int:
    sys.path.insert(0, str(public / "docs/wip/changes/0081_bridge_ids_on_their_rows"))
    from shim import load

    load(str(common))
    from sqlalchemy import create_engine

    from podcast_scraper.db.settings import normalize_url
    from podcast_scraper.upgrade import rows
    from podcast_scraper.upgrade.migrations import m0085_asr_loops_cut as m
    from podcast_scraper.upgrade.registry import get_migrations

    rounds_by_item: dict = {}
    where: dict = {}
    table: Counter = Counter()

    count_rounds = m._ItemCut._count_rounds

    def rec_rounds(self, rounds):
        rounds_by_item[int(self.item)] = len(rounds)
        return count_rounds(self, rounds)

    plan_chunks = m._ItemCut._plan_chunks

    def rec_plan(self, cut):
        first_touch = min(cut.dropped | cut.trimmed)
        for k in self.conn.execute(
            text(
                "SELECT chunk_id, start_seq, end_seq FROM corpus.search_chunks"
                " WHERE item_id = :i AND document_id = :d"
            ),
            {"i": self.item, "d": self.adfree_doc},
        ):
            if cut.touched(k.start_seq, k.end_seq):
                where[int(k.chunk_id)] = "over"
            elif k.start_seq > first_touch:
                where[int(k.chunk_id)] = "after"
            else:
                where[int(k.chunk_id)] = "before"
        return plan_chunks(self, cut)

    def rec_write(self, plan):
        for what, chunk_id, values in plan:
            key = {"chunk_id": chunk_id}
            if what == "deleted":
                self.rows.delete("search_chunks", key)
                self.counts["chunks_deleted"] += 1
                table[(where.get(chunk_id, "?"), "deleted")] += 1
            elif self.rows.update("search_chunks", key, values):
                self.counts[f"chunks_{what}"] += 1
                table[(where.get(chunk_id, "?"), f"{what}, changed")] += 1
            else:
                table[(where.get(chunk_id, "?"), f"{what}, unchanged")] += 1

    setattr(m._ItemCut, "_count_rounds", rec_rounds)
    setattr(m._ItemCut, "_plan_chunks", rec_plan)
    setattr(m._ItemCut, "_write_chunks", rec_write)
    if not any(x.id == m.MIGRATION_ID for x in get_migrations()):
        print("STOP: 0085 is not registered in this worktree")
        return 2
    mig = m.AsrLoopsCutMigration()
    engine = create_engine(normalize_url(gate85.migrator_url()))
    try:
        with engine.connect() as conn:
            try:
                rows.apply_dry_run(conn, mig, {})
                print("dry run: verify passed")
            except rows.VerifyFailed as exc:
                print("dry run: verify failed:", str(exc)[:160])
            conn.rollback()
    finally:
        engine.dispose()
    later = {i: n - 1 for i, n in sorted(rounds_by_item.items()) if n > 1}
    print(
        f"items {len(rounds_by_item)}; rounds {sum(rounds_by_item.values())}; "
        f"later rounds {sum(later.values())} on {len(later)} items"
    )
    for i, n in later.items():
        print(f"  item {i}: {n + 1} rounds (later rounds r2-r{n + 1})")
    print(f"chunks of the cut items: {sum(table.values())}")
    for (w, what), n in sorted(table.items()):
        print(f"  {w:6} {what:22} {n}")
    for w in ("over", "after", "before"):
        print(f"  {w} total: {sum(n for (x, _), n in table.items() if x == w)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
