"""Rewrite the topic ids in ``user_preferences`` through 0066's map (CADR-003 decision 5).

    python scripts/ops/rekey_user_preferences.py --map <topic_map.json>
    python scripts/ops/rekey_user_preferences.py --map <topic_map.json> --apply --receipts <file>
    python scripts/ops/rekey_user_preferences.py --undo <file>

Without ``--apply`` it is a dry run: it prints how many users and entries would change and writes
nothing. ``--apply`` writes the receipts file first, then every row in one transaction. ``--undo``
restores each receipt's payload where the row still holds the rewritten one, and lists the rows it
refused because they were written since.

It rewrites the database of the plane the environment names (``PODCAST_DATABASE_URL`` and the
plane setting): run it once per plane, the operator's (Workbench) and the player's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from podcast_scraper.db import preference_rekey
from podcast_scraper.db.engines import rw_engine


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, help="0066's topic_map.json.")
    parser.add_argument("--apply", action="store_true", help="Write; without it, a dry run.")
    parser.add_argument("--receipts", type=Path, help="Where --apply writes its receipts.")
    parser.add_argument("--undo", type=Path, help="Restore from this receipts file.")
    args = parser.parse_args(argv)

    if args.undo is not None:
        restored, refused = preference_rekey.undo(args.undo)
        print(f"restored {len(restored)} user(s); refused {len(refused)} written since")
        for uid in refused:
            print(f"REFUSED {uid}")
        return 1 if refused else 0
    if args.map is None:
        parser.error("--map is required unless --undo is given")
    topic_map = preference_rekey.read_topic_map(args.map)
    if args.apply:
        if args.receipts is None:
            parser.error("--apply needs --receipts")
        if args.receipts.exists():
            print(f"receipts file exists, not overwriting: {args.receipts}", file=sys.stderr)
            return 2
        changed = preference_rekey.apply(topic_map, args.receipts)
        print(f"rewrote {changed} user(s); receipts at {args.receipts}")
        return 0
    with rw_engine().connect() as conn:
        changes = preference_rekey.plan(conn, topic_map)
    for key in ("ui.recentSubjects", "ui.recentHandoffs", "lp.recent.viewed"):
        users = [c for c in changes if c.before.get(key) != c.after.get(key)]
        dropped = sum(len(c.before[key]) - len(c.after[key]) for c in users)
        print(f"{key}: {len(users)} user(s) change, {dropped} repeated entr(y/ies) dropped")
    print(f"dry run: {len(changes)} user(s) would change; nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
