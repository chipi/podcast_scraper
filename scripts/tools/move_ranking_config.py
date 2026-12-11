"""Move the discovery ranking config from Player's database row to the corpus file (batch 3).

Once, on the database session's go: reads ``player_ranking_config`` (one row, ``id = 1``) on the
player plane and writes it, through ``podcast_scraper.ranking_config``'s total parse, as
``<corpus>/ranking_config.json``, the file the control plane now writes and Player's Discover
reads. Prints the sha256 of the row's JSON and of the file written, for the record.

Refuses when the corpus already has the file (the control plane may have written it since; pass
``--replace`` to overwrite it on purpose), and writes nothing with ``--dry-run``. With no row,
there is nothing to move: it says so and writes nothing (Discover then ranks with the defaults,
as it did). Read only against the database.

Usage:
  move_ranking_config.py --database-url URL --corpus-root DIR [--schema player] [--dry-run]
      [--replace]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from sqlalchemy import create_engine, text

from podcast_scraper import ranking_config as rc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_row(database_url: str, schema: str) -> Optional[Any]:
    """The row's ``config``, or None when the table has no row."""
    if not schema.isidentifier():
        raise ValueError(f"not a schema name: {schema!r}")
    engine = create_engine(database_url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            query = f"SELECT config FROM {schema}.player_ranking_config WHERE id = 1"  # nosec B608
            return conn.execute(text(query)).scalar()
    finally:
        engine.dispose()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url", required=True, help="The player plane's database URL.")
    parser.add_argument("--corpus-root", required=True, type=Path)
    parser.add_argument("--schema", default="player")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args(argv)

    row = read_row(args.database_url, args.schema)
    if row is None:
        print("no player_ranking_config row: nothing to move")
        return 0
    row_json = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    print(f"row: sha256 {_sha(row_json)}")
    target = rc.ranking_config_path(args.corpus_root)
    if target.exists() and not args.replace:
        held = _sha(target.read_bytes())
        print(f"refused: {target} exists (sha256 {held}); --replace to overwrite")
        return 2
    config = rc.ranking_config_from_dict(row)
    if args.dry_run:
        print(f"dry run: would write {target}: {json.dumps(rc.ranking_config_to_dict(config))}")
        return 0
    rc.save_ranking_config(args.corpus_root, config)
    print(f"wrote {target}: sha256 {_sha(target.read_bytes())}")
    back = rc.ranking_config_to_dict(rc.load_ranking_config(args.corpus_root))
    if back != rc.ranking_config_to_dict(config):
        print("refused: the file does not read back as written", file=sys.stderr)
        return 1
    print("read back: equal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
