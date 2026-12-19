"""Shipped list = the list builder's output + the reviewed block (ids and integers only).

Usage: add_reviewed.py BUILDER_LIST REVIEWED_JSON OUT

BUILDER_LIST is ``list_from_rows.py``'s output (migration, measured_on, items, kg_removed);
REVIEWED_JSON holds the ``reviewed`` block; OUT is the list the migration ships, whose sha256 is the
migration's ``LIST_SHA256``. The format is the builder's: indent 1, a final newline.
"""

import json
import sys
from pathlib import Path


def main() -> None:
    built = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    reviewed = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    built["reviewed"] = reviewed
    Path(sys.argv[3]).write_text(
        json.dumps(built, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
