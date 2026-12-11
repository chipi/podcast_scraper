"""The 0049 list's fingerprint as its verdicts file names it (reviewer_verdicts.list_sha256 over
``{(episode, voice): (old, old_role, new, new_role, why)}``). Usage: list_fingerprint.py LIST_JSON
"""

import json
import sys

from podcast_scraper.upgrade.reviewer_verdicts import list_sha256

rows = json.load(open(sys.argv[1]))["voices"]
entries = {(r[0], r[1]): tuple(r[2:7]) for r in rows}
print(len(entries), list_sha256(entries))
