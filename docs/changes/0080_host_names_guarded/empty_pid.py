"""empty_pid.py <list.json>: person_id over every old and new name in 0080's list; a name whose
person_id raises ValueError (empty slug) is counted."""

import json
import sys

from podcast_scraper.identity.slugify import person_id

d = json.load(open(sys.argv[1], encoding="utf-8"))
for side, k in (("old", 2), ("new", 3)):
    names = sorted({row[k] for row in d["voices"] if row[k]})
    bad = []
    for n in names:
        try:
            if not person_id(n):
                bad.append(n)
        except ValueError:
            bad.append(n)
    print(side, "names", len(names), "raising or empty", len(bad), bad)
