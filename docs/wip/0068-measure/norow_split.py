"""The reply snapshot's 'no row' omissions, split by id shape (news: item:news_article:...)."""

import json
from collections import Counter
from pathlib import Path

m = json.loads(
    Path("/home/marko/.local/share/closelistening/0068-reply-snapshot/manifest.json").read_text()
)
no_row = [k for k, v in m["omitted"].items() if v == "no row"]
print(Counter("news" if k.startswith("item:news_article:") else "other" for k in no_row))
print([k for k in no_row if not k.startswith("item:news_article:")])
