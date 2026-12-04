#!/usr/bin/env python3
"""Re-anchor v3 app-validation-corpus GI quote spans to their transcript text.

Why: 47 of 178 Quote nodes under ``tests/fixtures/app-validation-corpus/v3`` carried
``char_start``/``char_end`` that do not slice the episode's transcript (the file named
by the sibling ``.metadata.json`` ``content.transcript_file_path``, resolved against the
run directory) to the quote's ``text``. The database GI import refuses such quotes
("span does not slice to its text"), so files and rows disagreed.

For each such quote: exactly one occurrence of the text -> use it; several -> the
occurrence nearest the old ``char_start`` (reported); none -> reported, unchanged.
Only the two span numbers are rewritten in place, so the JSON formatting is untouched.

Usage: fix_v3_gi_quote_spans.py [V3_DIR] [--dry-run]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DEFAULT = Path("tests/fixtures/app-validation-corpus/v3")


def occurrences(body: str, text: str) -> list[int]:
    out, i = [], body.find(text)
    while i != -1:
        out.append(i)
        i = body.find(text, i + 1)
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry-run" in sys.argv
    v3 = Path(args[0]) if args else DEFAULT
    changed = missing = multi = ok = 0
    for gi in sorted(v3.glob("feeds/**/*.gi.json")):
        meta = gi.with_name(gi.name.replace(".gi.json", ".metadata.json"))
        rel = (json.loads(meta.read_text()).get("content") or {}).get("transcript_file_path")
        body = (gi.parent.parent / rel).read_text(encoding="utf-8")
        raw = gi.read_text(encoding="utf-8")
        for node in json.loads(raw).get("nodes", []):
            if node.get("type") != "Quote":
                continue
            p = node["properties"]
            cs, ce, text = p["char_start"], p["char_end"], p["text"]
            if body[cs:ce] == text:
                ok += 1
                continue
            occ = occurrences(body, text)
            if not occ:
                missing += 1
                print(f"MISSING {gi.name} {node['id']} {cs}:{ce} text={text[:60]!r}")
                continue
            ns = min(occ, key=lambda o: abs(o - cs))
            ne = ns + len(text)
            note = ""
            if len(occ) > 1:
                multi += 1
                note = f"  [MULTI {len(occ)} occurrences {occ}, nearest old start]"
            pat = re.compile(
                r'("id": "'
                + re.escape(node["id"])
                + r'",\s*"properties": \{\s*"char_end": )'
                + str(ce)
                + r'(,\s*"char_start": )'
                + str(cs)
            )
            raw, n = pat.subn(lambda m: f"{m.group(1)}{ne}{m.group(2)}{ns}", raw)
            if n != 1:
                print(f"PATTERN MISS {gi.name} {node['id']}")
                return 2
            changed += 1
            print(f"{gi.name} {node['id']} {cs}:{ce} -> {ns}:{ne}{note}")
        if not dry:
            gi.write_text(raw, encoding="utf-8")
    print(f"{changed} changed, {multi} multi, {missing} missing, {ok} already ok")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
