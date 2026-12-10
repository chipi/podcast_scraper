"""The one-time stamp of ``audience`` on every feeds.spec entry (RFC-138 §7 step 1).

Specs are hand-edited and carry comments, and PyYAML drops comments on a dump, so a YAML spec is
stamped by inserting one line per entry. The edit is then checked, not trusted: the stamped text
must parse to the spec as it was, with ``audience`` added to exactly the entries that had none.
Any other shape (a flow-style entry, a list the edit cannot place a line in) is refused and
nothing is written. The previous file is kept beside it as the undo.

    python -m podcast_scraper.rss.audience_stamp --audience public [--apply] SPEC [SPEC ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import yaml

AUDIENCES = ("public", "review")
UNDO_SUFFIX = ".before-audience"

_ITEM = re.compile(r"^(?P<indent>\s*)-\s+(?P<rest>.*)$")


class StampRefused(ValueError):
    """The spec is not stamped: its shape is not one the edit can place a line in safely."""


@dataclass
class Receipt:
    """One spec's stamp: the entries ``stamped`` and ``kept`` (they stated an audience already),
    the file's sha256 before and after, and the undo file when the stamp was applied."""

    path: str
    audience: str
    stamped: List[str] = field(default_factory=list)
    kept: List[str] = field(default_factory=list)
    sha256_before: str = ""
    sha256_after: str = ""
    undo_path: Optional[str] = None


def _url(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        return str(entry.get("url") or entry.get("rss") or entry.get("rss_url") or "").strip()
    raise StampRefused(f"a feeds[] entry is neither a URL nor a mapping: {entry!r}")


def _feeds(raw: Any) -> List[Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("feeds"), list):
        raise StampRefused("not a feeds spec: no top-level `feeds` list")
    return [e for e in raw["feeds"] if e is not None]


def _wanted(entries: List[Any], audience: str) -> List[Any]:
    out: List[Any] = []
    for entry in entries:
        if isinstance(entry, str):
            out.append({"url": entry.strip(), "audience": audience})
        elif "audience" in entry:
            out.append(entry)
        else:
            out.append({**entry, "audience": audience})
    return out


def _stamp_yaml_text(text: str, entries: List[Any], audience: str) -> str:
    lines = text.splitlines(keepends=True)
    feeds_at = next(
        (i for i, ln in enumerate(lines) if re.match(r"^feeds\s*:\s*(#.*)?$", ln)), None
    )
    if feeds_at is None:
        raise StampRefused("`feeds:` is not a block list at the top level")
    end = next(
        (i for i in range(feeds_at + 1, len(lines)) if re.match(r"^[^\s#-]", lines[i])), len(lines)
    )
    first = next(
        (_ITEM.match(lines[i]) for i in range(feeds_at + 1, end) if _ITEM.match(lines[i])), None
    )
    indent = first.group("indent") if first else ""
    items = [
        i
        for i in range(feeds_at + 1, end)
        if (m := _ITEM.match(lines[i])) is not None and m.group("indent") == indent
    ]
    if len(items) != len(entries):
        raise StampRefused("the feeds list's items could not be matched one to one")
    for i, entry in reversed(list(zip(items, entries))):
        if isinstance(entry, dict) and "audience" in entry:
            continue
        rest = _ITEM.match(lines[i]).group("rest")  # type: ignore[union-attr]
        if rest.startswith(("{", "[", "|", ">", "&", "*", "!")):
            raise StampRefused(f"entry {_url(entry)}: a flow or tagged entry is not stamped")
        eol = "\n" if lines[i].endswith("\n") else ""
        key = f"{indent}  audience: {audience}\n"
        if isinstance(entry, str):
            lines[i] = f"{indent}- url: {rest.rstrip()}{eol or chr(10)}"
            lines.insert(i + 1, key)
        else:
            lines.insert(i + 1, key)
            if not eol:
                lines[i] += "\n"
    return "".join(lines)


def stamp_file(path: Path, audience: str, *, dry_run: bool) -> Receipt:
    """Stamp ``audience`` on every entry of the spec at ``path`` that states none, and keep the
    previous file as the undo; with ``dry_run``, only the receipt. Raises
    :class:`StampRefused` and writes nothing when the edit cannot be checked."""
    if audience not in AUDIENCES:
        raise StampRefused(f"audience must be one of {AUDIENCES}, not {audience!r}")
    path = Path(path)
    data = path.read_bytes()
    text = data.decode("utf-8")
    is_json = path.suffix.lower() == ".json"
    raw = json.loads(text) if is_json else yaml.safe_load(text)
    entries = _feeds(raw)
    receipt = Receipt(
        path=str(path), audience=audience, sha256_before=hashlib.sha256(data).hexdigest()
    )
    for entry in entries:
        has = isinstance(entry, dict) and "audience" in entry
        (receipt.kept if has else receipt.stamped).append(_url(entry))
    wanted = _wanted(entries, audience)
    if not receipt.stamped:
        receipt.sha256_after = receipt.sha256_before
        return receipt
    if is_json:
        new_text = json.dumps({**raw, "feeds": wanted}, indent=2, ensure_ascii=False) + "\n"
        reparsed = json.loads(new_text)
    else:
        new_text = _stamp_yaml_text(text, entries, audience)
        reparsed = yaml.safe_load(new_text)
    expected = {**raw, "feeds": wanted}
    if reparsed != expected:
        raise StampRefused(
            "the stamped text does not parse to the spec plus `audience`; not written"
        )
    new_bytes = new_text.encode("utf-8")
    receipt.sha256_after = hashlib.sha256(new_bytes).hexdigest()
    if dry_run:
        return receipt
    undo = path.with_name(path.name + UNDO_SUFFIX)
    if undo.exists():
        raise StampRefused(f"{undo} exists: a previous stamp's undo is kept; move it first")
    shutil.copy2(path, undo)
    path.write_bytes(new_bytes)
    receipt.undo_path = str(undo)
    return receipt


def main(argv: Optional[List[str]] = None) -> int:
    """The command line: one receipt per spec; exit 1 when any spec was refused."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--audience", required=True, choices=AUDIENCES)
    ap.add_argument("--apply", action="store_true", help="write; without it, a dry run")
    ap.add_argument("specs", nargs="+", type=Path)
    args = ap.parse_args(argv)
    refused = 0
    for spec in args.specs:
        try:
            r = stamp_file(spec, args.audience, dry_run=not args.apply)
        except (StampRefused, OSError, ValueError) as exc:
            refused += 1
            print(f"REFUSED {spec}: {exc}")
            continue
        mode = "APPLIED" if args.apply else "DRY RUN"
        print(f"{mode} {r.path} audience={r.audience} stamped={len(r.stamped)} kept={len(r.kept)}")
        for url in r.stamped:
            print(f"  stamp {url}")
        print(f"  sha256 before {r.sha256_before}")
        print(f"  sha256 after  {r.sha256_after}")
        if r.undo_path:
            print(f"  undo {r.undo_path}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main())
