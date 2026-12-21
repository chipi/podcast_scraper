"""closures_with_artifacts.py PUBLIC OTHER_MIGRATIONS_DIR: read-only. Every migration module in
Public's migration package and in OTHER_MIGRATIONS_DIR (Common's, as ``<repo>/src/<package
path>``; its dotted name is the path under ``src``) whose import closure
(``outcome_hook.module_closure``, the one the outcome digest hashes) contains
``podcast_scraper.translation.artifacts``. For each: its change record's status (Public's or the
other repo's ``docs/wip/changes/<id>.md``, else "no record") and, for Public's, whether Public's
registry lists it. The other repo's migrations register through the extension, which this run
does not load, so their column says ``other``. The step-8 condition (1) of
translated_segments_voice_fields: "list which other open migrations' closures contain
translation/artifacts.py"."""

import re
import sys
from pathlib import Path

from podcast_scraper.upgrade.outcome_hook import module_closure
from podcast_scraper.upgrade.registry import get_migrations

TARGET = "podcast_scraper.translation.artifacts"
PUBLIC_PACKAGE = "podcast_scraper.upgrade.migrations"
public, other_dir = Path(sys.argv[1]), Path(sys.argv[2]).resolve()
src = next(p for p in other_dir.parents if p.name == "src")
other = src.parent
packages = [
    (public / "src/podcast_scraper/upgrade/migrations", PUBLIC_PACKAGE),
    (other_dir, ".".join(other_dir.relative_to(src).parts)),
]
registered = {type(m).__module__ for m in get_migrations()}


def status(mid: str) -> str:
    for repo in (public, other):
        rec = repo / "docs/wip/changes" / f"{mid}.md"
        if rec.is_file():
            found = re.search(r"^status:\s*(\S+)", rec.read_text("utf-8"), re.M)
            return f"{found.group(1) if found else '?'} ({repo.name})"
    return "no record"


total = hits = 0
for directory, package in packages:
    for f in sorted(directory.glob("m[0-9][0-9][0-9][0-9]_*.py")):
        module = f"{package}.{f.stem}"
        total += 1
        try:
            closure = module_closure(module)
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            print(f"ERROR {f.stem}: {exc}")
            continue
        if TARGET in closure:
            hits += 1
            mid = f.stem[1:]
            if package != PUBLIC_PACKAGE:
                reg = "other"
            else:
                reg = "registered" if module in registered else "unregistered"
            print(f"{mid}\t{reg}\t{status(mid)}\t{len(closure)} modules")
print(f"{hits} of {total} migration modules reach {TARGET}")
