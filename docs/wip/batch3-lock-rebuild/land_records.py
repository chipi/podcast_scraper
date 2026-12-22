"""Mark the batch-3 migrations the deploy applied as landed: each record's front matter
``status: landed``, its step 10 stating the apply on prod and its step 11 what was measured after
(method v1.2; the form of 0063's record, ``quality/change_gate.py`` ``_applied_problems``).

    PYTHONPATH=<this tree>/src python land_records.py RECEIPTS.json [--root <this tree>] [--check]

Two of step 10's lines come from this tree: ``Outcome sha256`` (the shipped outcome's bytes) and
``Module sha256`` (the migration's own module). The others come from prod, in RECEIPTS.json:

    {
      "source": "who read them, from what, when",
      "after_apply": "step 11's text, shared by every record (the deploy's after-measures)",
      "migrations": {
        "0068_summaries_from_stored_replies": {
          "applied": "2026-12-22 10:01:02Z to 10:01:40Z, release b87eef2, migration run 7 ok",
          "operator_go": "2026-12-22 09:58:00Z",
          "accept_sha256": "<64 hex, only when the run used an accept file>",
          "after_apply": "optional: this record's own step-11 text, after the shared one"
        },
        ...
      }
    }

Every migration in RECEIPTS.json is landed; one with no receipt is left as it is. A record that is
already landed, a date that does not start ``YYYY-MM-DD``, or an outcome or module that cannot be
found stops the run before anything is written. ``--check`` then runs the gate's landing check
(``check_landing``) on the landed ids and prints each problem; exit 1 if any.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

OUTCOMES = Path("src/podcast_scraper/upgrade/outcomes")
RECORDS = Path("docs/wip/changes")
TODO = "_TODO_"
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}\b")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _section_span(text: str, step: str) -> tuple:
    """(start of the body, end of the body) of ``## <step>.``: up to the next ``## `` heading."""
    head = re.search(rf"^## {re.escape(step)}\.[^\n]*\n", text, re.MULTILINE)
    if head is None:
        raise SystemExit(f"no '## {step}.' section")
    nxt = re.search(r"^## ", text[head.end() :], re.MULTILINE)
    end = head.end() + nxt.start() if nxt else len(text)
    return head.end(), end


_HEADINGS = {"10": "## 10. Before apply / deploy", "11": "## 11. After apply / deploy"}


def _ensure(text: str, step: str) -> str:
    """The section, added empty when the record has none (0073 and 0075 end at step 8): before
    ``## Not covered`` when there is one, else at the end."""
    if re.search(rf"^## {re.escape(step)}\.", text, re.MULTILINE):
        return text
    heading = f"{_HEADINGS[step]}\n\n{TODO}\n\n"
    tail = re.search(r"^## Not covered", text, re.MULTILINE)
    if tail is None:
        return text.rstrip("\n") + "\n\n" + heading.rstrip("\n") + "\n"
    return text[: tail.start()] + heading + text[tail.start() :]


def _put(text: str, step: str, block: str) -> str:
    """``block`` as the section's body when it is still ``_TODO_``, else after what it holds."""
    text = _ensure(text, step)
    start, end = _section_span(text, step)
    body = text[start:end].strip("\n")
    if not body or body == TODO:
        new = f"\n{block.rstrip()}\n\n"
    else:
        new = f"\n{body}\n\n{block.rstrip()}\n\n"
    return text[:start] + new + text[end:]


def _landed(text: str) -> str:
    out, n = re.subn(r"^status:\s*open\s*$", "status: landed", text, count=1, flags=re.MULTILINE)
    if n != 1:
        raise SystemExit("front matter has no 'status: open' line")
    return out


def plan(root: Path, receipts: dict) -> dict:
    """Every record's new text, or SystemExit naming the first problem; nothing written."""
    from podcast_scraper.quality import change_gate as cg

    shared_after = str(receipts.get("after_apply") or "").strip()
    source = str(receipts.get("source") or "").strip()
    if not source:
        raise SystemExit("receipts: no 'source'")
    texts = {}
    for mid, r in sorted(receipts.get("migrations", {}).items()):
        rec_path = root / RECORDS / f"{mid}.md"
        out_path = root / OUTCOMES / f"{mid}.json"
        if not rec_path.is_file() or not out_path.is_file():
            raise SystemExit(f"{mid}: no record or no shipped outcome in {root}")
        text = rec_path.read_text(encoding="utf-8")
        if re.search(r"^status:\s*landed\s*$", text, re.MULTILINE):
            raise SystemExit(f"{mid}: already landed")
        for key in ("applied", "operator_go"):
            if not _DATE.match(str(r.get(key) or "")):
                raise SystemExit(f"{mid}: '{key}' does not start with YYYY-MM-DD")
        accept = r.get("accept_sha256")
        if accept is not None and not _HEX64.match(str(accept)):
            raise SystemExit(f"{mid}: accept_sha256 is not 64 hex")
        module = cg.own_module_sha256(mid)
        if module is None:
            raise SystemExit(f"{mid}: not a registered migration in this tree")
        after = "\n\n".join(x for x in (shared_after, str(r.get("after_apply") or "").strip()) if x)
        if not after:
            raise SystemExit(f"{mid}: no step-11 text (receipts 'after_apply')")
        lines = [
            f"Applied on prod: {r['applied']}",
            f"Operator go: {r['operator_go']}",
            f"Outcome sha256: {hashlib.sha256(out_path.read_bytes()).hexdigest()}",
        ]
        if accept is not None:
            lines.append(f"Accept sha256: {accept}")
        lines.append(f"Module sha256: {module}")
        step10 = f"The apply, from prod's logs ({source}):\n\n" + "\n".join(lines)
        text = _put(_put(_landed(text), "10", step10), "11", after)
        # A section appended at the end (0075's record ends at step 8) left two blank lines there:
        # markdownlint's MD012.
        texts[rec_path] = text.rstrip("\n") + "\n"
    if not texts:
        raise SystemExit("receipts: no migrations")
    return texts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipts")
    ap.add_argument("--root", default=".")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    receipts = json.loads(Path(a.receipts).read_text(encoding="utf-8"))
    texts = plan(root, receipts)
    for path, text in texts.items():
        path.write_text(text, encoding="utf-8")
        print(f"landed {path.relative_to(root)}")
    if not a.check:
        return 0
    from podcast_scraper.extensions import use_extensions
    from podcast_scraper.quality import change_gate as cg

    ids = [p.stem for p in texts]
    with use_extensions([]):
        problems = cg.check_landing(root, ids)
    for p in problems:
        print(f"PROBLEM {p}")
    print(f"check_landing: {len(ids)} records, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
