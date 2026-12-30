#!/usr/bin/env python3
"""Refuse writing content code before its change record has the method's pre-build steps.

Two modes, one rule (``podcast_scraper.quality.change_gate.check_edit``):

- Claude Code ``PreToolUse`` (default): reads the tool call on stdin. Edit/Write/MultiEdit/
  NotebookEdit/ctx_patch name their target. For a shell command, a guarded path is a target when it
  is a redirect's target or the command rewrites what it names (``sed -i``, ``tee``, ``cp``, ``mv``,
  ``git mv``, ``patch``, a formatter); a script that edits files names no target and is caught at
  the commit. A refusal is a ``deny`` with the reasons, so the agent sees what is missing.
- ``--staged``: the git pre-commit hook. Checks the staged files, whatever wrote them (a script run
  from elsewhere names no guarded path in its command line, so the commit is where it is caught),
  and every ``Dated:`` stamp the staged records add: zoned, and no later than now.
- ``--range A..B``: every ``Dated:`` stamp the range adds, read as one diff from A to B (what
  lands, not each commit's history), against B's author time (``change_gate.stamp_problems``).
- ``--diff BASE`` (CI) and ``[--base BASE] --files PATH...`` (gates-changed, ``--files`` last on
  the line): every content-code file changed from BASE to HEAD, or named, has a record listing it
  that is open at HEAD or was open at BASE (``change_gate.unrecorded``). Neither hook above sees a
  script that writes the file itself, and the pre-commit hook is only where it was installed
  (database, 2026-12-19). ``--diff`` is two-dot (``git diff BASE HEAD``): exact in CI, where BASE is
  the PR's base or the push's previous head, but run locally against a base that has moved on, it
  also lists the files changed upstream since the branch left it.

Any other flag, a flag missing its value, or a stdin that is not a tool call exits 2.

Stdlib only. A call that writes no guarded file is never touched. A gate that errors on a call
that does write one DENIES it (fails closed): a guard that silently stops guarding is the failure
this exists to prevent.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import inspect
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]


def _gate(root: Path):
    """``change_gate`` loaded from ``root``'s own file: importing the package would pull in its
    whole ``__init__`` (yaml and the rest), which the system Python running this hook lacks.

    An extension's checkout keeps its own config and records but no copy of the gate: its content
    code (moved here in E04 arc 2) is judged by this checkout's gate module.
    """
    path = root / "src" / "podcast_scraper" / "quality" / "change_gate.py"
    if not path.is_file():
        path = REPO / "src" / "podcast_scraper" / "quality" / "change_gate.py"
    name = f"change_gate_{abs(hash(str(root)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


#: Any file under a package's ``src/``: the config decides which are guarded (Common guards
#: ``stages/prompts/*``, which are not Python).
_SRC_PATH = r"(?:[\w./-]*/)?src/\w+/[\w./*-]+\.\w+"
#: Commands that rewrite the files they name: every guarded path in such a command is a target.
_IN_PLACE = re.compile(
    r"\bsed\s+(?:-[a-zA-Z]*\s+)*-i|\bperl\s+-[a-z]*i|"
    r"\bblack\b(?!.*--(?:check|diff)\b)|\bisort\b(?!.*--(?:check|diff)\b)|"
    r"\bpatch\b|\bgit\s+mv\b|\bmv\b|\bcp\b|\btee\b|\btruncate\b|\brm\b"
)
#: A redirect's target (``> path`` / ``>> path``), not a file descriptor duplication like 2>&1.
_REDIRECT = re.compile(r"(?<![0-9&])>>?\s*(" + _SRC_PATH + ")")
_REDIRECT_TO_VAR = re.compile(r"(?<![0-9&])>>?\s*\$")
#: ``NAME=value`` / ``export NAME=value`` anywhere in the command; ``$NAME`` / ``${NAME}``.
_ASSIGN = re.compile(r"(?:^|[\s;&|(])(?:export\s+)?([A-Za-z_]\w*)=(\"[^\"]*\"|'[^']*'|[^\s;&|)]*)")
_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_CD = re.compile(r"(?:^|[\s;&|(])cd\s+(\"[^\"]*\"|'[^']*'|[^\s;&|)]+)")
#: ``git`` and its global options, up to the subcommand: ``-C`` and ``--work-tree`` / ``--git-dir``
#: say which tree the command runs in, so its relative paths are that tree's.
_GIT = re.compile(
    r"(?:^|[\s;&|(])git((?:\s+(?:-C\s+\S+|-c\s+\S+|--work-tree(?:=|\s+)\S+|"
    r"--git-dir(?:=|\s+)\S+|--no-pager|--bare|--no-replace-objects|--literal-pathspecs))+)"
)
_GIT_OPTION = re.compile(r"(-C|--work-tree|--git-dir)(?:=|\s+)(\S+)")
#: A variable the command does not set, in front of a package path: the hook cannot tell where it
#: points, so a write through it is refused rather than let through unjudged.
_UNRESOLVED = re.compile(r"\$\{?(\w+)\}?[\w./-]*/(src/\w+/[\w./*-]+\.\w+)")


def _expand(cmd: str) -> str:
    """``cmd`` with the variables it assigns itself substituted, quotes dropped.

    Batch 3, 2026-12-14: ``black "$P/src/..."`` and ``F=$P/src/...; sed -i ... $F`` named a guarded
    file the old pattern never matched, and black and five sed edits rewrote migrations no open
    record listed. Assignments are applied whatever their order, which can only add targets.
    """
    env = {m.group(1): m.group(2).strip("\"'") for m in _ASSIGN.finditer(cmd)}
    for _ in range(5):  # F=$P/x then $F: each pass resolves one level
        expanded = _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), cmd)
        if expanded == cmd:
            break
        cmd = expanded
    return cmd.replace('"', "").replace("'", "")


def _git_trees(cmd: str, cwd: str) -> list:
    """The trees the command's ``git`` calls run in, from their ``-C`` (each relative to the one
    before, as git takes them), ``--work-tree`` and ``--git-dir`` (a ``.git`` directory's parent),
    in the order git applies them; a later ``--work-tree`` decides over ``--git-dir``."""
    trees = []
    for call in _GIT.finditer(cmd):
        at = Path(cwd or REPO)
        tree: Optional[Path] = None
        work: Optional[Path] = None
        for flag, value in _GIT_OPTION.findall(call.group(1)):
            if flag == "-C":
                at = at / value
                tree = at
            elif flag == "--work-tree":
                work = at / value
            elif Path(value).name == ".git":
                tree = tree if work else (at / value).parent
        for found in (work, tree):
            if found is not None:
                trees.append(str(found))
                break
    return trees


def _writes(cmd: str) -> bool:
    return bool(_IN_PLACE.search(cmd) or _REDIRECT.search(cmd) or _REDIRECT_TO_VAR.search(cmd))


def _checkout_of(cwd: str) -> Optional[Path]:
    for d in [Path(cwd or REPO).resolve(), *Path(cwd or REPO).resolve().parents]:
        if (d / "config" / "corpus_change_gate.json").is_file():
            return d
    return None


def _unresolved(call: dict) -> list:
    """``[(variable, package path)]`` for a shell write through a variable the command does not set
    in front of a path the session's checkout (or this one) guards."""
    tool = str(call.get("tool_name") or "")
    if not (tool.lower() == "bash" or tool.endswith("ctx_shell")):
        return []
    cmd = _expand(str((call.get("tool_input") or {}).get("command") or ""))
    if not _writes(cmd):
        return []
    roots = {r for r in (_checkout_of(str(call.get("cwd") or "")), REPO) if r is not None}
    return [
        (m.group(1), m.group(2))
        for m in _UNRESOLVED.finditer(cmd)
        if any(_guarded(r, m.group(2)) for r in roots)
    ]


def _root_and_rel(path: str, cwd: str) -> tuple:
    """``(checkout root, repo-relative path)`` for a target, or ``(None, "")`` outside any checkout.

    The root is the nearest parent holding the gate config, so a session whose hook comes from one
    checkout still judges an edit in another worktree by THAT worktree's config and records.
    """
    p = Path(path)
    if not p.is_absolute():
        p = Path(cwd or REPO) / p
    p = p.resolve()
    for parent in p.parents:
        if (parent / "config" / "corpus_change_gate.json").is_file():
            return parent, p.relative_to(parent).as_posix()
    return None, ""


def _targets(call: dict) -> list:
    """``[(root, rel)]`` for every guarded-looking file this tool call would write."""
    tool = str(call.get("tool_name") or "")
    args = call.get("tool_input") or {}
    cwd = str(call.get("cwd") or "")
    paths: list = []
    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit") or tool.endswith("ctx_patch"):
        paths = [str(args.get(k)) for k in ("file_path", "notebook_path", "path") if args.get(k)]
    elif tool.lower() == "bash" or tool.endswith("ctx_shell"):
        raw = str(args.get("command") or "")
        cmd = _expand(raw)
        paths = [m.group(1) for m in _REDIRECT.finditer(cmd)]
        if _IN_PLACE.search(cmd):
            paths += re.findall(_SRC_PATH, cmd)
        # A relative path after `cd <checkout> &&`, or in `git -C <checkout> ...`, is that
        # checkout's: judge it against every directory the command enters as well as the session's.
        dirs = [cwd] + [str(Path(cwd or REPO) / d) for d in _CD.findall(_expand(raw))]
        dirs += _git_trees(cmd, cwd)
        out = []
        for x in paths:
            for d in [cwd] if Path(x).is_absolute() else dirs:
                out.append(_root_and_rel(x, d))
        found = [(root, rel) for root, rel in out if root is not None and _guarded(root, rel)]
        return list(dict.fromkeys(found))
    out = [_root_and_rel(x, cwd) for x in paths]
    return [(root, rel) for root, rel in out if root is not None and _guarded(root, rel)]


def _guarded(root: Path, rel: str) -> bool:
    """Is ``rel`` content code in ``root``'s config? Read here, from the plain JSON, so a gate
    module that fails to load still knows which files it would have guarded."""
    patterns = json.loads((root / "config" / "corpus_change_gate.json").read_text())["content_code"]
    return any(fnmatch.fnmatch(rel, pat) for pat in patterns)


def _after_edit(text: str, old: str, new: str, every: bool) -> Optional[str]:
    """``text`` with an Edit applied as the tool applies it, or ``None`` when the tool would refuse
    it (no match, or more than one without ``replace_all``)."""
    count = text.count(old) if old else 0
    if not count or (count > 1 and not every):
        return None
    return text.replace(old, new) if every else text.replace(old, new, 1)


def _proposed(call: dict, root: Path, rels: list) -> dict:
    """``{rel: (text now, text after)}`` for each target an Edit, MultiEdit or Write call names and
    the hook can compute; the gate judges a registry write by it. A shell command names no text."""
    tool = str(call.get("tool_name") or "")
    args = call.get("tool_input") or {}
    if tool not in ("Edit", "Write", "MultiEdit") or not args.get("file_path"):
        return {}
    target, rel = _root_and_rel(str(args["file_path"]), str(call.get("cwd") or ""))
    if target != root or rel not in rels:
        return {}
    path = root / rel
    now = path.read_text(encoding="utf-8") if path.is_file() else ""
    if tool == "Write":
        after: Optional[str] = str(args.get("content") or "")
    elif tool == "Edit":
        after = _after_edit(
            now,
            str(args.get("old_string") or ""),
            str(args.get("new_string") or ""),
            bool(args.get("replace_all")),
        )
    else:
        after = now
        for edit in args.get("edits") or []:
            if after is None:
                break
            after = _after_edit(
                after,
                str(edit.get("old_string") or ""),
                str(edit.get("new_string") or ""),
                bool(edit.get("replace_all")),
            )
    return {} if after is None else {rel: (now, after)}


def _staged_pairs(root: Path, rels: list) -> dict:
    """``{rel: (HEAD's text, the staged text)}`` for each staged path HEAD already has."""
    out = {}
    for rel in rels:
        head = subprocess.run(
            ["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True, text=True
        )
        staged = subprocess.run(
            ["git", "show", f":{rel}"], cwd=root, capture_output=True, text=True
        )
        if head.returncode == 0 and staged.returncode == 0:
            out[rel] = (head.stdout, staged.stdout)
    return out


def _check_edit(gate, root: Path, rels: list, proposed: dict) -> list:
    """``gate.check_edit``, passing the proposed texts to a gate that reads them (a checkout's own
    gate module may predate them)."""
    if proposed and "proposed" in inspect.signature(gate.check_edit).parameters:
        return list(gate.check_edit(root, rels, proposed=proposed))
    return list(gate.check_edit(root, rels))


def _deny(reason: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "Corpus change gate "
                    "(docs/guides/CORPUS_CHANGE_METHOD.md): " + reason,
                }
            }
        )
    )


def _added_record_lines(root: Path, gate, diff_args: list) -> dict:
    """``{record path: [added line, ...]}`` for the change records a diff adds lines to.

    The diff is the whole tree's, with renames found (``-M``): a pathspec of the records dir alone
    leaves a moved record's old path out, so the move reads as every line added and its stamps from
    before the zone rule are judged again (batch 4 A32's move to docs/changes)."""
    records_dir = gate.load_config(root)["records_dir"].rstrip("/") + "/"
    out = subprocess.run(
        # The prefixes are pinned: diff.mnemonicPrefix (c/, i/, w/) would hide the b/ side.
        [
            "git",
            "diff",
            *diff_args,
            "-M",
            "--unified=0",
            "--no-color",
            "--src-prefix=a/",
            "--dst-prefix=b/",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    added: dict = {}
    current = None
    for line in out.splitlines():
        if line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else ""
            current = path if path.startswith(records_dir) and path.endswith(".md") else None
        elif current and line.startswith("+") and not line.startswith("+++"):
            added.setdefault(current, []).append(line[1:])
    return added


def _stamp_problems(root: Path, gate, diff_args: list, at) -> list:
    return [
        p
        for path, lines in sorted(_added_record_lines(root, gate, diff_args).items())
        for p in gate.stamp_problems(lines, at, path)
    ]


def _range_problems(root: Path, span: str) -> list:
    """The stamps ``span`` adds as one diff (what lands), against its last commit's author time.

    Not each commit on its own: a merged branch's history is immutable, so a stamp it wrote wrong
    and corrected later kept the gate red over a line no file holds (ba6406897's 0080 record,
    corrected by a63823bf1; 2026-12-15)."""
    gate = _gate(root)
    start, end = span.split("..", 1)
    when = subprocess.run(
        ["git", "log", "-1", "--format=%aI", end or "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    at = gate.as_utc(datetime.fromisoformat(when))
    return _stamp_problems(root, gate, [start, end or "HEAD"], at)


#: Every flag the hook reads. Anything else once fell through to the tool-call path, which read an
#: empty stdin and passed: Common's CI ran ``--diff`` against a lock hook without it (2026-12-20).
_FLAGS = frozenset({"--root", "--range", "--diff", "--files", "--base", "--staged"})
#: The flags that take the next argument as their value.
_VALUED = ("--root", "--range", "--diff", "--base")


def _refuse(why: str) -> int:
    print(f"corpus change gate: {why}", file=sys.stderr)
    return 2


def _git_out(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    ).stdout


def _open_at(root: Path, gate, rev: str) -> list:
    """The records open at ``rev``, read from git (the working tree holds HEAD's)."""
    records_dir = gate.load_config(root)["records_dir"]
    out = []
    for name in _git_out(root, "ls-tree", "--name-only", rev, f"{records_dir}/").split():
        if not name.endswith(".md") or Path(name).name in ("TEMPLATE.md", "README.md"):
            continue
        rec = gate.parse_record_text(root / name, _git_out(root, "show", f"{rev}:{name}"))
        if rec is not None and rec.is_open:
            out.append(rec)
    return out


def _open_in(root: Path, gate, base: str) -> list:
    """The records open at ``base``, and every open version a commit in ``base..HEAD`` wrote.

    A release branch opens a record with its code and lands it before the branch reaches main
    (Common #196, m0061): open at neither end of the diff, the record covered nothing and the PR
    failed (batch 4 item 45). A version the diff itself wrote open was written before the landing,
    as one open at the base was; a record born landed has no such version and still covers nothing.
    ``unrecorded`` still requires HEAD's copy to exist, list the file and not be withdrawn."""
    out = _open_at(root, gate, base)
    records_dir = gate.load_config(root)["records_dir"]
    for rev in _git_out(root, "rev-list", f"{base}..HEAD", "--", f"{records_dir}/").split():
        for name in _git_out(
            root, "diff-tree", "--no-commit-id", "--name-only", "-r", "--diff-filter=AM", rev
        ).split():
            if not name.startswith(f"{records_dir}/") or not name.endswith(".md"):
                continue
            if Path(name).name in ("TEMPLATE.md", "README.md"):
                continue
            rec = gate.parse_record_text(root / name, _git_out(root, "show", f"{rev}:{name}"))
            if rec is not None and rec.is_open:
                out.append(rec)
    return out


def main() -> int:
    args = sys.argv[1:]
    unknown = [a for a in args if a.startswith("--") and a not in _FLAGS]
    if unknown:
        known = ", ".join(sorted(_FLAGS))
        return _refuse(f"unknown flag {', '.join(unknown)}; the hook reads {known}")
    value = {}
    for flag in _VALUED:
        if flag in args:
            at = args.index(flag) + 1
            if at >= len(args) or args[at].startswith("--"):
                return _refuse(f"{flag} needs a value")
            value[flag] = args[at]
    # --root: an extension's own commit hook gates that checkout with this gate.
    root = Path(value["--root"]) if "--root" in value else REPO
    if "--range" in value:
        problems = _range_problems(root, value["--range"])
        for p in problems:
            print(f"corpus change gate: {p}", file=sys.stderr)
        return 1 if problems else 0
    if "--diff" in value or "--files" in args:
        if "--diff" in value:
            base = value["--diff"]
            names = _git_out(
                root, "diff", "--name-only", "--diff-filter=ACMR", base, "HEAD"
            ).split()
        else:
            base = value.get("--base", "")
            names = args[args.index("--files") + 1 :]
            if not names or any(n.startswith("--") for n in names):
                return _refuse("--files takes one or more paths, last on the line")
        gate = _gate(root)
        problems = gate.unrecorded(root, names, _open_in(root, gate, base) if base else [])
        for p in problems:
            print(f"corpus change gate: {p}", file=sys.stderr)
        return 1 if problems else 0
    if "--staged" in sys.argv:
        out = subprocess.run(
            ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        gate = _gate(root)
        problems = _check_edit(gate, root, out, _staged_pairs(root, out))
        problems += _stamp_problems(root, gate, ["--cached"], datetime.now(timezone.utc))
        for p in problems:
            print(f"corpus change gate: {p}", file=sys.stderr)
        return 1 if problems else 0
    try:
        call = json.load(sys.stdin)
    except ValueError:
        return _refuse("no tool call on stdin and no mode flag; nothing was checked")
    if not isinstance(call, dict) or not call.get("tool_name"):
        return _refuse("stdin is not a tool call (no tool_name); nothing was checked")
    unresolved = _unresolved(call)
    if unresolved:
        _deny(
            "a shell write names "
            + ", ".join(f"${var}/{path}" for var, path in unresolved)
            + ": the command does not set that variable, so the hook cannot judge the file. Name "
            "the path literally, or use Edit (only Edit for content code, 2026-12-14)."
        )
        return 0
    targets = _targets(call)
    if not targets:
        return 0
    by_root: dict = {}
    for root, rel in targets:
        by_root.setdefault(root, []).append(rel)
    try:
        problems = [
            p
            for root, rels in by_root.items()
            for p in _check_edit(_gate(root), root, rels, _proposed(call, root, rels))
        ]
    except Exception as exc:  # noqa: BLE001 - a broken gate fails CLOSED on the files it guards
        _deny(
            f"the gate itself failed ({type(exc).__name__}: {exc}); fix it before writing {targets}"
        )
        return 0
    if problems:
        _deny(" | ".join(problems))
    return 0


if __name__ == "__main__":
    sys.exit(main())
