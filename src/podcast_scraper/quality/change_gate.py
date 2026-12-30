"""The corpus change gate: which changes go through the method in full, and whether they did.

``docs/guides/CORPUS_CHANGE_METHOD.md`` is the method. On 2026-10-18 a migration (0031, the repair
of 0029) was built straight from the task, skipping the method's reading list, prediction and
acceptance steps, although the method had been written for exactly that kind of change the day
before. Memory did not make it happen, so this module makes it mechanical. Three places call it:

- a Claude Code hook (``scripts/hooks/corpus_change_gate_hook.py``) refuses an edit to content code
  until the change's record has its pre-build steps (``check_build_ready``);
- the git pre-commit hook runs the same check on staged files;
- a unit test (CI) refuses a registered migration without a complete record (``check_landing``).

WHICH CHANGES. The operator's rule: the full method is for changes that can alter what a listener
or reader is shown about what was said and who said it. A migration's class is decided by what it
WRITES (``classify_written``) and by whether any gating scoreboard number moves, never by a label
alone: ``scripts/measure/corpus_change_gate.py`` measures both on a clone and the landing check
refuses a record that says ``light`` when the measurement says ``full``.

A RECORD is ``<records_dir>/<id>.md``: a front matter block (``id``, ``class``, ``status``,
``issue``, ``touches``) and one ``## N. <step>`` section per method step. ``status`` is ``open``,
``landed`` (applied on prod) or ``withdrawn`` (will never run); only an open record guards the
paths it touches. A section still holding
the template's ``_TODO_`` is not done. A step that was skipped is written ``MISSED:`` with what was
skipped, and counts only once the record carries ``Operator accepted:`` with a date — the operator
decides what a miss costs, not the builder. Stdlib only: the Claude hook runs on the system Python.
"""

from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple


def as_utc(value: datetime) -> datetime:
    """``utils.utc.as_utc``, kept here: the hook loads this file by path on the system Python, so
    it imports the standard library only (``scripts/hooks/corpus_change_gate_hook.py``)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


CONFIG_PATH = Path("config") / "corpus_change_gate.json"
TODO = "_TODO_"
#: Steps whose sections must be done before any content code is written (method §4).
PRE_BUILD_STEPS = ("1", "2", "3", "4", "5")
#: Steps whose sections must be done before a migration lands on main.
LANDING_STEPS = PRE_BUILD_STEPS + ("6", "7", "8")
#: Steps a landed record holds: the apply on prod and what it measured.
APPLIED_STEPS = ("10", "11")
_DATED = re.compile(r"^Dated:\s*\d{4}-\d{2}-\d{2}", re.MULTILINE)
_DATED_AT = re.compile(
    r"^Dated:\s*(\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?)",
    re.MULTILINE,
)
#: Any ``Dated:`` whose value starts with a digit, wherever it sits on a line (a heading may carry
#: one in parentheses); a placeholder such as ``Dated: YYYY-...`` is not a stamp.
_STAMP = re.compile(r"\bDated:\s*(\d[^\s,;)]*)")
_ZONED = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})$")
_INTEGER = re.compile(r"\b\d+\b")
_ACCEPTED = re.compile(r"^Operator accepted:\s*\d{4}-\d{2}-\d{2}", re.MULTILINE)
_SECTION = re.compile(r"^## (\d+)\.[^\n]*\n", re.MULTILINE)
_VERDICT = re.compile(r"^Verdict:\s*(GO WITH CONDITIONS|GO|NO-GO)\b", re.MULTILINE)
#: A §4a review block starts at its header line and runs to the next one; its ``VERDICT:`` line
#: must be inside it.
_REVIEW_HEAD = re.compile(r"^[ \t]*REVIEW\b[^\n]*$", re.MULTILINE)
_REVIEW_DATE = re.compile(r"^[ \t]*REVIEW \S+\s+(\d{4}-\d{2}-\d{2})\b")
_REVIEW_VERDICT = re.compile(r"^[ \t]*VERDICT:\s*(\S+)[^\n]*$", re.MULTILINE)
_MINUTES = re.compile(r"\bminutes\s+(\d+)\b")
_BUDGET = re.compile(
    r"^[ \t]*(?:[-*][ \t]+)?Review budget:.*\bminutes\s+\d+.*\btokens\s+\d+", re.MULTILINE
)
_BUDGET_LINE = re.compile(r"^[ \t]*(?:[-*][ \t]+)?Review budget:", re.MULTILINE)
#: Reviews dated from here on are held to the §4a budget (method v1.0); earlier ones stand as read.
REVIEW_BUDGET_FROM = "2026-11-04"
REVIEW_HARD_STOP_MINUTES = 10


def load_config(repo_root: Path) -> Dict[str, Any]:
    """The gate's configuration from ``config/corpus_change_gate.json``."""
    data: Dict[str, Any] = json.loads((repo_root / CONFIG_PATH).read_text(encoding="utf-8"))
    return data


def is_content_code(rel_path: str, config: Dict[str, Any]) -> bool:
    """True when ``rel_path`` (repo-relative, ``/``-separated) is guarded content code."""
    return any(fnmatch.fnmatch(rel_path, pat) for pat in config["content_code"])


@dataclass
class Record:
    """One change record, parsed."""

    path: Path
    meta: Dict[str, Any]
    sections: Dict[str, str] = field(default_factory=dict)
    text: str = ""

    @property
    def id(self) -> str:
        return str(self.meta.get("id") or self.path.stem)

    @property
    def change_class(self) -> str:
        return str(self.meta.get("class") or "")

    @property
    def status(self) -> str:
        return str(self.meta.get("status") or "open")

    @property
    def is_open(self) -> bool:
        """Open records guard their ``touches``. Landed and withdrawn ones do not: a withdrawn
        change will never run (0057-0062 and 0064, operator 2026-12-02), so its files are free."""
        return self.status not in ("landed", "withdrawn")

    @property
    def is_landed(self) -> bool:
        return self.status == "landed"

    @property
    def is_withdrawn(self) -> bool:
        return self.status == "withdrawn"

    def touches(self, rel_path: str) -> bool:
        """True when the repo-relative path matches one of the record's ``touches`` patterns."""
        return any(fnmatch.fnmatch(rel_path, pat) for pat in self.meta.get("touches") or [])


def parse_record(path: Path) -> Optional[Record]:
    """A record from its file, or None when it has no front matter."""
    return parse_record_text(path, path.read_text(encoding="utf-8"))


def parse_record_text(path: Path, text: str) -> Optional[Record]:
    """A record from its text as it stood at ``path`` (a file, or a path at another revision)."""
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    meta: Dict[str, Any] = {}
    key: Optional[str] = None
    for line in text[4:end].splitlines():
        if line.lstrip().startswith("#") or not line.strip():
            continue
        if line.startswith("  - ") and key:
            meta.setdefault(key, []).append(line[4:].split(" #")[0].strip())
            continue
        k, _, v = line.partition(":")
        key = k.strip()
        value = v.split(" #")[0].strip()
        meta[key] = value if value else []
    body = text[end + 5 :]
    sections: Dict[str, str] = {}
    marks = list(_SECTION.finditer(body))
    for i, m in enumerate(marks):
        stop = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        sections[m.group(1)] = body[m.end() : stop].strip()
    return Record(path=path, meta=meta, sections=sections, text=text)


def records(repo_root: Path, config: Dict[str, Any]) -> List[Record]:
    """Every parseable record under the records directory. A template or README there is not one:
    public's live in docs/guides (config ``template``); Common keeps its own in its records dir."""
    out = []
    for p in sorted((repo_root / config["records_dir"]).glob("*.md")):
        if p.name in ("TEMPLATE.md", "README.md"):
            continue
        rec = parse_record(p)
        if rec is not None:
            out.append(rec)
    return out


def _section_problem(rec: Record, step: str) -> Optional[str]:
    body = rec.sections.get(step)
    if body is None:
        return f"step {step}: section missing"
    if not body or TODO in body:
        return f"step {step}: not done (still {TODO})"
    if body.startswith("MISSED:") and not _ACCEPTED.search(rec.text):
        return f"step {step}: MISSED, and the record has no 'Operator accepted: <date>'"
    if step == "4" and not body.startswith("MISSED:"):
        if not _DATED.search(body):
            return "step 4: the prediction has no 'Dated: YYYY-MM-DD' line"
        if not _INTEGER.search(_DATED.sub("", body)):
            return "step 4: the prediction states no integers"
    return None


def _measured_at(rec: Record) -> Optional[datetime]:
    """When the change was last measured (its gate report), or None before the first measurement."""
    gate = rec.path.with_suffix(".gate.json")
    if not gate.is_file():
        return None
    raw = json.loads(gate.read_text(encoding="utf-8")).get("measured_at")
    if raw:
        return as_utc(datetime.fromisoformat(str(raw).replace("Z", "+00:00")))
    return datetime.fromtimestamp(gate.stat().st_mtime, timezone.utc)


def _revision_problems(rec: Record) -> List[str]:
    """A change already measured is REVISED only after a new prediction AND new acceptance
    criteria: the 0031 repair passed steps 1-5 through accepted misses, so without this a second
    round of code needed neither (2026-10-18). The newest ``Dated:`` in steps 4 and 5 must each be
    later than the gate report."""
    measured = _measured_at(rec)
    if measured is None:
        return []
    out = []
    for step, what in (("4", "prediction"), ("5", "acceptance (by the reviewer)")):
        stamps = dated_stamps(rec.sections.get(step, ""))
        if not stamps or max(stamps) <= measured:
            out.append(
                f"step {step}: the change was measured at "
                f"{measured.isoformat(timespec='minutes')}; "
                f"a revision needs a new {what} dated after it ('Dated: YYYY-MM-DDTHH:MM', UTC)"
            )
    return out


def dated_stamps(text: str) -> List[datetime]:
    """Each line-leading ``Dated:`` stamp in ``text`` as a UTC datetime; one without a zone is read
    as UTC (the records before 2026-12-14 wrote none)."""
    return [
        as_utc(datetime.fromisoformat(m.replace(" ", "T").replace("Z", "+00:00")))
        for m in _DATED_AT.findall(text)
    ]


def stamp_problems(added_lines: Iterable[str], at: datetime, where: str) -> List[str]:
    """What is wrong with the ``Dated:`` stamps a change adds: each is an ISO date-time with its
    zone (``date -u +%Y-%m-%dT%H:%MZ``), no later than ``at``, the author time of the commit that
    adds it (the clock, at the commit hook).

    Batch 3, 2026-12-14: stamps were written from no clock, hours in the future, and a future stamp
    passes :func:`_revision_problems` whatever came first. A bare date stays legal in prose, but
    not as a stamp.
    """
    out: List[str] = []
    limit = as_utc(at)
    for line in added_lines:
        for m in _STAMP.finditer(line):
            value = m.group(1)
            if not _ZONED.match(value):
                out.append(
                    f"{where}: stamp 'Dated: {value}' has no zone; write the UTC date-time from "
                    "the clock (date -u +%Y-%m-%dT%H:%MZ)"
                )
                continue
            stamp = as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
            if stamp > limit:
                out.append(
                    f"{where}: stamp 'Dated: {value}' is later than the commit that adds it "
                    f"({limit.isoformat(timespec='seconds')}); read it from the clock"
                )
    return out


def review_budget_problems(rec: Record) -> List[str]:
    """§4a for every step-8 review dated from :data:`REVIEW_BUDGET_FROM`: the block reports its
    ``minutes``, the record states the budget the reviewer was launched with (``Review budget:
    minutes <n>, tokens <n>``), and a review past the hard stop ends ``INCOMPLETE``.

    The minutes are the reviewer's own report, so this checks the record's honesty of form, not
    the real cost (method §7, v1.0). The first read under §4a used 128,701 tokens against a 40k
    budget, and an earlier one re-ran the corpus checks for over an hour.
    """
    body = rec.sections.get("8", "")
    out: List[str] = []
    heads = list(_REVIEW_HEAD.finditer(body))
    preamble_from = 0
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        next_budget = _BUDGET_LINE.search(body, head.end(), end)
        if next_budget:  # the next review's budget line closes this block
            end = next_budget.start()
        block, preamble = body[head.start() : end], body[preamble_from : head.start()]
        verdict_m = _REVIEW_VERDICT.search(block)
        # The next block's budget line sits after this one's VERDICT line.
        preamble_from = head.start() + verdict_m.end() if verdict_m else end
        dated = _REVIEW_DATE.match(head.group(0))
        if dated is None:
            out.append(f"step 8: a review header has no date ({head.group(0).strip()[:60]!r})")
            continue
        date = dated.group(1)
        if date < REVIEW_BUDGET_FROM:
            continue
        if verdict_m is None:
            out.append(f"step 8: the review of {date} has no 'VERDICT:' line in its block")
        verdict = verdict_m.group(1) if verdict_m else ""
        minutes = _MINUTES.search(block[: verdict_m.end()] if verdict_m else block)
        if minutes is None:
            out.append(f"step 8: the review of {date} reports no 'minutes <n>'")
        elif int(minutes.group(1)) > REVIEW_HARD_STOP_MINUTES and verdict != "INCOMPLETE":
            out.append(
                f"step 8: the review of {date} took {minutes.group(1)} minutes, past the "
                f"{REVIEW_HARD_STOP_MINUTES}-minute hard stop, and says {verdict}; it must return "
                "INCOMPLETE (method §4a)"
            )
        if not _BUDGET.search(preamble):
            out.append(
                f"step 8: the review of {date} has no 'Review budget: minutes <n>, tokens <n>' "
                "line above its block"
            )
    return out


def check_reviews(repo_root: Path) -> List[str]:
    """:func:`review_budget_problems` over every record, migration or not."""
    config = load_config(repo_root)
    return [f"{r.id}: {p}" for r in records(repo_root, config) for p in review_budget_problems(r)]


def check_build_ready(rec: Record) -> List[str]:
    """Why content code may NOT yet be written under this record (empty: it may)."""
    if rec.change_class == "light":
        why = rec.sections.get("0", "")
        return [] if why and TODO not in why else ["light: '## 0. Why light' is not filled"]
    if rec.change_class != "full":
        return [f"class must be 'full' or 'light', is {rec.change_class!r}"]
    problems = [p for s in PRE_BUILD_STEPS if (p := _section_problem(rec, s))]
    return problems + _revision_problems(rec)


def _unrecorded_reason(rel: str, config: Dict[str, Any]) -> str:
    return (
        f"{rel} is content code and no open change record lists it under 'touches'. "
        f"Start one from {config.get('template') or config['records_dir'] + '/TEMPLATE.md'} "
        "(docs/guides/CORPUS_CHANGE_METHOD.md §4) before writing code."
    )


def unrecorded(
    repo_root: Path, rel_paths: Iterable[str], open_at_base: Iterable[Record] = ()
) -> List[str]:
    """Reasons for each content-code path that no open record lists: the part of ``check_edit``
    that holds for a change already written. A shell or script write gets past the edit hook, so
    gates-changed and CI run this over the diff (database, 2026-12-19, after d2005461b changed
    ``upgrade/file_rewrite.py`` through a script with no record). The readiness half does not apply
    there: a migration measured after its code was written must not fail for that code.

    ``open_at_base``: the records open where the diff starts. A change that lands its code and
    flips its record to ``landed`` is covered by the record as it stood before; one added already
    landed covers nothing, since it was not written before the code (reviewer, 2026-12-20).
    ``check_edit`` has no base: it judges a write now, and a landed record's change is finished,
    so a new write is a new change.

    A base record covers a file only while HEAD still has it, still listing the file, and not
    withdrawn: a change that deletes its record, empties its ``touches`` or withdraws it covered
    itself (reviewer of 2714271d1, 2026-12-20)."""
    config = load_config(repo_root)
    at_head = records(repo_root, config)
    head_by_name = {r.path.name: r for r in at_head}

    def covered(rel: str) -> bool:
        if any(r.is_open and r.touches(rel) for r in at_head):
            return True
        for base in open_at_base:
            now = head_by_name.get(base.path.name)
            if base.touches(rel) and now and not now.is_withdrawn and now.touches(rel):
                return True
        return False

    return [
        _unrecorded_reason(rel, config)
        for rel in sorted(set(rel_paths))
        if is_content_code(rel, config) and not covered(rel)
    ]


def _migration_list(tree: ast.Module) -> Optional[ast.List]:
    """The registry's ``_MIGRATIONS = [...]`` list, annotated or not."""
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        value = getattr(node, "value", None)
        if isinstance(value, ast.List) and any(
            isinstance(t, ast.Name) and t.id == "_MIGRATIONS" for t in targets
        ):
            return value
    return None


def registry_append_problem(old: str, new: str) -> Optional[str]:
    """Why ``new`` is not only an append to the registry text ``old``; ``None`` when it is: every
    line of ``old`` is kept in order, the migration list keeps its entries in place and gains new
    ones after them, and the rest of the module gains imports and nothing else. Comment lines may
    be added; none may be changed."""
    lines = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
    if any(tag not in ("equal", "insert") for tag, *_ in lines.get_opcodes()):
        return "a line of the registry is changed or removed"
    try:
        before, after = ast.parse(old), ast.parse(new)
    except SyntaxError as exc:
        return f"the registry does not parse ({exc.msg})"
    old_list, new_list = _migration_list(before), _migration_list(after)
    if old_list is None or new_list is None:
        return "no _MIGRATIONS list"
    kept = [ast.dump(e) for e in old_list.elts]
    if [ast.dump(e) for e in new_list.elts][: len(kept)] != kept:
        return "an existing entry of the migration list moved or changed; new ones go after them"
    new_list.elts = new_list.elts[: len(kept)]
    olds = [ast.dump(s) for s in before.body]
    news = [ast.dump(s) for s in after.body]
    for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(
        None, olds, news, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        if tag != "insert" or not all(
            isinstance(s, (ast.Import, ast.ImportFrom)) for s in after.body[j1:j2]
        ):
            return "the module gains or changes code other than imports and list entries"
    return None


def check_edit(
    repo_root: Path,
    rel_paths: Iterable[str],
    *,
    proposed: Optional[Mapping[str, Tuple[str, str]]] = None,
) -> List[str]:
    """Refusal reasons for writing ``rel_paths`` now; empty when every write is allowed.

    ``proposed`` maps a path to its text before and after the write, where the caller knows them
    (an Edit or Write, a staged commit). The registry (config ``registry``) needs them: a measured
    record that lists it lets another record's edit through only when it is an append
    (``registry_append_problem``; operator, 2026-12-30). Without them, as for a shell write, the
    registry refuses as any guarded path does."""
    config = load_config(repo_root)
    recs = [r for r in records(repo_root, config) if r.is_open]
    problems: List[str] = []
    for rel in sorted(set(rel_paths)):
        if not is_content_code(rel, config):
            continue
        mine = [r for r in recs if r.touches(rel)]
        if not mine:
            problems.append(_unrecorded_reason(rel, config))
            continue
        ready = [r for r in mine if not check_build_ready(r)]
        # A change already MEASURED guards its paths against edits made under another record:
        # each measured record listing the path must be ready for a revision itself (2026-10-18:
        # 0031's file was editable under the hook's record, skipping 0031's own revision rule).
        measured = [r for r in mine if _measured_at(r) is not None]
        blocking = [r for r in measured if check_build_ready(r)]
        # A registration only appends to the registry: the measured records' entries keep their
        # place, so their measured order of application holds (0097's registration behind 0095's
        # and 0096's, 2026-12-30). The editing record must still be ready.
        pair = (proposed or {}).get(rel)
        if blocking and rel == config.get("registry") and pair is not None:
            why = registry_append_problem(*pair)
            if why is None:
                blocking = []
            else:
                problems.append(
                    f"{rel}: a registry edit under a measured record is allowed only as an "
                    f"append: {why}"
                )
                continue
        if not ready or blocking:
            for r in blocking or mine:
                for why in check_build_ready(r):
                    problems.append(f"{rel}: record {r.path.name}: {why}")
    return problems


def check_landing(repo_root: Path, registered_ids: Iterable[str]) -> List[str]:
    """Refusal reasons for the registered migrations under the regime; empty when all may land."""
    config = load_config(repo_root)
    by_id = {r.id: r for r in records(repo_root, config)}
    problems: List[str] = []
    for mid in sorted(registered_ids):
        if mid[:4] < config["regime_from_migration"]:
            continue
        rec = by_id.get(mid)
        if rec is None:
            problems.append(f"{mid}: no change record {config['records_dir']}/{mid}.md")
            continue
        if rec.is_withdrawn:
            problems.append(f"{mid}: the record is withdrawn; a withdrawn change never lands")
            continue
        gate = rec.path.with_suffix(".gate.json")
        if not gate.is_file():
            problems.append(
                f"{mid}: no gate report {gate.name} (scripts/measure/corpus_change_gate.py)"
            )
            continue
        measured = json.loads(gate.read_text(encoding="utf-8")).get("computed_class")
        if rec.change_class == "light" and measured != "light":
            problems.append(f"{mid}: record says light, the gate measured {measured!r}")
        if rec.change_class == "full" or measured == "full":
            problems += [f"{mid}: {p}" for s in LANDING_STEPS if (p := _section_problem(rec, s))]
            problems += [f"{mid}: {p}" for p in review_budget_problems(rec)]
            verdicts = _VERDICT.findall(rec.sections.get("8", ""))
            if not verdicts or verdicts[-1] == "NO-GO":
                problems.append(
                    f"{mid}: step 8: the last 'Verdict:' line is "
                    f"{verdicts[-1] if verdicts else 'missing'}, not GO / GO WITH CONDITIONS"
                )
            else:
                problems += _outcome_problems(repo_root, mid, rec, gate, verdicts[-1])
        elif not rec.sections.get("0") or TODO in rec.sections.get("0", ""):
            problems.append(f"{mid}: light: '## 0. Why light' is not filled")
    return problems


OUTCOMES_DIR = Path("src") / "podcast_scraper" / "upgrade" / "outcomes"


def _outcome_problems(
    repo_root: Path, mid: str, rec: Record, gate: Path, verdict: str
) -> List[str]:
    """The shipped outcome (``upgrade/outcomes/<id>.json``, read by the migration outcome hook) is
    the measured one: its verdict is the record's last, the record names its sha256, and its
    scoreboards and plan equal the gate report's. Stated limit: an outcome, gate report and record
    edited together pass this; only the step-8 re-derivation guards that."""
    path = repo_root / OUTCOMES_DIR / f"{mid}.json"
    if not path.is_file():
        return [
            f"{mid}: no shipped outcome {OUTCOMES_DIR / path.name} "
            "(scripts/measure/build_outcome.py)"
        ]
    raw = path.read_bytes()
    out = json.loads(raw)
    rep = json.loads(gate.read_text(encoding="utf-8"))
    problems = []
    if out.get("verdict") != verdict:
        problems.append(f"{mid}: the outcome's verdict {out.get('verdict')!r} is not the record's")
    sha = hashlib.sha256(raw).hexdigest()
    if sha not in rec.sections.get("8", ""):
        problems.append(f"{mid}: step 8 does not name the outcome's sha256 {sha}")
    for key in ("scoreboard_before", "scoreboard_after", "plan_sha256", "episode_deltas"):
        if out.get(key) != rep.get(key):
            problems.append(f"{mid}: the outcome's {key} is not the gate report's")
    if out.get("code_dirty") or rep.get("code", {}).get("dirty"):
        problems.append(f"{mid}: the outcome was measured on uncommitted code")
    if rec.is_landed:
        # Landed means applied on prod (steps 10 and 11 hold the apply's evidence). From then on
        # the hook (``upgrade/outcome_hook.py``) refuses a stale outcome at any later apply, so
        # main stops comparing it with today's code: otherwise every edit anywhere in the
        # migration's import closure (667 modules for 0031) turned main red.
        landed = [f"{mid}: landed: {p}" for s in APPLIED_STEPS if (p := _section_problem(rec, s))]
        if landed:
            return problems + landed
        return problems + [f"{mid}: landed: {p}" for p in _applied_problems(mid, rec, sha)]
    now = current_digest(mid)
    if now is None:
        problems.append(f"{mid}: not a registered migration: its code digest cannot be checked")
    elif out.get("code_digest") != now:
        problems.append(
            f"{mid}: the outcome is stale: measured on code digest "
            f"{str(out.get('code_digest'))[:12]}, the tree's is {now[:12]} (re-measure, rebuild)"
        )
    return problems


_APPLIED_ON = re.compile(r"^Applied on prod:\s*\d{4}-\d{2}-\d{2}", re.MULTILINE)
_OPERATOR_GO = re.compile(r"^Operator go:\s*\d{4}-\d{2}-\d{2}", re.MULTILINE)
_OUTCOME_SHA = re.compile(r"^Outcome sha256:\s*([0-9a-f]{64})\s*$", re.MULTILINE)
_MODULE_SHA = re.compile(r"^Module sha256:\s*([0-9a-f]{64})\s*$", re.MULTILINE)


def _applied_problems(mid: str, rec: Record, outcome_sha: str) -> List[str]:
    """Step 10 of a landed record states the apply on prod (decision 2026-12-09): its date, the
    operator's go, the outcome it was compared against (the shipped one) and the sha256 of the
    migration's own module then. The import closure may change after the apply; the migration's
    own file may not, as a changed migration is a new change. ``Accept sha256:`` is stated when
    the run used one; it is not checked here."""
    body = rec.sections.get("10", "")
    problems = []
    if not _APPLIED_ON.search(body):
        problems.append("step 10: no 'Applied on prod: YYYY-MM-DD ...' line")
    if not _OPERATOR_GO.search(body):
        problems.append("step 10: no 'Operator go: YYYY-MM-DD ...' line")
    stated = _OUTCOME_SHA.search(body)
    if stated is None:
        problems.append("step 10: no 'Outcome sha256: <64 hex>' line")
    elif stated.group(1) != outcome_sha:
        problems.append(
            f"step 10 names outcome sha256 {stated.group(1)[:12]}, the shipped outcome's is "
            f"{outcome_sha[:12]}"
        )
    module = _MODULE_SHA.search(body)
    now = own_module_sha256(mid)
    if module is None:
        problems.append("step 10: no 'Module sha256: <64 hex>' line")
    elif now is None:
        problems.append("not a registered migration: its own module cannot be checked")
    elif module.group(1) != now:
        problems.append(
            f"its own module changed since it was applied on prod (step 10 names "
            f"{module.group(1)[:12]}, the tree's is {now[:12]}): a changed migration is a new "
            "change, measured again"
        )
    return problems


def own_module_sha256(mid: str) -> Optional[str]:
    """sha256 of the registered migration's own module file in this tree, or ``None`` when no
    registered migration has that id."""
    import inspect

    from ..upgrade.registry import get_migrations

    mig = next((m for m in get_migrations() if m.id == mid), None)
    if mig is None:
        return None
    source = inspect.getsourcefile(type(mig))
    return hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None


def current_digest(mid: str) -> Optional[str]:
    """The registered migration's code digest in this tree (what the hook compares at runtime),
    or ``None`` when no registered migration has that id."""
    from ..upgrade import outcome_hook
    from ..upgrade.registry import get_migrations

    mig = next((m for m in get_migrations() if m.id == mid), None)
    return outcome_hook.migration_digest(mig) if mig is not None else None


def _key_paths(a: Any, b: Any, prefix: str = "") -> List[str]:
    """Dotted key paths whose values differ between two JSON values (lists compared whole)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out: List[str] = []
        for k in sorted(set(a) | set(b)):
            out += _key_paths(a.get(k), b.get(k), f"{prefix}.{k}" if prefix else str(k))
        return out
    return [] if a == b else [prefix]


def classify_written(
    changed: Iterable[Tuple[str, Optional[bytes], Optional[bytes]]], config: Dict[str, Any]
) -> Tuple[str, List[str]]:
    """``(class, reasons)`` for a set of written files ``(rel path, before, after)``.

    Full when any written file is a content file, or a keyed file changed a content key.
    """
    reasons: List[str] = []
    for rel, before, after in changed:
        name = rel.split("/")[-1]
        if any(
            fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(name, p) for p in config["content_files"]
        ):
            reasons.append(f"content file written: {rel}")
            continue
        for pat, keys in config["content_keys"].items():
            if not fnmatch.fnmatch(name, pat):
                continue
            try:
                a = json.loads(before) if before else {}
                b = json.loads(after) if after else {}
            except ValueError:
                reasons.append(f"unreadable keyed file written: {rel}")
                continue
            hit = [
                k for k in _key_paths(a, b) if any(k == c or k.startswith(c + ".") for c in keys)
            ]
            if hit:
                reasons.append(f"content key changed in {rel}: {', '.join(hit[:3])}")
    return ("full" if reasons else "light"), reasons


def gating_moves(
    before: Dict[str, int], after: Dict[str, int], metrics: Iterable[str]
) -> Dict[str, int]:
    """Gating scoreboard numbers that moved, ``{metric: delta}``; ``metrics`` are the installed
    scoreboards' (``quality.scoreboard.gating_metrics``)."""
    return {
        m: int(after.get(m, 0)) - int(before.get(m, 0))
        for m in metrics
        if int(after.get(m, 0)) != int(before.get(m, 0))
    }
