"""No code under ``src/podcast_scraper`` writes an episode's transcript file except through
``workflow/transcript_writes.py``, which records the write so the corpus rows hear of it.

The check is static and heuristic: it parses every module and flags a write call (``open`` for
writing, ``write_text``, ``write_bytes``, ``filesystem.write_file``, ``os.replace`` / ``rename`` /
``shutil.move`` / ``shutil.copy*`` onto a destination, an atomic writer) whose path is, or is built
from, a transcript variant: a string literal ending ``.txt``, ``.segments.json`` or ``.admap.json``
(``.cleaned`` and ``.adfree`` tags included), a builder of such a name, or a name that holds the
episode's transcript path. A path whose last piece is a literal of another extension
(``.asr.json``, ``.swap.tmp``) is not a variant. A function that writes its own parameter is a
wrapper, and a call of it with a variant path is flagged too.

What it does not see: a path that arrives through a name this module does not recognise, a
dictionary, or another module's return value. A new writer of a differently named transcript path
is for review to catch; the writers that exist are what this lists.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import pytest

SRC = Path(__file__).resolve().parents[4] / "src" / "podcast_scraper"
HELPER = SRC / "workflow" / "transcript_writes.py"

#: (file relative to ``src/podcast_scraper``, enclosing function) -> why this write is not a
#: transcript variant's.
ALLOWED: Dict[Tuple[str, str], str] = {
    ("cli.py", "_doctor_check_write_permissions"): "a probe file the doctor writes and deletes",
    ("server/jobs.py", "_write_job_worklist"): "a job's id work-list under .viewer/jobs",
    (
        "upgrade/migrations/m0068_summaries_from_stored_replies.py",
        "make_reply_snapshot",
    ): "a snapshot of a stored LLM reply, named by hash; not an episode's transcript",
}

_VARIANT_SUFFIXES = (".txt", ".segments.json", ".admap.json")
_VARIANT_TAGS = (".cleaned", ".adfree")
#: Names that hold the episode's transcript path (or one of its siblings) wherever they appear.
_NAME_SEEDS = re.compile(
    r"^(rel_)?transcript(_path|_relpath)?$|^(txt|seg|segments|cleaned)_path$|^cleaned$"
    r"|^(abs_)?(canon|src)_(text|seg)$|^canonical_segments$"
)
#: Calls that return a transcript variant's path (``utils.filesystem``, ``translation.artifacts``).
_BUILDER_SEEDS = {
    "build_whisper_output_path",
    "build_whisper_output_name",
    "canonical_segments_relpath",
    "source_text_relpath",
    "source_segments_relpath",
}
_ATTR_SEEDS = {"TRANSCRIPTS_SUBDIR"}
#: Atomic writers by name, with the position of the path argument.
_NAMED_WRITERS = {"write_file": 0, "atomic_write_text": 0, "write_json_atomic": 0}
#: Calls that hand back the path they are given, in another form.
_PATH_PASS_THROUGH = {
    "Path",
    "PurePath",
    "str",
    "fspath",
    "splitext",
    "relpath",
    "normpath",
    "abspath",
    "realpath",
    "resolve",
    "basename",
    "expanduser",
    "format",
    "removesuffix",
}
_OS_NAMES = ("os", "_os")
_MOVERS = {(m, a) for m in _OS_NAMES for a in ("replace", "rename")} | {("shutil", "move")}
_COPIERS = {("shutil", "copy"), ("shutil", "copy2"), ("shutil", "copyfile")}


def _literal(node: ast.AST) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_variant_text(text: str) -> bool:
    return text.endswith(_VARIANT_SUFFIXES) or text in _VARIANT_TAGS


def _is_extension_literal(text: str) -> bool:
    """A literal that closes a path with an extension: it decides what the path is."""
    return text.endswith(_VARIANT_SUFFIXES) or bool(re.search(r"\.[A-Za-z0-9]+$", text))


class _Scope:
    """What the checker knows of one function (or the module): its assignments, and the
    functions in the module that return a variant's path or write a parameter."""

    def __init__(
        self, assigned: Dict[str, List[ast.AST]], returns_variant: Set[str], defined: Set[str]
    ) -> None:
        self.assigned = assigned
        self.returns_variant = returns_variant
        self.defined = defined

    def is_variant(self, node: ast.AST, seen: Optional[Set[str]] = None) -> bool:
        seen = seen if seen is not None else set()
        text = _literal(node)
        if text is not None:
            return _is_variant_text(text)
        if isinstance(node, ast.JoinedStr):
            last = node.values[-1] if node.values else None
            if isinstance(last, ast.Constant):
                return _is_variant_text(str(last.value))
            return any(
                self.is_variant(v.value, seen)
                for v in node.values
                if isinstance(v, ast.FormattedValue)
            )
        if isinstance(node, ast.BinOp):
            right = _literal(node.right)
            if right is not None and _is_extension_literal(right):
                return _is_variant_text(right)
            return self.is_variant(node.right, seen) or self.is_variant(node.left, seen)
        if isinstance(node, ast.Name):
            if node.id in seen:
                return False
            if node.id in self.assigned:
                return any(self.is_variant(v, seen | {node.id}) for v in self.assigned[node.id])
            return bool(_NAME_SEEDS.match(node.id))
        if isinstance(node, ast.Attribute):
            if node.attr in ("parent", "parents"):
                return False
            return node.attr in _ATTR_SEEDS or self.is_variant(node.value, seen)
        if isinstance(node, ast.Subscript):
            return self.is_variant(node.value, seen)
        if isinstance(node, ast.IfExp):
            return self.is_variant(node.body, seen) or self.is_variant(node.orelse, seen)
        if isinstance(node, (ast.Tuple, ast.List)):
            return any(self.is_variant(e, seen) for e in node.elts)
        if isinstance(node, ast.Call):
            name = _call_name(node)
            if name in _BUILDER_SEEDS:
                return True
            if name in self.defined:
                return name in self.returns_variant
            if name in ("with_name", "with_suffix", "join") and node.args:
                return self.is_variant(node.args[-1], seen)
            if name in _PATH_PASS_THROUGH:
                parts = list(node.args)
                if isinstance(node.func, ast.Attribute):
                    parts.append(node.func.value)
                return any(self.is_variant(p, seen) for p in parts)
        return False


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _module_and_attr(call: ast.Call) -> Tuple[str, str]:
    func = call.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id, func.attr
    return "", _call_name(call)


def _write_mode(call: ast.Call, position: int) -> bool:
    mode: Optional[ast.AST] = call.args[position] if len(call.args) > position else None
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    text = _literal(mode) if mode is not None else None
    return text is not None and any(flag in text for flag in "wax+")


def _write_targets(call: ast.Call, wrappers: Dict[str, int]) -> List[ast.AST]:
    """The path expressions this call writes to (none when it is not a write)."""
    module, attr = _module_and_attr(call)
    func = call.func
    if isinstance(func, ast.Name) and func.id == "open" and call.args and _write_mode(call, 1):
        return [call.args[0]]
    if isinstance(func, ast.Attribute):
        if attr in ("write_text", "write_bytes"):
            return [func.value]
        if attr == "open" and _write_mode(call, 0):
            return [func.value]
        if attr in ("replace", "rename") and len(call.args) == 1 and not call.keywords:
            return [call.args[0]]
    if (module, attr) in _MOVERS or (module, attr) in _COPIERS:
        return [call.args[1]] if len(call.args) > 1 else []
    if attr in _NAMED_WRITERS and call.args:
        return [call.args[_NAMED_WRITERS[attr]]]
    name = _call_name(call)
    if name in wrappers and len(call.args) > wrappers[name]:
        return [call.args[wrappers[name]]]
    return []


def _own_nodes(function: ast.AST) -> List[ast.AST]:
    """The nodes of ``function``'s own body, not those of a function nested in it."""
    found: List[ast.AST] = []
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        found.append(node)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))
    return found


def _target_names(target: ast.AST) -> List[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _target_names(element)]
    return []


def _assignments(nodes: List[ast.AST]) -> Dict[str, List[ast.AST]]:
    """Each name's assigned expressions in the scope; a loop target holds what it iterates."""
    assigned: Dict[str, List[ast.AST]] = {}
    for node in nodes:
        if isinstance(node, ast.Assign):
            pairs = [(t, node.value) for t in node.targets]
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
            pairs = [(node.target, node.value)]
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            pairs = [(node.target, node.iter)]
        else:
            continue
        for target, value in pairs:
            for name in _target_names(target):
                assigned.setdefault(name, []).append(value)
    return assigned


def _functions(tree: ast.AST) -> List[Union[ast.FunctionDef, ast.AsyncFunctionDef]]:
    return [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def _wrappers(tree: ast.AST) -> Dict[str, int]:
    """Functions that write one of their own parameters (name -> its position), to a fixpoint:
    a function that hands a parameter to a wrapper is one."""
    wrappers: Dict[str, int] = {}
    functions = _functions(tree)
    changed = True
    while changed:
        changed = False
        for function in functions:
            if function.name in wrappers:
                continue
            params = [a.arg for a in function.args.args]
            assigned = _assignments(_own_nodes(function))
            for node in _own_nodes(function):
                if not isinstance(node, ast.Call):
                    continue
                for target in _write_targets(node, wrappers):
                    if (
                        isinstance(target, ast.Name)
                        and target.id in params
                        and target.id not in assigned
                    ):
                        wrappers[function.name] = params.index(target.id)
                        changed = True
    return wrappers


def violations(source: str, filename: str) -> List[Tuple[str, int, str, str]]:
    """``(file, line, function, call)`` for each write of a transcript variant in ``source``."""
    tree = ast.parse(source)
    wrappers = _wrappers(tree)
    functions = _functions(tree)
    defined = {f.name for f in functions}
    returns: Set[str] = set()
    changed = True
    while changed:
        changed = False
        for function in functions:
            if function.name in returns:
                continue
            own = _own_nodes(function)
            scope = _Scope(_assignments(own), returns, defined)
            if any(
                isinstance(n, ast.Return) and n.value is not None and scope.is_variant(n.value)
                for n in own
            ):
                returns.add(function.name)
                changed = True
    found: List[Tuple[str, int, str, str]] = []
    scopes: List[Tuple[str, ast.AST, List[ast.AST]]] = [("<module>", tree, _own_nodes(tree))]
    scopes += [(f.name, f, _own_nodes(f)) for f in _functions(tree)]
    for name, _owner, nodes in scopes:
        scope = _Scope(_assignments(nodes), returns, defined)
        for node in nodes:
            if isinstance(node, ast.Call):
                for target in _write_targets(node, wrappers):
                    if scope.is_variant(target):
                        found.append((filename, node.lineno, name, ast.unparse(node)[:90]))
    return found


def _scan() -> List[Tuple[str, int, str, str]]:
    found: List[Tuple[str, int, str, str]] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == HELPER:
            continue
        relative = path.relative_to(SRC).as_posix()
        found += violations(path.read_text(encoding="utf-8"), relative)
    return found


def test_no_transcript_variant_is_written_outside_the_register_helper() -> None:
    found = [v for v in _scan() if (v[0], v[2]) not in ALLOWED]
    assert not found, (
        "a transcript file written without podcast_scraper.workflow.transcript_writes "
        "(the corpus rows would not hear of it):\n"
        + "\n".join(f"  {f}:{line} in {fn}: {call}" for f, line, fn, call in found)
    )


def test_every_allowed_write_is_still_there() -> None:
    seen = {(f, fn) for f, _line, fn, _call in _scan()}
    assert (
        set(ALLOWED) <= seen
    ), f"allowlist entries that no longer match a write: {set(ALLOWED) - seen}"


@pytest.mark.parametrize(
    "source",
    [
        'def f(d):\n    open(d + ".cleaned.txt", "w")\n',
        'def f(d):\n    p = d / (d.stem + ".cleaned" + d.suffix)\n    open(p, "w")\n',
        'def f(base):\n    (base + ".segments.json").write_text("x")\n',
        'def f(txt_path):\n    txt_path.write_text("x")\n',
        'import os\ndef f(a, base):\n    os.replace(a, f"{base}.adfree.txt")\n',
        'import shutil\ndef f(a, base):\n    shutil.move(a, base + ".adfree.admap.json")\n',
        'def w(path):\n    open(path, "wb")\ndef f(base):\n    w(base + ".txt")\n',
        'def f(base):\n    filesystem.write_file(filesystem.build_whisper_output_path(1), b"")\n',
    ],
)
def test_the_guard_flags_a_transcript_write(source: str) -> None:
    assert violations(source, "x.py")


@pytest.mark.parametrize(
    "source",
    [
        'def f(base):\n    open(base + ".asr.json", "w")\n',
        "def f(txt_path):\n"
        '    p = txt_path.with_name(txt_path.name + ".repunct.tmp")\n'
        '    p.write_text("x")\n',
        "def f(txt_path):\n    return txt_path.read_text()\n",
        'def f(path):\n    open(path, "r")\n',
        'def f(base):\n    open(base + ".txt", "r")\n',
        "def f(base):\n    base.unlink()\n",
    ],
)
def test_the_guard_leaves_other_files_alone(source: str) -> None:
    assert not violations(source, "x.py")
