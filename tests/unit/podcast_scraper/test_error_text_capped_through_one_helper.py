"""An error or reason text is capped through ``utils.reason_text.cap_reason``, never cut from its
end with a slice (audit D24: a cut from the end dropped the words after a long path, batch 4
item 10, and the other cuts stayed).

The scan reads every ``text[:n]`` in src whose sliced expression names an exception or a reason
(by the words below). Its limit: a slice of a variable with another name is not seen. The two
such sites D24 found (``llm_error_taxonomy.terminal_message``'s ``text``, ``sentry_init``'s
``driver``) have their own tests in ``test_error_text_keeps_its_end.py``.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "src" / "podcast_scraper"
ERRORISH = re.compile(
    r"\b(exc|err|error|error_message|sample_error|reason|stderr|detail|message)\b"
)
#: Slices that are not an error's text, each with why.
ALLOWED = {
    # The helper's own end cut, where no path is left to shorten.
    ("utils/reason_text.py", "reason"),
    # A model's reply logged as a preview, not an error.
    ("providers/openai/openai_provider.py", "response.choices[0].message.content or ''"),
}


def _end_cuts() -> list[tuple[str, int, str]]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Slice):
                continue
            s = node.slice
            if s.lower is not None or s.upper is None or s.step is not None:
                continue
            value = ast.unparse(node.value)
            if ERRORISH.search(value) and (rel, value) not in ALLOWED:
                found.append((rel, node.lineno, value))
    return found


def test_no_error_text_is_cut_from_its_end_by_a_slice() -> None:
    assert _end_cuts() == []


def test_the_scan_sees_an_end_cut(tmp_path: Path) -> None:
    tree = ast.parse("reason = str(exc)[:300]\nok = items[:3]\n")
    cuts = [
        ast.unparse(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)
        if ERRORISH.search(ast.unparse(n.value))
    ]
    assert cuts == ["str(exc)"]
