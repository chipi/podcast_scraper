"""sha256 of the source text of POST_SUMMARY_SANITIZATION_PATTERNS and sanitize_summary at a commit.

Reads preprocessing/core.py from stdin (git show <rev>:...); hashes each top-level definition's
exact source segment, as the migration's pin test will.
"""

import ast
import hashlib
import sys

src = sys.stdin.read()
tree = ast.parse(src)
for node in tree.body:
    name = None
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        t = node.targets[0] if isinstance(node, ast.Assign) else node.target
        name = getattr(t, "id", None)
    elif isinstance(node, ast.FunctionDef):
        name = node.name
    if name in ("POST_SUMMARY_SANITIZATION_PATTERNS", "sanitize_summary"):
        seg = ast.get_source_segment(src, node)
        assert seg is not None
        print(
            name,
            hashlib.sha256(seg.encode("utf-8")).hexdigest(),
            f"lines {node.lineno}-{node.end_lineno}",
        )
