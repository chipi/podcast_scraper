"""No code reaches PIL's ImageMath (CVE-2026-137940, GHSA-rr9w-vmjp-9cg9).

pillow <=13.0.0 can raise a hardware exception in ImageMath's integer division and modulo, and
13.0.0 is the latest release. The Makefile's pip-audit lists ignore the advisory because nothing
here uses ImageMath (operator, 2026-12-23: keep the ignore, with this guard). The ignore holds only
while that does; this fails the day ``src/`` names it.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator

import pytest

pytestmark = pytest.mark.unit

_SRC = Path(__file__).resolve().parents[3] / "src"


def _imagemath_uses(root: Path) -> Iterator[str]:
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, ast.Name):
                names = [node.id]
            if any(n == "ImageMath" or n.endswith(".ImageMath") for n in names):
                yield f"{path.relative_to(root)}:{node.lineno}"


def test_src_never_uses_pil_imagemath() -> None:
    assert list(_imagemath_uses(_SRC)) == []


@pytest.mark.parametrize(
    "source",
    [
        "from PIL import ImageMath\n",
        "import PIL.ImageMath\n",
        "import PIL\nPIL.ImageMath.lambda_eval(lambda a: a['x'] // 2, x=None)\n",
        "from PIL import Image as I, ImageMath as M\n",
    ],
)
def test_the_guard_sees_each_way_in(tmp_path: Path, source: str) -> None:
    (tmp_path / "m.py").write_text(source, encoding="utf-8")
    assert list(_imagemath_uses(tmp_path)), source
