"""Package identifiers (PURL) written one way, so that the one a person gives and the one a
catalogue gives are the same text when they name the same package.

``pkg:type/namespace/name@version?qualifiers#subpath``. Only what names the package is kept, the
type in lower case, and the name as its ecosystem compares names: any case for most, and for
Python's also any of ``-``, ``_`` and ``.`` between words. Percent-escapes are left as written.
"""

from __future__ import annotations

import re

#: Package types whose names are written in any case and mean the same package.
_ANY_CASE = ("pypi", "npm", "nuget", "composer", "golang", "github", "bitbucket", "gem", "cargo")
_PYPI_SEPARATORS = re.compile(r"[-_.]+")


_GO_MAJOR = re.compile(r"v\d+")


def _named(purl: str) -> tuple[str, str, str]:
    """The type, the path that names the package, and the version, of a PURL."""
    text = purl.strip()
    if not text.startswith("pkg:"):
        return "", "", ""
    before, _, subpath = text[4:].partition("#")
    path = before.split("?", 1)[0].strip("/")
    kind, _, rest = path.partition("/")
    last = rest.rpartition("/")[2]
    version = ""
    if "@" in last:
        version = last.rpartition("@")[2]
        rest = rest[: len(rest) - len(last)] + last.rpartition("@")[0]
    kind = kind.lower()
    if kind == "golang" and _GO_MAJOR.fullmatch(subpath.strip("/")) and rest:
        # A Go module of a later major version is another module, named with that version at
        # its end. Some tools write it after the "#": it is part of the name.
        rest = f"{rest}/{subpath.strip('/')}"
    return kind, rest, version


def package(purl: str) -> str:
    """The package a PURL names, without its version: ``pkg:maven/org.apache.struts/struts2-core``.
    Empty for text that is not a PURL of a package."""
    kind, rest, _ = _named(purl)
    if not kind or not rest or not kind.replace("-", "").replace(".", "").isalnum():
        return ""
    if kind in _ANY_CASE:
        rest = rest.lower()
    if kind == "pypi":
        rest = _PYPI_SEPARATORS.sub("-", rest)
    return f"pkg:{kind}/{rest}"


def version(purl: str) -> str:
    """The version a PURL carries after its name, when it carries one. A Go module's version is
    written with a "v" before the number, which is not part of the version."""
    kind, _, found = _named(purl)
    return found[1:] if kind == "golang" and re.fullmatch(r"v\d.*", found) else found
