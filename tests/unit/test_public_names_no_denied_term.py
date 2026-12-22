"""This repository names no real show, incident, private repository or operator host (ADR-170's
spirit, widened beyond ``test_public_names_no_private_package``'s package pattern).

The terms are not in this repository. ``public_denied_names.sha256`` holds one SHA-256 per term,
and the plaintext list with the script that prints this file lives in the private Common
repository (``scripts/public_names/``). To add a term, add it there, regenerate, and commit the
new hash file here.

How a line is matched:

- the line is cut into words (runs of letters and digits; punctuation, dots and dashes split);
- every run of 1..N consecutive words is hashed as ``i:`` + the casefolded words joined by one
  space, and also as ``c:`` + the words as written, for terms that are ordinary English in lower
  case and only a name when capitalised. A run is hashed only when its first word's hash is some
  term's first word (the file's third column), which keeps the scan to a few seconds;
- a hash in the file is a hit. The failure names the file, the line and the hash's first 12 hex
  digits, never the term, so CI logs do not print it either.

Limit: a hash hides a term from reading and from grep, not from a determined guesser. Short
names can be recovered by hashing candidate words (a list of podcast titles, say). The list is
kept out of the repository; it is not secret.

Exempt areas are named below with their reason and a ceiling on their current hit count. The
count is printed on every run, and a count above its ceiling fails, so a new name cannot slip
into an exempt area. Lower a ceiling when an area is cleaned.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
HASH_FILE = Path(__file__).with_name("public_denied_names.sha256")
WORD = re.compile(r"[^\W_]+")
BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".pdf",
    ".gz",
    ".zip",
    ".woff",
    ".woff2",
    ".ttf",
    ".lance",
    ".npy",
    ".pkl",
    ".db",
    ".sqlite",
}

#: (path prefix, ceiling on lines with a hit, reason). First match wins.
EXEMPT: tuple[tuple[str, int, str], ...] = (
    (
        "config/corpus-expansion.feeds.yaml",
        2,
        "the vetted feed list: each show sits beside its public feed URL, which names it anyway",
    ),
    ("docs/wip/", 747, "working notes and change records; whether to scrub them is the operator's"),
    (
        "src/podcast_scraper/upgrade/outcomes/",
        303,
        "recorded outcomes under the code digest; editing one changes what was measured",
    ),
    ("src/podcast_scraper/upgrade/verdicts/", 9, "recorded reviewer verdicts of landed migrations"),
)


class Terms:
    """The denied terms' hashes, their first words' hashes and the longest term's word count."""

    def __init__(self, full: set[str], first: set[str], longest: int) -> None:
        self.full = frozenset(full)
        self.first = frozenset(first)
        self.longest = longest
        self._word: dict[str, str] = {}

    @classmethod
    def load(cls, path: Path) -> "Terms":
        full: set[str] = set()
        first: set[str] = set()
        longest = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            words, digest, head = line.split()
            full.add(digest)
            first.add(head)
            longest = max(longest, int(words))
        return cls(full, first, longest)

    def starts_a_term(self, key: str) -> bool:
        digest = self._word.get(key)
        if digest is None:
            digest = self._word[key] = hashlib.sha256(key.encode()).hexdigest()
        return digest in self.first


def terms_of(*terms: tuple[str, bool]) -> Terms:
    """What the Common script writes for ``(term, exact)`` pairs; only for this file's tests."""
    full, first, longest = set(), set(), 0
    for term, exact in terms:
        prefix = "c:" if exact else "i:"
        words = WORD.findall(term if exact else term.casefold())
        full.add(hashlib.sha256((prefix + " ".join(words)).encode()).hexdigest())
        first.add(hashlib.sha256((prefix + words[0]).encode()).hexdigest())
        longest = max(longest, len(words))
    return Terms(full, first, longest)


def hits_in(line: str, terms: Terms) -> list[str]:
    """The hashes of every denied term in ``line``."""
    found = []
    exact = WORD.findall(line)
    folded = [w.casefold() for w in exact]
    for prefix, words in (("i:", folded), ("c:", exact)):
        for i, word in enumerate(words):
            if not terms.starts_a_term(prefix + word):
                continue
            for n in range(1, min(terms.longest, len(words) - i) + 1):
                key = prefix + " ".join(words[i : i + n])
                digest = hashlib.sha256(key.encode()).hexdigest()
                if digest in terms.full:
                    found.append(digest)
    return found


def _tracked_text_files() -> list[str]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True
    ).stdout.decode("utf-8")
    return [p for p in out.split("\0") if p and Path(p).suffix.lower() not in BINARY_SUFFIXES]


def _exemption(rel: str) -> str | None:
    for prefix, _ceiling, _reason in EXEMPT:
        if rel == prefix or (prefix.endswith("/") and rel.startswith(prefix)):
            return prefix
    return None


def test_no_tracked_file_names_a_denied_term() -> None:
    terms = Terms.load(HASH_FILE)
    offenders: list[str] = []
    exempt_lines: Counter[str] = Counter()
    for rel in _tracked_text_files():
        if rel == HASH_FILE.relative_to(ROOT).as_posix():
            continue
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        area = _exemption(rel)
        for n, line in enumerate(text.splitlines(), 1):
            found = hits_in(line, terms)
            if not found:
                continue
            if area is not None:
                exempt_lines[area] += 1
            else:
                offenders.append(f"{rel}:{n}: term {found[0][:12]}")
    over = []
    for prefix, ceiling, reason in EXEMPT:
        print(f"exempt {prefix}: {exempt_lines[prefix]} line(s), ceiling {ceiling} ({reason})")
        if exempt_lines[prefix] > ceiling:
            over.append(f"{prefix}: {exempt_lines[prefix]} line(s), above its ceiling {ceiling}")
    assert not offenders and not over, (
        "a denied name (a real show, incident, private repository or operator host) in public;"
        " the term is not printed, find it on the line:\n" + "\n".join(over + offenders)
    )


_SHOW = "Zyxw Quorble"  # made-up names: this file must not hold a real term


@pytest.mark.parametrize(
    ("line", "hit"),
    [
        (f"Measured on {_SHOW} (2026-10-09)", True),
        (f"measured on {_SHOW.lower()}", True),
        (f"feeds/{_SHOW.split()[0].lower()}-{_SHOW.split()[1].lower()}.xml", True),
        (f"{_SHOW.split()[0]} alone", False),
        ("Measured on The Plonk side", True),
        ("the plonk side of the coin", False),
    ],
)
def test_a_term_matches_by_words_casefolded_or_exact(line: str, hit: bool) -> None:
    assert bool(hits_in(line, terms_of((_SHOW, False), ("The Plonk", True)))) is hit


def test_every_exemption_names_its_reason() -> None:
    assert all(reason for _prefix, _ceiling, reason in EXEMPT)
