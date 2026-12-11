"""Step 6's mutation run: each mutant changes one rule of 0072's module; the 0072 tests must fail
(killed). The module is restored byte-identical after every mutant and at exit.
Usage (from the worktree root): mutation_run.py MODULE TEST_FILE [TEST_FILE ...]"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

MUTANTS = [
    (
        "NULL surfaceable read as True",
        "shown = True if surfaceable is None else bool(surfaceable)",
        "shown = bool(surfaceable)",
    ),
    ("undecidable verdict refused", "if applies and v.basis == rv.UNDECIDABLE:", "if False:"),
    ("swap group dropped whole", "apply.pop(key, None)", "pass"),
    (
        "roster departure (named voice leaves another's entry)",
        "(names[v] is None or other_name(e, v))",
        "names[v] is None",
    ),
    (
        "cleaned (C) alignment",
        "if cl_turns and cl_turns == [lab for lab, _ in raw_turns]:",
        "if False:",
    ),
    (
        "evidence char offsets shifted",
        "values.update(char_start=ns, char_end=ne)",
        "values.update()",
    ),
    ("chunk speakers recomputed", 'values["speakers"] = speakers', "pass"),
    (
        "stale person kept as mentioned",
        '"person_roles", {"item_id": self.item, "person_id": pid, "role": "mentioned"}',
        '"person_roles", {"item_id": self.item, "person_id": pid, "role": role}',
    ),
    ("attribution difference written", "if before == after:", "if True:"),
    ("document version bumped", '"version": version + 1,', '"version": version,'),
    ("a host is never demoted", 'not (cur == "host" and role == "guest")', "True"),
    ("chained rename refused", "if v.new and v.new in olds and v.new != v.old:", "if False:"),
    (
        "ledger respelling kept",
        "return shown is not None and shown == stored and stored != listed",
        "return False",
    ),
    ("evidence speaker set", "want = v.entity if v.new else None", "want = e.speaker_id"),
    (
        "unnamed segment typed unknown",
        '"voice_type": None if v.new else "unknown",',
        '"voice_type": None,',
    ),
    ("two prefixes refused", "if starts > 1:", "if False:"),
    (
        "a quote that does not slice as stored is refused",
        "if body_old[e.char_start : e.char_end] != e.text:",
        "if False:",
    ),
]

module = Path(sys.argv[1])
tests = sys.argv[2:]
original = module.read_bytes()
env = dict(os.environ, PYTHONPATH="src")
killed = survived = unapplied = 0
try:
    for name, old, new in MUTANTS:
        src = original.decode("utf-8")
        if src.count(old) != 1:
            print(f"UNAPPLIED ({src.count(old)} matches)  {name}")
            unapplied += 1
            continue
        module.write_text(src.replace(old, new), encoding="utf-8")
        run = subprocess.run(
            [".venv/bin/python", "-m", "pytest", *tests, "-q", "-x", "-p", "no:cacheprovider"],
            env=env,
            capture_output=True,
            text=True,
        )
        last = (run.stdout.strip().splitlines() or [""])[-1]
        if run.returncode == 0:
            survived += 1
            print(f"SURVIVED  {name}  ({last})")
        else:
            killed += 1
            print(f"killed    {name}  ({last})")
        module.write_bytes(original)
finally:
    module.write_bytes(original)
assert hashlib.sha256(module.read_bytes()).digest() == hashlib.sha256(original).digest()
print(f"mutants {len(MUTANTS)}: killed {killed}, survived {survived}, unapplied {unapplied}")
print("module restored byte-identical")
