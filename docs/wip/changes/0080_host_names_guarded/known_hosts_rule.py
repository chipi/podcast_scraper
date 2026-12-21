"""0080's known-host rule, restated for the predictor and the demotion check (no database access).

Known hosts of an item, from stored rows only: the speaker diagnostics' ``tried.known_hosts``,
``decision_trace.inputs.detection.hosts``, ``decision_trace.inputs.known_hosts`` and the names of
``decision_trace.inputs.host_pool``; and the ``context`` sidecar's ``basic.hosts``. Same person by
Common's ``_same_person_name`` (roster.py, guard (iv)): a subset of the other's words, the same
surname, or the same first name with surnames at least 0.60 alike as letters."""

import difflib
import re
import unicodedata
from typing import Any, Dict, Set

TITLES = {"dr", "dr.", "prof", "prof.", "professor", "mr", "mr.", "mrs", "ms", "sir"}


def letters(s: str) -> str:
    f = unicodedata.normalize("NFKD", s or "")
    return re.sub(r"[^a-z]", "", "".join(c for c in f if not unicodedata.combining(c)).lower())


def same_person(a: str, b: str) -> bool:
    ta = [t.lower() for t in a.split() if t.lower() not in TITLES]
    tb = [t.lower() for t in b.split() if t.lower() not in TITLES]
    if not (ta and tb):
        return False
    if set(ta) <= set(tb) or set(tb) <= set(ta) or ta[-1] == tb[-1]:
        return True
    if len(ta) < 2 or len(tb) < 2 or letters(ta[0]) != letters(tb[0]):
        return False
    return (
        difflib.SequenceMatcher(a=letters(" ".join(ta[1:])), b=letters(" ".join(tb[1:]))).ratio()
        >= 0.60
    )


def known(diag: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Set[str]]:
    inputs = ((diag.get("decision_trace") or {}).get("inputs")) or {}
    pool = [p[0] if isinstance(p, list) else p for p in inputs.get("host_pool") or []]
    return {
        "tried.known_hosts": set((diag.get("tried") or {}).get("known_hosts") or []),
        "detection.hosts": set((inputs.get("detection") or {}).get("hosts") or []),
        "inputs.known_hosts": set(inputs.get("known_hosts") or []),
        "host_pool": {str(p) for p in pool if p},
        "context.basic.hosts": set(((context or {}).get("basic") or {}).get("hosts") or []),
    }
