"""make_list0080.py <frozen_roles.json> <out.json>: Frozen list for 0080.

From 81 entries read as right. Columns as 0073's (episode, voice, old, new,
role, why); role = revision 3.2.2's roster for named voice, except where
read decides otherwise (ROLE_READ). Why = change source and verdict with
deciding lines. Remaining_duplicates: names verify still on two voices of
episode after apply."""

import json
import sys
from pathlib import Path

ROLE_READ = {  # (item id, voice): (role, why) where read overrules replay's role
    (2312, "SPEAKER_09"): (
        "guest",
        "role guest, not the replay's host: SPEAKER_05 opens "
        "'David, welcome back to The Daily' and the stored diagnostics "
        "role is guest",
    ),
}
entries = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rows = []
for e in sorted(entries, key=lambda e: (e["episode_id"], e["voice"])):
    role, why_role = ROLE_READ.get((e["item_id"], e["voice"]), (e["new_role"], None))
    why = f"{e['why']}; {e['kind']}, read right: {e['verdict_source']}"
    if why_role:
        why += f"; {why_role}"
    rows.append([e["episode_id"], e["voice"], e["old"] or "", e["new"] or "", role or "", why])
ep2312 = next(e["episode_id"] for e in entries if e["item_id"] == 2312)
dups = [[ep2312, "Michael Barbaro", ["SPEAKER_04", "SPEAKER_05"]]]
overrides = [[
    ep2312,
    "David Gelles",
    "guest",
    (
        "database 2026-12-13, option (c): SPEAKER_05 opens 'David, "
        "welcome back to The Daily' and the stored diagnostics role of "
        "SPEAKER_09 is guest; the context sidecar's basic.hosts naming "
        "him host was built while SPEAKER_05 carried his name, and "
        "diagnostics tried.known_hosts (Michael Barbaro, Natalie Kitroeff, "
        "Rachel Abrams) does not name him"
    ),
]]  # fmt: skip
out = {
    "migration": "0080_host_names_guarded",
    "columns": ["episode", "voice", "old", "new", "role", "why"],
    "remaining_duplicates_columns": ["episode", "name", "voices"],
    "remaining_duplicates": dups,
    "role_overrides_columns": ["episode", "person", "role", "why"],
    "role_overrides": overrides,
    "voices": rows,
}
Path(sys.argv[2]).write_text(
    "{\n"
    + f'  "migration": {json.dumps(out["migration"])},\n'
    + f'  "columns": {json.dumps(out["columns"])},\n'
    + '  "remaining_duplicates_columns": '
    + f'{json.dumps(out["remaining_duplicates_columns"])},\n'
    + '  "remaining_duplicates": [\n'
    + ",\n".join(f"    {json.dumps(d, ensure_ascii=False)}" for d in dups)
    + "\n  ],\n"
    + '  "role_overrides_columns": '
    + f'{json.dumps(out["role_overrides_columns"])},\n'
    + '  "role_overrides": [\n'
    + ",\n".join(f"    {json.dumps(o, ensure_ascii=False)}" for o in overrides)
    + "\n  ],\n"
    + '  "voices": [\n'
    + ",\n".join(f"    {json.dumps(r, ensure_ascii=False)}" for r in rows)
    + "\n  ]\n}\n",
    encoding="utf-8",
)
print(
    "voices:", len(rows), "| episodes:", len({r[0] for r in rows}), "| duplicates asserted:", dups
)
