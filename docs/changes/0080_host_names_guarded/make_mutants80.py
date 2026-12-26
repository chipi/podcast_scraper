"""make_mutants80.py <module.py> <out dir>: 0080 mutants (exact-once).

Each one exact-once replacement in module (refuses if pattern not found
exactly once). Writes <out>/mNN_<name>.py."""

import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8")
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
MUTANTS = {
    "m01_no_split_refusal": (
        "        if split:\n            raise RowsRefused(",
        "        if False:\n            raise RowsRefused(",
    ),
    "m02_cleaned_untouched": (
        "                if targets.get(label, label) == label:",
        "                if True:",
    ),
    "m03_demote_known_hosts": (
        "            if any(same_person(str(lab), h) for h in hosts):\n                self.counts",
        "            if False:\n                self.counts",
    ),
    "m04_no_known_host_check": (
        '        bad += [f"item {i}: known host {p} demoted" for i, p in '
        "sorted(self._known - seated)]\n",
        "",
    ),
    "m05_no_duplicate_check": ("        if dups != self._dups:", "        if False:"),
    "m06_no_unlisted_check": ("            if now.get(key) != digest:", "            if False:"),
    "m07_no_cleaned_check": ("            if got != want:", "            if False:"),
    "m08_no_unnamed_labels": ("        self._unnamed_labels(ctx, counts)\n", ""),
    "m09_no_diagnostics": ("        self._diagnostics(ctx, counts)\n", ""),
    "m10_any_state_accepted": (
        "            if not ((old and labels == {old}) or (not old and unnamed)):",
        "            if False:",
    ),
    "m11_no_surname_rule": (
        "    if set(ta) <= set(tb) or set(tb) <= set(ta) or ta[-1] == tb[-1]:",
        "    if set(ta) <= set(tb) or set(tb) <= set(ta):",
    ),
    "m12_no_context_hosts": (
        '        *(((context or {}).get("basic") or {}).get("hosts") or []),\n',
        "",
    ),
    "m13_no_outside_check": (
        '            bad += [f"written outside the listed items: {m}" for m in outside[:5]]\n',
        "",
    ),
    "m14_no_entity_check": (
        "                if v.entity is None:\n                    raise RowsRefused(",
        "                if False:\n                    raise RowsRefused(",
    ),
    "m15_no_replaced_mention_check": (
        '            if r != "mentioned" or not any((i, p, x) in roles '
        'for x in ("host", "guest")):',
        "            if False:",
    ),
    "m16_as_listed_not_skipped": (
        '                counts["voices_as_listed"] += 1\n                continue\n',
        '                counts["voices_as_listed"] += 1\n',
    ),
    "m17_no_prefix_check": (
        '                    if v.old and (text_.startswith(f"{v.old}:") or '
        'f"\\n{v.old}:" in text_):',
        "                    if False:",
    ),
    "m18_no_label_check": (
        "                    if label != (v.new or v.voice):",
        "                    if False:",
    ),
    "m19_no_rule_check": (
        (
            "                    if label is None:\n"
            '                        bad.append(f"item {item} {voice} {variant}: a null label")'
        ),
        (
            "                    if False:\n"
            '                        bad.append(f"item {item} {voice} {variant}: a null label")'
        ),
    ),
    "m20_no_diag_check": (
        (
            "            if body is not None and "
            "diagnostics_agreed(body, states.get(item, {}))[1]:\n"
            "                bad.append"
        ),
        "            if False:\n                bad.append",
    ),
    "m21_no_slicing_check": (
        "            bad.extend(_slicing_problems(conn, item, self._corrected))\n",
        "",
    ),
    "m22_no_overrides": ("        self._role_overrides(ctx, counts)\n", ""),
    "m23_override_edge_untouched": (
        '                ctx.rows.update("item_entities", edge, {"edge_props": [{"role": role}]})',
        "                pass",
    ),
    "m24_no_override_role_check": (
        "            if {r for j, q, r in roles if (j, q) == (i, p) and "
        'r in ("host", "guest")} != {want}:',
        "            if False:",
    ),
    "m25_no_override_edge_check": (
        '            if edge and edge[0][0] != [{"role": want}]:',
        "            if False:",
    ),
    "m26_override_keeps_old_role": (
        "            for other in sorted(held - {role}):\n                ctx.rows.delete(",
        "            for other in []:\n                ctx.rows.delete(",
    ),
    "m27_override_needs_pending_voice": (
        "            item = by_ep.get(ep)\n            if item is None:\n",
        "            item = by_ep.get(ep)\n"
        "            if item is None or item not in self._pending:\n",
    ),
    "m28_unlisted_by_label_only": (
        '                    " s.seq, s.speaker_label, s.voice_type,'
        ' s.speaker_role, s.speaker_id,"\n'
        "                    \" md5(s.text)), '|' order by s.document_id, s.seq))\"",
        "                    \" s.seq, s.speaker_label, s.voice_type), '|'\"\n"
        '                    " order by s.document_id, s.seq))"',
    ),
}
for name, (a, b) in MUTANTS.items():
    k = src.count(a)
    if k != 1:
        sys.exit(f"{name}: pattern found {k} times")
    (out / f"{name}.py").write_text(src.replace(a, b, 1), encoding="utf-8")
print(len(MUTANTS), "mutants written")
