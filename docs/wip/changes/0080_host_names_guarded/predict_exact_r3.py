"""0080's exact prediction, Revision 2 after the second step-5 read (database's rulings,
2026-12-14): predict_exact_r2.py with the alignment taken from ``align0080`` (the one alignment,
condition 7) and its guard (condition 2): a pair needs 20 normalised characters on both turns, and
a prefix on a swap label is rewritten only on a pair of ratio >= 0.8 and margin >= 0.15 over the
runner-up within 3 turns, else it is left. It also prints each bucket's ratio histogram and writes
the pairs to read (condition 2d) to PAIRS_JSONL: every pair on a swap label, every pair of item
1658, and every 40th other aligned pair.

Usage: predict_exact_r3.py READ_URL SCRATCH_URL LIST_JSON PAIRS_JSONL

predict_exact_r2.py's docstring follows.

0080's exact prediction, Revision 2 (fable review M1, M3): predict_exact.py with the cleaned
variant decided by alignment and the turns sidecar rebuilt with 0076's builder. Public names no
private package (ADR-170), so the builder comes from a ``turns_builder`` module on the path that
re-exports Common's 0076 ``build_document``, ``build_from_body_spans``, ``transcript_path`` and the
turns ``TurnInvariantError``: the scratchpad's ``ci88/turns_builder.py``, as role_of.py takes
``rows_replay`` (§8). Run with that directory and Common's src on PYTHONPATH.

Usage: predict_exact_r2.py READ_URL SCRATCH_URL LIST_JSON

The original's docstring follows.

0080's exact prediction (§4, acceptance read rows 1-10).

Read from READ_URL (c_mv_b) read-only except attribution: on SCRATCH_URL
(a TEMPLATE copy) predicted evidence speakers are written in transaction
(rolled back), attribution rule (db.graph.first_speakers) read before rollback.
Segments, prefixes, cleaned variant, evidence, chunks, insights, person rows
restated from 0072 §3 (not imported). Diagnostics and record use 0072/0073
pure functions (diagnostics_after, roster_after, diagnostics_agreed), so
those two rows not independent of writer."""

import json
import re
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import turns_builder as m76  # Common's 0076 builder, re-exported (see the docstring)
from sqlalchemy import create_engine, select, text

from podcast_scraper.db.graph import first_speakers
from podcast_scraper.db.schema import insights as insights_t
from podcast_scraper.identity.slugify import person_id
from podcast_scraper.upgrade.migrations.m0072_published_names_completed import (
    diagnostics_after,
    roster_after,
)
from podcast_scraper.upgrade.migrations.m0073_voice_records_agree import (
    diagnostics_agreed,
    voice_state,
)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import known_hosts_rule as kh  # noqa: E402

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
read = create_engine(sys.argv[1])
scratch = create_engine(sys.argv[2])
data = json.load(open(sys.argv[3], encoding="utf-8"))
n: Counter = Counter()
ident: Dict[str, List[str]] = defaultdict(list)
CUR = (
    " from corpus.segments s join corpus.documents d on d.document_id=s.document_id"
    " and d.item_id=s.item_id and d.kind='transcript' and d.supersedes_id is null"
)


import align0080 as al  # noqa: E402  (the one alignment, condition 7)

pairs_out = open(sys.argv[4], "w", encoding="utf-8")
hist: Dict[str, Counter] = defaultdict(Counter)
n_pairs_seen = 0


def _bin(x: float) -> str:
    return f"{min(int(x * 10), 9) / 10:.1f}"


def _note(bucket: str, swap: bool, p, item, ct_j, rt_i, decision: str, always: bool) -> None:
    """Counts ``p``'s ratio (and, on a swap label, its margin) under ``bucket``; writes the pair
    for the read when it is on a swap label, in item 1658, or every 40th other."""
    global n_pairs_seen
    hist[bucket][_bin(p.ratio)] += 1
    if swap:
        hist["swap: " + bucket][_bin(p.ratio)] += 1
        hist["swap margin: " + bucket][f"{max(min(p.margin, 0.99), -0.99):+.1f}"] += 1
    n_pairs_seen += 1
    if swap or always or n_pairs_seen % 40 == 0:
        pairs_out.write(
            json.dumps(
                {
                    "item": item,
                    "swap_label": swap,
                    "decision": decision,
                    "ratio": round(p.ratio, 3),
                    "margin": round(p.margin, 3),
                    "cleaned": {"seq": ct_j[2], "label": ct_j[0], "text": ct_j[4][:200]},
                    "raw": {
                        "seq": rt_i[2],
                        "label": rt_i[0],
                        "voice": rt_i[1],
                        "text": rt_i[4][:200],
                    },
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def q(c, sql, **kw):
    return list(c.execute(text(sql), kw).all())


def prefix(t: str, was: str) -> Optional[Tuple[int, int]]:
    k = int(t.startswith(f"{was}:")) + t.count(f"\n{was}:")
    if k > 1:
        n["segments_two_prefixes"] += 1
    if k != 1:
        return None
    p = f"{was}:" if t.startswith(f"{was}:") else f"\n{was}:"
    return t.find(p), len(p)


def route(tier: int, grounded: bool, surf: Optional[bool]) -> Tuple[str, float]:
    shown = True if surf is None else bool(surf)
    tag = "drop" if tier <= 0 else ("surface" if shown and tier >= 2 else "connect")
    return tag, round(
        min(1.0, (tier / 3.0) * 0.7 + (0.2 if grounded else 0.0) + (0.1 if shown else 0.0)), 4
    )


by_item: Dict[str, Dict[str, Tuple]] = defaultdict(dict)
for ep, v, old, new, role, _w in data["voices"]:
    by_item[ep][v] = (old or None, new or None, role or None)
ev_updates: List[Tuple[int, Optional[int]]] = []
attr_items: List[int] = []

with read.connect() as c:
    c.execute(text("set transaction read only"))
    # One pass per item, read top to bottom against 0072 §3; split, it would need re-proving.
    for ep, vs0 in sorted(by_item.items()):  # noqa: C901
        item = q(
            c, "select item_id from corpus.content_items where natural_id=:n and served=1", n=ep
        )[0][0]
        attr_items.append(item)
        ent = {}
        for v, (old, new, role) in vs0.items():
            ent[v] = (
                q(c, "select entity_id from corpus.entities where natural_id=:n", n=person_id(new))[
                    0
                ][0]
                if new
                else None
            )
        vs = {v: (*t, ent[v]) for v, t in vs0.items()}
        for v, (old, new, _r, _e) in vs.items():
            if new and any(o == new and w != v for w, (o, *_x) in vs.items()):
                ident["swap_voices"].append(f"{item} {v} {old}->{new}")
        # Segment speakers (the writer's GI rule, read before any write).
        quoted = {
            r[0]
            for r in q(
                c,
                "select distinct s.voice_id from corpus.evidence e join corpus.segments s"
                " on s.item_id=e.item_id and s.document_id=e.document_id and s.seq=e.start_seq"
                " where e.item_id=:i",
                i=item,
            )
        }
        speakers = {
            r[0]
            for r in q(
                c, "select distinct speaker_id from corpus.evidence where item_id=:i", i=item
            )
        }
        speakers |= {vs[v][3] for v in vs if v in quoted and vs[v][3]}
        sid = {v: (e if new and e in speakers else None) for v, (_o, new, _r, e) in vs.items()}
        for v, (_o, new, _r, e) in vs.items():
            if new:
                n[
                    (
                        "named_voices_segments_hold_entity"
                        if sid[v]
                        else "named_voices_segments_hold_null"
                    )
                ] += 1
        docs = {
            var: d
            for d, var in q(
                c,
                "select document_id, variant from corpus.documents where item_id=:i"
                " and kind='transcript' and supersedes_id is null",
                i=item,
            )
        }
        raw_rows = q(
            c,
            "select seq, voice_id, speaker_label, text from corpus.segments "
            "where document_id=:d order by seq",
            d=docs.get("raw"),
        )
        after_sid: Dict[int, Dict[int, Optional[int]]] = {}
        changed_by_doc: Dict[str, Dict[int, Tuple[int, int, int]]] = {}
        for var in ("raw", "adfree"):
            if var not in docs:
                continue
            segs = q(
                c,
                "select seq, voice_id, speaker_label, speaker_role, "
                "voice_type, speaker_id, text from corpus.segments where "
                "document_id=:d order by seq",
                d=docs[var],
            )
            changed: Dict[int, Tuple[int, int, int]] = {}
            deltas: List[Tuple[int, int]] = []
            texts, pos = [], 0
            after_sid[docs[var]] = {}
            for s in segs:
                t = s.text
                sp = s.speaker_id
                if s.voice_id in vs:
                    old, new, role, _e = vs[s.voice_id]
                    want = (
                        new,
                        None if new else "unknown",
                        role if new else s.speaker_role,
                        sid[s.voice_id],
                    )
                    if want != (s.speaker_label, s.voice_type, s.speaker_role, s.speaker_id):
                        n[f"segments_{var}_written"] += 1
                    n[f"segments_{var}_speaker_id_changes"] += int(s.speaker_id != sid[s.voice_id])
                    n[f"segments_{var}_role_changes"] += int(want[2] != s.speaker_role)
                    if want[2] != s.speaker_role:
                        ident["segment_role_changes"].append(
                            f"{item} {s.voice_id} {s.speaker_role}->{want[2]}"
                        )
                    n[f"segments_{var}_type_changes"] += int(want[1] != s.voice_type)
                    if not new:
                        n[f"segments_{var}_second_write"] += 1
                    sp = sid[s.voice_id]
                    was = s.speaker_label or s.voice_id
                    at = prefix(t, was)
                    if at is not None:
                        rep = new or s.voice_id
                        d = len(rep) - len(was)
                        changed[s.seq] = (at[0], at[1], d)
                        deltas.append((pos + at[0] + at[1], d))
                        t = (
                            t[: at[0]]
                            + t[at[0] : at[0] + at[1]].replace(was, rep, 1)
                            + t[at[0] + at[1] :]
                        )
                        n[f"segments_{var}_text_rewritten"] += 1
                after_sid[docs[var]][s.seq] = sp
                texts.append(t)
                pos += len(s.text)
            changed_by_doc[var] = changed
            if changed:
                n[f"documents_{var}_corrected"] += 1
            if var != "adfree":
                continue
            body_old, body_new = "".join(s.text for s in segs), "".join(texts)
            voice_at = {s.seq: s.voice_id for s in segs}

            def shift(p):
                return p + sum(d for a, d in deltas if a <= p)

            def shifted(seq, off):
                if seq in changed:
                    i, pl, d = changed[seq]
                    if off >= i + pl:
                        return off + d
                return off

            for e in q(
                c,
                "select evidence_id, start_seq, start_offset, end_seq, "
                "end_offset, char_start, char_end, text, speaker_id from "
                "corpus.evidence where item_id=:i and document_id=:d",
                i=item,
                d=docs[var],
            ):
                w = False
                v = voice_at.get(e.start_seq)
                if v in vs:
                    ev_want = vs[v][3] if vs[v][1] else None
                    if e.speaker_id != ev_want:
                        n["evidence_speaker_changes"] += 1
                        ev_updates.append((e.evidence_id, ev_want))
                        w = True
                if changed:
                    if body_old[e.char_start : e.char_end] != e.text:
                        n["evidence_not_its_slice_refuses"] += 1
                    ns, ne = shift(e.char_start), shift(e.char_end)
                    if (ns, ne) != (e.char_start, e.char_end):
                        n["evidence_offsets_moved"] += 1
                        w = True
                    if (shifted(e.start_seq, e.start_offset), shifted(e.end_seq, e.end_offset)) != (
                        e.start_offset,
                        e.end_offset,
                    ):
                        w = True
                    if body_new[ns:ne] != e.text:
                        n["evidence_text_rewritten"] += 1
                        w = True
                n["evidence_rows_written"] += int(w)
            for k in q(
                c,
                "select chunk_id, start_seq, start_offset, end_seq, end_offset, speakers"
                " from corpus.search_chunks where item_id=:i and document_id=:d",
                i=item,
                d=docs[var],
            ):
                moved = (
                    shifted(k.start_seq, k.start_offset),
                    shifted(k.end_seq, k.end_offset),
                ) != (k.start_offset, k.end_offset)
                sp = sorted(
                    {
                        after_sid[docs[var]][x]
                        for x in range(k.start_seq, k.end_seq + 1)
                        if after_sid[docs[var]].get(x) is not None
                    }
                )
                spk = sp != sorted(k.speakers or [])
                n["chunks_offsets_moved"] += int(moved)
                n["chunks_speakers_changed"] += int(spk)
                n["chunks_written"] += int(moved or spk)
        for var in ("raw", "adfree"):
            n[f"segments_{var}_second_write_total"] += 0
        # Cleaned, Revision 2 (fable review M1; database 2026-12-14): each turn prefix on a label a
        # raw voice holds is decided by its aligned raw turn (difflib over the turns' normalised
        # first 80 chars, a pair kept at ratio >= 0.6): aligned to a listed voice, that voice's
        # target (left when it already says it, or names another); aligned to an unlisted voice,
        # left; unaligned on a swap label (one listed voice's old name and another's new), left;
        # unaligned otherwise, by label. Restated, not imported from the writer.
        if "cleaned" in docs:
            csegs = q(
                c,
                "select seq, text from corpus.segments where document_id=:d order by seq",
                d=docs["cleaned"],
            )
            holders = defaultdict(set)
            for r in raw_rows:
                if r.voice_id:
                    holders[r.speaker_label or r.voice_id].add(r.voice_id)
                    holders[r.voice_id].add(r.voice_id)
            mapping = {}
            for lab, hs in holders.items():
                tg = {(vs[h][1] or h) if h in vs else lab for h in hs}
                if len(tg) == 1:
                    mapping[lab] = next(iter(tg))
            olds = {(vs[v][0] or v) for v in vs}
            news = {(vs[v][1] or v) for v in vs}
            swap_labels = olds & news
            rt = al.turns([(r.seq, r.voice_id, r.text) for r in raw_rows])
            ct = al.turns([(s.seq, None, s.text) for s in csegs])
            pairs = al.align(rt, ct)
            unguarded = al.align(rt, ct, min_chars=0)
            decided: Dict[Tuple[int, int], str] = {}
            for j, (lab, _v, seq, k, _t) in enumerate(ct):
                if lab not in holders:
                    continue
                n["cleaned_prefixes_known"] += 1
                p = pairs.get(j)
                swap = lab in swap_labels
                always = item == 1658
                if p is not None and swap and not al.swap_guard_ok(p):
                    n["cleaned_left_swap_label_below_guard"] += 1
                    ident["cleaned_left_swap_label_below_guard"].append(
                        f"{item} seq {seq} {lab!r} ratio {p.ratio:.2f} margin {p.margin:+.2f}"
                    )
                    _note(
                        "left: swap label, below the guard",
                        swap,
                        p,
                        item,
                        ct[j],
                        rt[p.raw],
                        "left (guard)",
                        always,
                    )
                    continue
                if p is not None:
                    voice = rt[p.raw][1]
                    if voice in vs:
                        old, new = vs[voice][0], vs[voice][1]
                        target = new or voice
                        if lab == target:
                            n["cleaned_left_aligned_already_target"] += 1
                            _note(
                                "left: aligned, already target",
                                swap,
                                p,
                                item,
                                ct[j],
                                rt[p.raw],
                                "left (already target)",
                                always,
                            )
                            continue
                        if lab != (old or voice):
                            n["cleaned_left_aligned_names_another"] += 1
                            ident["cleaned_left_aligned_names_another"].append(
                                f"{item} seq {seq} {lab!r} (aligned {voice})"
                            )
                            _note(
                                "left: aligned, names another",
                                swap,
                                p,
                                item,
                                ct[j],
                                rt[p.raw],
                                "left (names another)",
                                always,
                            )
                            continue
                        decided[(seq, k)] = target
                        n["cleaned_rewritten_aligned"] += 1
                        _note(
                            "rewritten: aligned",
                            swap,
                            p,
                            item,
                            ct[j],
                            rt[p.raw],
                            f"rewrite to {target!r}",
                            always,
                        )
                        continue
                    n["cleaned_left_aligned_unlisted"] += 1
                    _note(
                        "left: aligned, unlisted voice",
                        swap,
                        p,
                        item,
                        ct[j],
                        rt[p.raw],
                        "left (unlisted)",
                        always,
                    )
                    if mapping.get(lab, lab) != lab:
                        ident["cleaned_left_aligned_unlisted_the_map_rewrote"].append(
                            f"{item} seq {seq} {lab!r} (aligned {voice})"
                        )
                    continue
                if lab in swap_labels:
                    n["cleaned_left_unaligned_swap_label"] += 1
                    ident["cleaned_left_unaligned_swap_label"].append(f"{item} seq {seq} {lab!r}")
                    continue
                if mapping.get(lab, lab) != lab:
                    # Database's ruling (2026-12-14): by label only when the unguarded alignment
                    # (no character floor) has no pair for this prefix, or pairs it with a listed
                    # voice whose old name is this label; otherwise left.
                    p0 = unguarded.get(j)
                    if p0 is not None:
                        v0 = rt[p0.raw][1]
                        if not (v0 in vs and lab == (vs[v0][0] or v0)):
                            n["cleaned_left_unaligned_unguarded_pair_disagrees"] += 1
                            ident["cleaned_left_unaligned_unguarded_pair_disagrees"].append(
                                f"{item} seq {seq} {lab!r} (map {mapping[lab]!r}); unguarded pair"
                                f" raw seq {rt[p0.raw][2]} {rt[p0.raw][0]!r} ({v0})"
                                f" ratio {p0.ratio:.2f}"
                            )
                            continue
                    decided[(seq, k)] = mapping[lab]
                    n["cleaned_rewritten_unaligned_by_label"] += 1
                else:
                    n["cleaned_left_unaligned_label_unchanged"] += 1
            n["cleaned_prefixes_rewritten"] += len(decided)
            seg_changed = len({seq for seq, _k in decided})
            n["cleaned_segments_rewritten"] += seg_changed
            n["documents_cleaned_corrected"] += int(seg_changed > 0)
        # Turns, Revision 2 (fable review M3; database 2026-12-14, option a): the item's turns
        # sidecar rebuilt from its raw rows as 0080 leaves them, with 0076's own builder (Common
        # m0076.build_document, then build_from_body_spans), against the stored body.
        meta = q(
            c,
            "select ci.language, (select f.transcript_path from corpus.audio_fingerprints f"
            " where f.item_id = ci.item_id and f.transcript_path is not null"
            " order by f.recorded_at desc nulls last, f.digest limit 1) as transcript_path"
            " from corpus.content_items ci where ci.item_id=:i",
            i=item,
        )[0]
        after_rows = []
        for r in q(
            c,
            "select item_id, seq, start_ms, end_ms, speaker_label, text, voice_id, speaker_role,"
            " voice_type from corpus.segments where document_id=:d order by seq",
            d=docs["raw"],
        ):
            row = dict(r._mapping)
            if r.voice_id in vs:
                _old, new, role, _e = vs[r.voice_id]
                was = r.speaker_label or r.voice_id
                at = prefix(r.text or "", was)
                if at is not None:
                    t = r.text
                    row["text"] = (
                        t[: at[0]]
                        + t[at[0] : at[0] + at[1]].replace(was, new or r.voice_id, 1)
                        + t[at[0] + at[1] :]
                    )
                row["speaker_label"] = new or r.voice_id
                row["voice_type"] = None if new else "unknown"
                row["speaker_role"] = role if new else r.speaker_role
            after_rows.append(SimpleNamespace(**row))
        try:
            built = m76.build_document(
                after_rows, meta.language, m76.transcript_path(meta.transcript_path)
            )
            if built is None:
                built = m76.build_from_body_spans(
                    after_rows, meta.language, m76.transcript_path(meta.transcript_path)
                )
                if built is not None:
                    n["turns_from_body_spans"] += 1
        except m76.TurnInvariantError:
            built = None
            n["turns_invariant_failure_refuses"] += 1
            ident["turns_refused"].append(f"{item} invariant")
        stored_turns = q(
            c,
            "select body from corpus.item_sidecars where item_id=:i and kind='turns'",
            i=item,
        )
        if built is None:
            n["turns_not_built_refuses"] += 1
            ident["turns_refused"].append(f"{item} not built")
        elif not stored_turns:
            n["turns_inserted"] += 1
        elif stored_turns[0].body.get("turns") == built["turns"]:
            n["turns_unchanged"] += 1
        else:
            n["turns_updated"] += 1
        # Insights first quoted on a listed voice.
        for r in q(
            c,
            "select i.insight_id, i.speaker_voice_type, i.surfaceable, "
            "i.routing_tag, i.tier, i.grounded, i.salience, s.voice_id "
            "from corpus.insights i join lateral (select sp.evidence_id "
            "from corpus.insight_support sp where sp.insight_id=i.insight_id "
            "order by sp.ord limit 1) f on true join corpus.evidence e on "
            "e.evidence_id=f.evidence_id join corpus.segments s on "
            "s.item_id=e.item_id and s.document_id=e.document_id and "
            "s.seq=e.start_seq where i.item_id=:i and "
            "s.voice_id = any(:vs)",
            i=item,
            vs=list(vs),
        ):
            new = vs[r.voice_id][1]
            vt, surf = (
                (None, None)
                if new
                else ("commercial" if r.speaker_voice_type == "commercial" else "unknown", False)
            )
            ins_want = [vt, surf, r.routing_tag, r.salience]
            if isinstance(r.tier, int):
                ins_want[2], ins_want[3] = route(r.tier, bool(r.grounded), surf)
            n["insights_written"] += int(
                ins_want != [r.speaker_voice_type, r.surfaceable, r.routing_tag, r.salience]
            )
        # Person rows (0072 §3, `_people` then `_demote_stale`).
        roles_now: Dict[int, set] = defaultdict(set)
        for pid, role in q(
            c, "select person_id, role from corpus.person_roles where item_id=:i", i=item
        ):
            roles_now[pid].add(role)
        edges = {
            (r[0], r[1])
            for r in q(
                c, "select entity_id, role from corpus.item_entities where item_id=:i", i=item
            )
        }
        nodes = {
            r[0] for r in q(c, "select entity_id from corpus.item_nodes where item_id=:i", i=item)
        }
        for v, (old, new, role, pe) in vs.items():
            if not new or pe is None:
                continue
            role = role or "guest"
            if pe not in nodes:
                n["item_nodes_inserted"] += 1
                ident["item_nodes_inserted"].append(f"{item} {new}")
                nodes.add(pe)
            cur = next(
                iter(sorted(roles_now.get(pe, set()) & {"host", "guest", "mentioned"})), None
            )
            if cur != role and not (cur == "host" and role == "guest"):
                if cur is not None:
                    n["person_roles_deleted"] += 1
                n["person_roles_inserted"] += 1
                ident["person_roles_set"].append(f"{item} {new} {cur}->{role}")
                roles_now[pe] = (roles_now[pe] - {cur}) | {role}
            if (pe, "contributes_to") not in edges:
                n["item_entities_inserted"] += 1
                ident["contributes_to_inserted"].append(f"{item} {new}")
                edges.add((pe, "contributes_to"))
        labels_after = set()
        for r in raw_rows:
            if r.voice_id in vs:
                if vs[r.voice_id][1]:
                    labels_after.add(vs[r.voice_id][1])
            elif r.speaker_label:
                labels_after.add(r.speaker_label)
        on_voice = set()
        for lab in labels_after:
            try:
                on_voice.add(person_id(lab))
            except ValueError:
                pass
        olds = {t[0] for t in vs.values() if t[0]}
        for pid, nat, lab, role in q(
            c,
            "select pr.person_id, e.natural_id, e.label, pr.role from corpus.person_roles pr"
            " join corpus.entities e on e.entity_id=pr.person_id where pr.item_id=:i"
            " and pr.role in ('host','guest') order by pr.person_id",
            i=item,
        ):
            if lab not in olds or person_id(lab) in on_voice or nat in on_voice:
                continue
            side = dict(
                q(
                    c,
                    "select kind, body from corpus.item_sidecars where item_id=:i"
                    " and kind in ('speaker_diagnostics','context')",
                    i=item,
                )
            )
            hosts = set().union(
                *kh.known(side.get("speaker_diagnostics") or {}, side.get("context") or {}).values()
            )
            if any(kh.same_person(lab, h) for h in hosts):
                n["demotions_kept_known_host"] += 1
                ident["kept_known_host"].append(f"{item} {lab} {role}")
                continue
            n["person_roles_deleted"] += 1
            ident["demoted"].append(f"{item} {lab} {role}->mentioned")
            if "mentioned" not in roles_now.get(pid, set()):
                n["person_roles_inserted"] += 1
            if (pid, "contributes_to") in edges:
                n["item_entities_deleted"] += 1
            n["persons_demoted"] += 1
        # Diagnostics and record (0072's and 0073's pure functions).
        names = {v: t[1] for v, t in vs.items()}
        roles = {v: t[2] for v, t in vs.items() if t[1]}
        body = (
            q(
                c,
                "select body from corpus.item_sidecars where item_id=:i and "
                "kind='speaker_diagnostics'",
                i=item,
            )
            or [[None]]
        )[0][0]
        if body is None:
            n["items_without_diagnostics"] += 1
        else:
            b1 = diagnostics_after(body, names, roles)
            n["diagnostics_files_writer"] += int(b1 != body)
            n["diagnostics_voices_writer"] += sum(
                1 for a, b in zip(body.get("voices") or [], b1.get("voices") or []) if a != b
            )
            held: Dict[str, Tuple[set, set]] = {}
            for v, var, lab, vt in q(
                c,
                "select s.voice_id, d.variant, s.speaker_label, s.voice_type"
                + CUR
                + " where s.item_id=:i and s.voice_id is not null and d.variant='raw'"
                " group by 1, 2, 3, 4",
                i=item,
            ):
                if v in vs:
                    lab, vt = (vs[v][1] or v), (None if vs[v][1] else "unknown")
                held.setdefault(v, (set(), set()))[0].add(lab)
                held[v][1].add(vt)
            states = {
                v: st for v, (ls, ts) in held.items() if (st := voice_state(ls, ts, v)) is not None
            }
            b2, ch = diagnostics_agreed(b1, states)
            n["diagnostics_files_agreement"] += int(ch > 0)
            n["diagnostics_voices_agreement"] += ch
            n["diagnostics_receipts"] += int(b1 != body) + int(ch > 0)
        attrs = (
            q(c, "select type_attrs from corpus.content_items where item_id=:i", i=item)[0][0] or {}
        )
        roster = attrs.get("speakers")
        if isinstance(roster, list):
            new_roster = roster_after(roster, names, roles)
            n["records_changed"] += int(new_roster != roster)
            n["records_older_shape"] += int(
                not any(isinstance(e, dict) and "voices" in e for e in roster)
            )
            if item == 2312:
                ident["2312_roster_after"] = [
                    json.dumps([(e.get("name"), e.get("voices")) for e in new_roster])
                ]
        n["content_items_written"] += 1
        # Must not move: the unlisted voices of the item.
        n["unlisted_segments_raw_adfree"] += q(
            c,
            "select count(*)" + CUR + " and d.variant in ('raw','adfree')"
            " where s.item_id=:i and s.voice_id <> all(:vs)",
            i=item,
            vs=list(vs),
        )[0][0]

# Role overrides (list's exceptions): each other host/guest role deleted,
# listed one inserted if absent, contributes_to edge's props set to it if
# they differ. Read on stored rows (no listed voice moves them: person rows
# above never touch role an override names, checked by identity lists).
with read.connect() as c:
    c.execute(text("set transaction read only"))
    for ep, person, role, _w in data.get("role_overrides") or []:
        item = q(
            c, "select item_id from corpus.content_items where natural_id=:n and served=1", n=ep
        )[0][0]
        pid = q(
            c, "select entity_id from corpus.entities where natural_id=:n", n=person_id(person)
        )[0][0]
        ov_held = {
            r[0]
            for r in q(
                c,
                "select role from corpus.person_roles where item_id=:i and person_id=:p"
                " and role in ('host','guest')",
                i=item,
                p=pid,
            )
        }
        n["person_roles_deleted"] += len(ov_held - {role})
        n["person_roles_inserted"] += int(role not in ov_held)
        edge = q(
            c,
            "select edge_props from corpus.item_entities where item_id=:i and entity_id=:p"
            " and role='contributes_to'",
            i=item,
            p=pid,
        )
        n["item_entities_updated"] += int(bool(edge) and edge[0][0] != [{"role": role}])
        ident["role_overrides"].append(
            f"{item} {person} {sorted(ov_held)}->{role} edge {edge[0][0] if edge else None}"
        )

# Attribution: the predicted evidence speakers, written and rolled back on the scratch copy.
with scratch.connect() as c:
    tx = c.begin()
    stored = {
        (r[0], r[1])
        for r in q(
            c,
            "select insight_id, person_id from corpus.insight_attribution"
            " where item_id = any(:i)",
            i=attr_items,
        )
    }
    for eid, sp in ev_updates:
        c.execute(
            text("update corpus.evidence set speaker_id=:s where evidence_id=:e"),
            {"s": sp, "e": eid},
        )
    fs = first_speakers()
    found = {
        (int(a), int(b))
        for a, b in c.execute(
            select(fs.c.insight_id, fs.c.person_id)
            .select_from(fs.join(insights_t, insights_t.c.insight_id == fs.c.insight_id))
            .where(insights_t.c.item_id.in_(attr_items))
        ).all()
    }
    tx.rollback()
s_by, f_by = dict(stored), dict(found)
for iid in set(s_by) | set(f_by):
    b, a = s_by.get(iid), f_by.get(iid)
    if b == a:
        continue
    kind = "removed" if a is None else "added" if b is None else "changed"
    n[f"attribution_{kind}"] += 1

seg = (
    sum(n[f"segments_{v}_written"] + n[f"segments_{v}_second_write"] for v in ("raw", "adfree"))
    + n["cleaned_segments_rewritten"]
)
receipts = {
    "segments": seg,
    "documents": n["documents_raw_corrected"]
    + n["documents_adfree_corrected"]
    + n["documents_cleaned_corrected"],
    "evidence": n["evidence_rows_written"],
    "search_chunks": n["chunks_written"],
    "insights": n["insights_written"],
    "insight_attribution": n["attribution_removed"]
    + n["attribution_added"]
    + 2 * n["attribution_changed"],
    "item_nodes": n["item_nodes_inserted"],
    "person_roles": n["person_roles_deleted"] + n["person_roles_inserted"],
    "item_entities": n["item_entities_inserted"]
    + n["item_entities_deleted"]
    + n["item_entities_updated"],
    "item_sidecars": n["diagnostics_receipts"] + n["turns_updated"] + n["turns_inserted"],
    "content_items": n["content_items_written"],
}
for k in sorted(n):
    print(f"{k} {n[k]}")
for k, v in sorted(ident.items()):
    print(f"[{k}] ({len(v)})")
    for x in v:
        print(f"  {x}")
print("receipts_by_table", json.dumps(receipts, sort_keys=True))
print("receipts_total", sum(receipts.values()))
print(
    "note: turns_not_built_refuses counts every item the builder cannot build; the migration's"
    " turns_left list (default [2312]) leaves those instead of refusing, which this script does"
    " not model"
)
print(
    f"guard: min_chars {al.MIN_CHARS}, ratio {al.RATIO}, swap ratio {al.SWAP_RATIO},"
    f" swap margin {al.SWAP_MARGIN}, window {al.WINDOW}"
)
for k in sorted(hist):
    print(f"hist [{k}] " + " ".join(f"{b}:{hist[k][b]}" for b in sorted(hist[k])))
for k in ("", "swap: "):
    band = sum(
        c
        for name, h in hist.items()
        if name.startswith(k) and "margin" not in name and (k or not name.startswith("swap"))
        for b, c in h.items()
        if b == "0.6"
    )
    print(f"pairs in 0.6-0.7{' on swap labels' if k else ' (all)'}: {band}")
pairs_out.close()
