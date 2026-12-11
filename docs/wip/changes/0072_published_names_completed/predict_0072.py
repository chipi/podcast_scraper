"""0072's prediction on m0068_measure: per surface, what applying 0049's 610-entry list to rows
changes. Read only (one READ ONLY transaction, rolled back). Independent of the migration's code.

Usage: predict_0072.py DB_URL LIST_JSON
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from typing import Any, DefaultDict

from sqlalchemy import create_engine, text

from podcast_scraper.identity.slugify import person_id

db_url, list_path = sys.argv[1], sys.argv[2]
raw = open(list_path, "rb").read()
print("list", list_path, "sha256", hashlib.sha256(raw).hexdigest())
entries = json.loads(raw)["voices"]
print("entries", len(entries))

import re  # noqa: E402

TURN = re.compile(r"(?:^|\n)([^\n:]{1,60}):")
C: Counter[str] = Counter()
problems: list[tuple[Any, ...]] = []
MOVES: list[tuple[str, str, Any, Any, Any, Any]] = []
PER_VOICE: list[tuple[str, str, str, str, dict[str, int]]] = []
LEFT: Counter[str] = Counter()
TRADES = []
B_ITEMS = set()
C_ITEMS = set()


def _around_first_difference(a, b):
    i = next((n for n, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return repr(a[max(0, i - 20) : i + 40]), repr(b[max(0, i - 20) : i + 40])


# Failure counters print as 0 when nothing fails, so a reader sees them checked.
for _k in (
    "segments: more than one turn prefix in a segment (refuse)",
    "evidence: no char_start (refuse)",
    "evidence: stored slice is not its text BEFORE (pre-existing)",
    "S12 segment slice: quote not its slice BEFORE",
    "S12 segment slice: quote not its slice AFTER (refuse)",
    "S1n: insights in it before",
    "S1n: insights in it after",
):
    C[_k] = 0
eng = create_engine(db_url)
with eng.connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    q = lambda sql, **kw: conn.execute(text(sql), kw).all()  # noqa: E731

    # --- 1. classify the 610 voices against the raw segments
    pending: DefaultDict[Any, dict[Any, tuple[Any, Any, Any, Any, str]]] = defaultdict(
        dict
    )  # item_id -> voice -> (old, old_role, new, new_role, ep)
    item_of = {}
    for ep, voice, old, old_role, new, new_role, *_ in entries:
        if ep not in item_of:
            r = q("select item_id from corpus.content_items where natural_id=:n and served=1", n=ep)
            item_of[ep] = r[0][0] if r else None
        item = item_of[ep]
        if item is None:
            C["voices: episode not served"] += 1
            continue
        labels = {
            r[0]
            for r in q(
                "select distinct s.speaker_label from corpus.documents d join corpus.segments s"
                " on s.document_id=d.document_id where d.item_id=:i and d.kind='transcript'"
                " and d.variant='raw' and d.supersedes_id is null and s.voice_id=:v",
                i=item,
                v=voice,
            )
        }
        if not labels:
            C["voices: no segments (refuse)"] += 1
            problems.append(("no segments", ep, voice))
            continue
        if new is not None and labels == {new}:
            C["voices unchanged: as listed"] += 1
        elif new is None and old not in labels and labels <= {voice, None}:
            C["voices unchanged: as listed"] += 1
        elif new is not None and len(labels) == 1 and old not in labels and voice not in labels:
            C["voices unchanged: the ledger's respelling"] += 1
        elif (old in labels or (old is None and labels <= {voice, None})) and len(labels) == 1:
            pending[item][voice] = (old, old_role, new, new_role, ep)
        else:
            C["voices: stored state is neither old nor new (refuse)"] += 1
            problems.append(("neither", ep, voice, sorted(map(str, labels)), old, new))
    C["voices written"] = sum(len(v) for v in pending.values())
    C["episodes written"] = len(pending)

    # --- 2. per item: segments, text, documents, evidence, chunks
    # One loop on purpose: its outputs are the record's §4, and splitting it would change the
    # script the stored output came from.
    for item, voices in pending.items():  # noqa: C901
        docs = q(
            "select document_id, variant from corpus.documents"
            " where item_id=:i and kind='transcript' and supersedes_id is null"
            " order by document_id",
            i=item,
        )
        quote_speakers = {
            r[0]: r[1]
            for r in q(
                "select distinct e.speaker_id, lower(n.label) from corpus.evidence"
                " e join corpus.entities n on n.entity_id=e.speaker_id"
                " where e.item_id=:i",
                i=item,
            )
        }
        new_entity = {}
        for v, (old, _, new, _, ep) in voices.items():
            if new:
                r = q("select entity_id from corpus.entities where natural_id=:n", n=person_id(new))
                if not r:
                    problems.append(("no entity for", ep, v, new, person_id(new)))
                new_entity[v] = r[0][0] if r else None
                C["named voices with an entity at person_id(name)"] += bool(r)
        # The GI rule (Common gi/db_write.py:362-389) after the quotes move: a segment holds the
        # one entity whose label is its label among the item's quote speakers, else NULL.
        voice_has_quote = {
            r[0]
            for r in q(
                "select distinct s.voice_id from corpus.evidence e join corpus.segments s"
                " on s.document_id=e.document_id and s.seq=e.start_seq where e.item_id=:i",
                i=item,
            )
        }
        speakers_after = {sid for sid, _ in quote_speakers.items()}
        for v, (old, _, new, _, _) in voices.items():
            if v in voice_has_quote and new_entity.get(v):
                speakers_after.add(new_entity[v])
        seg_sid = {
            v: (new_entity.get(v) if new and new_entity.get(v) in speakers_after else None)
            for v, (old, _, new, _, _) in voices.items()
        }
        C["named voices whose segments get no speaker_id (GI rule)"] += sum(
            1 for v, (_, _, new, _, _) in voices.items() if new and seg_sid[v] is None
        )
        for doc, variant in docs:
            segs = q(
                "select seq, voice_id, speaker_label, speaker_role, voice_type, speaker_id, text"
                " from corpus.segments where document_id=:d order by seq",
                d=doc,
            )
            body_old = "".join(s.text for s in segs)
            new_texts, deltas = [], []  # deltas: (old char pos in body, delta)
            pos = 0
            touched = False
            changed_seq = {}
            # The cleaned variant has no voice ids: a turn prefix is
            # rewritten by label, when the old label is on no other voice
            # after the change (else it is ambiguous and stays, as 0064).
            by_label: dict[str, str | None] = {}
            if variant == "cleaned":
                kept = {
                    r[0]
                    for r in q(
                        "select distinct s.speaker_label from corpus.documents d"
                        " join corpus.segments s on s.document_id=d.document_id"
                        " where d.item_id=:i and d.variant='raw' and"
                        " d.supersedes_id is null and s.speaker_label is not null"
                        " and s.voice_id <> all(:vs)",
                        i=item,
                        vs=list(voices),
                    )
                } | {new for (_, _, new, _, _) in voices.values() if new}
                for v, (old, _, new, _, _) in voices.items():
                    if not old:
                        continue
                    if old in kept or sum(1 for o in voices.values() if o[0] == old) > 1:
                        by_label[old] = None
                    else:
                        by_label[old] = new or v
            if variant == "cleaned":
                # 0023's file rule, counted only: a label whose CHANGED voices map to one target is
                # renamed on every line, a voice that kept the label notwithstanding.
                targets = defaultdict(set)
                for v, (old, _, new, _, _) in voices.items():
                    if old:
                        targets[old].add(new or v)
                for old, tg in targets.items():
                    n_lines = sum(
                        s.text.count(f"\n{old}:") + s.text.startswith(f"{old}:") for s in segs
                    )
                    if len(tg) == 1:
                        C["cleaned (0023 rule): lines renamed"] += n_lines
                        if by_label.get(old) is None:
                            C[
                                "cleaned (0023 rule): of which the label is kept by another voice"
                            ] += n_lines
                    else:
                        C["cleaned (0023 rule): ambiguous, left"] += n_lines
            aligned = None  # cleaned turn index -> raw turn's voice, when the sequences are equal
            if variant == "cleaned":
                raw_doc = [d for d, vv in docs if vv == "raw"]
                known = set()
                raw_turns = []
                if raw_doc:
                    rsegs = q(
                        "select seq, voice_id, speaker_label, text from corpus.segments"
                        " where document_id=:d order by seq",
                        d=raw_doc[0],
                    )
                    known = {r.voice_id for r in rsegs if r.voice_id} | {
                        r.speaker_label for r in rsegs if r.speaker_label
                    }
                    raw_turns = [
                        (m.group(1), r.voice_id)
                        for r in rsegs
                        for m in TURN.finditer(r.text)
                        if m.group(1) in known
                    ]
                cl_turns = [
                    m.group(1) for s in segs for m in TURN.finditer(s.text) if m.group(1) in known
                ]
                if cl_turns and cl_turns == [lab for lab, _ in raw_turns]:
                    aligned = [v for _, v in raw_turns]
                    C["cleaned: items aligned by turn order (C)"] += 1
            if variant in ("raw", "adfree"):
                olds = {o for (o, _, _, _, _) in voices.values() if o}
                for s in segs:
                    if s.voice_id in voices or not s.text:
                        continue
                    if any(s.text.startswith(f"{o}:") or f"\n{o}:" in s.text for o in olds):
                        C[
                            f"{variant}: unlisted-voice segments whose turn prefix"
                            f" carries a listed old label (kept)"
                        ] += 1
            turn_no = 0
            for s in segs:
                t = s.text
                if variant == "cleaned" and aligned is not None:
                    out, last = [], 0
                    for m in TURN.finditer(t):
                        if m.group(1) not in known:
                            continue
                        v = aligned[turn_no]
                        turn_no += 1
                        if v in voices and m.group(1) == (voices[v][0] or v):
                            old, _, new, _, _ = voices[v]
                            rep_label = new or v
                            if rep_label != m.group(1):
                                a, b = m.span(1)
                                out.append(t[last:a] + rep_label)
                                deltas.append((pos + b + 1, len(rep_label) - (b - a)))
                                changed_seq[s.seq] = (a, b - a, len(rep_label) - (b - a))
                                last = b
                                C["cleaned: turn prefixes rewritten (C, aligned)"] += 1
                                C_ITEMS.add(item)
                                touched = True
                    t = "".join(out) + t[last:]
                elif variant == "cleaned":
                    for old, rep_label in by_label.items():
                        for prefix in (f"\n{old}:",) + (
                            (f"{old}:",) if t.startswith(f"{old}:") else ()
                        ):
                            n = t.count(prefix) if prefix.startswith("\n") else 1
                            if not n:
                                continue
                            if rep_label is None:
                                C[
                                    "cleaned: ambiguous turn prefixes left (old label"
                                    " kept by another voice)"
                                ] += n
                                LEFT[next(iter(voices.values()))[4]] += n
                                continue
                            rep = prefix.replace(old, rep_label, 1)
                            start = 0
                            while True:
                                i = (
                                    t.find(prefix, start)
                                    if prefix.startswith("\n")
                                    else (0 if t.startswith(prefix) else -1)
                                )
                                if i < 0:
                                    break
                                deltas.append((pos + i + len(prefix), len(rep) - len(prefix)))
                                changed_seq[s.seq] = (i, len(prefix), len(rep) - len(prefix))
                                t = t[:i] + rep + t[i + len(prefix) :]
                                C["cleaned: turn prefixes rewritten"] += 1
                                B_ITEMS.add(item)
                                touched = True
                                start = i + len(rep)
                                if not prefix.startswith("\n"):
                                    break
                if s.voice_id in voices:
                    old, _, new, new_role, _ = voices[s.voice_id]
                    lab_old = s.speaker_label
                    # As 0049 left its applied voices on prod: unnamed = label NULL, type unknown,
                    # role kept, no speaker; the text's turn prefix names the voice id.
                    lab_new = new
                    vt_new = None if new else "unknown"
                    role_new = new_role if new else s.speaker_role
                    sid_new = seg_sid[s.voice_id]
                    cols = []
                    if lab_old != lab_new:
                        cols.append("speaker_label")
                    if s.speaker_role != role_new:
                        cols.append("speaker_role")
                    if s.voice_type != vt_new:
                        cols.append("voice_type")
                    if s.speaker_id != sid_new:
                        cols.append("speaker_id")
                    for c in cols:
                        C[f"segments: {c} changes ({variant})"] += 1
                    if cols:
                        C[f"segments changed ({variant})"] += 1
                    text_new = lab_new or s.voice_id
                    if lab_old and lab_old != text_new:
                        if t.count(f"\n{lab_old}:") + t.startswith(f"{lab_old}:") > 1:
                            C["segments: more than one turn prefix in a segment (refuse)"] += 1
                        for prefix in (f"\n{lab_old}:",):
                            i = t.find(prefix)
                            if t.startswith(f"{lab_old}:"):
                                i, prefix = 0, f"{lab_old}:"
                            if i >= 0:
                                rep = prefix.replace(lab_old, text_new, 1)
                                deltas.append((pos + i + len(prefix), len(rep) - len(prefix)))
                                changed_seq[s.seq] = (i, len(prefix), len(rep) - len(prefix))
                                t = t[:i] + rep + t[i + len(prefix) :]
                                C[f"segments: text rewritten ({variant})"] += 1
                                touched = True
                if t != s.text:
                    C[f"segments: text changed ({variant})"] += 1
                pos += len(s.text)
                new_texts.append(t)
            if not touched:
                continue
            C[f"documents corrected ({variant})"] += 1
            body_new = "".join(new_texts)

            def shift(p):
                return p + sum(d for at, d in deltas if at <= p)

            def shifted(sq, off):
                # A segment-relative offset past its segment's rewritten prefix shifts by the delta.
                if sq in changed_seq:
                    i0, plen, d = changed_seq[sq]
                    if off >= i0 + plen:
                        return off + d
                return off

            for e in q(
                "select evidence_id, start_seq, start_offset, end_seq,"
                " end_offset, char_start, char_end, text from corpus.evidence"
                " where document_id=:d",
                d=doc,
            ):
                if e.char_start is None:
                    C["evidence: no char_start (refuse)"] += 1
                    continue
                if body_old[e.char_start : e.char_end] != e.text:
                    C["evidence: stored slice is not its text BEFORE (pre-existing)"] += 1
                ns, ne = shift(e.char_start), shift(e.char_end)
                if body_new[ns:ne] != e.text:
                    # The quote's own text holds a rewritten turn prefix: it takes its new slice.
                    C["evidence: text rewritten (a turn prefix inside the quote)"] += 1
                    problems.append(
                        (
                            "quote text rewritten",
                            item,
                            e.evidence_id,
                            *_around_first_difference(e.text, body_new[ns:ne]),
                        )
                    )
                if ns != e.char_start or ne != e.char_end:
                    C["evidence: char offsets move"] += 1
                if e.start_seq in changed_seq or e.end_seq in changed_seq:
                    C["evidence: anchored in a rewritten segment"] += 1
                if e.start_seq in changed_seq:
                    C["evidence: start_seq in a rewritten segment"] += 1
                # Segment-relative offsets move only past the rewritten prefix of their own segment.
                moved = False
                for sq, off in ((e.start_seq, e.start_offset), (e.end_seq, e.end_offset)):
                    if sq in changed_seq:
                        i0, plen, d = changed_seq[sq]
                        if d and off >= i0 + plen:
                            moved = True
                if moved:
                    C["evidence: start_offset/end_offset move"] += 1

                # S12 in the segment coordinate system, before and after: the quote's text is the
                # slice of its segment range, start_offset into the first, end_offset (exclusive)
                # into the last. After, an offset past its segment's rewritten prefix shifts by it.
                def seg_slice(texts, so, eo):
                    rng = [texts[sq] for sq in range(e.start_seq, e.end_seq + 1)]
                    joined = "".join(rng)
                    return joined[so : len(joined) - len(rng[-1]) + eo]

                old_by_seq = {s.seq: s.text for s in segs}
                new_by_seq = {s.seq: t for s, t in zip(segs, new_texts)}
                if seg_slice(old_by_seq, e.start_offset, e.end_offset) != e.text:
                    C["S12 segment slice: quote not its slice BEFORE"] += 1
                new_text = body_new[ns:ne]
                after = seg_slice(
                    new_by_seq,
                    shifted(e.start_seq, e.start_offset),
                    shifted(e.end_seq, e.end_offset),
                )
                C["S12 segment slice: quotes checked after"] += 1
                if after != new_text:
                    C["S12 segment slice: quote not its slice AFTER (refuse)"] += 1
                    problems.append(("segment slice after", item, e.evidence_id))
            sid_after = {
                s.seq: (seg_sid[s.voice_id] if s.voice_id in voices else s.speaker_id) for s in segs
            }
            chunks = q(
                "select start_seq, start_offset, end_seq, end_offset, speakers"
                " from corpus.search_chunks where document_id=:d",
                d=doc,
            )
            if chunks:
                C[
                    "search_chunks re-embedded by the next build (every chunk"
                    " of a document whose text changes)"
                ] += len(chunks)
            for k in chunks:
                if any(k.start_seq <= sq <= k.end_seq for sq in changed_seq):
                    C[f"search_chunks: text changes ({variant})"] += 1
                # A chunk is a segment range (no text column); its offsets shift as evidence's do.
                if (
                    shifted(k.start_seq, k.start_offset) != k.start_offset
                    or shifted(k.end_seq, k.end_offset) != k.end_offset
                ):
                    C[f"search_chunks: start_offset/end_offset move ({variant})"] += 1
        # Chunks whose ``speakers`` change, over every current adfree document of the item.
        for doc, variant in docs:
            if variant != "adfree":
                continue
            segs = q(
                "select seq, voice_id, speaker_id from corpus.segments" " where document_id=:d",
                d=doc,
            )
            sid_after = {
                s.seq: (seg_sid[s.voice_id] if s.voice_id in voices else s.speaker_id) for s in segs
            }
            for k in q(
                "select start_seq, end_seq, speakers from"
                " corpus.search_chunks where document_id=:d",
                d=doc,
            ):
                after = sorted(
                    {
                        sid_after[sq]
                        for sq in range(k.start_seq, k.end_seq + 1)
                        if sq in sid_after and sid_after[sq] is not None
                    }
                )
                if after != sorted(k.speakers or []):
                    C["search_chunks: speakers change"] += 1

        # --- 3. evidence speaker, insights
        for v, (old, _, new, _, ep) in voices.items():
            want = new_entity.get(v) if new else None
            per_voice: Counter[str] = Counter()
            for r in q(
                "select e.evidence_id, e.speaker_id from corpus.evidence e"
                " join corpus.segments s on s.document_id=e.document_id and"
                " s.seq=e.start_seq where e.item_id=:i and s.voice_id=:v",
                i=item,
                v=v,
            ):
                if r.speaker_id != want:
                    C["evidence: speaker_id changes"] += 1
                    per_voice["evidence"] += 1
            for r in q(
                "select i.insight_id, i.speaker_voice_type, i.surfaceable,"
                " i.routing_tag, i.tier, i.grounded, i.salience, s.voice_type"
                " seg_vt, s.speaker_label seg_label, s.voice_id seg_voice,"
                " (select array_agg(a.person_id) from corpus.insight_attribution"
                " a where a.insight_id=i.insight_id) attributed from"
                " corpus.insights i join lateral (select sp.evidence_id from"
                " corpus.insight_support sp where sp.insight_id=i.insight_id"
                " order by sp.ord limit 1) f on true join corpus.evidence e on"
                " e.evidence_id=f.evidence_id join corpus.segments s on"
                " s.document_id=e.document_id and s.seq=e.start_seq where"
                " i.item_id=:i and s.voice_id=:v",
                i=item,
                v=v,
            ):
                if new:
                    vt, surf = None, None
                else:
                    vt = "commercial" if r.speaker_voice_type == "commercial" else "unknown"
                    surf = False
                tag = r.routing_tag
                if isinstance(r.tier, int):
                    s_ok = True if surf is None else bool(surf)
                    tag = (
                        "drop"
                        if r.tier <= 0
                        else ("surface" if s_ok and r.tier >= 2 else "connect")
                    )
                C["insights of the voice (first quote)"] += 1
                if isinstance(r.tier, int):
                    # _apply_route_and_tag reads a stored NULL surfaceable as
                    # True (props.get default).
                    sal = round(
                        min(
                            1.0,
                            (r.tier / 3.0) * 0.7
                            + (0.2 if r.grounded else 0.0)
                            + (0.1 if s_ok else 0.0),
                        ),
                        4,
                    )
                    if r.salience is None or abs(r.salience - sal) > 1e-4:
                        C["insights: salience changes"] += 1
                in_s1n_before = (
                    r.seg_label is not None
                    and r.seg_label != r.seg_voice
                    and r.surfaceable is False
                    and r.speaker_voice_type in ("unknown", "unidentified")
                )
                C["S1n: insights in it before"] = C["S1n: insights in it before"] + in_s1n_before
                # After, with the values 0072 writes: the segment label is
                # the list's name (or NULL).
                in_s1n_after = (
                    new is not None
                    and new != v
                    and surf is False
                    and vt in ("unknown", "unidentified")
                )
                C["S1n: insights in it after"] += in_s1n_after
                before_attr = sorted(r.attributed or [])
                after_attr = []
                if new and new_entity.get(v):
                    canon = q(
                        "select canonical_id from corpus.entities where entity_id=:e",
                        e=new_entity[v],
                    )[0][0]
                    after_attr = [canon]
                if before_attr != after_attr:
                    C[
                        "insight_attribution: "
                        + (
                            "removed"
                            if not after_attr
                            else "added" if not before_attr else "changed"
                        )
                    ] += 1
                if r.speaker_voice_type != vt or r.surfaceable != surf:
                    TRADES.append(
                        (
                            ep,
                            v,
                            old or "",
                            new or "",
                            r.insight_id,
                            f"{r.speaker_voice_type}/{r.surfaceable}",
                            f"{vt}/{surf}",
                            "leaving a wrong name" if not new else "named by the list",
                        )
                    )
                if r.speaker_voice_type != vt:
                    C["insights: speaker_voice_type changes"] += 1
                if r.surfaceable != surf:
                    C["insights: surfaceable changes"] += 1
                if tag != r.routing_tag:
                    C[f"insights: routing_tag {r.routing_tag} -> {tag}"] += 1
                    per_voice[f"{r.routing_tag}->{tag}"] += 1
                    MOVES.append((ep, v, r.insight_id, r.routing_tag, tag, r.tier))
            PER_VOICE.append((ep, v, old or "", new or "", dict(per_voice)))

        # --- 3b. KG person rows: Common m0025 _graph_people / _edges_moved_off, on rows
        roles_now = defaultdict(set)
        for pid, nat, lab, role in q(
            "select pr.person_id, e.natural_id, e.label, pr.role from corpus.person_roles pr"
            " join corpus.entities e on e.entity_id=pr.person_id where pr.item_id=:i",
            i=item,
        ):
            roles_now[pid].add(role)
        contrib = {
            r[0]
            for r in q(
                "select entity_id from corpus.item_entities where item_id=:i"
                " and role='contributes_to'",
                i=item,
            )
        }
        nodes = {
            r[0] for r in q("select entity_id from corpus.item_nodes where item_id=:i", i=item)
        }
        after_labels = {
            r[0]
            for r in q(
                "select distinct s.speaker_label from corpus.documents d join corpus.segments s"
                " on s.document_id=d.document_id where d.item_id=:i and d.kind='transcript'"
                " and d.variant='raw' and d.supersedes_id is null and s.speaker_label is not null"
                " and s.voice_id <> all(:vs)",
                i=item,
                vs=list(voices),
            )
        } | {new for (_, _, new, _, _) in voices.values() if new}
        on_voice = set()
        for lab in after_labels:
            try:
                on_voice.add(person_id(lab))
            except ValueError:
                pass
        for v, (old, _, new, new_role, _) in voices.items():
            if not new:
                continue
            pe = new_entity.get(v)
            role = new_role or "guest"
            have = roles_now.get(pe, set())
            if pe not in nodes:
                C["kg persons: added to the item (item_nodes)"] += 1
            cur = next(iter(have & {"host", "guest", "mentioned"}), None)
            if cur != role and not (cur == "host" and role == "guest"):
                C[f"kg persons: role {cur} -> {role}"] += 1
            if pe not in contrib:
                C["kg persons: contributes_to added"] += 1
        old_labels = {old for (old, _, _, _, _) in voices.values() if old}
        for pid, nat, lab in q(
            "select distinct pr.person_id, e.natural_id, e.label from corpus.person_roles pr"
            " join corpus.entities e on e.entity_id=pr.person_id where pr.item_id=:i"
            " and pr.role in ('host','guest')",
            i=item,
        ):
            if lab in old_labels and person_id(lab) not in on_voice and nat not in on_voice:
                renamed_to = [new for (old, _, new, _, _) in voices.values() if old == lab and new]
                C[
                    "kg persons: stale speaker removed"
                    + (" (edges moved to the new name)" if renamed_to else "")
                ] += 1

        # --- 4. sidecar, roster
        diag = q(
            "select body from corpus.item_sidecars where item_id=:i and kind='speaker_diagnostics'",
            i=item,
        )
        dv: dict[Any, Any] = (
            {x.get("voice"): x for x in ((diag[0][0] or {}).get("voices") or [])} if diag else {}
        )
        roster_data = (
            q("select type_attrs->'speakers' from corpus.content_items where item_id=:i", i=item)[
                0
            ][0]
            or []
        )
        roster: list[Any] = roster_data if isinstance(roster_data, list) else []
        for v, (old, _, new, new_role, ep) in voices.items():
            dv_val = dv.get(v)
            if dv_val is None:
                C["diagnostics: voice absent"] += 1
            elif (new and (dv_val.get("resolved_name") != new or not dv_val.get("named"))) or (
                not new and (dv_val.get("named") or dv_val.get("resolved_name") != v)
            ):
                C["diagnostics: voices changed"] += 1
            entry = [e for e in roster if isinstance(e, dict) and v in (e.get("voices") or [])]
            if new and not any(e.get("name") == new for e in entry):
                C["roster: voice moves to the new name's entry"] += 1
            if not new and entry:
                C["roster: voice removed from its entry"] += 1
                if all(x in voices and not voices[x][2] for x in entry[0].get("voices") or []):
                    C["roster: entry dropped (no named voice left)"] += 1
    conn.rollback()

C["cleaned: items with a turn prefix rewritten by label (B)"] = len(B_ITEMS)
C["cleaned: aligned items (C) with a turn prefix rewritten"] = len(C_ITEMS)
C["cleaned: items with a turn prefix rewritten, (C) or (B)"] = len(C_ITEMS | B_ITEMS)
for k_ in sorted(C):
    print(f"{C[k_]:>8}  {k_}")
with open(list_path + ".per_voice.tsv", "w") as f:
    for ep, v, old, new, pv in sorted(PER_VOICE):
        f.write(f"{ep}\t{v}\t{old}\t{new}\t{json.dumps(pv, sort_keys=True)}\n")
with open(list_path + ".routing_moves.tsv", "w") as f:
    f.write("episode\tvoice\tinsight_id\tfrom\tto\ttier\n")
    for move in sorted(MOVES):
        f.write("\t".join(map(str, move)) + "\n")
with open(list_path + ".insight_trades.tsv", "w") as f:
    f.write(
        "episode\tvoice\told_name\tnew_name\tinsight_id\tbefore(type/surfaceable)\tafter\tclass\n"
    )
    for trade in sorted(TRADES):
        f.write("\t".join(map(str, trade)) + "\n")
tc = Counter((trade[5], trade[6], trade[7]) for trade in TRADES)
for trade_key, n in sorted(tc.items()):
    print(f"{n:>8}  insight trade {trade_key[0]} -> {trade_key[1]} ({trade_key[2]})")
with open(list_path + ".cleaned_left.tsv", "w") as f:
    for ep, n in sorted(LEFT.items()):
        f.write(f"{ep}\t{n}\n")
print("problems", len(problems))
for p in problems[:40]:
    print("  ", p)
