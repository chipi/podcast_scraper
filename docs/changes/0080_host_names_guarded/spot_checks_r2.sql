-- 0080 Revision 2's step-8 spot checks for the cleaned variant's left prefixes (third step-5 read,
-- condition 5; database 2026-12-14). Read-only. Each row is one check: `ok` must be true on the
-- measuring copy after the apply, and is true on c_mv_b before it (nothing to rewrite there).
--   1640 seq 40: 'Kevin Roose', left (ruling ii: the unguarded pair is SPEAKER_02's turn);
--   277 seq 134: 'Dominic Sandbrook', and 277 seq 136: 'Tom Holland', left (ratio 1.00, margin
--   +0.00, below the swap guard).
with want(item_id, seq, label) as (
  values (1640, 40, 'Kevin Roose'), (277, 134, 'Dominic Sandbrook'), (277, 136, 'Tom Holland')
)
select w.item_id, w.seq, w.label,
       left(s.text, 40) as text_head,
       s.text ~ ('(^|\n)' || w.label || ':') as ok
from want w
join corpus.documents d
  on d.item_id = w.item_id and d.kind = 'transcript' and d.variant = 'cleaned'
 and d.supersedes_id is null
join corpus.segments s on s.document_id = d.document_id and s.seq = w.seq
order by w.item_id, w.seq;
