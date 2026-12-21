-- On the chain clone: which migrations' receipts touch the evidence or segments of the three items
-- the dump has in classes a/b and the clone does not, by the item_id in each receipt's before/after.
set default_transaction_read_only = on;

with items as (
    select item_id, natural_id from corpus.content_items
    where natural_id in ('1_2766053', '4388d737-726c-412f-8545-13c2c66188ca',
                         '4791b7dd-b149-47de-9adf-b12621a29677')
)
select m.natural_id as migration, r.target_table, i.natural_id as item, count(*) as receipts
from corpus.migration_receipts r
join corpus.corpus_migrations m on m.migration_id = r.migration_id
join items i on (r.before ->> 'item_id')::bigint = i.item_id
          or (r.after ->> 'item_id')::bigint = i.item_id
where r.target_table in ('evidence', 'segments')
group by 1, 2, 3 order by 3, 1, 2;
