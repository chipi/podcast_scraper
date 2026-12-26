-- 0073: do the reviewed names and the 0057 placed names have person entities? Read only.
begin read only;
select n, (select entity_id from corpus.entities where natural_id = n) from (values
  ('person:david-clark'), ('person:chris-odinet'), ('person:william-dalrymple')) v(n);
select natural_id, entity_id from corpus.entities where natural_id ~ '^person:(david-clark|chris-odinet|chris-orenay)';
rollback;
