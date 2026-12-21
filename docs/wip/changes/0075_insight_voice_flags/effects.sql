-- 0075 §5 conditions 2 and 4: what the change does to what a listener and the enrichers read,
-- over predict.sql's view (the same rule, predict_view.sql), rolled back. "Shown" approximates
-- graph.insight_shown: grounded and quoted on a served item (supersession and editorial visibility
-- not applied). "Attributed" approximates intents._attribute by routing alone (routing_tag <>
-- connect); its raw-label part (no named quote speaker, a raw one) is not applied.
\i docs/wip/changes/0075_insight_voice_flags/predict_view.sql
\echo no-quote insights shown again (surfaceable false to NULL): what the enrichers would newly read
select count(*) insights, count(distinct item_id) items, count(*) filter (where grounded) grounded,
  count(*) filter (where tier >= 2) tier_2_up, string_agg(distinct coalesce(ty0, '-'), ',') stored_types
from w where sf0 is false and sf1 is null and not quoted;
\echo items whose shown surface-routed insights go from some to none, and from none to some
with per as (
  select item_id,
    count(*) filter (where grounded and quoted and rt0 = 'surface') surf0,
    count(*) filter (where grounded and quoted and rt1 = 'surface') surf1,
    count(*) filter (where grounded and quoted and rt1 = 'connect' and coalesce(ty1, '') <> 'commercial'
      and tier >= 2) fallback1,
    count(*) filter (where grounded and quoted) shown
  from w group by item_id having bool_or(rt0 is distinct from rt1))
select case when surf0 > 0 and surf1 = 0 then 'loses every surface-routed'
            when surf0 = 0 and surf1 > 0 then 'gains its first surface-routed' end what,
  ci.natural_id, left(ci.title, 60) title, surf0, surf1, fallback1, shown
from per join corpus.content_items ci using (item_id)
where (surf0 > 0 and surf1 = 0) or (surf0 = 0 and surf1 > 0) order by 1, 2;
\echo the 649 hidden: how many the fallback still headlines (their item has no attributed insight left)
with per as (
  select item_id, count(*) filter (where grounded and quoted and rt1 <> 'connect') attributed1
  from w group by item_id)
select count(*) hidden, count(*) filter (where p.attributed1 = 0 and coalesce(ty1, '') <> 'commercial'
  and tier >= 2 and grounded and quoted) fallback_headlined
from w join per p using (item_id) where sf0 is null and sf1 is false;
rollback;
