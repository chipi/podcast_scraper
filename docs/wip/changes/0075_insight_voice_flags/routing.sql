-- 0075: insights whose routing_tag or salience differ from Common _apply_route_and_tag over their
-- stored tier, grounded and surfaceable (m0072.route_and_tag restated: shown = surfaceable is not
-- false; tier <= 0 drop; shown and tier >= 2 surface; else connect; salience = min(1, tier/3*0.7 +
-- 0.2 if grounded + 0.1 if shown), 4 places), and the same after the rule's new surfaceable.
-- Served podcast insights with a tier. Read only.
begin read only;
with ins as (
  select i.*, (i.surfaceable is distinct from false) shown
  from corpus.insights i join corpus.content_items ci on ci.item_id = i.item_id and ci.served = 1
    and ci.content_type = 'podcast_episode' where i.tier is not null),
r as (
  select insight_id, routing_tag, salience,
    case when tier <= 0 then 'drop' when shown and tier >= 2 then 'surface' else 'connect' end tag1,
    round(least(1.0, (tier / 3.0) * 0.7 + (case when grounded then 0.2 else 0 end)
      + (case when shown then 0.1 else 0 end))::numeric, 4) sal1
  from ins)
select count(*) with_tier,
  count(*) filter (where routing_tag is distinct from tag1) routing_differs,
  count(*) filter (where round(salience::numeric, 4) is distinct from sal1) salience_differs
from r;
rollback;
