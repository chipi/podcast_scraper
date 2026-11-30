# KG files in prod's shape

Six KG 3.0 files copied unchanged from snapshot-prod-20261129 (the gate-0055 extract), for
`tests/integration/db/test_artifacts_from_rows.py`: the app-validation corpus's KG files predate the
writer's shape (no Source node, no `HAS_ITEM`, no edge `properties`), so a KG rebuilt from rows is
compared with these as JSON.

| File | Item (`item_id`) | Covers |
| --- | --- | --- |
| `plain.kg.json` | `47342fe8-1d49-413c-a43f-5c21a018c6e2` (simplecast feed, "Bose-Einstein Condensate") | a podcast episode with people `CONTRIBUTES_TO` its source |
| `org_contributes.kg.json` | `Buzzsprout-19591569` (buzzsprout feed, "Ep 78") | an Organization `CONTRIBUTES_TO` the source (28 such edges in the snapshot) |
| `host_and_guest.kg.json` | `1_2766044` (meldingcloud feed, "From chaos to order") | a person `CONTRIBUTES_TO` the source twice, as host and as guest (7 items) |
| `role_differs.kg.json` | `6a0f600080978431dab7fe13` (acast feed, "The oil reserves dwindle") | an edge's `role` that is not its Person node's own (151 edges) |
| `name_differs.kg.json` | `244dd792-6508-11f1-9de8-43219ea6ca13` (wsj feed, "How Beef Got So Expensive") | a node whose `name` differs from its `label` (25 in podcast_test_drill0059c), and a `published_at` with no offset |
| `news_byline.kg.json` | `item:news_article:f084bc38ca7146ab9c45` (nature.com, "Postcards from your graves") | a news byline Person and a publisher Organization, each with a name and no label or role (749 and 720 nodes in podcast_test_drill0059c) |

Picked as the smallest file of each case by a scan of every KG 3.0 file in that snapshot,
2026-11-30.
