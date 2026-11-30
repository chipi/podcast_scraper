# Podcasting 2.0 and video: the plan on `feat/podcasting-2-0` (2026-11-30)

Design: [RFC-136](../rfc/RFC-136-podcasting-2-0-tags.md); video: Player PRD-049. Branch
`feat/podcasting-2-0` in public, Common, Player and Studio, cut from `feat/corpus-database-release`.
E06 rules (database, 2026-11-30): no prod action until E06 is done; one PR per deliverable, pushed
once; no PR against `feat/corpus-database-release`. Whether this joins E06 is the operator's call.

## Done

- Step 1, capture (4197d3582): `rss/podcast_ns.py`, metadata and row keys, Workbench/Studio panel.
- 0063, the backfill (eb9100a95): migration and tests; change record steps 1 to 6.

## To do, at the end

- **Register 0063** (`upgrade/registry.py`) and its CLI (`--feed-snapshot`, `upgrade feed-snapshot`
  in `upgrade/cli_handlers.py`), once the operator decides whether this ships with E06 or later.
  The change gate holds both files while 0055's record is open (record 0063, section 6).
- 0063 steps 7 to 11: gate on a restored prod snapshot on X3 (the operator's go), the verdict
  read, the operator's review, prod's plan after E06, the run, the re-measure. The feed copy is
  made again and the prediction restated before the prod run.

## Next items

1. Alternate files in the episode API (RFC-136 §4.1 data half; PRD-049 FR1): each episode's
   alternates (type, URL, bitrate, height, title, length, file or stream) and a has-video flag,
   from `content_items.type_attrs.podcast_ns`. No screen changes.
2. Screens that use them (smaller audio for downloads, the Video mark): scoped with the operator
   first, since they change the UI.

## Rule for every Player screen change (the operator, 2026-11-30)

The Player is web, iOS and Android. A screen change is built and checked on all three, with a
screenshot of each sent to the operator for early feedback, before it counts as done. Workbench and
Studio views only need to work and be decent; their polish is a separate pass.
