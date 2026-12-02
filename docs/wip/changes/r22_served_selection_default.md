---
id: r22_served_selection_default
class: light
status: open
issue: 2730
touches:
  - src/podcast_scraper/upgrade/corpus_selection.py
  - src/podcast_scraper/upgrade/outcome_hook.py
  - src/podcast_scraper/upgrade/runner.py
  - src/podcast_scraper/upgrade/migrations/m0021_backfill_feed_language.py
  - src/podcast_scraper/upgrade/migrations/m0027_missing_covers_stored.py
  - src/podcast_scraper/upgrade/migrations/m0051_kg_3_0.py
---

# r22 — `select_served_artifacts` holds to the served rule by default; every caller passes the all form

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Plan row 22, PR #2730
(database coordinator, 2026-12-01: the served rule in `discover_metadata_files` and
`select_served_artifacts`, the all form for every migration caller so no measured plan moves).

## 0. Why light

It writes no corpus file and changes no selection any caller makes today.

- `corpus_selection.select_served_artifacts` gains `include_unserved` (default `False`). By
  default a newest-run copy whose metadata `corpus_rows.served_for` does not serve (unusable,
  withheld) is in neither list, as `search.corpus_scope.discover_metadata_files` already does.
- Every existing caller passes `include_unserved=True`, so each selects exactly what it selected
  before:
  - the migrations m0021, m0027, m0051;
  - `upgrade/outcome_hook.py` and `upgrade/runner.py`;
  - `corpus_language_audit.py` (it must see the unusable episodes it marks);
  - `quality/scoreboard.py`.
- The scoreboard stays on the all form on purpose. Moving it to the served default would move
  gating scoreboard numbers, which makes a change full (README "Full or light", rule 2). That is a
  separate decision, put to the database coordinator.
- The test `test_the_default_selection_leaves_out_what_is_not_served_and_the_all_form_keeps_it`
  holds the default and the all form.
- The existing membership tests (`test_migrations_honour_corpus_membership.py`,
  `test_upgrade_rerun.py`, `test_mixed_corpus_guards.py`) hold the all form unchanged.
- The 0055 and 0063 outcome digests cover these modules and are re-measured on this head by the
  database coordinator's re-gates.
