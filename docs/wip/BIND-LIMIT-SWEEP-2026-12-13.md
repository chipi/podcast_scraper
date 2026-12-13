# Bind-parameter limit sweep (2026-12-13)

Dated: 2026-12-13T00:23Z

Postgres binds at most 65,535 parameters in one statement. SQLAlchemy's `column.in_(list)` and a
multi-row `insert().values([...])` take one parameter per element (per column, for an insert), so
a list built from a corpus-wide set raises `OperationalError: number of parameters must be between
0 and 65535` once it grows past that. `= ANY(:array)` with one array parameter and `in_(select(...))`
have no such limit.

## Fixed

| Commit | Site | Bound |
| --- | --- | --- |
| `cad335a7a` | `db/graph.py` `carried_by` | every id an enrichment output names (40,764 for `temporal_velocity` on the walk corpus) |
| `c725467fa` | `db/graph.py` `_entity_types` | a walk's last step: `FANOUT` 200 per frontier node, `MAX_BUDGET` 3,000 frontier nodes, so only the entity count (105,811 on the walk corpus) |

Both now ask in chunks of `_CARRIED_CHUNK` (20,000) ids, and each has a test at 70,000 ids that
raised before the fix.

## Below the limit, with the headroom to watch

Live counts on the walk corpus (a prod copy at `corpus_0035`), read-only:

| Site | Size now | Params now | Headroom |
| --- | --- | --- | --- |
| `db/transcript_segments.py:68,69` `raw_segments_of_documents`: two lists in one statement, items and their documents | 4,721 items, 12,932 documents with segments (at most 3 on one item) | at most about 17,650 | about 3.7x prod: **the next site to reach the limit as the corpus grows** |
| item-wide lists, one per statement (`artifacts_from_rows`, `ledger_inputs`, `rows_artifacts`) | 4,721 items | 4,721 | about 13x |
| `db/intents.py:3611` `trending`, every ranked topic before the `limit` cut (no caller in any `src` tree) | 2,144 ranked | 2,144 | about 30x |
| `db/importers/corpus_groupings.py:585,593` canonical-insight import | 150 canonical insights | 150 | large |
| history imports, 4-column multi-row inserts | 932 cluster history rows, 0 canonical-insight history rows | 3,728 | about 17x |
| storyline fingerprints, 4 columns | 234 storylines | 936 | large |

The transcript-segments statement takes one served document per variant, so 12,932 (which may
count superseded documents too) is its worst case: 4,721 + 12,932 = 17,653 parameters, about
35,000 at twice prod, and the limit at about 3.7 times the walk corpus. When the corpus nears
that size, chunk it the same way.

## How the sweep was done

- grep for `.in_(`, `any_(` and `ANY(` in public (184 non-literal sites), Common (35) and Player's
  branch head `bbb0769c` (13), plus multi-row inserts.
- A sonnet subagent traced each site's callers. Every site it marked risky or unsure was checked
  against the code and the live counts above.
- The other sites are literal lists, subqueries, one array parameter, or capped (`MAX_KEYS` 500,
  `MAX_BUDGET`, `MAX_ITEM_SEEDS`, chunk constants of 1,000 and 5,000). That classification is the
  subagent's reading, not re-checked site by site.

## Not covered

- "Twice prod" is the walk corpus's counts doubled, not a measured corpus.
- The walk corpus is at `corpus_0035`. A table filled by a later migration may be larger on prod.
- The `m0079` operations import is bounded by ingestion runs, which were not counted.
- The `ANY` sites assume psycopg sends a Python list as one array parameter. Not run.
- How large a real walk's reached-entity set gets was not measured; `_entity_types` was fixed on
  its structural bound.
