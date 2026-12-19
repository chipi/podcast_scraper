# Turn prefix where a segment's label differs from the last printed name (rung 1, 2026-12-19)

Database's ruling, 2026-12-19: fix at read time, on #2791's replacement list; no rows change.
Measured on rhx (prod 2026-12-18 data, after 0073 and 0076): 96 of 3,958 served podcast items,
14,293 segments opening with no printed name sit in the joined text under another voice's name.

Rule (`document_cut.show_turns`, split into segments then substituted): a segment's own
`<label>:` at a line start is respelled as its speaker is shown (#2791); where its shown name (else
its label) differs from the name last printed above it, a turn prefix `<name>:` and a space goes before it (a segment that
opens mid-line starts a new line first). The first labelled segment, an empty or unlabelled one,
and a diarization `SPEAKER_nn:` prefix add none.

Surfaces that read the joined text (file:line at this commit):

| Surface | Where | Path |
| --- | --- | --- |
| Plain-tab `.txt` (`shown=1`) | `server/rows_transcript_files.py` `rows_text_file` -> `db/transcript_segments.py` `shown_body` | `show_turns` |
| Transcript search hit text | `db/intents.py` `chunks_by_natural_ids` -> `_shown_slice` | `show_turns` |
| Search hit, English render of a source-layer hit | `db/intents.py` `english_passages` | `show_turns` |
| Viewer body | `web/workbench/src/utils/transcriptViewerModel.ts` `turnBreaks` (segment entries) | already inserts at a label change |
| Stored `.txt` (default, viewer's fetch) | `rows_text_file` -> `joined_body` | stored by design: quote offsets |
| Query-word test only | `intents.english_bodies` | not displayed |

Tests: `tests/unit/podcast_scraper/db/test_turn_prefix_where_label_changes.py`.
