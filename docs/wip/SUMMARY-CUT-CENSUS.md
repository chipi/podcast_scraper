# Summaries cut by the reply sanitiser: census (b), 2026-12-10

**To fix from stored replies: 50 rows.** 24 podcast episodes (cut bullets), 16 news articles (cut
summary string) and 10 news articles (raw JSON shown as the summary).

Batch 3 item 9, finding 3, revised. Operator's decisions D1 and D2 (2026-12-10, via the database
session): Langfuse's stored summarization replies count as stored evidence, and census (b)
measures every one of them.

## Cause and fix

`sanitize_summary` ran `POST_SUMMARY_SANITIZATION_PATTERNS` over the model's raw reply before
parsing it. `\bTranscript\b[^.]*\.?`, matched with IGNORECASE, deleted from each "transcript" to
the next period, and the same shape applied to "Newsletter", "Read more", "More from",
"Advertisement", "Subscribe to" and "Sign up for". In a JSON reply that period is inside the same
bullet string, so the JSON still parsed and the bullet was stored cut. In some replies it deleted
a string's closing quote, and the reply did not parse at all.

Fixed in 335212d0b (batch-3/public): the reply is parsed as it came, and a bullet goes only when
it is page furniture as a whole. Tests: `tests/unit/podcast_scraper/workflow/test_summary_reply_keeps_its_words.py`.

## Method

- **Pull.** Read-only GETs on Langfuse `podcast-prod` fetched every `summarization` generation:
  3,935 generations; 3,620 items by their latest reply; 3 generations with no item trace. The
  oldest is 2026-10-15T17:59Z.
- **Two paths.** Each latest reply ran through the old path (code at bbafb89c0: sanitise, then
  parse) and the new one (335212d0b: `parse_summary_reply`).
- **Result.** The fix changes 101 items: 91 get words back with the same bullet count, and 10
  that did not parse now parse. None newly fails.
- **Rows.** A read-only prod read (corpus_ro, operator's go, 2026-12-10) compared each row with
  both paths.
- **Not found.** 14 latest replies do not parse even unsanitised. They are batch 3 item 30, not
  counted here.

## Podcast episodes: 25 in the census

Podcast rows store the bullets (`summary_bullets`), and `summary_text` and `summary_short` are
bullet 0 + " " + bullet 1. Prod's read: 24 rows hold the old path's cut bullets, and 1 already
holds the whole ones (`https://iono.fm/e/1735760`, BizNews Radio).

| show | cut rows |
| --- | --- |
| BizNews Radio | 7 |
| The Business of Africa | 2 |
| The Daily | 2 |
| The Rest Is Science | 2 |
| Azeem Azhar's Exponential View | 1 |
| BRAVE Southeast Asia (English) | 1 |
| Capitalisn't | 1 |
| Complex Systems with Patrick McKenzie (patio11) | 1 |
| Empire: World History | 1 |
| Explaining Brazil | 1 |
| In Moscow's Shadows | 1 (item 886) |
| Odd Lots | 1 |
| Sinica Podcast | 1 |
| The a16z Show | 1 |
| Unhedged | 1 |
| **total** | **24** |

## News articles: 76 in the census

A news row keeps no bullets. It stores one string, bullet 0 + " " + bullet 1, under
`type_attrs.summary` (`news/document.py` `_summary_text`). So only 26 of the 76 can differ: 16
where a cut fell in the first two bullets, and 10 whose reply did not parse on the old path. The
other 50 rows show nothing of the cut.

Prod's read of the 26 (corpus_ro, read-only, operator's go, 2026-12-10T22:47Z): all are served 1
and `serveable: summary`, so readers see them.

- 16 rows hold the old path's cut string, their length exactly the old path's.
- 10 rows hold the raw reply as their summary: the broken JSON, 161 to 1,466 characters, opening
  `{"title": ...`. These are the replies that did not parse. With no bullets, `_summary_text`
  falls back to the raw text. All 10 are about the fake Macron-Burnham call, and their stored
  text shows the same cuts inside the JSON (`"title": "Fake ",`).

| publisher | cut string | raw JSON shown |
| --- | --- | --- |
| BBC | 3 | 1 |
| The Verge | 3 | 0 |
| STAT | 2 | 0 |
| TechCabal | 2 | 0 |
| Meduza | 1 | 9 |
| Ars Technica | 1 | 0 |
| lapcatsoftware.com | 1 | 0 |
| MIT Technology Review | 1 | 0 |
| The Conversation | 1 | 0 |
| The Diplomat | 1 | 0 |
| **total** | **16** | **10** |

## Items with no stored reply

Prod has 3,828 podcast episodes and 2,837 news articles. Langfuse holds a latest reply for 1,261
podcast episodes and 2,359 news articles. That leaves 2,567 podcast episodes and 478 news
articles with no stored reply, if each trace name is its item's natural id; it is for all 101
census items.

For those items the evidence missing is the model's reply. They may hold cut bullets that cannot
be rebuilt from stored evidence. Per the operator's rule they stop here: counted, not fixed. The
rows census (a) (`summary_census2.sql`) could flag the ones whose cut left a fragment bullet; it
has not been run on prod.

## Not covered

- Replies before 2026-10-15, and any item summarised outside the prod gateway.
- The 14 replies that do not parse even unsanitised (item 30).
- Whether an item's later re-summary, outside Langfuse, replaced its row. Prod's read shows 1 of
  25 podcast rows already whole, and its cause is not known.
- The search index rows built from the cut bullets. The rows migration's record must cover them.
