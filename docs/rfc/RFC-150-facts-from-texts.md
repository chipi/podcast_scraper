# RFC-150: Facts from texts, first version

- **Status**: Withdrawn on 2026-12-31. Its code, tables and page were removed
- **Date**: 2026-12-30
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (cost, which texts may leave the network, the page); database (three tables and
  their migration); public (the job and the code)
- **Related ADRs**:
  - [ADR-104](../adr/ADR-104-enrichment-layer-boundary-vs-kg-direct.md),
    [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md),
    [ADR-178](../adr/ADR-178-ontology-v3-in-two-halves.md),
    [ADR-179](../adr/ADR-179-article-text-extracted-never-served.md)
- **Related RFCs**:
  - [RFC-148](RFC-148-typed-things-and-stored-links.md): stores links and what states them. This RFC takes the
    place of one of its tables that is not built, `link_quotes`
  - [RFC-149](RFC-149-knowledge-packs-and-answer-keys.md): the definition of `needs`, and the runs that chose
    the method

## Withdrawn, and what was learnt

A model that reads talk and finds statements in it does not produce facts. By
[the ontology design](../architecture/corpus/ontology-design.md), a fact is asserted by an authoritative source;
news and podcasts give mentions. The job, its three tables, its command and its page are removed. What follows is
kept as the record of what was tried and measured:

- An open "find what needs what" on podcast talk was right 3 times in 10 with a local model, and needed paid models
  to pass 8 in 10.
- Of the statements kept, almost none named two entities that the platform knew: reading without identity gives
  sentences, not relationships.
- Two things worked and are kept for reading authoritative documents: the quote is checked by code, word for word
  at its place; and a closed question about two named entities, asked in several orders, where only one answer
  counts.

## Abstract

- **What:** a job that reads a talk's transcript and stores its facts: who uses or needs what, with the
  sentence. And one page where a person reads them and marks each right or wrong.
- **Why:** RFC-149 found a method whose kept facts are right in 77 of 84 cases on speech. It exists as scripts.
- **How:** one strong model finds, a model of another family checks each fact, code checks each quote. A fact
  belongs to its item and keeps the names the speaker used.
- **What it does not do yet:** put these facts in the graph. A sample says that the names do not meet the
  corpus's things (below).

## Problem statement

1. **The method has no home.** Its steps, versions, cost and failures are nobody's job.
2. **The finder costs money and sends the text to an outside provider.** Neither may happen by default.
3. **A person cannot say "wrong"** anywhere but in a chat.
4. **RFC-148 stores a statement only beside a link between two known things.** Speech rarely names two.

**What was measured on point 4.** Twelve of the 84 kept facts were drawn at random and their 24 names looked up
in the production corpus, on 2026-12-30:

| | Of 24 names |
| --- | --- |
| The same name exists | 2: "nuclear submarines", a topic, and "Vikings", an organisation, which may be another thing |
| Only a similar name is offered | 14, some right ("the UK": Britain), some wrong ("databases": the organisation DBS) |
| Nothing | 8 |

**No fact of the twelve had both names.** With exact names nearly no fact would become a link, and with similar
names wrong ones would. It is a small sample, but far from the point where it would matter.

**Use cases of this version:**

1. The operator opens one page, reads new facts with their sentences, and marks them.
2. An admin sees, on an episode, what was said to need what, each with its moment in the audio.

## Goals

| # | Goal | Accepted when |
| --- | --- | --- |
| G1 | The job does what the test did | the gates of "Testing" are met, through the providers' interfaces and not by hand |
| G2 | Nothing runs, costs or leaves the network unless switched on | a corpus with the defaults makes no call and writes no row |
| G3 | A fact is never shown without its words | every served fact's quote is in the served document, word for word, also after a transcript is cleaned again |
| G0 | It works without paid models (operator, 2026-12-30) | the method that a corpus runs by default uses only models on the operator's own machines, and meets the marks with them. A paid model may measure it on a small sample, and is never what makes it work |
| G4 | A person's word lasts | a fact marked wrong stays hidden when the item is read again and says the same |

## Non-goals

- **No links, no graph, no page of a thing.** Section 7 says what must be true first.
- **No other link than `needs`,** no `impact` and no `replaceable`: no run on speech has measured them.
- **Only talk, only English.** Filings, news and other languages come with their own methods.
- **Not shown to listeners.** Studio, for an admin.
- **No change to insights, topics or the KG** of an item.

## Design

### 1. The method

A method is a guide, two models and their settings, named and versioned in code. A change makes a new version,
which passes its gate before it writes to a served corpus.

**`speech-1` is what was measured, unchanged:**

1. **Cut** the served document into passages of about 170 words, at sentence ends, each with its place.
2. **Find.** Claude Sonnet 5.6 gets the guide and the passages, and returns A, B and a quote of at most 45 words.
3. **Check the quote** by code: word for word in its passage. If not, the fact is dropped and counted.
4. **Check the fact.** DeepSeek 4.1 Flash gets the passage and the claim, and answers right or wrong.

**One question is added: when.** The operator asked for it on reading the results: "needed" is not "needs".
After the check, the checker is asked about each kept fact whether the sentence says it as so `now`, as so in the
`past`, or as `ended`. Steps 1 to 4 do not change, so their measurement stands. The answer has its own mark, and
until it is met the page shows "when not known".

**The pipeline's own model.** A method's endpoint `configured` is the model that the pipeline's settings name for
summaries (`summary_provider: vllm`, its address and its model), read from the file that `facts read --config`
names. Other providers are not asked yet.

**A method that proposes** (`proposes: true`) stores what its checker kept with the verdict `unsure`. The page lists
those with what nobody has decided, and only a person's "right" shows one. That word is on the words the person saw:
when the item is read again and other words are proposed for the same two names, they are new again. A "wrong" holds
over every reading, as every word on a checked fact does.

What such a method read is stored under its name and the model's (`local-1@<model>`), so another model under the same
settings reads the items again. An item whose answers cannot be read is not marked as read and is tried at every run.

### 2. The job

A data job (`DataJob`, with `writes_corpus`), on a schedule, like the others. A failure or a slow provider never
holds an episode back.

- **What it reads:** items of the listed sources that have no reading by this method version of the document's
  present body, newest first, up to a number of items and an amount of money for each run.
- **What it may repeat:** a slot runs again after a failure. An item already read is skipped, so nothing is paid
  twice but the item in hand.
- **Two at once:** a lease on the job's name (`job_leases`), so two runs never pay for one item.
- **The write** is one transaction for each item. It locks the document's row and compares the hash of the body
  with the one that was read. If it differs, the reading is given up and the item waits for the next run.
- **What it reports,** by item and in sum: passages, facts found, dropped by the quote, refused by the checker,
  kept, tokens and money.

**The budget needs new work.** `RunBudget` counts for one process and the jobs worker does not set it up today.
The job sets its own, checks it before each request, and stops clean when it is reached.

### 3. Storage

Two tables for facts. RFC-148's `link_quotes` is not built.

**`item_readings`**: one row for a document read by a method. It makes "read, and nothing found" different from
"not read".

| Column | Meaning |
| --- | --- |
| `reading_id` | key |
| `item_id`, `document_id` | what was read; gone with the document, by cascade |
| `body_sha256` | the body that was read |
| `method` | name and version |
| `read_at`, `counts` | when, and the counts of section 2 |

**`item_facts`**: one row for a fact.

| Column | Meaning |
| --- | --- |
| `fact_id` | key |
| `reading_id` | gone with its reading, by cascade |
| `item_id`, `document_id`, the place | the evidence contract of ADR-178, with the same checks as `evidence` |
| `quote` | the words, verbatim |
| `type` | `needs`, by a check |
| `from_text`, `to_text` | A and B as the finder named them |
| `held` | `now`, `past`, `ended`, or null when not known |
| `verdict` | `right` or `wrong`, by the checker. Wrong ones are kept for the counts and are not served |

- **A transcript that is cleaned again** replaces the body in the same document row. So both tables join the list
  of rows cut from a body (`_CUT_FROM_BODY` in `db/corpus_writer.py`), and the item's writer deletes them in
  that transaction. The item is then read again.
- **A new method version** writes its reading and deletes the older one in one transaction.
- **The speaker** is read from the segments the quote stands in. When a quote crosses two speakers, both show.
- **The day** is the item's date. "Now" means that day, and the page shows it.

### 4. What a person decides

**`fact_decisions`**, a third table, in the shape of RFC-148's `link_decisions`: `wrong` hides a fact, `right`
shows it even if the checker refused it. A name is required, a reason may be given, and a decision is withdrawn,
never deleted.

It names the fact by its item, its type and the two names, normalised for case, spaces and a leading article.
It does not use the quote: a second reading may choose other words of the same sentence. So a decision covers
every sentence of that item that says the same of the same two names, and the page says so. When the finder
names a thing differently the next time, the decision does not hold, and the fact shows as new. The report
counts decisions that found no fact.

### 5. What is served

One reader, for an admin: the facts of an item, and all facts by date. A fact is served when its item is visible
to the viewer, its document is the served one, and either a person's word is `right`, or the checker's is and no
person's is `wrong`. Where the text of an item's content type may not be shown (ADR-179), its items are not read
at all in this version.

### 6. The page

In Studio, "Facts": a catalogue (operator, 2026-12-30). One short line a fact, from talk and from datasets whose links
carry their words; filters by origin and by what a person said. Judging is an extra inside an opened fact, not the
purpose of the page. A dataset's fact opens its connections on the graph, along links that carry a proof.

- Opened, a fact shows its quote within the text around it, the speaker, the item with its date and the moment.
- **Right** and **wrong** inside it, with undo.
- Not built: a link that plays that moment, and the last run's report on top.

It is the second view of the page of [RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md), and the first part of
the facts page of RFC-148, section 9.

### 7. What must be true before facts become links

This version measures it, since the names are stored:

1. **Enough names meet.** The report counts, for each run, the names that equal a thing of the corpus. Links are
   worth an RFC when both names of at least 20 in 100 facts can be matched, by whatever method, with at most 5 in
   100 of the matches wrong on an answer key.
2. **The rules of RFC-148 hold:** no row of an item points at a thing that a dataset states; and only a fact that
   may be served states a link, or a refused one would keep its link alive.

## Which texts may leave the network

**Off by default.** Three settings, all needed: the method, a budget for each run, and the list of sources. A
source that is not listed is not read. **Before the first source is listed, the operator decides:**

1. **The providers' terms:** how long each keeps what it is sent, and whether it trains on it. The finder and the
   checker both receive the passages.
2. **By which account.** The tests reached DeepSeek, Qwen and GLM through a subscription at a cloud provider whose
   [usage policy](https://www.alibabacloud.com/help/en/model-studio/token-plan-permissions-and-usage), read on
   2026-12-30, allows interactive use in tools only: no scripts, no application backends, no batch calls. So the
   job may not use it. It needs an account paid by use, or an endpoint of our own.
3. **Persons.** A transcript names people and holds what they said.
4. **Our own logs.** The gateway and the tracing may keep each prompt, and with it the transcript.

The tests sent 20 episodes to these providers with the operator's yes. That yes covered the tests.

## Cost

Measured on 2026-12-30, at list prices, on ten episodes of 6,500 words on average:

| | One such episode | 1,000 |
| --- | --- | --- |
| `speech-2`: Haiku finds, Sonnet checks | $0.07 | $68 |
| Haiku for both, below the mark | $0.03 | $26 |
| Sonnet finds, Haiku checks | $0.11 | $110 |

An hour of talk is about 10,000 words and costs half as much again. The provider's batch interface takes half of
the price; the platform has no client for it, so this version calls at once. Each new method version pays again for
what it reads again.

## Failures

| What | Then |
| --- | --- |
| The finder's answer cannot be read | asked once more, then the item waits for the next run and is counted |
| The checker is down | nothing of the item is written: an unchecked fact is not a fact |
| The body changed while it was read | the hash differs and the reading is given up |
| The budget is reached | the item in hand is dropped, the rest waits |
| The provider answers with another model | refused: the model is part of the method |

## Alternatives considered

1. **A step in the episode pipeline.** Rejected: it ties the nightly to one more provider.
2. **An enricher.** Rejected: its outputs are files of scores (ADR-104), and a person's decisions need rows.
3. **Links from the start,** as in this RFC's first draft. Put off: no fact of twelve would have made one.
4. **A new thing for every unknown name.** Rejected: about 15 an episode, few of which would ever meet another.
5. **The local model as finder, with its own check and then Haiku's.** On a sample, 37 of 42 kept facts were right;
   weighted for the wrong facts that the sample left out, about 79 in 100. It is the candidate for a cheap start, at
   about $9 for 1,000 podcasts, and needs a method with two checkers. Not built.
6. **The local model as finder, checked by DeepSeek only.** With the same checker 47 of 77 were right, against 77 of 84. It costs nothing
   and keeps the text at home, so it is tried again when a better one is there.
7. **Three finders that agree.** On speech they kept 13 of about 177 right facts.
8. **Qwen 4 Max as finder.** It passed with 88 right of 105 kept, against 77 of 84, and finds more. It is the
   second choice, through an account whose terms allow a job.
9. **Claude Haiku 5.5 as finder,** at a twentieth of the price. Not tried. It is worth a test before a large run.

## Testing

**Gate A, the plumbing, without a paid call.** A replay of the last run's recorded answers through the job's code
keeps exactly the 84 facts that the run kept of the first finder's 103. **Met on 2026-12-30.**

**Gate B, one episode by the interface.** In the tests the finder read about 200 passages in a session. One
episode shows that one request does as well, and gives the true tokens and price.

**Run on 2026-12-30, and not met.** One new episode of 11,656 words, five passages a request, no thinking asked
for. Two checkers, both Claude Sonnet in a session, had to agree; they refused all five false facts.

| Finder | Price | Facts | Right by both |
| --- | --- | --- | --- |
| Claude Haiku 5.5 | $0.009 | 11 | 5 |
| Claude Sonnet 5.5 | $0.097 | 11 | 5 |
| Claude Sonnet in a session, as in the earlier runs | | 12 | 9 |

With 25 passages a request they found 4 and 8. So the earlier marks do not pass over to the interface by
themselves. One episode with few facts decides nothing between the first two, so a second run followed.

**The ten episodes of RFC-149's third run, through the interface, 2026-12-30.** Five passages a request. "Careful"
is the highest effort but one and a note to go through every sentence. A fact that a panel had judged before kept
that verdict; for the other 94 two blind readers had to agree. They refused all 15 false facts.

| Finder | Facts | Right | Checker | Kept | Right of the kept | Price of 65,000 words |
| --- | --- | --- | --- | --- | --- | --- |
| Haiku 5.5, careful | 137 | 96 (70%) | Sonnet 5.5 | 99 | **88 (89%)** | $0.68 |
| Haiku 5.5, careful | 137 | 96 (70%) | Haiku 5.5 | 112 | 86 (77%) | $0.26 |
| Sonnet 5.5, careful | 82 | 73 (89%) | Haiku 5.5 | 69 | 65 (94%) | $1.10 |
| Haiku 5.5 | 115 | 76 (66%) | Haiku 5.5 | 91 | 65 (71%) | $0.11 |

**None of these rows is the method to run at scale:** each needs a paid model (G0). They show what a good answer looks
like, and are the yardstick for a local method. None of them is shipped.

**The shipped method, `local-1`, asks only the pipeline's own model** (in production the DGX's, Qwen3 30B), for
nothing. That model finds a fact in most passages and says yes too easily, so `local-1` checks in the way that
suits it and **only proposes**:

1. **Find,** one passage a request.
2. **Check step by step:** what the words say, whether each of the two is a thing, the link, its direction, and
   whether it is a fact.
3. **Ask what the second is to the first,** as one of eight things it could be, three times with the eight in
   another order. Only "uses or needs", all three times, keeps the fact.
4. What is kept is stored as `unsure`. **Nothing of it is shown until a person says that it is right.**

Measured on 2026-12-31, on the ten episodes used before and so not as a gate: of 52 right facts the two checks kept
37, and of 142 wrong ones they removed 101. With right and wrong in the share the finder gives, about 3 in 10 of what
is kept is right. Asking for the role alone kept 155 of 340 with 37 right; asked of a company's yearly report about
one named supplier, the same question was right 23 times in 26. It is the open talk that this model cannot judge.
A first run on three episodes of a security podcast took 71 seconds and proposed 6 facts of 17 found.

So the free method saves a person most of the reading and decides nothing. A stronger local model, or one trained
on the facts people confirm, takes its place under a new name when it passes the mark.

**The best of the paid rows is the first, called `speech-2` here:** a cheap finder that misses less, and a stronger checker. It keeps
more right facts than any pair before it, needs one provider, and passes the mark. Two weak points: the finder and
the checker are of one family, and so were the two readers; and the episodes had been used before. Gate C decides,
on fresh episodes and with judges of other families.

**Gate C, ten fresh episodes,** none seen in any run, through the job:

- judged blind by three models of families that neither find nor check, with false facts mixed in; two of three
  decide;
- the mark is set now: 80 in 100 kept facts right, and at most 5 in 100 of the false ones accepted;
- `held` right in 90 of 100, by the same judges;
- a person reads ten.

The passages of the earlier runs are spent (RFC-149): they test code, not the method.

**In code:** a fake finder and checker for every row of "Failures"; a transcript cleaned again; a second method
version; decisions that hold over a second reading; a corpus with the settings off; and what a viewer who is not
an admin gets.

## Rollout

1. The job writing files only: gates A and B.
2. The three tables, reviewed by Database, the writer and the page, on a development corpus.
3. Gate C.
4. One show on production, with the operator's go. Then more.

**Going back:** switch the method off, and delete its readings by method: the facts go with them. No other table
depends on them.

## Open questions

1. **Which sources, and are the providers' terms acceptable?** The operator's.
2. **Through which account do the finder and the checker run?** The subscription of the tests may not be used.

## Not covered

Links and the graph; names that differ in spelling; filings, news, other languages; conclusions from two facts;
and how many facts the finder misses: RFC-149 knows only what two finders found.
