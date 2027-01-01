# RFC-149: Knowledge packs, their sources and their answer keys

- **Status**: Implemented. Closed by [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md), which records its decisions (operator, 2027-01-01); ADR-191 itself is Proposed.
- **Date**: 2026-12-30
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (decides the words, the pass marks and each pack); database (reads any
  new table: none is proposed); public (the code)
- **Related ADRs**:
  - [ADR-156](../adr/ADR-156-topics-come-only-from-the-extractor.md),
    [ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md)
- **Related RFCs**:
  - [RFC-148](RFC-148-typed-things-and-stored-links.md): stores and serves things, links and their proof;
    this RFC says how they are chosen, found and measured
  - [RFC-141](RFC-141-non-text-content-types.md): datasets, their licence and what may be shown
  - [RFC-146](RFC-146-identity-from-several-feeders.md): when two names are one thing

## Abstract

- **What:** one repeatable way to add an area of knowledge to the platform (a **pack**), to choose where
  its facts come from, and to measure how good they are.
- **Why:** RFC-148 can store any link between any two things. It does not say which to collect, from where,
  or how anyone would know that they are right. Without a common method each product invents its own.
- **How:** a generic set of links that every pack shares; a manifest that names what a pack is made of; an
  order of sources; and an answer key per way of finding links, with pass marks set before the run.

**Built so far:** the two base links are declared (`knowledge_types.py`), and Studio's panel shows a fact with
the words it rests on, their document and date, and who checked it. A kind that a pack declares gets a colour
of its own. Nothing else of this RFC is built: no manifest, no finder in the pipeline. The security vocabulary and its ten datasets (RFC-148) have the shape
of a pack without a manifest or an answer key.

## Terms

| Word | Meaning |
| --- | --- |
| **Fact** | on screen, one link between two things, or "these two names are one thing", with everything said about it. It means "this source says so", never "this is true" |
| **Proof** | what a fact rests on: the sentence and its document, or the dataset and its release |
| **Pack** | an area of knowledge that can be added and removed: its words, sources, ways of finding links and answer keys |
| **Use case** | a question a product or a view asks. It reads from any number of packs and stores nothing |
| **Answer key** | passages with labels agreed beforehand, to measure one way of finding links. It is not in the corpus and says nothing about the world |

A pack was first called a slice. In the code a slice is a piece of the graph (`graph-slice/1`), so the word
is taken.

## Problem statement

1. **Two layers were mixed.** The first definition of depending on a thing left out a company's staff, customers
   and brand, because one product had no use for them. Another product would.
2. **The definitions were not clear enough to label.** Thirty passages from annual reports, four AI readers.
   Three of them, of one model family, differed from each other on 1 to 5 passages, and from the fourth on 8
   to 10. Seven of the 11 disputed passages turned on what may be depended on. A person who is not a
   specialist found the labelling hard, because the guide was written in the words of the design.
3. **Finding links with a model fails in ways a single score hides.** The label can be wrong, the quote can be
   missing from the text, or it can be there and not support the label. Early trials showed all three, and
   that picking from a list of known things is steadier than naming freely.
4. **No published answer key fits.** A search on 2026-12-29 found no public data, labelled by people, that
   separates depending on a thing from using it.

**Use cases:**

1. **Security:** which products have this weakness, and who attacks it?
2. **Investing:** which companies are hit if this factory stops?
3. **Health, energy, transport and others:** their own questions over the same links.

## Goals

| # | Goal | Accepted when |
| --- | --- | --- |
| G1 | One set of base links serves every pack | the same definitions pass their test on passages from at least six areas |
| G2 | A pack can be added and removed as one | removing it leaves no undeclared type, and nothing of it is served |
| G3 | Quality is measured before anything is shown | no way of finding links writes to a served corpus without a passed answer key on record |
| G4 | A source is chosen by the same questions each time | every dataset and document source of a pack has a filled-in source record |
| G5 | A person who is no specialist can settle a dispute | the question they get is one sentence, about one passage, with yes, no and "can't tell" |

## Non-goals

- **No new state for how true a fact is.** See "Three questions, not one scale".
- **No storage or serving rules:** they are RFC-148's, with the page for facts (its section 9).
- **No inferred links,** and no rule that walks a chain.
- **No choice of the next pack.** That is a plan, not a design.

## Design

### 1. The base is generic, a use case selects

Decided by the operator, 2026-12-30.

- The base stores what a source states, between any kinds of things.
- A use case chooses kinds, links and questions when it reads. It never narrows a definition: what one
  product does not need, another may.
- What one product needs becomes a kind, declared by its pack, not an exception in a base link.

### 2. The base links

The test is about two things, A and B, of any kind.

| Link | On screen | The source says | It is not | Example | Counter-example |
| --- | --- | --- | --- | --- | --- |
| `needs` | "uses or needs" | A uses B, relies on it, or would be harmed by trouble with it | a plan or a mere possibility; a higher price alone; B needing A | "We bake with flour" | "Many cafés rely on our bread" |
| `connected_to` | "connected to" | A and B are joined, physically or technically, with no word on use | use or need; an agreement on paper | "The road leads to the port" | "We ship through the port" |

- **What A owns counts.** A company needs its own plant as much as someone else's.
- **B is a particular thing, or a particular kind of thing.** "Many factors" is not.

**Using and depending are one link** (operator, 2026-12-30). They were two at first, told apart by whether the
source says that losing B would do harm. A person who labelled ten passages could not tell them apart, since
what one uses is missed when it is gone. What the source says about that is kept as an attribute, so no reader
has to guess:

- `impact`: what the source says happens without B, in its own words. Empty when it says nothing;
- `replaceable`: `no`, `hard`, `with_effort` or `easily`, only when the source says so;
- `when`: `now`, `past` or `ended`, as the source puts it (operator, 2026-12-30). `past` is a thing of its time,
  such as Viking colonies; `ended` says that it was so and is no longer. On screen: "needs", "needed", "no
  longer needs". A date that the source gives goes to the statement's dates (RFC-148), beside it. "Now" is the
  day of the source, not the day of reading, so the screen shows that day.

A use case that looks for serious need asks for links with an `impact`. An empty one means that the source was
silent, not that the need is small, and the screen says so.

The examples are made up, to teach the difference. The registry asks for real ones with their source, and
the first run provides them. `connected_to` is rare in what was read so far and stays only if a real source
needs it.

**Where the wording comes from.** The EU's Digital Operational Resilience Act (Regulation 2022/2554, Article
3(22)) calls a function critical when its disruption "would materially impair" the entity. The register its
supervisors drafted asks how substitutable a provider is, in four steps, and what the impact of discontinuing
it is. The act covers financial firms and their technology providers; the base covers any two things. The US
rules for annual reports (Regulation S-K, Item 101) list raw materials, customers, employees and trademarks as
separate subjects. In the base that is a difference of kind, not of link.

**A publisher's word is not a base link.** `security.uses` is what a catalogue says about an attacker and a
technique. The base `needs` is read from a text. A view names the one it means.

**A B without a kind.** A text can name something no pack has a kind for: "our reputation". The link is
stored with an empty kind. It joins nothing until someone declares the kind, so:

- the graph leaves it out by default, and the page for facts shows the number, not the rows;
- each run reports the share of links with such an end. Over a third means that the words of the pack are
  not ready.

### 3. Three questions, not one scale

It is tempting to rank facts: published, stated, confirmed. That mixes three questions, and a catalogue can be
wrong while a sentence is right. RFC-148 already keeps the answers apart, and the screen shows them apart:

| Question | Stored as (RFC-148) | On screen |
| --- | --- | --- |
| Where does it come from? | origin | "from CISA's list of 29 December", "from this sentence" |
| What checked it? | the quote's verdict; a person's decision | "checked by the quote test", "checked by Ana on 3 January", "not checked" |
| May it be shown? | the dataset's or item's rule | shown, hidden, needs a look |

The words "true", "proven" and "confirmed" are not used.

### 4. A pack

A pack bundles what already exists. It adds a manifest and no table.

```python
@dataclass(frozen=True)
class Pack:
    name: str                        # "security"
    question: str                    # what it helps to answer, in one sentence
    thing_types: tuple[str, ...]     # names from the registry
    link_types: tuple[str, ...]      # its own, and the base links it fills
    datasets: tuple[str, ...]        # provider/dataset, each with a source record
    finders: tuple[str, ...]         # the stages that read links from text
    answer_keys: tuple[str, ...]     # one per finder
```

- A module declares it as it declares its types. The registry refuses a manifest that names something absent.
- `podcast_scraper knowledge packs` lists each with its datasets, what is shown and its last score.
- Removing a pack hides its datasets first; its rows go by RFC-148's removal command, once that exists.

**Adding one, step by step:** write the question; reuse the base words and add the fewest kinds; choose the
sources; make the answer key and set its pass marks; load and score in development; show it to the operator;
only then a served corpus, by the [corpus change method](../guides/CORPUS_CHANGE_METHOD.md).

### 5. Choosing sources

**The order:**

1. **An official or open list.** Nobody has to guess. Each new format needs a reader.
2. **The structured parts of documents already held,** such as tables and named fields of a filing.
3. **The text of those documents.** The finder picks from known things before it names a new one, and gives
   the sentence.
4. **A person,** who adds a fact with a reason.

**The source record,** one per source, kept beside the reader:

| Question | Why |
| --- | --- |
| Who publishes it, and are they the authority or a copy? | a copy is dropped when the original can be had |
| What does the licence allow: storing, showing, commercial use? | decides `show`; unclear means hidden |
| Does each thing have a key that lasts? | without one it cannot be loaded (RFC-148) |
| How often does it change, and does it say what it withdrew? | sets how often it is loaded |
| How does it correct a mistake, and can we report one? | a wrong fact is fixed at its source |
| When was each release public? | needed to ask what was known on a day |
| What does it leave out? | shown with the pack, so that silence is not read as "no" |

### 6. The answer key

An answer key measures one finder on one kind of text. A definition is tested first, a finder second.

**The label guide** asks plain questions about one passage, and the label follows from the answers:

1. Does the text say that A uses, relies on or needs a particular thing, B?
2. If so, does it say what happens to A without B? Copy the words.
3. If not, does it say that A and B are joined?

**Who labels:**

- At least three independent readers from **two model families**. Readers of one family share their mistakes,
  so their agreement proves little.
- A person labels ten passages first, blind, before seeing any other answer.
- After that a person sees only disputes, as a yes-or-no question.
- A pack whose passages need special knowledge names a specialist. Without one, its score is marked
  "not checked by a specialist".

**Two sizes, two purposes:**

| Set | Size | What it can tell |
| --- | --- | --- |
| Test of the words | 36 passages from six areas, at least a third with no link | whether readers understand the definitions. It is no grade: at 80% right, 30 examples leave about 14 points of doubt either way |
| Grade of a finder | 100 found links, drawn at random, and 100 passages read in full | about 8 points either way for the found links; and what was missed |

**What is measured,** each as a count:

| Measure | Question |
| --- | --- |
| Agreement | do the readers agree: the plain share, and corrected for chance (kappa) |
| Right label and direction | is it this link, and does it run this way? |
| Quote in the text | word for word, checked by code |
| Quote supports it | does the sentence say this? |
| Right thing | is each end the thing it was joined to? A wrong join is counted on its own |
| Missed | links in the passages that the finder did not find |
| False alarm | links found where the passage has none |

**Pass marks** (operator, 2026-12-30). They are fixed before a run and not moved after it.

| Mark | Words | Finder |
| --- | --- | --- |
| Readers disagree on | at most one passage in five, in each area | |
| The person disagrees with the majority of readers on | at most 2 of 10 | |
| Links right | | at least 80 of 100, or that link type is dropped |
| Quotes not in the text | | none stored; the share refused is reported |
| Wrong joins | | at most 2 of 100 |
| Missed | | reported; no mark until there is a first number |

A finder cannot be more certain than its readers: where they agree on 80%, a score of 90% means little.

**Keeping it honest:**

- Passages of an answer key are never used to write a prompt or a definition. Once used, they retire.
- What people mark on the page for facts is a **separate list**. People see mostly doubtful facts, so it is
  not a fair sample. It shows which mistakes repeat, and a new answer key then covers them.
- Every score is stored with the key's version, the finder's version and the date.

## Alternatives considered

- **A level per fact (published, stated, confirmed).** Rejected: section 3.
- **Two links, `depends_on` and `uses`.** Rejected: section 2.
- **Narrow definitions per product.** Rejected by the operator: each product would need its own reading of
  the same text.
- **Using existing labelled data.** REFinD (annual reports) has no such link and forbids commercial use. The
  AI supply chain relationships data has a one-sided dependency, but was labelled by a model, with 50 rows
  checked by people, and forbids commercial use. SC-RED was derived from Wikidata and Wikipedia. FIRE may be
  reused, and its published rules name no such link.
- **A table for packs.** Rejected for now: a manifest in code lists and removes them, as content types do.

## Rollout

1. Test the base words on 36 new passages from six areas.
2. Fix the words, and declare the base links in the registry with real examples.
3. Add the manifest, and write the security pack's as the first.
4. The second pack brings the first finder and its answer key.

**Round 1 of the words, 2026-12-30: not passed.** 35 passages from six areas; the energy texts had one too few
for the rule of the draw. Counted as "uses or needs, yes or no", since that link was merged during the round:

| Measure | Result | Mark |
| --- | --- | --- |
| Not all three readers agree | 12 of 35 passages | at most one in five |
| Two readers of one family differ | 6 of 35 | |
| Either of them and the reader of the other family differ | 9 of 35 | |
| The reader of the other family differs from itself when the order is turned round | 8 of 35 | |
| The person differs from the majority | 3 of 10 | at most 2 |

- The third reader, a model of 30 billion parameters, was not steady enough to judge the words with, and
  turned some links round. So the first line measures the reader as well as the words.
- The person read shortened passages, after an example reply that could have led them. That line is weak.
- What the words leave open: a stated plan ("will use"), an instruction ("use a data logger"), a possible
  need ("may be the only means"), and pointing to a document or a duty.

**For round 2,** on new passages: the words answer those four; a reader first labels the same passages twice,
in two orders, and is left out if it differs from itself on more than one in ten; and the person reads the
passages whole, one question at a time, with no example answer.

**Round 2 of the words, 2026-12-30: better, and not passed.** 34 new passages. The words now left out plans,
instructions, possibilities and pointers. Three readers of two model families, each twice, in two orders.
Counted as "uses or needs, yes or no":

| Measure | Round 1 | Round 2 | Mark |
| --- | --- | --- | --- |
| Not all three readers agree, first order | 12 of 35 | 9 of 34 | at most one in five |
| Two readers of one family differ | 6 of 35 | 6 of 34 | |
| A reader differs from itself | 8 of 35, the one that was tried | 3, 3 and 4 of 34 | at most one in ten |

- The reader that differed from itself on 4 was the only one of the second family. Without it the two that are
  left are of one family, and their agreement proves little. By all three labels no reader keeps the mark: 4,
  4 and 5 of 34.
- **All six readings agree on 21 of 34:** 5 with the link, 16 without. The five are plain cases, such as a
  landing system that relies on a ground station, or turbines that burn fuel oil.
- What is still open: a part that a thing has (a telescope "has a camera"), an ability ("can also use"), an
  abstract B ("our ability to source products"), and a website that something is published on.
- No person read this round.

This is the first of the signs below: after two rounds the readers still differ on more than one passage in
five. A third round of the same kind is not planned. **Decided instead by the operator, 2026-12-30:** a link
is stored only when three separate readings agree on it. What they disagree on is counted and not stored. The
measure is then the one that matters, the share of stored links that are right, on real documents and known
things, by the marks of section 6. It is taken over several cases of different kinds at once, and shown for
each, so that one good case does not carry the rest.

**First run of the method, 2026-12-30, over five cases.** 211,000 words of company filings: chips, a hacked
network product, a pipeline, a canal, and two service providers. Three readers of three model families picked
from a list of 29 things, fixed before the run. A link was kept when all three named the same link and thing in
the same passage, each with words that are in it. The guide, the list and the marks were frozen with a hash.

| Measure | Result | Mark |
| --- | --- | --- |
| Kept links | 151, from 356 passages' worth of agreement; two readers alone agreed on 396 | |
| Right, by a judge of a fourth family | 99 of 100, drawn at random | 80 |
| Joined to the wrong thing | 0 of 100 | 2 |
| False links hidden among them that the judge refused | 25 of 25 | |
| Right, by the person | 9 of 10; one in doubt over the name of the thing | |
| Quotes that are not in the text | 2 to 3 in 100 finds, dropped by code | reported |
| Expected links that were found | 11 of 12 where answers were written before the run | first number |

- **What it is good at:** few false links. The same three companies gave a link to chips in 2021 and none in
  2020, as they should. The pipeline and the company that runs it were never mixed up.
- **What it misses:** one company that names the hacked product in so many words. The list held both the
  product and its maker, the readers chose differently, and the link was lost. The case failed.
- **What one case does not show:** of the 42 filers that name a payment service, none was expected to need it
  without doubt. Keeping nothing there shows that a mere name makes no link. It says nothing about misses.
- **The list of things decides more than the readers.** Two things that a text does not tell apart belong
  under one entry, and the finer name is settled when the thing is matched. Two things that a person tells
  apart, such as storing goods and carrying them, do not.
- **To be tried:** when readers name two things that a stored link joins, as "made by" or "belongs to", they
  agree at the level the two share, and each reading keeps its own. The hard case is a company with many
  products. A fresh product and maker must judge it, not the one that failed here.
- **Limits:** the judge is a model too, and saw one passage a link. The person read shortened passages. All
  texts are company filings in English. No figure says how much was missed beyond the expected answers.

**Second run, on speech, 2026-12-30.** Ten podcast episodes of five shows, 51,000 words, five models. They named
the two things themselves, with no list, and were compared by the sentence they quoted. A sixth model judged
every fact, with 95 false ones hidden among them, of which it let two through.

| Reader | Facts, quote in the text | Judged right |
| --- | --- | --- |
| Claude Sonnet | 97 | 94 (96%) |
| Qwen 3.8 Max | 74 | 51 (68%) |
| DeepSeek 4 Pro | 35 | 23 (65%) |
| DeepSeek 4.1 Flash | 23 | 20 (86%) |
| Qwen3 30B, hosted locally | 199, and 48 more with a quote that is not in the text | 67 (33%) |

- **Three that agree is too strict here.** What three or more of the five said was right in 22 of 24 cases, but
  the best three together kept 13 of 177 right facts. In speech each reader picks other sentences.
- **The judge was too kind.** A person took 8 of 10 facts that it had called right, doubted one and refused
  one: "wanting is not needing". With that rule added, and two judges, of the local model's 199 facts 22 were
  right for both and 46 for at least one.
- **One finds, another checks.** The local model found and others answered yes or no on each fact:

| Checker | Keeps of 199 | Right for both judges, for at least one | Hidden false ones let through |
| --- | --- | --- | --- |
| DeepSeek 4.1 Flash | 47 | 20, 36 | 0 of 40 |
| Qwen 3.8 Max | 42 | 14, 28 | 0 of 40 |
| the local model itself | 125 | 21, 43 | 9 of 40 |

- **No pair reaches the mark of 80 in 100 yet.** A checker removes most of what is wrong and loses little: the
  first kept 20 of the 22 sure ones. A model does not check itself well enough.
- **The judges differ** on 24 of the 46, so on speech the words of the guide are still too loose. The person
  took two facts that one or both judges refused.
- **Not comparable with the first run:** other texts, no list, another way to agree. The local model read
  eight passages at a time and the rule on wanting came after it had read.

**Third run, on speech, 2026-12-30: passed by one pair.** Ten other episodes, 65,000 words. Two readers found
facts, the local one a passage at a time, and DeepSeek 4.1 Flash answered yes or no on each. Three models that
took no part judged, blind to the finder, and two of three decided. Of 110 false facts hidden among them one
got through. All of it was fixed before the run.

| Finder, then the check | Found | Right | Kept | Right of the kept |
| --- | --- | --- | --- | --- |
| Claude Sonnet | 103 | 87 (84%) | 84 | **77 (91%)** |
| Qwen3 30B, hosted locally | 346 | 58 (16%) | 77 | 47 (61%) |

- **The first pair passes the mark of 80 in 100,** and keeps 77 of about 123 different right facts that either
  found. What neither found is not known.
- **The check pays for both:** it takes 10 or 11 right facts away and most of the wrong ones.
- **The person took all ten** facts shown, five of each finder, chosen from the kept ones.
- **What the person added: when.** "College football money used to pay for the other sports" is a need that has
  ended. A fact says whether the source states it as so today, as so in the past, or as ended.
- **Limits:** two of the shows and most of the words are long talks; the local model gave no readable answer on
  10 of 406 passages; the judge of one family with the checker sat among the three.

**Fourth run, other finders, 2026-12-30.** The same ten episodes, guide and checker, with three more finders.
Two of three judges decide, and no judge is of the finder's family: a Claude model took the empty place. None of
53 hidden false facts got through.

| Finder, then the check | Found | Kept | Right of the kept |
| --- | --- | --- | --- |
| Qwen 4 Max | 119 | 105 | **88 (84%)** |
| GLM 5.4 | 102 | 93 | **78 (84%)** |
| Qwen 3.8 Max | 105 | 76 | 57 (75%) |

The first two pass the mark. The panels differ from the third run's, so 84 and 91 are not one scale. By the two
judges that Qwen 4 Max and Claude Sonnet share, both said right to 62 of 105 (59%) and to 53 of 84 (63%). The
episodes had been used before, so this chooses a candidate and proves nothing fresh.

**For speech, the method is therefore:** one strong finder, one checker of another family, quotes checked by
code. For filings, where three readers pick the same sentences, agreement of three stays.

**Signs that the approach fails:** after two rounds the readers still disagree on more than one passage in
five; over a third of links end in a thing without a kind; more than a third of quotes are refused; or a plain
word search answers the pack's question as well.

## Open questions

1. **Is one supported sentence enough** to show a link, or do some links need two? Shared with RFC-148.
2. **Which second model family** labels, where it runs and what it costs.
3. **Specialists:** who checks a pack in health or energy?

## Not covered

Which model finds links, how long documents are cut into passages, and how a name in a text is matched to a
known thing. The search for existing data covered public sources in English only. The final text of the EU
register was not read, only its supervisors' published draft.
