# Licence and terms text: findings (batch 3 item 8)

Status: fixes F1-F6 and F8 built (public 08a2a6b00, Player 23de6c3c); "Published by" (option c) built in public; acceptance on rehearsal in section 9, prod after the deploy.
Author: ingestion, 2026-12-10. Prod data: read-only queries run by the prod session as `corpus_ro`
inside `BEGIN READ ONLY`, 2026-12-10. Feeds: one fetch of each feed's XML on 2026-12-10, from the
feed list in prod's `feeds.spec.yaml` (80 podcast feeds; the 21 news feeds have no licence record).
Code: public `batch-3/public` (a125528d8), Player `batch-3/player` (f3efa1ac).

## The answer in one paragraph

No show we carry declares a licence for its audio, its transcript or anything else. 0 of 80 feeds
carry a recognisable licence (a Creative Commons URL or identifier). 3 use `<podcast:license>`, and
all 3 put a name in it, not a licence. No feed has a licence element on any item. What the Player
shows as the "licence" line is the RSS `<copyright>` element, verbatim. Publishers fill that
element with anything: a copyright notice (19 shows), a company or person name with no notice
(30), a year or "All rights reserved" with no holder (12), a hosting platform's internal ID
(7), nothing at all (5), or a paragraph of terms that we cut at 90 characters (3). Our pipeline
stores exactly what the feed says: prod's stored channel records equal today's feeds for all 79
feeds fetched. So the data is not being lost or mangled between feed and database. The weak line
comes from two places: the feeds themselves, and our presenting a free-text copyright field as a
licence.

## 1. What the feeds say (80 podcast feeds)

| What the channel declares | Shows |
| --- | --- |
| A copyright notice with a holder ("© 2021 Vox Media, Inc. All Rights Reserved") | 19 |
| A holder's name only, no copyright word ("Goalhanger", "Financial Times") | 30 |
| A year and/or "All rights reserved", no holder ("© 2024", "2023", "All rights reserved") | 12 |
| A platform identifier, alone or after a notice ("467016", a UUID, "All rights reserved e203f610-…") | 7 |
| An empty `<copyright></copyright>` | 5 |
| Terms text longer than 90 characters (The Daily, Hard Fork, Odd Lots) | 3 |
| A name in `<podcast:license>` (and the same name in `<copyright>`) | 3 |
| Nothing (Sinica) | 1 |

- **Item level:** across 29,891 items in the 79 fetched feeds, no item carries `<copyright>`,
  `<podcast:license>`, `<creativeCommons:license>`, `media:license`, `media:copyright` or
  `dc:rights`.
- **Channel descriptions:** no channel description contains a licence or terms sentence or link.
- **Show notes:** 234 items in 8 feeds contain a sentence our parser takes as a licence notice. All
  of them are credits for third-party music or photos ("Music: Apache Force by Little Glass Men
  available under an Attribution Creative Commons License", "Serena Williams: Hanson K Joseph /
  CC BY-SA"). None is the episode's own licence. Prod stores one of them (Philosophy For Our Times,
  2017-08-02), because prod holds mostly recent episodes and these credits sit in older ones.
- **What matters most in the list:** Odd Lots' `<copyright>` forbids text and data mining and AI
  training ("Any use of this intellectual property for text and data mining or computational
  analysis including as training material for artificial intelligence systems is strictly
  prohibited without express written consent from iHeartMedia"). The Player label cuts it at 90
  characters, after "Any use of this intellectual property for tex…". Planet Money's says
  "For Personal Use Only". The Daily and Hard Fork's say RSS is for personal, non-commercial use,
  subject to the NYT Terms of Service.
- **Not fetched:** Round Table China (`aezfm.meldingcloud.com`) cut the connection twice (IncompleteRead).
  Its row uses prod's stored value.

## 2. What our code reads

- **Feed:** `rss/parser.py:1072` and `workflow/stages/scraping.py:113` call
  `channel_licence_from_bytes`. `rss/licence.py:228-275` (`_declarations`) reads, by namespace URI:
  - the channel `<copyright>` (`:238`; channel only, kept verbatim with whitespace collapsed);
  - `<podcast:license>` (text plus `url`; a value with no url and no known licence gets the note
    "custom licence without a url");
  - `<creativeCommons:license>`.
- **Notices:** `_notices_and_links` (`:185-215`) splits the channel or item description, show
  notes and itunes:summary into sentences (`_SENTENCE`, `:161`, splits at every `.`, `!` or `?`).
  It keeps those matching `_NOTICE` (`:155`: "all rights reserved", "creative commons", "cc-by",
  "licensed under", "under a … licence"), cut at 400 characters (`:211`). It also collects links
  that look like licence or terms pages.
- **Episode:** `workflow/metadata_generation.py:3708-3715` calls `episode_licence` for each item.
  It records only the item's own declarations; the channel's are not copied in (`licence.py:340`).
- **Status:** `declared` if there is any declaration, else `no_explicit_licence_found` (`:304`). An
  empty `<copyright>` is a declaration (`raw=""`), so its record says `declared`.
- **Not read:** item `<copyright>`, `media:license`, `media:copyright`, `dc:rights`. No feed of ours
  has them (section 1), so this costs nothing today.

## 3. What we store (prod, read-only)

- **Channel:** `corpus.sources.licence` (text JSON) is written from the stored metadata by
  `db/corpus_rows.py:220`. For 79 of 80 podcast sources the status is `declared`; Sinica's is
  `no_explicit_licence_found`. For every feed fetched (78 plus BizNews), the stored `<copyright>`
  raw equals today's, with 0 differences. Conflicts and documents_for_review are empty everywhere.
- **Episode:** the item's `type_attrs['licence']` (`db/corpus_rows.py:397`). All records are
  `no_explicit_licence_found` with one exception, and one episode has none:
  - one `declared` notice (Philosophy For Our Times, the music credit above);
  - one In Our Time episode (`urn:bbc:podcast:p0p1980m`) has **no** episode record. Corrected
    2026-12-10: this note first called it a double-encoded record. My query read
    `coalesce(type_attrs->'licence', source_attrs->'licence')`, and for this item the coalesce
    returned the source's licence, which is the channel record as JSON text by design
    (`corpus_rows.py:220`). There is no double-encoded record. On the 12-08 snapshot clone it is
    1 of 3,624 served episodes without a record; the four other episodes of its run (2026-08-30)
    got theirs from the licence backfill of 2026-10-12, which fills an episode only when its GUID
    is in that day's RSS (`workflow/backfill.py:165-168`). It is not in today's feed; whether it
    was on 10-12 is not known.
- **News sources (20):** no licence record (`licence` null).

## 4. What we show

As audited on 2026-12-10, before the fixes: the labels and line numbers below are that code's
(a125528d8). Section 9 is what is shown after them.

- **API:**
  - Player `GET /podcasts` gives each show's `licence_summary`: `summary_label` of the newest
    episode's channel record (`app_episodes.py:215`; `corpus_catalog.py:897`).
  - `GET /episodes/{slug}` gives `licence_summary` and `licence_scope`
    (`app_episodes.py:524-531`). It uses the episode's own record if declared, else the channel
    record stored with that episode.
  - The two `/licence` routes return the full records and history.
- **The label** (`rss/licence.py:388-407`):
  - a known licence's name;
  - otherwise the first declaration's raw text, cut at 89 characters plus "…" (`:406`);
  - otherwise "No explicit licence found".
- **Show page** (`PodcastView.vue:432`): the label as a link to the licence page. It is hidden when
  `isIdentifierOnly(label)`, which is true only for a bare UUID or a single token of 12 or more
  characters containing a digit (`utils/licenceText.ts`). "467016", "087667", "767045",
  "All rights reserved <uuid>" and the Atlantic's trailing "313699" all pass the filter and are shown.
- **Episode sheet** (`EpisodeDescriptionSheet.vue:171-178`): the same label, with **no** identifier
  filter, so bare UUIDs show there too. `licence_scope` is returned but no screen reads it
  (it appears only in `types.ts`), so the sheet never says the line is the show's, not the episode's.
- **Licence page** (`PodcastLicenceView.vue`, `LicenceDeclarationCard.vue:43`): each declaration
  as a card, its raw text verbatim. For the 5 empty `<copyright>` shows the record is `declared`, so
  the page renders a declaration card with no text, while the label says "No explicit licence
  found". This is from the code; I haven't rendered it.
- **Studio:** shows no licence anywhere. A grep of the Studio repo for licen[cs]e and copyright
  finds only two e2e comments.

## 5. Per show

Verdict: **right** means it is shown as the feed declares it, and that is a real copyright notice
or the absence of one. **wrong** means what is shown is not a licence or copyright statement (a
name, an ID). **missing** means the feed gives no holder or terms, so there is nothing to show.
**garbled** means the meaning is lost in the presentation (cut, or an empty card). "Feed says"
and "We store" agree for every fetched feed; the column is kept so the reader can check.

| # | Show | Feed says (today) | We store (prod) | Show page | Episode sheet | Verdict | Cause |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Curious Cases | copyright: '(C) BBC 2026' | declared: '(C) BBC 2026' | (C) BBC 2026 | (C) BBC 2026 | right (copyright notice) | C1 |
| 2 | The Curiosity Shop with Brené Brown and Adam | copyright: '© 2024' | declared: '© 2024' | © 2024 | © 2024 | missing (year / 'all rights reserved' only) | C2 |
| 3 | Philosophy For Our Times | copyright: '2026 Institute of Art and Ideas' | declared: '2026 Institute of Art and Ideas' | 2026 Institute of Art and Ideas | 2026 Institute of Art and Ideas | wrong (holder name only) | C1 |
| 4 | The Pragmatic Engineer | copyright: 'Gergely Orosz' | declared: 'Gergely Orosz' | Gergely Orosz | Gergely Orosz | wrong (holder name only) | C1 |
| 5 | No Priors: Artificial Intelligence \| Technolo | copyright: '© Copyright 2023 Conviction. All Rights Reserved.' | declared: '© Copyright 2023 Conviction. All Rights Reserved.' | © Copyright 2023 Conviction. All Rights Reserved. | © Copyright 2023 Conviction. All Rights Reserved. | right (copyright notice) | C1 |
| 6 | The China-Global South Podcast | copyright: '2023' | declared: '2023' | 2023 | 2023 | missing (year / 'all rights reserved' only) | C2 |
| 7 | The Rest Is History | copyright: 'Goalhanger' | declared: 'Goalhanger' | Goalhanger | Goalhanger | wrong (holder name only) | C1 |
| 8 | The Naked Pravda | copyright: 'Medusa Project, SIA' | declared: 'Medusa Project, SIA' | Medusa Project, SIA | Medusa Project, SIA | wrong (holder name only) | C1 |
| 9 | Explaining Brazil | copyright: '© 2026 The Brazilian Report' | declared: '© 2026 The Brazilian Report' | © 2026 The Brazilian Report | © 2026 The Brazilian Report | right (copyright notice) | C1 |
| 10 | NN/G UX Podcast | copyright: '467016' | declared: '467016' | 467016 | 467016 | wrong (identifier) | C3 |
| 11 | Odd Lots | copyright: '2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining or computational analysis including as training material for artificial intelligence systems is strictly prohibited without express written consent from iHeartMedia' | declared: '2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining or computational analysis including as training material for artificial intelligence systems is strictly prohibited without express written consent from iHeartMedia' | 2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining o… | 2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining o… | garbled (terms text) | C6 |
| 12 | Unexplainable | copyright: '© 2021 Vox Media, Inc. All Rights Reserved' | declared: '© 2021 Vox Media, Inc. All Rights Reserved' | © 2021 Vox Media, Inc. All Rights Reserved | © 2021 Vox Media, Inc. All Rights Reserved | right (copyright notice) | C1 |
| 13 | The Journal. | copyright: 'Copyright © Dow Jones & Company, Inc. All rights reserved.' | declared: 'Copyright © Dow Jones & Company, Inc. All rights reserved.' | Copyright © Dow Jones & Company, Inc. All rights reserved. | Copyright © Dow Jones & Company, Inc. All rights reserved. | right (copyright notice) | C1 |
| 14 | ChinaTalk | copyright: 'Jordan Schneider' | declared: 'Jordan Schneider' | Jordan Schneider | Jordan Schneider | wrong (holder name only) | C1 |
| 15 | ZOE Science & Nutrition | copyright: '3bb79d20-ed7d-11f1-94ab-6786dd6e08e5' | declared: '3bb79d20-ed7d-11f1-94ab-6786dd6e08e5' | (hidden: identifier) | 3bb79d20-ed7d-11f1-94ab-6786dd6e08e5 | wrong (identifier) | C3 |
| 16 | The Peter Attia Drive | copyright: 'Copyright © Peter Attia, MD' | declared: 'Copyright © Peter Attia, MD' | Copyright © Peter Attia, MD | Copyright © Peter Attia, MD | right (copyright notice) | C1 |
| 17 | In Moscow's Shadows | copyright: "© 2026 In Moscow's Shadows" | declared: "© 2026 In Moscow's Shadows" | © 2026 In Moscow's Shadows | © 2026 In Moscow's Shadows | right (copyright notice) | C1 |
| 18 | Colombia Calling - The English Voice in Colom | copyright: 'EscapeArtist' | declared: 'EscapeArtist' | EscapeArtist | EscapeArtist | wrong (holder name only) | C1 |
| 19 | Interpreting India | copyright: '2024 Carnegie India' | declared: '2024 Carnegie India' | 2024 Carnegie India | 2024 Carnegie India | wrong (holder name only) | C1 |
| 20 | Capitalisn't | copyright: '087667' | declared: '087667' | 087667 | 087667 | wrong (identifier) | C3 |
| 21 | Talk Eastern Europe | copyright: 'Talk Eastern Europe' | declared: 'Talk Eastern Europe' | Talk Eastern Europe | Talk Eastern Europe | wrong (holder name only) | C1 |
| 22 | Korea Deconstructed | copyright: 'Korea Deconstructed 2021' | declared: 'Korea Deconstructed 2021' | Korea Deconstructed 2021 | Korea Deconstructed 2021 | wrong (holder name only) | C1 |
| 23 | The Business of Africa | copyright: 'Moneyweb Radio' | declared: 'Moneyweb Radio' | Moneyweb Radio | Moneyweb Radio | wrong (holder name only) | C1 |
| 24 | Made In Africa Podcasts | copyright: 'ncbethebest1tv2024'; podcast:license: 'ncbethebest1tv2024' (no url) | declared: 'ncbethebest1tv2024' | (hidden: identifier) | ncbethebest1tv2024 | wrong (name in <podcast:license>) | C5 |
| 25 | AI and Design | copyright: '2026 Dan Saffer and Nik Martelaro' | declared: '2026 Dan Saffer and Nik Martelaro' | 2026 Dan Saffer and Nik Martelaro | 2026 Dan Saffer and Nik Martelaro | wrong (holder name only) | C1 |
| 26 | Complex Systems with Patrick McKenzie (patio1 | copyright: '© Kalzumeus Software, LLC' | declared: '© Kalzumeus Software, LLC' | © Kalzumeus Software, LLC | © Kalzumeus Software, LLC | right (copyright notice) | C1 |
| 27 | The a16z Show | copyright: 'All rights reserved' | declared: 'All rights reserved' | All rights reserved | All rights reserved | missing (year / 'all rights reserved' only) | C2 |
| 28 | Unbelievable? | copyright: 'Premier' | declared: 'Premier' | Premier | Premier | wrong (holder name only) | C1 |
| 29 | Empire: World History | copyright: '' | declared: '' | No explicit licence found | No explicit licence found | garbled (empty <copyright>) | C4 |
| 30 | Sinica Podcast | no <copyright> | no_explicit_licence_found | No explicit licence found | No explicit licence found | right (nothing declared) | - |
| 31 | Conversations with Tyler | copyright: '' | declared: '' | No explicit licence found | No explicit licence found | garbled (empty <copyright>) | C4 |
| 32 | The Gray Area with Sean Illing | copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | declared: '© 2019 Vox Media, Inc. All Rights Reserved' | © 2019 Vox Media, Inc. All Rights Reserved | © 2019 Vox Media, Inc. All Rights Reserved | right (copyright notice) | C1 |
| 33 | The Long Run with Luke Timmerman | copyright: 'All rights reserved' | declared: 'All rights reserved' | All rights reserved | All rights reserved | missing (year / 'all rights reserved' only) | C2 |
| 34 | People I (Mostly) Admire | copyright: '2024 All Rights Reserved' | declared: '2024 All Rights Reserved' | 2024 All Rights Reserved | 2024 All Rights Reserved | missing (year / 'all rights reserved' only) | C2 |
| 35 | Hard Fork | copyright: '© 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | declared: '© 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | © 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for… | © 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for… | garbled (terms text) | C6 |
| 36 | Why This Universe? | copyright: '© 2026 Why This Universe?' | declared: '© 2026 Why This Universe?' | © 2026 Why This Universe? | © 2026 Why This Universe? | right (copyright notice) | C1 |
| 37 | Azeem Azhar's Exponential View | copyright: 'Copyright 2024 EPIIPLUS1 Ltd' | declared: 'Copyright 2024 EPIIPLUS1 Ltd' | Copyright 2024 EPIIPLUS1 Ltd | Copyright 2024 EPIIPLUS1 Ltd | right (copyright notice) | C1 |
| 38 | Eco-Business Podcast | copyright: 'All rights reserved' | declared: 'All rights reserved' | All rights reserved | All rights reserved | missing (year / 'all rights reserved' only) | C2 |
| 39 | The Every Podcast | copyright: 'Every Inc.' | declared: 'Every Inc.' | Every Inc. | Every Inc. | wrong (holder name only) | C1 |
| 40 | Freakonomics Radio | copyright: '2024 Dubner Productions and Stitcher' | declared: '2024 Dubner Productions and Stitcher' | 2024 Dubner Productions and Stitcher | 2024 Dubner Productions and Stitcher | wrong (holder name only) | C1 |
| 41 | The Living Philosophy | copyright: 'The Living Philosophy' | declared: 'The Living Philosophy' | The Living Philosophy | The Living Philosophy | wrong (holder name only) | C1 |
| 42 | EconTalk | copyright: 'Copyright 2006-2026' | declared: 'Copyright 2006-2026' | Copyright 2006-2026 | Copyright 2006-2026 | missing (year / 'all rights reserved' only) | C2 |
| 43 | Huberman Lab | copyright: 'Copyright © 2021-2026 Scicomm Media LLC' | declared: 'Copyright © 2021-2026 Scicomm Media LLC' | Copyright © 2021-2026 Scicomm Media LLC | Copyright © 2021-2026 Scicomm Media LLC | right (copyright notice) | C1 |
| 44 | The Flip | copyright: 'The Flip Media' | declared: 'The Flip Media' | The Flip Media | The Flip Media | wrong (holder name only) | C1 |
| 45 | Disrupting Japan | copyright: 'Tim Romero'; podcast:license: 'Tim Romero' (no url) | declared: 'Tim Romero' | Tim Romero | Tim Romero | wrong (name in <podcast:license>) | C5 |
| 46 | Latin America in Focus | copyright: 'All rights reserved' | declared: 'All rights reserved' | All rights reserved | All rights reserved | missing (year / 'all rights reserved' only) | C2 |
| 47 | Past Present Future | copyright: '767045' | declared: '767045' | 767045 | 767045 | wrong (identifier) | C3 |
| 48 | The Trivium China Podcast | copyright: '© 2026 The Trivium China Podcast' | declared: '© 2026 The Trivium China Podcast' | © 2026 The Trivium China Podcast | © 2026 The Trivium China Podcast | right (copyright notice) | C1 |
| 49 | FUTURES Podcast | copyright: 'Luke Robert Mason, 2021' | declared: 'Luke Robert Mason, 2021' | Luke Robert Mason, 2021 | Luke Robert Mason, 2021 | wrong (holder name only) | C1 |
| 50 | How to Touch Grass | copyright: 'Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699' | declared: 'Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699' | Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699 | Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699 | wrong (identifier) | C3 |
| 51 | Machine Learning Street Talk (MLST) | copyright: 'Machine Learning Street Talk (MLST)' | declared: 'Machine Learning Street Talk (MLST)' | Machine Learning Street Talk (MLST) | Machine Learning Street Talk (MLST) | wrong (holder name only) | C1 |
| 52 | NVIDIA AI Podcast | copyright: 'All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9' | declared: 'All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9' | All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9 | All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9 | wrong (identifier) | C3 |
| 53 | The Daily | copyright: '© 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | declared: '© 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | © 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feed… | © 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feed… | garbled (terms text) | C6 |
| 54 | Explain It to Me | copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | declared: '© 2019 Vox Media, Inc. All Rights Reserved' | © 2019 Vox Media, Inc. All Rights Reserved | © 2019 Vox Media, Inc. All Rights Reserved | right (copyright notice) | C1 |
| 55 | AI 4 UX with John Whalen, PhD | copyright: 'Copyright 2024 All rights reserved.' | declared: 'Copyright 2024 All rights reserved.' | Copyright 2024 All rights reserved. | Copyright 2024 All rights reserved. | missing (year / 'all rights reserved' only) | C2 |
| 56 | Unhedged | copyright: 'Financial Times' | declared: 'Financial Times' | Financial Times | Financial Times | wrong (holder name only) | C1 |
| 57 | Analyse Podcast | copyright: 'Bernard Leong' | declared: 'Bernard Leong' | Bernard Leong | Bernard Leong | wrong (holder name only) | C1 |
| 58 | Ottoman History Podcast | copyright: 'All Rights Reserved' | declared: 'All Rights Reserved' | All Rights Reserved | All Rights Reserved | missing (year / 'all rights reserved' only) | C2 |
| 59 | Biz Talk | copyright: 'Copyright @ China Plus' | declared: 'Copyright @ China Plus' | Copyright @ China Plus | Copyright @ China Plus | right (copyright notice) | C1 |
| 60 | Invest Like the Best with Patrick O'Shaughnes | copyright: '' | declared: '' | No explicit licence found | No explicit licence found | garbled (empty <copyright>) | C4 |
| 61 | Ground Truths | copyright: 'Eric Topol' | declared: 'Eric Topol' | Eric Topol | Eric Topol | wrong (holder name only) | C1 |
| 62 | Google DeepMind: The Podcast | copyright: 'Google DeepMind Technologies Limited 2022' | declared: 'Google DeepMind Technologies Limited 2022' | Google DeepMind Technologies Limited 2022 | Google DeepMind Technologies Limited 2022 | wrong (holder name only) | C1 |
| 63 | The Open Africa Podcast | copyright: 'Open Africa Podcast' | declared: 'Open Africa Podcast' | Open Africa Podcast | Open Africa Podcast | wrong (holder name only) | C1 |
| 64 | Round Table China | (not fetched) | declared: 'Copyright @ China Plus' | Copyright @ China Plus | Copyright @ China Plus | right (copyright notice) | C1 |
| 65 | Macro Musings with David Beckworth | copyright: '' | declared: '' | No explicit licence found | No explicit licence found | garbled (empty <copyright>) | C4 |
| 66 | In Our Time | copyright: '(C) BBC 2026' | declared: '(C) BBC 2026' | (C) BBC 2026 | (C) BBC 2026 | right (copyright notice) | C1 |
| 67 | Ideas of India | copyright: '' | declared: '' | No explicit licence found | No explicit licence found | garbled (empty <copyright>) | C4 |
| 68 | The Knowledge Project | copyright: 'Farnam Street Media Inc.' | declared: 'Farnam Street Media Inc.' | Farnam Street Media Inc. | Farnam Street Media Inc. | wrong (holder name only) | C1 |
| 69 | The Rest Is Politics: Leading | copyright: 'Goalhanger Podcasts' | declared: 'Goalhanger Podcasts' | Goalhanger Podcasts | Goalhanger Podcasts | wrong (holder name only) | C1 |
| 70 | The Rest Is Science | copyright: 'Goalhanger' | declared: 'Goalhanger' | Goalhanger | Goalhanger | wrong (holder name only) | C1 |
| 71 | Turkey Book Talk | copyright: 'Copyright 2015 . All rights reserved.' | declared: 'Copyright 2015 . All rights reserved.' | Copyright 2015 . All rights reserved. | Copyright 2015 . All rights reserved. | missing (year / 'all rights reserved' only) | C2 |
| 72 | StarTalk with Neil deGrasse Tyson | copyright: '2026 Neil deGrasse Tyson' | declared: '2026 Neil deGrasse Tyson' | 2026 Neil deGrasse Tyson | 2026 Neil deGrasse Tyson | wrong (holder name only) | C1 |
| 73 | BRAVE Southeast Asia: Singapore, Indonesia, V | copyright: '2023 All Rights Reserved' | declared: '2023 All Rights Reserved' | 2023 All Rights Reserved | 2023 All Rights Reserved | missing (year / 'all rights reserved' only) | C2 |
| 74 | How I Write | copyright: 'ab8b0190-9b0d-11f1-82a1-a16b4966728c' | declared: 'ab8b0190-9b0d-11f1-82a1-a16b4966728c' | (hidden: identifier) | ab8b0190-9b0d-11f1-82a1-a16b4966728c | wrong (identifier) | C3 |
| 75 | Dwarkesh Podcast | copyright: 'Dwarkesh Patel' | declared: 'Dwarkesh Patel' | Dwarkesh Patel | Dwarkesh Patel | wrong (holder name only) | C1 |
| 76 | BizNews Radio | copyright: 'BizNews' | declared: 'BizNews' | BizNews | BizNews | wrong (holder name only) | C1 |
| 77 | Planet Money | copyright: 'Copyright 2015-2026 NPR - For Personal Use Only' | declared: 'Copyright 2015-2026 NPR - For Personal Use Only' | Copyright 2015-2026 NPR - For Personal Use Only | Copyright 2015-2026 NPR - For Personal Use Only | right (copyright notice) | C1 |
| 78 | Lenny's Podcast: Product \| Career \| Growth | copyright: 'Lenny Rachitsky' | declared: 'Lenny Rachitsky' | Lenny Rachitsky | Lenny Rachitsky | wrong (holder name only) | C1 |
| 79 | Latent Space: The AI Engineer Podcast | copyright: '© 2026 Latent.Space' | declared: '© 2026 Latent.Space' | © 2026 Latent.Space | © 2026 Latent.Space | right (copyright notice) | C1 |
| 80 | Africa Tech Summit Podcast | copyright: 'Africa Tech Summit'; podcast:license: 'Africa Tech Summit' (no url) | declared: 'Africa Tech Summit' | Africa Tech Summit | Africa Tech Summit | wrong (name in <podcast:license>) | C5 |

## 6. Causes, ranked by shows affected

| Cause | Where | Shows | What goes wrong |
| --- | --- | --- | --- |
| C1 | Presentation: the `<copyright>` free text is the "licence" line | 30 wrong (and 19 notices shown under the licence heading) | A holder's name ("Goalhanger", "Financial Times", "Lenny Rachitsky") reads as if it were a licence. |
| C2 | The feed | 12 | "© 2024", "2023", "All rights reserved" with no holder: nothing to show beyond that. |
| C3 | The feed (platform IDs), and a narrow display filter | 7 | "467016", "087667", "767045", bare UUIDs, "All rights reserved e203f610-…", "… 313699". The show page hides only the 2 bare UUIDs; the episode sheet hides none. |
| C4 | Our parser: an empty `<copyright>` counts as a declaration | 5 | Status `declared` with an empty card on the licence page, while the label says "No explicit licence found". |
| C5 | The feed misuses `<podcast:license>` | 3 | A name in the licence tag. We record it as a custom licence and note "without a url", and the label shows the name. |
| C6 | The 90-character label cut | 3 | The terms (NYT personal use; iHeartMedia's ban on AI training and text mining) are cut mid-sentence before the substance. |
| E1 | Our parser: show-note credits taken as the episode's licence | 1 episode on prod; 234 items in 8 feeds | Music and photo credits become a licence notice, split at dots (`https://creativecommons.`). |
| E2 | (withdrawn) No double-encoded record exists: my query's coalesce read the source's licence for an episode with no record of its own (section 3) | 1 episode (In Our Time) has no episode record | Its line falls back to the show's, with scope "show", which is right. |
| E3 | Episode sheet ignores `licence_scope` and the identifier filter | every episode of all 80 shows | The sheet shows the show's line without saying it is the show's; IDs show unfiltered. |

## 7. Proposed fixes (F1-F6 and F8 built, public 08a2a6b00 and Player 23de6c3c; F7 dropped)

The stored raw text is complete and correct (section 3), so every channel-level fix below can be
made at read time (rung 1 of the corpus-fix ladder), with no data migration and no re-fetch.

| Fix | Covers | How |
| --- | --- | --- |
| F1: call the line what it is | C1, C2 (61 shows) | When no licence is recognised, the line says "Copyright: <text as written>" (or "No licence declared"), not a bare text that reads as a licence; the licence page heads the card "Copyright notice". |
| F2: one identifier rule, in Public, used by both surfaces | C3 (7) | Recognise UUIDs, platform numbers of 5 digits or more, and a trailing ID after a notice. The line shows the notice without the ID, or "No licence declared" when only an ID remains. Player's own filter goes. |
| F3: an empty `<copyright>` is not a declaration | C4 (5) | Read time: an empty raw counts as no declaration. Optional at write time too. |
| F4: a name in `<podcast:license>` is not a licence | C5 (3) | A value that is neither a known identifier nor a URL is noted as "a name, not a licence" and does not lead the line. |
| F5: terms text is not cut before its point | C6 (3) | The line names the holder and says "terms in the feed"; the licence page shows the full text, which it already does. |
| F6: show-note notices only for the episode itself | E1 | Drop credits ("Music:", "Photo", "image:", a "Title by Artist / CC …" credit). Split sentences so URLs and version numbers stay whole. Or stop deriving episode notices from show notes altogether. |
| F7: (dropped) | E2 | E2 was a misreading; there is nothing to fix. |
| F8: the episode sheet says whose line it is | E3 | Use `licence_scope` ("This show's copyright: …") and the same filter as the show page, through F2. |

## 8. What the feeds cannot tell us

- **Any reuse licence for 79 of 80 shows:** none is declared. "No licence declared" is the true
  answer, and the fixes above only make it read as such.
- **The holder** for the 12 shows whose feed gives only a year or "All rights reserved". The
  `itunes:author` or `itunes:owner` could be offered as the publisher, but that is our inference,
  not the publisher's declaration.
  - **Decided by the operator, 2026-12-11 (option c):** the line keeps the feed's text and adds
    the feed's `itunes:author` labelled as publisher, never as the holder: "Copyright: All rights
    reserved · Published by Andreessen Horowitz". Shows with a named holder do not change.
  - **Code:** `licence.summary_label(record, publisher=...)` with `publisher_name(feed_authors)`.
    "Names no holder" is one rule, `licence.names_no_holder`, shared with the table's "unclear"
    verdict. The verdict stays "unclear", since the name is our reading, not the feed's.
  - **A host, not a publisher, on 2 of 14:** EconTalk's `itunes:author` is "Russ Roberts" (owner:
    Library of Economics and Liberty). Latin America in Focus's is "AS/COA Online, Carin Zissis,
    Council of the Americas, Americas Society", which makes a 116-character line; the name is
    not cut.
- **What "All rights reserved" covers** (audio, transcript, artwork): the feeds do not say.

## 9. Acceptance on rehearsal (2026-12-11)

The operator's acceptance (2026-12-10): after the fixes, every show checked in a per-show table,
on rehearsal before merge and on prod after the migration. The fixes are read time only
(public 08a2a6b00, Player 23de6c3c), so there is no migration; the prod table is the same
command run after the deploy.

- **How:** `scripts/tools/licence_acceptance_table.py <db url> <feeds dir>`, one READ ONLY
  transaction, on `podcast_test_rehearsal_final` (database-fullsize-pg) with public
  `batch-3/public`'s code. The feeds are the ones fetched on 2026-12-10 for this note.
- **What each column is:** see the tool's docstring.
  - "Shown: show page" is `summary_label`, as `GET /podcasts` calls it.
  - The episode sheet is checked for each of the 3,624 served episodes, as the Player's
    `_episode_licence_line` chooses.
  - The verdict is the worst of the show line and every distinct episode-sheet line. The rules
    are in `verdict`, pinned by `tests/unit/scripts/measure/test_licence_acceptance_table.py`.
- **Result:** of 80 shows, 55 are right, 14 are unclear, 11 have nothing declared, and **0 are
  wrong**.
  - **Unclear (14):** the feed names no holder.
    - 12 are the C2 shows.
    - Turkey Book Talk declares "Copyright 2015 . All rights reserved.".
    - Philosophy For Our Times: its current line names the holder, but 9 older episodes keep the
      record fetched with them, which reads "© All rights reserved".
    - The feeds cannot say more (section 8).
    - **All 14 gain "Published by"** (the operator's option c, re-run 2026-12-11; the "Publisher
      shown" column): 13 on the show page and every episode sheet; Philosophy For Our Times on
      the 9 older episode sheets only, since its current line names its holder.
  - **Nothing declared (11):**
    - 5 empty `<copyright>`;
    - 4 bare platform identifiers ("087667", "467016", "767045", How I Write's UUID);
    - Made In Africa Podcasts, whose copyright and `<podcast:license>` both hold the code
      "ncbethebest1tv2024", read as an identifier;
    - Sinica, which has no record.
  - **Episodes on their own record:** 0 of 3,624 (F6). Every episode sheet shows its show's line.
    For Huberman Lab, Latent Space and Philosophy For Our Times, older episodes carry an older
    show record.
  - **Feed = stored:** yes for 78 shows.
    - Round Table China was not fetched.
    - ZOE Science & Nutrition: today's feed declares a UUID, while rehearsal still stores
      "Copyright 2024 ZOE". Rehearsal's copy is older; prod stored today's value on 2026-12-10
      (section 3), so prod's line there reads "No licence declared".
    - The show's stored record equals its newest episode's for all 80.
- **Not covered:**
  - **Prod.** It is the same command, read only, after the deploy, on the operator's go for
    the prod read.
  - **A browser.** The shown column is the API's line. The Player shows it as given, with the
    scope heading of F8 (Player 23de6c3c, its unit tests); it was not rendered here.
  - **Old episodes outside rehearsal,** and any feed's change since 2026-12-10.

| # | Show | Feed declares | Stored (`sources.licence`) | Feed = stored / source = episode rows | Shown: show page | Episode sheet, when not the show's line | Episodes on their own record | Publisher shown | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Africa Tech Summit Podcast | rss_copyright: 'Africa Tech Summit'; podcast_license: 'Africa Tech Summit' | rss_copyright: 'Africa Tech Summit'; podcast_license: 'Africa Tech Summit' | yes / yes | Copyright: Africa Tech Summit | same | 0 of 12 | - | right (copyright) |
| 2 | AI 4 UX with John Whalen, PhD | rss_copyright: 'Copyright 2024 All rights reserved.' | rss_copyright: 'Copyright 2024 All rights reserved.' | yes / yes | Copyright 2024 All rights reserved. · Published by Brilliant Experience | same | 0 of 29 | Brilliant Experience (show page, 29 of 29 episode sheets) | unclear (no holder) |
| 3 | AI and Design | rss_copyright: '2026 Dan Saffer and Nik Martelaro' | rss_copyright: '2026 Dan Saffer and Nik Martelaro' | yes / yes | Copyright: 2026 Dan Saffer and Nik Martelaro | same | 0 of 15 | - | right (copyright) |
| 4 | Analyse Podcast | rss_copyright: 'Bernard Leong' | rss_copyright: 'Bernard Leong' | yes / yes | Copyright: Bernard Leong | same | 0 of 16 | - | right (copyright) |
| 5 | Azeem Azhar's Exponential View | rss_copyright: 'Copyright 2024 EPIIPLUS1 Ltd' | rss_copyright: 'Copyright 2024 EPIIPLUS1 Ltd' | yes / yes | Copyright 2024 EPIIPLUS1 Ltd | same | 0 of 13 | - | right (copyright) |
| 6 | BizNews Radio | rss_copyright: 'BizNews' | rss_copyright: 'BizNews' | yes / yes | Copyright: BizNews | same | 0 of 181 | - | right (copyright) |
| 7 | Biz Talk | rss_copyright: 'Copyright @ China Plus' | rss_copyright: 'Copyright @ China Plus' | yes / yes | Copyright @ China Plus | same | 0 of 32 | - | right (copyright) |
| 8 | BRAVE Southeast Asia: Singapore, Indonesia, Vietnam, Philippines, Thailand & Malaysia Startups, Founders & Venture Capital VC (English) | rss_copyright: '2023 All Rights Reserved' | rss_copyright: '2023 All Rights Reserved' | yes / yes | Copyright: 2023 All Rights Reserved · Published by Jeremy Au | same | 0 of 33 | Jeremy Au (show page, 33 of 33 episode sheets) | unclear (no holder) |
| 9 | Capitalisn't | rss_copyright: '087667' | rss_copyright: '087667' | yes / yes | No licence declared | same | 0 of 47 | - | nothing declared |
| 10 | ChinaTalk | rss_copyright: 'Jordan Schneider' | rss_copyright: 'Jordan Schneider' | yes / yes | Copyright: Jordan Schneider | same | 0 of 69 | - | right (copyright) |
| 11 | Colombia Calling - The English Voice in Colombia | rss_copyright: 'EscapeArtist' | rss_copyright: 'EscapeArtist' | yes / yes | Copyright: EscapeArtist | same | 0 of 20 | - | right (copyright) |
| 12 | Complex Systems with Patrick McKenzie (patio11) | rss_copyright: '© Kalzumeus Software, LLC' | rss_copyright: '© Kalzumeus Software, LLC' | yes / yes | Copyright: © Kalzumeus Software, LLC | same | 0 of 49 | - | right (copyright) |
| 13 | Conversations with Tyler | rss_copyright: '' | rss_copyright: '' | yes / yes | No licence declared | same | 0 of 49 | - | nothing declared |
| 14 | Curious Cases | rss_copyright: '(C) BBC 2026' | rss_copyright: '(C) BBC 2026' | yes / yes | Copyright: (C) BBC 2026 | same | 0 of 37 | - | right (copyright) |
| 15 | Disrupting Japan | rss_copyright: 'Tim Romero'; podcast_license: 'Tim Romero' | rss_copyright: 'Tim Romero'; podcast_license: 'Tim Romero' | yes / yes | Copyright: Tim Romero | same | 0 of 13 | - | right (copyright) |
| 16 | Dwarkesh Podcast | rss_copyright: 'Dwarkesh Patel' | rss_copyright: 'Dwarkesh Patel' | yes / yes | Copyright: Dwarkesh Patel | same | 0 of 50 | - | right (copyright) |
| 17 | Eco-Business Podcast | rss_copyright: 'All rights reserved' | rss_copyright: 'All rights reserved' | yes / yes | Copyright: All rights reserved · Published by Eco-Business | same | 0 of 10 | Eco-Business (show page, 10 of 10 episode sheets) | unclear (no holder) |
| 18 | EconTalk | rss_copyright: 'Copyright 2006-2026' | rss_copyright: 'Copyright 2006-2026' | yes / yes | Copyright 2006-2026 · Published by Russ Roberts | same | 0 of 52 | Russ Roberts (show page, 52 of 52 episode sheets) | unclear (no holder) |
| 19 | Empire: World History | rss_copyright: '' | rss_copyright: '' | yes / yes | No licence declared | same | 0 of 67 | - | nothing declared |
| 20 | Explaining Brazil | rss_copyright: '© 2026 The Brazilian Report' | rss_copyright: '© 2026 The Brazilian Report' | yes / yes | Copyright: © 2026 The Brazilian Report | same | 0 of 49 | - | right (copyright) |
| 21 | Explain It to Me | rss_copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | rss_copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | yes / yes | Copyright: © 2019 Vox Media, Inc. All Rights Reserved | same | 0 of 16 | - | right (copyright) |
| 22 | Freakonomics Radio | rss_copyright: '2024 Dubner Productions and Stitcher' | rss_copyright: '2024 Dubner Productions and Stitcher' | yes / yes | Copyright: 2024 Dubner Productions and Stitcher | same | 0 of 21 | - | right (copyright) |
| 23 | FUTURES Podcast | rss_copyright: 'Luke Robert Mason, 2021' | rss_copyright: 'Luke Robert Mason, 2021' | yes / yes | Copyright: Luke Robert Mason, 2021 | same | 0 of 30 | - | right (copyright) |
| 24 | Google DeepMind: The Podcast | rss_copyright: 'Google DeepMind Technologies Limited 2022' | rss_copyright: 'Google DeepMind Technologies Limited 2022' | yes / yes | Copyright: Google DeepMind Technologies Limited 2022 | same | 0 of 32 | - | right (copyright) |
| 25 | Ground Truths | rss_copyright: 'Eric Topol' | rss_copyright: 'Eric Topol' | yes / yes | Copyright: Eric Topol | same | 0 of 46 | - | right (copyright) |
| 26 | Hard Fork | rss_copyright: '© 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | rss_copyright: '© 2022 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | yes / yes | Copyright: © 2022 THE NEW YORK TIMES COMPANY — terms in the feed | same | 0 of 82 | - | right (copyright) |
| 27 | How I Write | rss_copyright: 'ab8b0190-9b0d-11f1-82a1-a16b4966728c' | rss_copyright: 'ab8b0190-9b0d-11f1-82a1-a16b4966728c' | yes / yes | No licence declared | same | 0 of 17 | - | nothing declared |
| 28 | How to Touch Grass | rss_copyright: 'Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699' | rss_copyright: 'Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. 313699' | yes / yes | Copyright © 2023 by The Atlantic Monthly Group. All Rights Reserved. | same | 0 of 10 | - | right (copyright) |
| 29 | Huberman Lab | rss_copyright: 'Copyright © 2021-2026 Scicomm Media LLC' | rss_copyright: 'Copyright © 2021-2026 Scicomm Media LLC' | yes / yes | Copyright © 2021-2026 Scicomm Media LLC | 'Copyright © 2021-2026 Scicomm Media LLC' ×5; 'Copyright © 2021-2025 Scicomm Media LLC' ×17 | 0 of 22 | - | right (copyright) |
| 30 | Ideas of India | rss_copyright: '' | rss_copyright: '' | yes / yes | No licence declared | same | 0 of 46 | - | nothing declared |
| 31 | In Moscow's Shadows | rss_copyright: "© 2026 In Moscow's Shadows" | rss_copyright: "© 2026 In Moscow's Shadows" | yes / yes | Copyright: © 2026 In Moscow's Shadows | same | 0 of 49 | - | right (copyright) |
| 32 | In Our Time | rss_copyright: '(C) BBC 2026' | rss_copyright: '(C) BBC 2026' | yes / yes | Copyright: (C) BBC 2026 | same | 0 of 60 | - | right (copyright) |
| 33 | Interpreting India | rss_copyright: '2024 Carnegie India' | rss_copyright: '2024 Carnegie India' | yes / yes | Copyright: 2024 Carnegie India | same | 0 of 13 | - | right (copyright) |
| 34 | Invest Like the Best with Patrick O'Shaughnessy | rss_copyright: '' | rss_copyright: '' | yes / yes | No licence declared | same | 0 of 76 | - | nothing declared |
| 35 | Korea Deconstructed | rss_copyright: 'Korea Deconstructed 2021' | rss_copyright: 'Korea Deconstructed 2021' | yes / yes | Copyright: Korea Deconstructed 2021 | same | 0 of 14 | - | right (copyright) |
| 36 | Latent Space: The AI Engineer Podcast | rss_copyright: '© 2026 Latent.Space' | rss_copyright: '© 2026 Latent.Space' | yes / yes | Copyright: © 2026 Latent.Space | 'Copyright: © 2026 Latent.Space' ×21; 'Copyright: Latent.Space' ×59 | 0 of 80 | - | right (copyright) |
| 37 | Latin America in Focus | rss_copyright: 'All rights reserved' | rss_copyright: 'All rights reserved' | yes / yes | Copyright: All rights reserved · Published by AS/COA Online, Carin Zissis, Council of the Americas, Americas Society | same | 0 of 45 | AS/COA Online, Carin Zissis, Council of the Americas, Americas Society (show page, 45 of 45 episode sheets) | unclear (no holder) |
| 38 | Lenny's Podcast: Product / Career / Growth | rss_copyright: 'Lenny Rachitsky' | rss_copyright: 'Lenny Rachitsky' | yes / yes | Copyright: Lenny Rachitsky | same | 0 of 67 | - | right (copyright) |
| 39 | Machine Learning Street Talk (MLST) | rss_copyright: 'Machine Learning Street Talk (MLST)' | rss_copyright: 'Machine Learning Street Talk (MLST)' | yes / yes | Copyright: Machine Learning Street Talk (MLST) | same | 0 of 53 | - | right (copyright) |
| 40 | Macro Musings with David Beckworth | rss_copyright: '' | rss_copyright: '' | yes / yes | No licence declared | same | 0 of 51 | - | nothing declared |
| 41 | Made In Africa Podcasts | rss_copyright: 'ncbethebest1tv2024'; podcast_license: 'ncbethebest1tv2024' | rss_copyright: 'ncbethebest1tv2024'; podcast_license: 'ncbethebest1tv2024' | yes / yes | No licence declared | same | 0 of 15 | - | nothing declared |
| 42 | NN/G UX Podcast | rss_copyright: '467016' | rss_copyright: '467016' | yes / yes | No licence declared | same | 0 of 12 | - | nothing declared |
| 43 | No Priors: Artificial Intelligence / Technology / Startups | rss_copyright: '© Copyright 2023 Conviction. All Rights Reserved.' | rss_copyright: '© Copyright 2023 Conviction. All Rights Reserved.' | yes / yes | © Copyright 2023 Conviction. All Rights Reserved. | same | 0 of 80 | - | right (copyright) |
| 44 | NVIDIA AI Podcast | rss_copyright: 'All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9' | rss_copyright: 'All rights reserved e203f610-4315-11f0-9656-27588e6ca9e9' | yes / yes | Copyright: All rights reserved · Published by NVIDIA | same | 0 of 65 | NVIDIA (show page, 65 of 65 episode sheets) | unclear (no holder) |
| 45 | Odd Lots | rss_copyright: '2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining or computational analysis including as training material for artificial intelligence systems is strictly prohibited without express written consent from iHeartMedia' | rss_copyright: '2026 iHeartMedia, Inc. © Any use of this intellectual property for text and data mining or computational analysis including as training material for artificial intelligence systems is strictly prohibited without express written consent from iHeartMedia' | yes / yes | Copyright: 2026 iHeartMedia, Inc. — terms in the feed | same | 0 of 89 | - | right (copyright) |
| 46 | Ottoman History Podcast | rss_copyright: 'All Rights Reserved' | rss_copyright: 'All Rights Reserved' | yes / yes | Copyright: All Rights Reserved · Published by Ottoman History Podcast | same | 0 of 15 | Ottoman History Podcast (show page, 15 of 15 episode sheets) | unclear (no holder) |
| 47 | Past Present Future | rss_copyright: '767045' | rss_copyright: '767045' | yes / yes | No licence declared | same | 0 of 64 | - | nothing declared |
| 48 | People I (Mostly) Admire | rss_copyright: '2024 All Rights Reserved' | rss_copyright: '2024 All Rights Reserved' | yes / yes | Copyright: 2024 All Rights Reserved · Published by Freakonomics Radio + Stitcher | same | 0 of 16 | Freakonomics Radio + Stitcher (show page, 16 of 16 episode sheets) | unclear (no holder) |
| 49 | Philosophy For Our Times | rss_copyright: '2026 Institute of Art and Ideas' | rss_copyright: '2026 Institute of Art and Ideas' | yes / yes | Copyright: 2026 Institute of Art and Ideas | 'Copyright: 2026 Institute of Art and Ideas' ×36; 'Copyright: © All rights reserved · Published by Institute of Art and Ideas' ×9 | 0 of 45 | Institute of Art and Ideas (9 of 45 episode sheets) | unclear (no holder) |
| 50 | Planet Money | rss_copyright: 'Copyright 2015-2026 NPR - For Personal Use Only' | rss_copyright: 'Copyright 2015-2026 NPR - For Personal Use Only' | yes / yes | Copyright 2015-2026 NPR - For Personal Use Only | same | 0 of 97 | - | right (copyright) |
| 51 | Round Table China | - | rss_copyright: 'Copyright @ China Plus' | not fetched / yes | Copyright @ China Plus | same | 0 of 97 | - | right (copyright) |
| 52 | Sinica Podcast | (none) | (none) | yes / yes | No licence declared | same | 0 of 49 | - | nothing declared |
| 53 | StarTalk with Neil deGrasse Tyson | rss_copyright: '2026 Neil deGrasse Tyson' | rss_copyright: '2026 Neil deGrasse Tyson' | yes / yes | Copyright: 2026 Neil deGrasse Tyson | same | 0 of 24 | - | right (copyright) |
| 54 | Talk Eastern Europe | rss_copyright: 'Talk Eastern Europe' | rss_copyright: 'Talk Eastern Europe' | yes / yes | Copyright: Talk Eastern Europe | same | 0 of 33 | - | right (copyright) |
| 55 | The a16z Show | rss_copyright: 'All rights reserved' | rss_copyright: 'All rights reserved' | yes / yes | Copyright: All rights reserved · Published by Andreessen Horowitz | same | 0 of 163 | Andreessen Horowitz (show page, 163 of 163 episode sheets) | unclear (no holder) |
| 56 | The Business of Africa | rss_copyright: 'Moneyweb Radio' | rss_copyright: 'Moneyweb Radio' | yes / yes | Copyright: Moneyweb Radio | same | 0 of 15 | - | right (copyright) |
| 57 | The China-Global South Podcast | rss_copyright: '2023' | rss_copyright: '2023' | yes / yes | Copyright: 2023 · Published by The China-Global South Project | same | 0 of 22 | The China-Global South Project (show page, 22 of 22 episode sheets) | unclear (no holder) |
| 58 | The Curiosity Shop with Brené Brown and Adam Grant | rss_copyright: '© 2024' | rss_copyright: '© 2024' | yes / yes | Copyright: © 2024 · Published by Vox Media Podcast Network | same | 0 of 10 | Vox Media Podcast Network (show page, 10 of 10 episode sheets) | unclear (no holder) |
| 59 | The Daily | rss_copyright: '© 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | rss_copyright: '© 2020-2021 THE NEW YORK TIMES COMPANY; The New York Times encourages the use of RSS feeds for personal use in a news reader or as part of a non-commercial blog, subject to your agreement to our Terms of Service.' | yes / yes | Copyright: © 2020-2021 THE NEW YORK TIMES COMPANY — terms in the feed | same | 0 of 159 | - | right (copyright) |
| 60 | The Every Podcast | rss_copyright: 'Every Inc.' | rss_copyright: 'Every Inc.' | yes / yes | Copyright: Every Inc. | same | 0 of 15 | - | right (copyright) |
| 61 | The Flip | rss_copyright: 'The Flip Media' | rss_copyright: 'The Flip Media' | yes / yes | Copyright: The Flip Media | same | 0 of 43 | - | right (copyright) |
| 62 | The Gray Area with Sean Illing | rss_copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | rss_copyright: '© 2019 Vox Media, Inc. All Rights Reserved' | yes / yes | Copyright: © 2019 Vox Media, Inc. All Rights Reserved | same | 0 of 24 | - | right (copyright) |
| 63 | The Journal. | rss_copyright: 'Copyright © Dow Jones & Company, Inc. All rights reserved.' | rss_copyright: 'Copyright © Dow Jones & Company, Inc. All rights reserved.' | yes / yes | Copyright © Dow Jones & Company, Inc. All rights reserved. | same | 0 of 141 | - | right (copyright) |
| 64 | The Knowledge Project | rss_copyright: 'Farnam Street Media Inc.' | rss_copyright: 'Farnam Street Media Inc.' | yes / yes | Copyright: Farnam Street Media Inc. | same | 0 of 16 | - | right (copyright) |
| 65 | The Living Philosophy | rss_copyright: 'The Living Philosophy' | rss_copyright: 'The Living Philosophy' | yes / yes | Copyright: The Living Philosophy | same | 0 of 13 | - | right (copyright) |
| 66 | The Long Run with Luke Timmerman | rss_copyright: 'All rights reserved' | rss_copyright: 'All rights reserved' | yes / yes | Copyright: All rights reserved · Published by Timmerman Report | same | 0 of 46 | Timmerman Report (show page, 46 of 46 episode sheets) | unclear (no holder) |
| 67 | The Naked Pravda | rss_copyright: 'Medusa Project, SIA' | rss_copyright: 'Medusa Project, SIA' | yes / yes | Copyright: Medusa Project, SIA | same | 0 of 14 | - | right (copyright) |
| 68 | The Open Africa Podcast | rss_copyright: 'Open Africa Podcast' | rss_copyright: 'Open Africa Podcast' | yes / yes | Copyright: Open Africa Podcast | same | 0 of 14 | - | right (copyright) |
| 69 | The Peter Attia Drive | rss_copyright: 'Copyright © Peter Attia, MD' | rss_copyright: 'Copyright © Peter Attia, MD' | yes / yes | Copyright © Peter Attia, MD | same | 0 of 51 | - | right (copyright) |
| 70 | The Pragmatic Engineer | rss_copyright: 'Gergely Orosz' | rss_copyright: 'Gergely Orosz' | yes / yes | Copyright: Gergely Orosz | same | 0 of 63 | - | right (copyright) |
| 71 | The Rest Is History | rss_copyright: 'Goalhanger' | rss_copyright: 'Goalhanger' | yes / yes | Copyright: Goalhanger | same | 0 of 65 | - | right (copyright) |
| 72 | The Rest Is Politics: Leading | rss_copyright: 'Goalhanger Podcasts' | rss_copyright: 'Goalhanger Podcasts' | yes / yes | Copyright: Goalhanger Podcasts | same | 0 of 53 | - | right (copyright) |
| 73 | The Rest Is Science | rss_copyright: 'Goalhanger' | rss_copyright: 'Goalhanger' | yes / yes | Copyright: Goalhanger | same | 0 of 46 | - | right (copyright) |
| 74 | The Trivium China Podcast | rss_copyright: '© 2026 The Trivium China Podcast' | rss_copyright: '© 2026 The Trivium China Podcast' | yes / yes | Copyright: © 2026 The Trivium China Podcast | same | 0 of 23 | - | right (copyright) |
| 75 | Turkey Book Talk | rss_copyright: 'Copyright 2015 . All rights reserved.' | rss_copyright: 'Copyright 2015 . All rights reserved.' | yes / yes | Copyright 2015 . All rights reserved. · Published by William Armstrong | same | 0 of 16 | William Armstrong (show page, 16 of 16 episode sheets) | unclear (no holder) |
| 76 | Unbelievable? | rss_copyright: 'Premier' | rss_copyright: 'Premier' | yes / yes | Copyright: Premier | same | 0 of 46 | - | right (copyright) |
| 77 | Unexplainable | rss_copyright: '© 2021 Vox Media, Inc. All Rights Reserved' | rss_copyright: '© 2021 Vox Media, Inc. All Rights Reserved' | yes / yes | Copyright: © 2021 Vox Media, Inc. All Rights Reserved | same | 0 of 21 | - | right (copyright) |
| 78 | Unhedged | rss_copyright: 'Financial Times' | rss_copyright: 'Financial Times' | yes / yes | Copyright: Financial Times | same | 0 of 95 | - | right (copyright) |
| 79 | Why This Universe? | rss_copyright: '© 2026 Why This Universe?' | rss_copyright: '© 2026 Why This Universe?' | yes / yes | Copyright: © 2026 Why This Universe? | same | 0 of 31 | - | right (copyright) |
| 80 | ZOE Science & Nutrition | rss_copyright: '3bb79d20-ed7d-11f1-94ab-6786dd6e08e5' | rss_copyright: 'Copyright 2024 ZOE' | NO / yes | Copyright 2024 ZOE | same | 0 of 45 | - | right (copyright) |

## Not covered

- **Rendering:** I haven't rendered any page. The Player and Studio behaviour is read from code (a
  code survey, with three of its claims re-checked by hand: the episode-line fallback, the unused
  `licence_scope`, and the missing filter on the episode sheet).
- **Round Table China:** its feed was not fetched (two IncompleteReads); its row uses prod's stored value.
- **Old episodes:** prod's episode records were read as status counts per source and the newest
  record per source. The episodes prod does not hold were not compared.
- **Why In Our Time's `p0p1980m` has no episode record:** not proven. The backfill missing it
  because its GUID had left the feed is the reading the evidence fits (section 3), not a traced
  cause.
- **News sources (20):** not analysed. They carry no licence record by design; their terms are a
  separate question.
- **Studio:** shows no licence. Whether it should is not decided here.
