# UXS-007: Topic Entity View

- **Status**: Active (`components/subject/TopicEntityView.vue`, mounted by
  `components/graph/NodeDetail.vue`)
- **Authors**: Podcast Scraper Team
- **Parent UXS**: [UXS-001: Workbench](UXS-001-workbench.md) -- shared tokens,
  typography, layout, states
- **Related PRDs**:
  - [PRD-026: Topic Entity View](../prd/PRD-026-topic-entity-view.md) -- full
    requirements and data sources
- **Related RFCs**:
  - [RFC-088: Enrichment Layer Architecture](../rfc/RFC-088-enrichment-layer-architecture.md) --
    `topic_cooccurrence` and `temporal_velocity` enrichers that provide the data
  - [RFC-062: Workbench](../rfc/RFC-062-gi-kg-viewer-v2.md)
  - [RFC-094: Surfaces Query Layer](../rfc/RFC-094-search-powered-surfaces-query-layer.md) -- the relational-query layer (`cross_show_synthesis` / `who_said` / `insights_about` over the #874 edges) powering this view; surface plan in [PRD-033](../prd/PRD-033-search-powered-surfaces.md) FR4.2, tracked in [#886](https://github.com/chipi/podcast_scraper/issues/886)
- **Related UX specs**:
  - [UXS-003: Corpus Library](UXS-003-corpus-library.md) -- Episode subject rail shared with
    Topic Entity View
  - [UXS-004: Graph Exploration](UXS-004-graph-exploration.md) -- "View in graph"
    handoff
  - [UXS-005: Semantic Search](UXS-005-semantic-search.md) -- "Search this topic"
    handoff
  - [UXS-009: Position Tracker](UXS-009-position-tracker.md) -- person chip click
    can open Person Landing with Position Tracker
  - [UXS-010: Person Profile](UXS-010-person-profile.md) --
    person chip click can open Person Landing with Person Profile
- **Implementation paths**:
  - **Shipped (#672)**:
    `web/workbench/src/components/subject/TopicEntityView.vue` (rail panel),
    `web/workbench/src/components/subject/SubjectTimelineChart.vue` (Chart.js
    monthly mentions bar), `web/workbench/src/utils/subjectMentionsTimeline.ts`
    (walks ABOUT / RELATED_TO / MENTIONS edges incident to the subject, hops to
    linked Insight / Quote, resolves each item's `episode_id` to the ContentItem
    node's `published_at` (KG 3.0) for YYYY-MM bucketing). Subject store entry: `focusTopic`
    /  `focusEntity` (#672 Fix 2 alias). Mounts inside `SubjectRail` for
    `subject.kind === 'topic'`.
  - **Existing graph-rail surface stays separate**:
    `web/workbench/src/components/graph/GraphNodeRailPanel.vue` +
    `NodeDetail.vue` continue to render for `subject.kind === 'graph-node'`.
    Graph **clicks** route through `focusGraphNode` → rich graph-aware detail;
    `focusTopic` / `focusEntity` from non-graph surfaces (Digest, Search,
    ~~Explore~~, retired) go through this UXS's higher-level overview panel.
  - ~~**Graph-node timeline surface is separate from TEV**:
    `web/workbench/src/components/graph/NodeDetail.vue` renders the topic/cluster
    CIL timeline inline inside graph-node **Details** (`node-detail-inline-timeline`),
    complementary to this rail timeline overview.~~ Removed from public; the private viewer draws it (Studio's `topic-timeline-tab.spec.ts`).
- **Shell IA:** [WORKBENCH_IA.md](WORKBENCH_IA.md) — subject rail as single context layer; navigation axes; status bar

---

**Where it renders (2026-11-17).** The Workbench draws the Topic header (name, aliases, description; `TopicEntityView.vue:100-140`), the action buttons (`TopicEntityView.vue:156-167`) and, in the node detail panel, a **Mentions by month** chart in the Enrichment tab (`node-detail-signals-timeline`, `NodeDetail.vue:1135`). It also draws **NodeEpisodesSection** (`node-episodes`, `NodeEpisodesSection.vue`) in the Details tab of Topic, Person and Organization nodes (`NodeDetail.vue:1079`): the 10 newest episodes from `POST /api/corpus/node-episodes`, each with title, show and date, headed "(10 newest of N)" when there are more, and nothing at all when the node is in no episode.

The rest of the **Section layout** below is not drawn by `TopicEntityView.vue`: the trend badge and episode count badge, the Timeline section, Insights, Persons, Related topics and the relational sections (`tev-cross-show`, `tev-voices`, `tev-entities`). None of those ids is in `web/workbench/src`. The only slot the view provides is `topicViewSections`, region `after-description` (`TopicEntityView.vue:146`); node detail sections go through `nodeDetailExtensions`. Which entries the private viewer registers: not checked. Without extensions these parts are absent.

Removed from public: `TopicConversationArc` and the topic perspectives tab (`NodeTopicPerspectives`), both now in the private viewer; the topic timeline dialog (`TopicTimelineDialog`; removed 2026-11-17), the Timeline rail tab (`node-detail-inline-timeline`) and `SemanticSearchTip` (the Timeline rail tab is the private viewer's; the dialog and the tip are in neither repo). Explore is retired.

## Summary

For shell layout, the three navigation axes, subject rail persistence and clearing, status bar, and first-run empty corpus behavior, see **[WORKBENCH_IA.md](WORKBENCH_IA.md)**. This document specifies **Topic Entity View** in the subject rail only (sections, density, handoffs).

The Topic Entity View is a concept-first navigable surface in the right rail panel
where `topic:{slug}` is the subject. The user navigates *to a topic* and sees the
entire corpus through that lens: which episodes discuss it, how frequently over time,
what the most insightful things said about it are, and who said them.

This UXS defines the visual contract for the Topic Entity View panel layout, section
density, chart appearance, and graceful degradation states. All tokens reference
[UXS-001](UXS-001-workbench.md). Functional requirements are in
[PRD-026](../prd/PRD-026-topic-entity-view.md).

---

## Placement

The Topic Entity View is presented in the **right rail panel** of the viewer (same
panel used for graph node detail and episode detail in Library). It is not a new main
tab. The panel header shows "Topic" with the `kg` domain token color, consistent with
KG identity coloring in UXS-001.

---

## Entry points

- Clicking a Topic node in the Cytoscape graph opens the Topic Entity View in the
  right rail (same mechanism as existing node detail, expanded to full Topic Entity
  layout).
- Topic pills on **Semantic Search** episode result cards are clickable and open the
  Topic Entity View. **Corpus Library** episode **list** rows do **not** show topic
  pills ([UXS-003](UXS-003-corpus-library.md) keeps that catalog dense; Digest carries
  CIL topic pills that open **Graph**). From Library, reach this view via Graph topic
  nodes, Digest/Dashboard entry points, or Search — not from list-row chips.
- Topic rows in the Dashboard Content Intelligence section (from `temporal_velocity`
  enricher output) are clickable and open the Topic Entity View.

---

## Section layout

*As of 2026-11-17 the public Workbench draws only the header's name, aliases and description from this list, plus NodeEpisodesSection. See Where it renders.*

The panel is a single scrollable column on `surface` background. Sections stack
vertically with `border` dividers between them:

### Topic header

- Topic display name (`text-lg font-semibold`) and canonical `topic:{slug}` ID
  (`muted`, `text-xs`, monospace).
- Total episode count badge (`surface` chip, `text-sm`).
- Trend badge: `accelerating` / `stable` / `declining` / `insufficient data`.
  Uses intent tokens: `success` for accelerating, `muted` for stable, `warning` for
  declining, `disabled` for insufficient data. Badge is a small pill with icon +
  label.
- Date range (first and last appearance) in `muted` `text-xs`.

### Timeline section

- Monthly bar chart using Chart.js with `series-1` token for bars.
- Bars are clickable -- clicking a bar filters the Insights section to that month.
  Active bar uses `primary` fill; inactive bars use `series-1` at reduced opacity.
- When `sources.gi: true` appears in the bridge for a given episode, the
  corresponding bar segment is visually distinguished using `gi` domain token. This
  indicates months where structured Insights exist vs months where the topic was
  mentioned but not deeply analysed.
- Insight line below the chart (`muted`, `text-sm`, italic) when the data supports a
  clear takeaway (e.g. "This topic appeared in 14 episodes in Q1 2026, up from 2 in
  2024"). Computed by the viewer from enricher data, not a separate enricher output.
- Chart height: ~120px (compact, data-dense).

### Insights section

- Scrollable list of grounded Insight cards on `surface` background. Insight cards
  follow the **shared InsightCard** contract in
  [UXS-001 — InsightCard (shared component)](UXS-001-workbench.md#insightcard-shared-component).
  This view uses the following InsightCard slots: insight text, grounding badge,
  speaker chip, episode attribution, and supporting quote blockquote.
- Each card: insight text (`text-sm`), speaker name chip (`muted`), episode title +
  publish date (`muted`, `text-xs`), supporting verbatim quote in a `border`-left
  blockquote with a timestamp jump link (`link` token).
- Maximum 20 shown by default; "Show more" control (`primary`, `text-sm`) loads
  additional results via API pagination.
- When no grounded Insights exist, honest empty state: `muted` text, "No grounded
  insights yet for this topic. Insights appear when the pipeline runs with GIL
  extraction enabled."
- Filterable by person (clicking a person chip in the Persons section filters this
  list).

### Persons section

- Compact horizontal list of person chips (`surface` background, `border`, `text-sm`).
- Each chip: display name, Insight count badge, most recent episode date (`muted`,
  `text-xs`).
- When `grounding_rate` corpus enricher has run: small grounding quality badge on each
  chip -- percentage of grounded Insights. Intent tokens: `success` for >= 80%,
  `muted` for 50-79%, `warning` for < 50%. Hidden when enricher has not run.
- Clicking a person chip filters the Insights section. A secondary action (e.g.
  dedicated link icon or long-press) opens the Person Landing (UXS-010) for that
  person, giving access to their Person Profile and Position Tracker.
- Sorted by Insight count descending.
- When diarization is unavailable: `muted` note, "Speaker attribution requires
  diarization. Enable pyannote in pipeline config."

### Related topics section

- Compact list of topic chips (`surface` background, `kg` domain token border,
  `text-sm`).
- Each chip: display name and co-occurrence count badge.
- Clicking a related topic navigates to that topic's Topic Entity View (replaces
  current panel content).
- Maximum 8 related topics shown.
- Hidden entirely when `topic_cooccurrence` enricher has not run.

### Relational sections (PRD-033 FR4.2)

*Not drawn by the public Workbench; the private viewer draws them (Studio `TopicGi`, `tev-cross-show`).*

Shipped in #886 over the RFC-094 relational layer (`web/workbench/src/api/relationalApi.ts`).
Both fetch async on subject change, render skeleton-first (`Loading…`), and are
StaleGeneration-gated against rapid subject switches; each is hidden when its query
returns nothing.

- **Across shows** (`tev-cross-show`) — `cross_show_synthesis(topic)`: the top insight
  from each distinct show covering this topic (the corpus differentiator), one row per
  show (`tev-cross-show-row`) with the resolved show label + insight text.
- **Key voices** (`tev-voices`) — `who_said(topic)`: the people who stated insights on
  this topic, each a button (`tev-voice-link`) opening their **Person Landing** rail
  (`focusPerson`), with their insight count.
- **Entities involved** (`tev-entities`) — `entities_in_topic(topic)`: the people/orgs
  the topic's insights mention (`Insight→MENTIONS→Entity`), ranked by mention frequency,
  rendered as `tev-entity-chip` chips that open each entity's Person/Topic rail.

---

## Action buttons

Below the header, a row of two equal-width buttons:

- **View in graph** -- navigates to the Graph tab and focuses/centers on this topic's
  node in the Cytoscape canvas. Uses `primary` token.
- **Search this topic** -- prefills the semantic search panel with the topic label.
  Uses `primary` token. Consistent with existing "Search topic" affordance in Digest.

**As built (2026-10-05).** Since the node-view unification the topic view renders inside the
rail's `NodeDetail`, and these actions live in its topic shortcut row:
**Prefill semantic search** (`node-detail-topic-prefill-search`), **Set Search topic filter**
(`node-detail-topic-explore-filter`) and, only when the Graph tab is not showing, **View in
graph** (`node-detail-topic-view-in-graph`), which opens the Graph with the topic focused. The
standalone view's own row (`topic-entity-view-go-graph` / `-prefill-search`) renders only
outside `NodeDetail`, which no surface uses today.

---

## Graceful degradation

All degradation states use `muted` text and honest language:

- Missing `temporal_velocity` -> Timeline section shows: "Run `podcast enrich` to
  generate topic analytics."
- Missing `topic_cooccurrence` -> Related Topics section is hidden entirely.
- Missing GIL Insights -> Insights section shows honest empty state (see above).
- Missing `grounding_rate` -> Person grounding badges hidden; chips still show.
- Core artifacts only -> Header shows episode count from KG MENTIONS scan; Timeline
  hidden; Insights hidden; Related Topics hidden. View is still useful for basic
  topic identity.

---

## Accessibility

- All interactive elements (topic chips, person chips, buttons, timeline bars) are
  keyboard-focusable and have visible focus indicators using UXS-001 `focus-ring`
  token.
- Screen reader: panel announces "Topic: [name]" on open. Trend badge, section
  headings, and empty states use `aria-label` or `aria-live` for dynamic content.
- Colour is not the sole differentiator for intent tokens -- trend badges include
  both icon and text label; grounding badges include percentage text.
- Minimum contrast: all text meets WCAG 2.1 AA (4.5:1 for `text-sm`, 3:1 for
  `text-lg`).

---

## E2E contract

New visible labels and selectors require updates to the
[E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md)
before or with implementation. Key surfaces:

- Right rail panel with `aria-label="Topic"` (use `exact: true` in automation)
- Topic header, trend badge, timeline chart
- Insights list, person chips, related topic chips
- "View in graph" and "Search this topic" buttons
- All degradation empty states

---

## Revision history

| Date       | Change                                                         |
| ---------- | -------------------------------------------------------------- |
| 2026-04-13 | Initial draft (PRD-026 companion)                              |
| 2026-04-19 | Entry points: Library rows per UXS-003; InsightCard anchor     |
| 2026-06-05 | PRD-033 FR4.2: cross-show + key-voices sections (#886)         |
