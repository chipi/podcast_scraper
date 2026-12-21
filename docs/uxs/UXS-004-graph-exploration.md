# UXS-004: Graph Exploration

- **Status**: Active
- **Authors**: Podcast Scraper Team
- **Parent UXS**: [UXS-001: Workbench](UXS-001-workbench.md) -- shared tokens,
  typography, layout, states
- **Related PRDs**:
  - [PRD-024: Graph Exploration Toolkit](../prd/PRD-024-graph-exploration-toolkit.md)
- **Related specifications** (design docs under `docs/rfc/`):
  - [Graph exploration toolkit](../rfc/RFC-069-graph-exploration-toolkit.md)
  - [Workbench](../rfc/RFC-062-gi-kg-viewer-v2.md)
  - [Progressive graph expansion (cross-episode)](../rfc/RFC-076-progressive-graph-expansion.md) (`onetap` rail, `dbltap` expand/collapse, `POST /api/corpus/node-episodes`)
- **Implementation paths**:
  - `web/workbench/src/components/graph/GraphCanvas.vue`
  - `web/workbench/src/components/episode/EpisodeDetailPanel.vue` (**Open in graph** hand-off)
  - `web/workbench/src/utils/graphEpisodeMetadata.ts` (corpus episode → Cytoscape id; metadata + episode-id fallback)
  - `web/workbench/src/components/graph/GraphStatusLine.vue` (summary **counts** strip + bottom-bar **lens** row; `docs/architecture/VIEWER_GRAPH_SPEC.md`)
  - `web/workbench/src/components/graph/GraphBottomBar.vue` (minimap / re-layout / lens centre / zoom+PNG+optional Gestures / collapse)
  - `web/workbench/src/components/graph/GraphFilterBar.vue` + `chips/{GraphFeedChip,GraphTypesChip,GraphEdgesChip,GraphDegreeChip}.vue` (#658 chip-bar replaces the legacy `GraphFiltersPopover.vue` ⚙ popover with per-dimension chips)
  - `web/workbench/src/components/graph/GraphGestureOverlay.vue` (one-time gesture discovery overlay)
  - `web/workbench/src/components/graph/GraphNodeRailPanel.vue`
  - `web/workbench/src/components/graph/NodeDetail.vue`
  - `web/workbench/src/components/shared/TranscriptViewerDialog.vue`
  - `web/workbench/src/components/graph/GraphConnectionsSection.vue`
  - `web/workbench/src/components/graph/GraphNeighborhoodMiniMap.vue`
  - ~~`web/workbench/src/components/explore/ExplorePanel.vue`~~ (retired)
  - `web/workbench/src/utils/cyGraphStylesheet.ts`
  - `web/workbench/src/utils/cyCoseLayoutOptions.ts` (COSE tuning for topic clusters + semantic edge lengths)
  - `web/workbench/src/utils/parsing.ts` (Cytoscape node data: `shortLabel`, `recencyWeight`, `confidenceOpacity`, canonical `edgeType`)
  - `web/workbench/src/utils/topicClustersOverlay.ts` (corpus **TopicCluster** compound parents)
  - `web/workbench/src/stores/graphExplorer.ts` (graph-only time lens + layout prefs; seeded from Digest/Library lens once)
  - `web/workbench/src/utils/graphEpisodeSelection.ts` (graph lens filter + scored episode cap before corpus load)
  - `web/workbench/src/stores/graphFilters.ts`
  - `web/workbench/src/stores/graphNavigation.ts`
  - `web/workbench/src/stores/graphExpansion.ts` (cross-episode expand seed → appended paths)
- **Shell IA:** [WORKBENCH_IA.md](WORKBENCH_IA.md) — canonical shell layout, navigation axes, subject rail, status bar, first-run behavior

---

**Where it renders (2026-11-17).** The Workbench draws the canvas, filter chips (Feed, Types, Edges, Degree), the bottom bar, the gesture overlay and the node detail panel with its Details, Enrichment and Neighbourhood tabs (`NodeDetail.vue:808,847,865`). It also draws **NodeEpisodesSection** (`node-episodes`) in Details for Topic, Person and Organization nodes: the 10 newest episodes from `POST /api/corpus/node-episodes`, with "(10 newest of N)" (`NodeDetail.vue:1079`).

Slots that only a registered extension fills:

- Node detail sections in regions `header`, `overview`, `body`, `after-aliases`, `details`, extra rail tabs and the neighbour list: `nodeDetailExtensions` (`NodeDetail.vue:165,611`). An Insight's own blocks and the Quote transcript affordance are these.
- Graph chips, panels, lenses, stylesheet rules and canvas behaviour: `graphFilterBarChips`, `graphBottomBarChips`, `graphPanels`, `graphLenses`, `graphStylesheet`, `graphCanvasPlugins` (line refs in [UXS-001](UXS-001-workbench.md)).

Removed from public: the topic **Timeline** (the private viewer's) (`node-detail-inline-timeline*`, `node-detail-topic-timeline`; moved out earlier) and the topic perspectives tab (`NodeTopicPerspectives`) and `TopicConversationArc` (both the private viewer's), and the topic timeline dialog (`TopicTimelineDialog`, removed 2026-11-17, in neither repo). None of those names or ids is in `web/workbench/src`. The **Explore** panel is retired (`ExplorePanel.vue` does not exist; `stores/shell.ts:38-48`). The **TopicCluster** compound parents loaded from `GET /api/corpus/topic-clusters`: no fetch of that route is in `web/workbench/src`; which extension supplies them: not checked. Without extensions, the slots and the removed parts above are absent.

## Summary

For shell layout, the three navigation axes, subject rail persistence and clearing, status bar, and first-run empty corpus behavior, see **[WORKBENCH_IA.md](WORKBENCH_IA.md)**. This document specifies the **Graph** tab only (toolbar, canvas, overlays, node detail in the subject rail, and graph-specific chrome).

The Graph tab provides a Cytoscape-powered interactive graph canvas for exploring
merged GI/KG artifacts.

### Default graph load (corpus API + local files)

- **Graph lens (`graphLens`):** Independent from Digest/Library **Published on or after** (`corpusLens`). On first **Graph** tab visit per browser session, the graph lens is **seeded** from the shared corpus lens; if Library/Digest is **all time**, the graph defaults to **last 7 days** instead of loading the whole corpus. Changing Digest/Library filters **does not** change the graph lens after seed; changing the graph lens **does not** change Digest/Library.
- **Episode cap:** The merged graph loads at most **15** episodes (tunable in [UXS-001](UXS-001-workbench.md)) from the current graph lens window. Episodes are **ranked by score** (recency within the window + topic-cluster bonus when `topic_clusters.json` is available; tie-break newer publish), not “newest 15 only”. **`(capped)`** appears in the **counts** strip (`graph-status-line`) when more episodes matched the window than the cap (hidden while RFC-076 cross-episode expansion adds rows).
- **Stats strip + time lens (full merged graph):** **`data-testid="graph-status-line"`** is **counts only** — muted **`text-[10px]`** row at the **top** of the graph card (**Showing … · N episodes · M nodes · C components**; **`graph-status-component-count`**; **`graph-status-episode-count`** / **`graph-status-node-count`** with optional **`k`** suffix on large node counts). **`data-testid="graph-gesture-overlay-reopen"`** (**Gestures**) sits on the **same strip, right-aligned**, and reopens the gesture overlay **without** clearing `localStorage`. The **graph time lens** (**`data-testid="graph-status-lens-selector"`**, presets **7d / 30d / 90d / All**, **`data-testid="graph-status-since-input"`**, optional **`data-testid="graph-status-reset"`** after RFC-076 **expand**) renders in **`data-testid="graph-bottom-bar-centre"`** as **`data-testid="graph-status-line-controls"`** (same **Digest-style** active ring on presets / custom **Since**). Changing the lens clears RFC-076 expansion and reloads the graph from the API list (or re-filters local file picks). When there is **no** full merged-graph strip (e.g. some offline slices), **Gestures** stays in the **bottom bar** right zone instead. Normative test ids: [E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md) (**Graph shell** row).
- **Search highlight chip:** When search (or library) highlights are active, **`data-testid="graph-search-highlight-chip"`** appears in a **thin row between** the stats strip and the **Types** toolbar — not in the bottom bar.
- **Default node types:** **Quote**, **Speaker**, and **Episode** checkboxes start **off** for a cleaner first read; a **reset** affordance (**`data-testid="graph-types-reset"`**) inside the Types chip popover appears when the user deviates from defaults. After #658 each filter dimension is a separate chip (**Feed** / **Types** / **Sources** / **Edges** / **Degree**) — non-default values surface in the chip's own active label (e.g. `Types: 2 of 5 ▾`) instead of a separate ⚙ warning dot.

Full spec: [Viewer graph spec — Graph initial load](../architecture/VIEWER_GRAPH_SPEC.md#graph-initial-load).

When **`GET /api/corpus/topic-clusters`** returns clustering JSON,
the graph adds **TopicCluster** parent nodes (dashed compound outline) and sets
Cytoscape **`parent`** on member **Topic** nodes whose bare id matches **`topic:…`** members.
Payload **v2** uses **`graph_compound_parent_id`** (`tc:`…) for those parents; **`cil_alias_target_topic_id`**
is for CIL aliases only, not for graph ids.
This UXS defines the visual contract for graph chrome:
toolbar, bottom bar, filters popover, minimap, degree filter, node detail rail, and
neighborhood visualization. On the **main graph canvas**, node captions default to
the **side** of the disc (dynamic `text-margin-x` — a Cytoscape node
stylesheet property, not a Tailwind class) with a canvas-tinted halo so edge
splines stay readable; **above** / **below** placement remain available via the shared
Cytoscape stylesheet builder. COSE and the rail mini-map use slightly looser spacing.
All tokens reference [UXS-001](UXS-001-workbench.md).

**Topic cluster context (phase 1):** When **`topic_clusters.json`** is loaded (API corpus
path), the **graph node detail rail** for a **Topic** that is a cluster member shows a **Topic cluster:**
line with the cluster **`canonical_label`** and a help tip. **Primary selection** stays on the Topic
node; **TopicCluster** compound parents remain graph grouping chrome.

When the user selects a **TopicCluster** compound node, the rail shows **Member topics** (rows from
`topic_clusters.json`: label, `topic:…` id, optional **Focus** when that Topic exists in the merged
graph, or a warning when the member is not in the current view). **Hide topics on graph** / **Show
topics on graph** toggles visibility of member Topic nodes on the Cytoscape canvas (compound outline
may remain). The header uses avatar **TC** and a **Topic cluster** badge line. **Cluster neighborhood**
(minimap) shows the compound, member topics, and **one hop outward from any member** (not ego of the
compound alone). **Connections to other nodes** lists edges from member topics to the rest of the
graph; each row can show **Via:** which member topic(s) that edge comes from when merged. Duplicate
neighbors by id are merged.

Later phases may extend **Show on graph** and search highlighting — see [UXS-005](UXS-005-semantic-search.md).

**Progressive cross-episode expansion:** With a healthy corpus path, **double-activation** (Cytoscape **`dbltap`**; mouse: **double-click**, touch: **double-tap**) without Shift on an
eligible **Topic**, **Person**, or **Entity** node (canonical `topic:` / `person:` / `org:` id, degree
greater than one) loads additional episodes whose `bridge.json` lists that identity via
`POST /api/corpus/node-episodes`, appending GI/KG paths into the merged graph. A **second**
double-activation on the same node **collapses** that expansion by removing those appended paths.
**Single activation** uses Cytoscape **`onetap`** so the episode or graph-node rail opens after the
`dbltap` debounce window and does not fire on an expand gesture. A thin **strip**
above the graph (`data-testid="graph-expansion-truncation-line"`) shows truncation, empty-result,
or error text when applicable, with **Dismiss**.

**Cross-episode expand rings on the canvas:** Eligible nodes show a **teal** border only when the corpus library reports at least one **other** episode’s GI/KG for that identity that is **not** already merged into the graph (plain **dbl-click** merges those paths). After expand, the **seed** node shows a **blue** border until you collapse. **Ring semantics** and non-obvious gestures (Shift neighbourhood expand, Shift+drag box zoom, plain double-click expand/collapse) are explained in the **Gesture discovery overlay** below, not in a persistent toolbar sentence.

**RFC-076 state vs full graph reload:** A normal **`artifacts.loadSelected()`** (default) clears **`graphExpansion`** in the Pinia store **before** refetching merged GI/KG so `expandedBySeed` never points at artifact paths that are no longer in the selection. That applies to graph **lens** changes, corpus **auto-sync** when the capped episode slice changes, **Digest/Library → graph** handoffs (`loadRelativeArtifacts`), **Dashboard → Load into graph**, **Refresh graph** on the overview, and any other path that replaces the merged load without using expand/collapse internals. **`appendRelativeArtifacts`** and **`removeRelativeArtifacts`** (progressive expand / collapse) call **`loadSelected({ preserveExpansion: true })`** so the merged graph can reload while unrelated expand seeds stay consistent until the UI updates the record. Normative detail: [RFC-076 — Expansion reset vs full reload](../rfc/RFC-076-progressive-graph-expansion.md#expansion-reset-vs-full-reload).

---

## Camera framing and selection (merged graph)

**User-visible contract** (Cytoscape canvas + subject rail):

1. **Cross-panel focus** — When the app moves focus onto a node **from outside the canvas** (pending focus / `requestFocusNode`: Digest **topic band** hit rows that land on Graph, **Open in graph** from the Episode rail, Library → Graph with focus, Semantic Search **Show on graph**, etc.), after the merged graph finishes its layout pass the canvas **selects** that node, applies **selection dimming** (see *Selection dim* under **Graph visual styling** below), updates the **subject rail**, and runs one **short animated pan/zoom** so the focal element(s) are **centered** in the viewport. Some handoffs pass **extra graph ids** so the camera’s bounding box can include a related compound (e.g. TopicCluster) while **primary selection** stays on the main id — see [UXS-005 — Results](UXS-005-semantic-search.md#results) (**Show on graph**).

2. **Single-tap on the canvas** — A normal **single** activation on a node (Cytoscape **`tap`** + debounced **`onetap`**; opens the Episode or graph-node rail) runs the **same** camera animation as cross-panel focus. The newly inspected node should not stay parked at the edge of the viewport while the rail updates. **Double** activation remains **RFC-076** expand/collapse on eligible seeds (**`dbltap`**); **`onetap`** is debounced so a double-click expand does not open the rail first.

3. **Minimum zoom during focus animation** — The animation uses at least **`GRAPH_FOCUS_FRAME_MIN_ZOOM`** (**1.3×**, roughly **130%** in the bottom zoom readout) unless the user was already zoomed in further (`max(current zoom, constant)` in `GraphCanvas.vue`). This keeps hand-offs readable without zooming “into your face” as aggressively as earlier **1.6×** defaults.

4. **Stable episode neighbourhood after hand-off** — After **Open in graph** (or any path that focuses an **Episode** on the merged slice), **1-hop neighbourhood dimming** must remain on the intended episode and its neighbours once layout settles — not revert to **uniform full brightness** a second or two later. Corpus **metadata path** strings and graph **Episode** row text can diverge (punctuation, apostrophes, normalisation); the product resolves the Cytoscape episode node by **metadata match first**, then **stable corpus episode id**, and must **not** discard a **valid** stored graph episode id when a path-only match fails.

**Implementation anchors:** `GraphCanvas.vue` (`animateCameraToFocusedNode`, `tryApplyPendingFocus`, `onetap` handler), `EpisodeDetailPanel.vue`, `graphEpisodeMetadata.ts`, Pinia **`subject`** (`graphConnectionsCyId`) and **`graphNavigation`** (`pendingFocusNodeId`, optional `pendingFocusCameraIncludeRawIds`).

---

## Graph visual styling (Cytoscape)

Normative numbers and formulas live in the [Viewer graph spec — Graph visual styling](../architecture/VIEWER_GRAPH_SPEC.md#graph-visual-styling) (tracks [GitHub #608](https://github.com/chipi/podcast_scraper/issues/608)). This subsection states the **user-visible contract** only.

**Phase 1 (stylesheet + wiring):**

- **Node hierarchy:** Disc sizes follow type tiers (Insight / Topic largest; Episode / Speaker / Podcast smallest; **Entity_person** and **Entity_organization** map to the Person vs Entity tiers in the WIP table). **TopicCluster** compounds use a faint **`kg`** fill tint, dashed **`kg`** border, and padding so members read as one region.
- **Edges:** Each relationship is distinguished by stroke width, dash pattern, colour (**`gi`**, **`kg`**, **`primary`**, **`muted`** tokens), and arrowheads where applicable. Edge data uses **`edgeType`** (canonical uppercase in `parsing.ts`), not a generic `type` field. Unknown types fall back to a muted neutral stroke. **Synthetic** `_tc_cohesion` edges stay invisible. **No edge labels** on the canvas (type is read from stroke alone).
- **Selection dim:** When a node is selected, unrelated nodes and edges drop in opacity; the **focused** node stays at full strength (times **recency**); **1-hop neighbours** read slightly softer (**~85%** × recency) than the focus node (`graph-dimmed`, `graph-focused`, `graph-neighbour`, `graph-edge-dimmed`, `graph-edge-neighbour`). Dimming composes with **search-hit** and **RFC-076** expand rings (teal eligible / blue seed) without stripping those cues. **At most one** graph node is selected in normal use (**multi-select is not supported**).
- **Motion:** Opacity transitions use a short duration unless **`prefers-reduced-motion: reduce`**, in which case transitions are disabled when the stylesheet is built. Above 600 nodes the selection dim snaps with no transition (`SELECTION_DIM_TRANSITION_MAX_NODES`).
- **Zoom-driven labels:** Cytoscape has no min-zoom stylesheet selectors. **`GraphCanvas.vue`** (and the episode-rail **`GraphNeighborhoodMiniMap`**) call **`syncGraphLabelTierClasses`** from **`cyGraphLabelTier.ts`** so every node carries exactly one of **`graph-label-tier-none`**, **`graph-label-tier-short`**, or **`graph-label-tier-full`**, driven by **zoom** (main graph) or post-**fit** zoom (minimap). Constants **`GRAPH_LABEL_ZOOM_NONE_MAX`** (**0.5**) and **`GRAPH_LABEL_ZOOM_SHORT_MAX`** (**1.0**) match the WIP table. Tier 1–2 types use **`data(shortLabel)`** in the short band; full **`data(label)`** in the full band. Tier-1/2 set matches the WIP list (Insight, Topic, TopicCluster, Entity_person, Entity_organization).
- **Label collisions (2026-11-17):** labels never draw over each other on the main graph. **`cyGraphLabelCollision.ts`** keeps labels greedily by priority (the selected node, its neighbours, then degree) and gives the rest **`graph-label-collides`** (text hidden, node kept). It runs after each layout pass, when the zoom crosses a label tier, on select/unselect and on drag end; label sizes are in graph units, so overlap does not change with pan or zoom within a tier. Tapping a node lifts its neighbours' labels.

**Phase 2 (data-driven accents, additive):**

- **Recency:** Nodes get **`recencyWeight`** from the episode **publish** date when resolvable; default **1.0** when missing. Combined with selection dim via a single opacity function on nodes.
- **Insight confidence:** **`confidenceOpacity`** on Insight nodes (default when the GI field is absent). **`background-opacity`** on the Insight fill reads this value.
- **Topic degree heat:** After each layout pass, **Topic** nodes get **`degreeHeat`** from graph degree (capped by **`maxDegree`**). **Border width is 0** when heat is **0** so hubs do not add a baseline ring next to expand/search styling; width ramps once heat is positive. High-heat nodes may gain **`graph-topic-heat-high`** (glow).
- **Search-context emphasis (PRD-033 FR5.1, #887):** while a search context is active (`activeSearchContext`, RFC-094 OQ-2), nodes whose episode is relevant get the **`context-relevant`** class — a **size bump + `primary` ring** — so the canvas reflects *retrieval relevance*, not only degree. Distinct from the yellow **`search-hit`** ring (direct hits) and composes with selection dim. Applied/cleared reactively by `GraphCanvas.applyContextEmphasis`. *(FR5.2 edge-confidence weighting already ships for `ABOUT` edges; always-on node-size-by-density remains the opt-in degree lens.)*

Tuning knobs for COSE semantics, label zoom breakpoints, and **`maxDegree`** are listed as **Open** under [UXS-001 — Tunable parameters](UXS-001-workbench.md#tunable-parameters).

---

## Gesture discovery overlay

A **one-time, dismissible** overlay on the graph canvas teaches gestures and ring colours the first time the user sees a **non-empty** merged graph in this browser profile, unless they already dismissed it (`localStorage` key **`ps_graph_hints_seen`** set to **`1`**). Persistence is **per browser profile** (until storage is cleared), not per browser session. Full visual and interaction spec: [Viewer graph spec — Graph gesture overlay](../architecture/VIEWER_GRAPH_SPEC.md#graph-gesture-overlay).

**Mounting context:** [`App.vue`](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/src/App.vue) mounts [`GraphTabPanel`](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/src/components/graph/GraphTabPanel.vue) only when the **Graph** main tab is active (`v-if="mainTab === 'graph'"`), and [`GraphCanvas`](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/src/components/graph/GraphCanvas.vue) mounts only when artifacts display — the overlay does not need a separate `mainTab` prop unless that shell layout changes.

**Dismiss:** primary control **Got it** (`data-testid="graph-gesture-overlay-dismiss"`), backdrop click outside the card (`@click.self` on the overlay root; card uses `@click.stop`), and **Escape** via a `window` `keydown` listener (capture) that ignores **Escape** when focus is outside the overlay (e.g. **Since** (`graph-status-since-input`) in the bottom bar lens row, **⚙** filters popover, or **Fit** / zoom in the bottom bar) so graph chrome stays predictable.

**Accessibility:** `role="dialog"`, `aria-modal="true"`, heading **Graph gestures** referenced with `aria-labelledby`, initial focus on **Got it** after open; on dismiss, focus returns to the graph canvas host for keyboard continuity.

**Surface map:** overlay root `data-testid="graph-gesture-overlay"`. **`data-testid="graph-gesture-overlay-reopen"`** (**Gestures**) reopens the card **without** clearing `localStorage`: **right** on the **stats** strip when a full merged graph is loaded, otherwise in the **bottom bar** right zone (same test id in both places).

---

## Graph chrome (toolbar, bottom bar, filters popover)

Normative layout and test ids: **Graph chrome** (this section) and [E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md) (**Graph shell** row).

- **Filter chip bar (#658, `data-testid="graph-filter-bar"`):** Replaces the legacy `graph-toolbar-types` Types row + ⚙ popover. Per-dimension chips: **Feed** (`graph-chip-feed`), **Types** (`graph-chip-types`, popover hosts the per-type checkboxes + swatches + `graph-types-reset`), **Edges** (`graph-chip-edges`), **Degree** (`graph-chip-degree`); a build's registered chips (`graphFilterBarChips`) sit after Feed. Each chip's label switches from `Type ▾` (default) to `Type: detail ▾` when active. Pointerdown outside / Escape close popovers (shared `useFilterChipPopover` composable).
- **Bottom bar (`data-testid="graph-bottom-bar"`):** Under the canvas; optional collapse (**`graph-bottom-bar-toggle`** / **`graph-bottom-bar-expand`**, **`ps_graph_bottom_bar_collapsed`**, **Alt+B**). **Left:** **`graph-minimap-toggle`**, **`graph-relayout`**, **`graph-layout-cycle`** (cycles layout algorithm and re-layouts). **Centre (full merged graph):** **`graph-bottom-bar-centre`** — **`graph-status-line-controls`** / **`graph-status-lens-selector`** (lens presets, **Since**, optional **Reset**). **Right:** **`role="toolbar"`** — **Fit**, **−** / **+** / **100%**, optional **Gestures** (only when the stats strip is absent), **PNG** (2× full graph); toolbar **`aria-label`** omits “gestures” when that button is hidden. (Legacy floating zoom / layout strips on the canvas were removed in favour of this bar.)
- **Minimap:** Lower-left on the canvas host; **`graph-minimap-close`** (**×**) on the frame; visibility toggled from the bottom bar **⊞** control and the close button.

---

## Node detail (subject rail)

**Graph node subject rail (`GraphNodeRailPanel`, `NodeDetail` with `embed-in-rail`):** the
**`GraphNodeRailPanel`** mounts inside **`SubjectRail`** whenever **`subject.kind === 'graph-node'`**
(including when the main tab is **Digest**, **Library**, or **Dashboard**). Prefill handoffs
switch the **left** rail to the **Search** tab and fill **Search** filters (~~Explore~~ is retired); they do **not**
replace the right column. A pill **tablist** sits under the node header — **Details** (default) vs **Neighbourhood** — **`data-testid`** **`node-detail-rail-tab-details`** / **`node-detail-rail-tab-neighbourhood`**. The scroll body shows either node content (**Details**) or **`graph-connections-section`** (**Neighbourhood**); the active tab resets to **Details** when the focused graph node id changes. If the center id is not in the merged slice, **Neighbourhood** shows **`node-detail-rail-neighbourhood-unavailable`** instead of an empty panel. In the rail the node **Type** is the panel heading (**Topic**, **Person**, **Organization**, **TopicCluster**, …); `NodeDetail`'s own kind row (**`node-detail-kind-row`**, Type plus **`entity_kind`**) renders only un-embedded, and every current mount is the rail. Insight **L** / **G** / **S** on graph neighbors (see long **Insight** paragraph below) live under **Neighbourhood**, not **Details**. **PRD-033 FR5.3 (#887):** a graph node is never a dead-end — topic and person node **Details** embed the subject overview inline: a **Topic** node renders **Topic Entity View** (`embedded`, **`topic-entity-view`**) and a **Person** node renders **Person Landing** (`embedded`, profile view, **`person-landing-view`**). There is no separate **Open full profile →** hop (the original button, **`node-detail-open-topic-profile`** / **`node-detail-open-person-profile`**, was folded into the inline views; `NodeDetail.test.ts` asserts it is gone). Non-person entities (organizations) keep the generic node view, since Topic Entity View is topic-oriented. This **augments** NodeDetail; the graph-aware neighbourhood/expand/connections stay in place.

The header primary title (**h3**) expands vertically to fit the full label (`whitespace-pre-wrap`, `select-text`; no `line-clamp`). **Quote**, **Topic**, **Insight**, **Person**, **Speaker**, and **Entity** nodes set **`data-testid`** on that span (**`node-detail-full-quote`**, **`node-detail-full-topic`**, **`node-detail-full-insight`**, **`node-detail-full-person-entity`**) and expose a **`C`** chip stacked **under** **`?`** (**`node-detail-full-*-copy`**, same square footprint as **E** / **`?`**; native tooltip and **`aria-label`** **Copy title**, then **Copied to clipboard** / **Copy failed; try again** briefly). Other node types keep a native **`title`** on the span for hover. **Topic** optional **Aliases:** line (**`data-testid="node-detail-topic-aliases"`**) when **`properties.aliases`** is a non-empty string array (GI schema); aliases are omitted from the generic property list for topics. Below the header (above neighborhood / **Where this appears**), a compact gateway row mirrors Episode handoffs: **`data-testid="node-detail-topic-prefill-search"`** **Prefill semantic search** opens **Search** with the topic label as query (no feed filter); **`data-testid="node-detail-topic-explore-filter"`** **Set Search topic filter** (label as built, `NodeDetail.vue:926-935`; formerly ~~Set Explore topic filter~~) fills the Search **Topic contains** filter. Both are disabled when corpus/API health is not OK. ~~Topic/cluster timeline now renders **inline** inside the same **Details** panel (**`data-testid="node-detail-inline-timeline"`**) instead of opening a topic timeline modal.~~ *(Removed from public; the private viewer's. See Where it renders.)* ~~Heading switches between **Topic timeline** (single-topic `GET /api/topics/{topic_id}/timeline`) and **Cluster timeline** (merged `POST /api/topics/timeline`), and inline states use **`node-detail-inline-timeline-loading`**, **`node-detail-inline-timeline-error`**, **`node-detail-inline-timeline-empty`**, **`node-detail-inline-timeline-results`**. In this graph-node details flow there is no **`node-detail-topic-timeline`** launch button and no **`topic-timeline-dialog`** dependency.~~ **Person** / **Entity** scroll body: optional **`data-testid="node-detail-person-entity-role"`** (**SPOKEN_BY** / **SPOKE_IN** counts in the loaded slice), optional **`data-testid="node-detail-person-entity-aliases"`**, and (**`data-testid="node-detail-person-entity-prefill-search"`**, **`data-testid="node-detail-person-entity-explore-filter"`**) — compact labels **Speaker filter** / **Topic filter** (maps to **Speaker contains** vs **Topic contains**; see **`aria-label`** and **`?`** HelpTip). An **Insight**'s own blocks (grounding tip, Search shortcuts, related topics, supporting quotes and their transcript) are a downstream build's: it registers them as a `body` section (`nodeDetailExtensions`), and names the property keys they show (`hiddenProperties`) so the generic list omits them.
A body paragraph is omitted when it would only repeat that full primary label.
**`entity_kind: episode`** is not
shown as a subtitle under Insight (and similar) nodes -- the rail header already gives
the graph type. Header **E** (id), **`?`** diagnostics, and optional **Copy** are **stacked vertically**
(**E** above **`?`** above **`C`**, right-aligned) so the title column can use width for wrapping. The **subject** column header includes **Close subject panel** (**×**, **`data-testid="subject-rail-close"`**)
in addition to in-panel controls; type avatars reuse graph fill/border colors.
**Quote** transcript affordance (a downstream build's since E04 step 8b, registered as a
`details` node detail section; the platform's panel renders none of it): a compact **View transcript** (`button`, `aria-label` **View transcript**, **`data-testid="node-detail-view-transcript"`**) opens an in-app viewer (`dialog`, **`data-testid="transcript-viewer-dialog"`**, heading **Transcript**) via `GET /api/corpus/text-file`. The rail does not duplicate “open in new tab” or GI passage/audio lines — those sit in the dialog header: optional file subtitle, **Audio** timing, **Passage** (GI character span), **Open raw transcript in new tab** (**`data-testid="transcript-viewer-open-raw"`**), and a short note that highlight position is approximate when the served transcript variant differs from what GI indexed (e.g. cleaned vs raw). Body text uses monospace and `whitespace-pre-wrap`; `char_start` / `char_end` map to a highlighted range (`mark`, **`data-testid="transcript-viewer-highlight"`**) with smooth scroll. When a sibling `.segments.json` exists (Whisper-style list), a **Timeline** collapsible section (`details`, ordered list **`data-testid="transcript-viewer-timeline"`**) lists segment times and text; missing or invalid sidecar leaves that section absent. Files over the size cap (default **5 MiB**, chosen with headroom above typical dev transcripts in the tens of KiB) are not rendered in the dialog body; the user sees an explanation in the body and uses the header link for the raw file. When **`speaker_id`** is set, a muted line shows **Speaker:** *value* (below the button row when **View transcript** is available). When the quote has **`transcript_ref`** but no resolved speaker, **`GI_QUOTE_SPEAKER_UNAVAILABLE_HINT`** (**`data-testid="node-detail-quote-speaker-unavailable"`**) appears on the **same row** as **View transcript** when the API + corpus path yield an in-app **`href`**; if only a ref line is shown (no **`href`**), the same copy appears **below** that ref block (GitHub **#541** — same contract as Semantic Search supporting quotes, Explore, and the Search **Lifted GI insight** hint). When **`timestamp_start_ms`** and **`timestamp_end_ms`** are both **0**, the dialog **Audio** line still explains missing timed segments; see Development Guide (Transcript hash cache) and GitHub issue **543**.

---

## Explore panel (supporting quotes)

**Explore & query** (`ExplorePanel.vue`) is retired with Explore mode (UXS-016 §S4-shell); the component and its Playwright spec no longer exist. The supporting-quote rule it carried — a quote with text but **no** speaker fields shows the muted **#541** line, **`data-testid="supporting-quote-speaker-unavailable"`** — lives on in [UXS-005 — Results](UXS-005-semantic-search.md#results) (semantic search result cards), covered by `search-to-graph-mocks.spec.ts`.

---

## Minimap

Fixed footprint (~7.5rem tall x ~10.5rem wide, capped vs short viewports) in the
lower-left of the graph canvas host (same `overflow-hidden` region as the main
Cytoscape surface), not a viewport-fixed tile and not over the app's right rail.

---

## Density

Use existing `text-[10px]` / `border-border` patterns so toolbar and bottom bar stay compact
and scannable; minimap is a fixed footprint in the lower-left of the graph canvas host.

---

## E2E contract

[E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md) --
graph shell row.

---

## Revision history

- 2026-06-05: PRD-033 FR5: search-context node emphasis (FR5.1) + Open-full-profile button (FR5.3) (#887).
- 2026-05-06: Topic/cluster timeline moved inline in graph-node Details; no timeline popup launch in that flow.
- 2026-04-21: Graph chrome: stats strip (counts + **Gestures** when full graph); lens **centre**; search chip.
- 2026-04-21: Graph chrome: Types + **⚙** popover; bottom bar (minimap, re-layout, zoom, PNG, collapse).
- 2026-04-21: 100%: `zoom(1)` then `center(:visible)`; clears debounced zoom-out recenter.
- 2026-04-21: Camera: hand-off + single-tap share focus anim; min zoom 1.3x; stable episode dim.
- 2026-04-20: Episode cap: scored pick (recency+cluster); store=graphExplorer; **Reset** + E2E ref.
- 2026-04-19: Default graph load: graphLens, cap, stats strip; Q/S/E off (VIEWER_GRAPH_SPEC).
- 2026-04-19: RFC-076: loadSelected clears graphExpansion; preserveExpansion on append/remove.
- 2026-04-10: Initial content (in UXS-001).
- 2026-04-13: Extracted from UXS-001 into standalone UXS-004.
- 2026-04-15: Quote node: 0ms audio timing explained (#543).
- 2026-04-15: In-app transcript dialog + segments timeline (#546).
- 2026-04-15: Transcript rail: button-only; passage + raw link in dialog header.
- 2026-04-15: Quote rail + Explore: muted #541 hint (shared copy, UXS-005).
- 2026-04-15: Topic node detail: full label + copy block; optional aliases line.
- 2026-04-15: Insight full-text + copy; no header title for Quote/Topic/Insight.
- 2026-04-15: Quote rail #541: **`GI_QUOTE_SPEAKER_UNAVAILABLE_HINT`** (same as Search / Explore).
- 2026-04-16: Quote node detail UXS: markdown cleanup + #541 hint layout; Explore E2E ref in panel section.
- 2026-04-15: Topic node detail: Search prefill + Explore topic-filter gateway row.
- 2026-04-15: Topic node: CIL **Topic timeline** modal (#548), `cil_queries_api` shell flag.
- 2026-04-15: Topic/cluster timeline: flat blocks, middot lines; date sort (newest default).
- 2026-04-15: Insight node: meta strip, Search/Explore handoffs, supporting quotes, source episode focus.
- 2026-04-16: Insight gateway: shorter labels; items-center with Topic rows; Episode on graph + aria-label.
- 2026-04-16: Topic/cluster timeline legend: **Where we looked:** / **How to read:** (two lines); library wording.
- 2026-04-16: CIL timeline dialog: single-mode **h2** from graph node type; **Cluster timeline** unchanged.
- 2026-04-16: Topic timeline modal: legend in header HelpTip; teleport to dialog for showModal.
- 2026-04-16: Topic cluster: per-row Timeline opens single-topic CIL (not merged cluster modal).
- 2026-04-16: Graph node rail: **Details** / **Neighbourhood** tabs; connections on Neighbourhood tab only.
- 2026-04-16: Graph node rail: **Graph** tab only; stash node id; restore **Details** on return.
- 2026-04-16: NodeDetail: type + entity_kind row; top of Details (`node-detail-kind-row`).
- 2026-04-15: Insight detail: provenance, related topics, Library handoff, quote sort + collapse.
- 2026-04-15: Insight: grounding + lineage in **i** HelpTip; related topics scroll + row opens topic on graph.
- 2026-04-15: Connections L/G/S on neighbors; insight rail drops episode graph + Library buttons.
- 2026-04-17: Graph styling: WIP tiers, edges, dim, zoom label classes, Phase 2 accents.
- 2026-04-17: UXS: default **side** labels; neighbour ~85%; minimap tier sync + reduced motion.
