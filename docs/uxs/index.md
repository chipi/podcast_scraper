# UX Specifications (UXS)

## Purpose

UX Specifications define the **experience and visual contract** for user-facing surfaces:
layout density, **semantic design tokens** (color, type, spacing), key interaction patterns,
accessibility expectations, and checklists for review.

They complement:

- **PRDs** -- what and why (requirements, success metrics)
- **RFCs** -- technical how (APIs, architecture, implementation)
- **ADRs** -- durable architectural *decisions* (token detail stays in UXS, not ADRs)

## When to create a UXS

Create a UXS when a feature introduces or significantly changes **UI** (web viewer, local
server UI, dashboards maintained in-repo). Skip for pure CLI behavior unless you explicitly
standardize terminal presentation.

## How UXS fits the lifecycle

1. PRD may list **Related UX specs** for features with a meaningful UI.
2. RFC references the same UXS so implementation maps tokens to code (`tailwind.config`,
   `:root` CSS variables, Cytoscape/Chart.js themes).
3. GitHub issues can link PRD + RFC + UXS for a single source of truth.

See [Engineering Process](../guides/ENGINEERING_PROCESS.md) for the full PRD / RFC / ADR flow.

## UXS vs RFC boundary

A UXS owns the **static visual contract**: tokens, type scale, layout grid, component
appearance, and accessibility targets. The RFC owns **behavioral rules**: animation
timing, debounce intervals, resize/collapse logic, data-fetching strategies, and keyboard
shortcut maps.

**Rule of thumb:** if the specification changes a CSS variable or a Tailwind class, it
belongs in the UXS. If it changes a `setTimeout`, an event handler, or a state machine
transition, it belongs in the RFC. When a section could live in either document, prefer
the RFC and reference the UXS for the visual aspect only.

This boundary will sharpen over time. When reviewing a UXS, flag any bullet that describes
*when* or *how often* something happens (rather than *how it looks*) as a candidate to
move into the RFC.

**Workbench — IA vs visuals vs behavior:** For **`web/workbench/`**, **[WORKBENCH_IA.md](WORKBENCH_IA.md)** is the canonical spec for **shell information architecture** (regions, the three navigation axes, persistence and clearing, first-run behavior, and cross-surface flows). **UXS** (**[UXS-001](UXS-001-workbench.md)** and feature **UXS-002+**) define the **static visual contract** (tokens, typography, density, component styling) for those regions and surfaces. **[RFC-062: Workbench](../rfc/RFC-062-gi-kg-viewer-v2.md)** (and feature RFCs) own **behavioral** rules: animation timing, debounce, resize/collapse logic, and keyboard shortcut maps. Do not duplicate full shell IA in UXS-001 — link **WORKBENCH_IA** instead.

## Status lifecycle

| Status         | Meaning                                                                |
| -------------- | ---------------------------------------------------------------------- |
| **Draft**      | Under review; tokens and rules may change before implementation begins |
| **Active**     | Authoritative; implementations should conform to this spec             |
| **Superseded** | Replaced by a newer UXS (link the replacement in revision history)     |

## Living documents and ship boundary

UX specifications are **living documents** for product UI: they are created or extended
**when building new surfaces**, then **updated whenever shipped behavior changes** so
**Active** UXS stays aligned with what users see in the built app.

**Draft versus Active:** **Draft** UXS may trail or lead `main` while work is in motion;
temporary gaps between a branch and the index are normal. When a feature **merges**,
resolve Draft work (promote, fold into an existing Active UXS, or supersede) so
**Active** UXS does **not** stay authoritative for chrome that never shipped.

**RFCs:** RFCs record technical design and often keep a longer historical arc (for example
**Completed** viewer RFCs). UXS tracks the **current** visible and interaction contract
for reviewers and E2E more tightly; keep both linked from issues and PRs.

**Same delivery:** Prefer updating UXS in the **same PR** as viewer changes (or an
immediate docs follow-up in the same release train). See [Conventions](#conventions)
for the E2E surface map and UXS order.

## UXS architecture

**Shell information architecture** (regions, axes, persistence, first-run states)
is centralized in **[WORKBENCH_IA.md](WORKBENCH_IA.md)**. UXS-001 holds tokens and
shared components; WORKBENCH_IA holds *where* things live in the app chrome.

The viewer UXS is split into a **shared design system hub** (UXS-001) and
**per-feature specs** (UXS-002+). Each feature UXS references UXS-001
for tokens, typography, and shared conventions. This keeps individual specs short
(2-4 pages) while the shared foundation stays in one place.

**Where a surface renders.** Each UXS says which parts the public Workbench draws itself and which it does not. The convention is **(a)** drawn by the Workbench, **(b)** a slot the Workbench provides that only a registered extension fills (the extension point is named; `web/workbench/src/extensions/index.ts`), and **(c)** removed from public, and either drawn by the private viewer (Studio) or retired. Without a downstream build's extensions, the (b) and (c) parts are absent. A "Where it renders" paragraph near the top of a spec lists its (b) and (c) items.

## Conventions

- **Browser E2E + UXS (Workbench):** Anyone changing **viewer UX** (including AI agents)
  should treat **docs + tests** as part of the same change, in order:
  **(1)** [E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md)
  (Playwright contract: `getByRole` strings, hooks, entry flows),
  **(2)** `web/workbench/e2e/*.spec.ts` and helpers -- run **`make test-ui-e2e`**,
  **(3)** the relevant feature UXS when **tokens, layout density, or stated experience rules**
  change (not only when tests fail). See
  [E2E Testing Guide](../guides/E2E_TESTING_GUIDE.md#when-you-change-viewer-ux-required-workflow)
  and [GitHub #509](https://github.com/chipi/podcast_scraper/issues/509). Meta / rollout for **WORKBENCH_IA inside UXS**: [GitHub #623](https://github.com/chipi/podcast_scraper/issues/623).
- **IDs:** `UXS-NNN` with three digits (see table below for the next number).
- **Files:** `docs/uxs/UXS-NNN-kebab-case-slug.md`
- **Length:** Keep specs short (about two to four printed pages). Split or move narrative
  to an RFC if a doc grows too large; keep UXS as the token table and principles.

## Active UX specifications

Authoritative specs; current implementations should conform
(see [status lifecycle](#status-lifecycle)).

| UXS | Title | Related PRDs / RFCs | Description |
| --- | ----- | ------------------- | ----------- |
| [UXS-001](UXS-001-workbench.md) | Workbench (Shared Design System) | PRD-003, PRD-017, PRD-019; RFC-062 | Shared tokens, typography, layout, states, accessibility, components; shell regions / navigation → [WORKBENCH_IA](WORKBENCH_IA.md) |
| [UXS-002](UXS-002-corpus-digest.md) | Corpus Digest | PRD-023; RFC-068 | Digest tab: topic bands, recent episodes, rolling window |
| [UXS-003](UXS-003-corpus-library.md) | Corpus Library | PRD-022; RFC-067 | Library tab: feed/episode catalog, Episode subject rail, filters |
| [UXS-004](UXS-004-graph-exploration.md) | Graph Exploration | PRD-024; RFC-069, RFC-076 | Graph chrome, canvas, overlays, node detail; **camera framing** + selection/dimming contract for focus hand-offs and single-tap |
| [UXS-005](UXS-005-semantic-search.md) | Semantic Search | PRD-021; RFC-061 | Search panel: query, advanced filters, result cards, insights modal |
| [UXS-006](UXS-006-dashboard.md) | Dashboard | PRD-025; RFC-071 | Dashboard tab: briefing + Coverage / Intelligence / Pipeline (normative spec in UXS-006) |
| [UXS-007](UXS-007-topic-entity-view.md) | Topic Entity View | PRD-026 | The topic rail panel: episodes, mentions over time, insights and who said them |
| [UXS-009](UXS-009-position-tracker.md) | Position Tracker | RFC-062 | A person's positions on a topic over time; the public Workbench keeps the slot, an extension draws the panel |
| [UXS-010](UXS-010-person-profile.md) | Person Profile | PRD-029; RFC-094 | The person rail view with Profile and Positions tabs; the sections come from extensions |
| [UXS-015](UXS-015-operator-shows-library.md) | Operator Shows Library (shows-first browse) | PRD-044; RFC-104 | Shows-first browse in the operator Library tab: shows grid → show detail → cross-linked episode list (covers + descriptions). Reuses `PodcastCover` + `focusEpisode`; no backend change. Inherits UXS-001; episode row from UXS-003. |
| [UXS-016](UXS-016-query-workspace.md) | Query Workspace | PRD-045; RFC-107 | Search as a main tab: the filter chip bar, result-set operators, saved and recent queries |
| [UXS-017](UXS-017-share-cards.md) | Shareable cards | — | The one server-rendered card (`server/og/card.py`) for every shared kind and the highlight quote card; OG unfurls and the app's Share card use the same image. |
| [UXS-018](UXS-018-operator-ops-and-admin.md) | Operator Ops and Admin tabs | #1128; ADR-113, ADR-142 (not in this repository) | Ops (source cards, LLM gateway, resilience + reset, token/cost usage) and Admin (users, extension-registered panels, graph analytics + replay). Admin-only, server-enforced. Inherits UXS-001. |
| [UXS-019](UXS-019-news-in-the-public-viewer.md) | News in the public viewer | RFC-134; ADR-179, ADR-180 | News 1.0: the search Type chip, the news result row and the article card in the subject rail; title, summary and a link out, never the article's text. Later items listed. Inherits UXS-001. |

## Templates

- [UXS template](UXS_TEMPLATE.md) -- copy when adding `UXS-NNN-*.md`
