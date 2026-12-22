# RFC-140: The MCP server in the platform

- **Status**: Draft
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (decides the open questions); database (release order); the projects that will
  serve their own corpus over MCP
- **Related ADRs**:
  - `docs/adr/ADR-168-installed-extensions.md` (the extension contract this extends)
  - `docs/adr/ADR-170-private-repo-split-platform-common-apps.md` (public never names private)
- **Related RFCs**:
  - `docs/rfc/RFC-139-every-entity-every-source.md` (source-agnostic entities, which the tools read)

## Abstract

The MCP server, the agent-facing read layer over a corpus, lives today in a private extension.
This RFC moves the server and every tool that reads only the platform into `podcast_scraper`, and
adds two extension seams: one that verifies a bearer token, one that contributes tools. A public
project then serves its own corpus over MCP and adds its own tools; the private extension keeps
sign-in, entitlements and the tools that need its private code, and plugs them in through the
same seams.

**Architecture alignment:** the seams are new fields on `Extension` (ADR-168), discovered by
`load_extensions()` like `cli_commands`, `read_hooks` and `corpus_migrations`. Nothing in the
platform names the private package (ADR-170).

## Problem Statement

A project built only on the public platform cannot offer MCP. The server, its token check and
all its tools sit in a private extension, so every public project would have to write its own
server and keep it in step by hand.

The platform already carries most of what the server needs. Prod's `mcp` service runs
`python -m podcast_scraper.cli mcp` (the platform's CLI). The API image installs the MCP SDK
(`docker/api/Dockerfile:71`, `mcp>=1.2.0,<2.0.0`), and `make serve-mcp` starts the server over
stdio (`Makefile:816-817`). Only the server code is missing from the platform.

**Use cases:**

1. **A public project's corpus over MCP**: an install with no private extension serves its corpus
   to a local agent over stdio, and over HTTP with its own token check.
2. **An extension's own tools**: an extension adds tools for its own content (for example an
   ocean-data extension) through one hook, beside the platform's.
3. **The private product unchanged**: prod's MCP keeps its sign-in, `mcp_access` entitlement,
   tokens, tools and URLs, now plugged into the platform's server.

## Goals

1. **One server, in the platform**: the server shell, the token middleware and every tool that
   reads only the platform move into `podcast_scraper`.
2. **Two seams**: a verifier hook (who may call) and a tools hook (what can be called), both
   optional, both default to nothing.
3. **Same answers**: each moved tool returns what it returns today, shown by a parity test per
   tool.
4. **No flag day**: the private extension keeps working at every step, and no two repos must
   release together.

## Constraints & Assumptions

**Constraints** (hard; the rollout is wrong if it breaks one):

- Prod's `mcp` service command stays `python -m podcast_scraper.cli mcp --transport http
  --port 8009`, on the same image.
- The service's settings keep their names and meaning: `INTERNAL_MCP_TOKEN`,
  `APP_MCP_VERIFY_URL` (today `http://api:8000/internal/mcp/verify`), `APP_MCP_RESOURCE_URL`,
  `APP_MCP_ISSUER_URL`, `APP_MCP_ALLOWED_ORIGINS`, `PODCAST_SENTRY_DSN_MCP`, `MCP_PORT` 8009.
- The edge keeps working unchanged: Caddy's vhost to 8009, the deploy drill's probe of
  `/.well-known/oauth-protected-resource`.
- The telemetry names stay: the OTel service name `player-mcp` (`cli.py:4387`) and the metric
  `mcp_tool_duration_seconds`, which a production dashboard reads.
- The apps' image and CI checks pass unchanged: `check_extensions.py mcp intelligence ...` in the
  Player and Studio builds, and the Player's lifecycle test that `cli.parse_args(["mcp", ...])`
  parses to the `mcp` command.
- The platform never names the private package (ADR-170). Both name guards stay green:
  `test_public_names_no_private_package.py` and the hashed-term guard.

**Assumptions:**

- The verify endpoint, the token and OAuth routes, and the `mcp_access` entitlement stay in the
  private app. The server only calls the endpoint.
- The observability MCP (`make serve-obs`) is a separate server and out of scope.

## Design & Implementation

### 1. What moves, and what becomes a hook

Read from the private extension's main branch, 2026-12-22. About 4,000 lines in 17 modules.

| Part | Today's imports beyond the platform | Decision |
| --- | --- | --- |
| Server shell (build, HTTP app, run) | the served-rows helper; the identity resolver's warm-up | moves; the warm-up becomes a hook |
| Token middleware and bearer check | none (it POSTs to the verify URL) | moves as is; the check becomes the default verifier the private side installs |
| Request context, telemetry, CLI handler | none | move as is |
| Served-rows helper (39 lines) | none: it imports only `podcast_scraper.db` and `podcast_scraper.server` | moves as is |
| Tools: relational, composites, briefing pack | none | move as is |
| Tools: graph scope, admin | the served-rows helper | move with it |
| Tools: connectivity (most), enrichment signals (most) | a few private helpers | split: what reads only the platform moves; the rest registers from the private side |
| Tools that need private stages or search operators | identity resolver, entity clusters, CIL and GI queries, person catalogue, search operators, topic clusters, storylines, momentum | stay private; register through the tools hook |

By tool name (the names MCP clients see), the split is:

- **Platform:** `person_positions`, `who_said_about_topic`, `cross_show_synthesis`,
  `insights_about_entity`, `topic_entities`, `related_insights`, `insight_detail`,
  `show_episodes`, `corpus_briefing_pack`, `entity_neighborhood`, `person_topics`,
  `co_occurring_entities`, `bridge`, `related_topics`, `ego_network`, `entity_dossier`,
  `episode_digest`, `corpus_status`, `reenrich`, `reindex`, and the enrichment-signal tools once
  their two private helpers are split out.
- **Private, through the hook:** `search_corpus`, `resolve_entity`, the CIL and GI tools,
  `top_people`, `cluster_search`, `consensus_search`, `topic_clusters`, `corpus_trending`.

The build's first step settles each split tool function by function. A tool moves only when its
whole call path is in the platform.

### 2. The seams

One new optional field on `Extension`:

```python
@dataclass(frozen=True)
class McpContribution:
    #: Bearer token -> the verified principal (scopes, audience) or None. At most one installed
    #: extension supplies it; two is a load error.
    verifier: Callable[[str], VerifiedToken | None] | None = None
    #: Adds the extension's tools to the server: (server, corpus_context) -> None.
    register_tools: Callable[[Any, Any], None] | None = None
    #: Runs once before the server takes requests (caches, warm-ups).
    warm: Callable[[Any], None] | None = None
```

- **No verifier installed:** HTTP refuses every request. stdio needs no token, because its caller
  is the local process owner.
- **Tools:** the platform registers its own, then each extension's `register_tools` in load order.
  A tool name registered twice is a start-up error, not a silent override.
- **Discovery:** as for every other field, through `load_extensions()` (`extensions.py:287`).

### 3. The command changes hands without a flag day

`parse_args` checks extension commands before the platform's own (`cli.py:3326-3331`), so the
platform's built-in `mcp` command can land while the private extension still registers its own:

1. **Platform release A:** the server, the moved tools and `McpContribution` land, plus a built-in
   `mcp` command. The private extension still registers `mcp`, which still wins. Nothing changes
   in prod.
2. **Private release B:** the private extension's `mcp` command starts the platform's server with
   its `McpContribution` (the verifier, its tools, the warm-up). Its own server copy stays one
   release as the fallback.
3. **Private release C:** the private extension stops registering the `mcp` command and deletes
   its server copy. The platform's built-in takes the command; the contribution supplies the rest.

Each step is one repo's release, and each leaves prod's command line, settings and URLs as they
were. A rollback is the previous release of that one repo.

### 4. The threat model, each line with the test that enforces it

A deployment of the platform's server must never expose:

| Never | Enforced by |
| --- | --- |
| Corpus content to a token the verifier did not accept | a test that HTTP with no verifier installed answers 401 on every tool; a test that a token the verifier rejects gets 401 |
| A write tool (`reenrich`, `reindex`) to a token without the write scope; read-only tokens once ran them, when the scope was dropped | a test per write tool: a read-scoped token gets 403 and no job is queued |
| An unpublished show's rows | a test per tool over a fixture with one unpublished show: none of its items, people or insights appear in any reply |
| The internal verify secret, or the verify endpoint | a test that no reply, error or log line carries `INTERNAL_MCP_TOKEN`'s value; the endpoint stays in the private app on the internal network |
| A token bound to another audience (RFC 8707) | the existing audience test, moved with the middleware |
| Raw error text: stack traces, paths, DSNs | a test that a tool raising inside returns the generic error shape only |

### 5. Parity: the same answers

For each moved tool, a parity test runs the tool through today's private server and through the
platform's server with the private contribution installed, on the same fixture database. It asserts
equal JSON replies. These tests live in the private repo (they need both servers) and are deleted
with the private copy at step C. A tool whose replies differ does not move until they match.

### 6. After the move, not in it

The move's rule is parity: every moved tool answers as it did. So nothing that changes an
answer rides with it. These come after release C, as their own changes, each with its own tests:

1. **The tools' reply shapes**, the first items after the move:
   - `list_feeds` has a summary mode or a slimmer default. One page of 50 feeds measured 160,489
     characters (licence blocks, podcast namespace tags), over an MCP client's tool-result limit.
   - `search_corpus`, `insights_about_entity` and `who_said_about_topic` return the item's URL.
   - `insights_about_entity` and `who_said_about_topic` return the item's title, date and show,
     and the supporting quote, as `search_corpus` already does for `tier=insight` with
     `grounded_only=true`.
2. **Other content types.** Today the tools return podcast items only. A content-type filter on
   `search_corpus`, and item listing and detail tools that cover every content type (ADR-177,
   RFC-139), come after the move and after the reply shapes.

These findings come from a client reading prod during a migration window, and each is
re-checked on prod after that window before its change is written.

## Key Decisions

1. **Hooks at the tool level, not per private function:** a tool that needs private code stays
   whole in the private extension. That keeps the platform free of half-tools and the seam small.
2. **Default deny over HTTP:** an install with no verifier cannot be reached over the network by
   accident.
3. **The built-in command loses to an extension's:** the CLI's existing order moves the command from one owner to the other.

## Alternatives Considered

1. **A seam per private function** (the resolver, the clusters, the CIL queries as hooks): more
   tools would move, but the platform would carry calls it cannot run alone. Rejected for the
   first release; any of them can move later by itself.
2. **A separate public MCP package:** a second package to release and pin. Rejected: the platform
   already owns the command and installs the SDK.
3. **Move everything at once with the private extension pinned:** a flag day across three repos.
   Rejected by the constraint above.

## Testing Strategy

- **Platform:** unit tests for the seams (no verifier, one verifier, two verifiers, duplicate tool
  names), the threat-model tests above, and the moved tools' own tests (rewritten to the platform's
  imports).
- **Private repo:** the parity tests, and its current MCP tests pointed at the platform's server
  from step B.
- **Apps:** the Player's lifecycle test and the `check_extensions.py` runs, unchanged, at each step.
- **Prod:** after each release, the deploy drill's `.well-known` probe and one authenticated tool
  call.

## Rollout & Monitoring

The three releases of section 3, each followed by the drill and a read of `player-mcp`'s errors
and `mcp_tool_duration_seconds` against the week before. A regression rolls back that one release.

## Open Questions (the operator's)

1. **Product naming in the platform's server.** Six lines of the moved code carry the product's
   name (a server name, instructions text), and six logger names are under the private package.
   *Recommendation:* the platform's server has no product name. The private contribution sets the
   display name and instructions through the hook, and loggers become `podcast_scraper.mcp.*`. The
   dashboard reads the service name and the metric, which stay. A log query that filters on the
   old logger names would need its filter changed; I have not checked whether one exists.
2. **The MCP SDK as a dependency.** Today it is in the `observability` and `dev` extras, and the API
   image installs it by name. *Recommendation:* a new `mcp` extra holding the SDK (and its `pyjwt`
   floor), which the API image installs; the base install stays without it.
3. **The split tools.** The connectivity and enrichment-signal tools each have a function or two
   that need private helpers. *Recommendation:* split them at the build's first step, by the rule in
   section 1, and list the result in this RFC before code.

## Not covered

- The bodies of the private stages and search modules the staying tools use.
- Whether the platform's read intents return the same rows as the private modules some tools
  call today; the parity tests are where that is shown.
- The test fixtures and data files the moved tests use.
- The observability MCP.
