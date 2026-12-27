# ADR-190: A content type declares its documents

- **Status**: Proposed
- **Date**: 2026-12-25
- **Authors**: Marko Dragoljevic
- **Related**: [ADR-177](ADR-177-content-types-and-transports-are-seams.md) (content types are
  seams; this extends it), [ADR-178](ADR-178-ontology-v3-in-two-halves.md),
  [ADR-179](ADR-179-article-text-extracted-never-served.md),
  [ADR-181](ADR-181-a-content-types-own-fields.md),
  [ADR-185](ADR-185-an-entity-is-source-agnostic.md); issues #2830 and #2835

## Context & Problem Statement

A content type an extension registers (ADR-177) is fetched, read by the topic stage and written to
the corpus rows like podcasts and news. Its documents were not:

- the corpus allowed two document kinds, by a CHECK on `documents.kind` and
  `documents_retired.kind` (`'transcript'`, `'article'`);
- the writer refused any type missing from a fixed map of version policies
  (`corpus_writer.DOCUMENT_VERSIONS`, podcast and news only);
- the writers chose how to cut a body by comparing the kind with `'article'`;
- the readers that serve grounded insights listed the two types by name
  (`intents.GI_CONTENT_TYPES`, the episode GI catalog read).

So a third type's documents could not be stored, and each new type would have meant editing those
lists, which is what the content-type seam exists to avoid.

## Decision

1. **A `ContentType` declares its documents.** Six fields, all optional, so a type that holds no
   text declares none:
   - `text_shape`: `timed` (spoken, cut into timed segments with speakers) or `written` (untimed,
     cut into paragraphs);
   - `document_kinds`: the `documents.kind` values its items use, the first being the one its
     insights quote;
   - `keeps_versions`: whether a changed body is a new version superseding the old one (news) or
     replaces it in place (podcast); `None` states no policy;
   - `serves_gi`: whether its items' grounded insights are served. This is a reading rule, apart
     from whether its profile runs the GI stage;
   - `attribution`: for a written item, the entity its text is attributed to (an author, issuer or
     publisher), since its quotes have no speaker;
   - `index_spec`: what the search index holds of its items (#2835), and its `part`: the type's
     part of the rows index build. The build calls each registered type's part once, in registry
     order (`content_types.indexed_types`), then sweeps the vectors no part kept. Podcast's part
     is its walk into the segment, insight and aux tiers, and runs once a build; news's writes
     the news tables. A type with no part is not indexed (2026-12-26, #2835 WP6a). Every part
     builds what its spec declares (the operator, 2026-12-27, #2830). A type that is not
     `searchable` has no hit rows, and only its declared kinds are cut into passages. Its KG rows
     are indexed whatever it says (ADR-185). Podcast's walk filters each item's rows by its spec
     (`two_tier_rows.rows_by_spec`), after the item's search chunks are stored; news's part reads
     its spec in `news_index_rows_from_rows`.

   Two more fields tell GI how to read a long document (Common #220): `gi_reads`, the declared
   kinds GI extracts from, in order (unset: the item's primary text), and `gi_max_insights`, the
   type's insight ceiling in place of the run's (unset: the run's). Common's GI reads both.

   A declaration that contradicts itself is refused when the type is built: a shape without kinds,
   a kind named twice, GI served with no document, an index of an undeclared kind, GI reading no
   kind or an undeclared one, a ceiling below 1.
2. **Podcast and news are the first two users,** declaring what the fixed lists said: a podcast's
   timed `transcript`, replaced in place; a news article's written `article`, versioned. Both
   serve GI. A test pins that the derived lists equal the old ones.
3. **The corpus holds only what an installed type declares.** The writers refuse a kind the item's
   type does not declare, a type nothing registers, and a type that states no version policy
   (`corpus_documents.declared_type`, `corpus_writer.keeps_versions`). The two kind CHECKs are
   dropped (`corpus_0039_document_kinds`), as corpus_0025 dropped the content-type CHECKs: the
   rule lives in the registry, not in fixed DDL.
4. **The readers derive their lists from the registry:** the document kinds
   (`content_types.document_kinds`) and the types whose insights are served
   (`content_types.gi_content_types`). A body is cut by its type's shape, not by its kind's name.

## Consequences

- **Positive:**
  - an extension's type stores its documents with no change to Public: a declaration;
  - Common's writer and pipeline (Common #220, #217) branch on the declared shape, kind and
    attribution instead of comparing type names;
  - the index build asks the registry for its types instead of selecting podcast items by a
    literal and importing the news build by name (#2835 WP6a). A golden of the app-validation
    corpus's index, written before the change, pins podcast and news output
    (`tests/integration/search/test_index_golden.py`).
- **Negative:**
  - the rows no longer stop a wrong kind; only the writers do. A writer that bypasses
    `declared_type` (a raw `INSERT`) is not refused. The corpus check `document_kinds_declared`
    reports such a row against the installed types (the operator, 2026-12-27, #2830). The news
    withdraw row is written without `declared_type` on purpose: it copies a stored kind, and a
    refused withdraw would keep a gone page served;
  - downgrading `corpus_0039` is refused while a row holds a kind outside the two.
- **Neutral:**
  - podcast and news rows and documents are unchanged: the clone held only `article` documents
    on news items and only `transcript` documents on podcast items (2026-12-25);
  - one kind has one served document per item and variant (the operator, 2026-12-27, #2830): a
    type that needs two attachments declares two kinds. The rows keep this with
    `documents_series_root_key`; a second body of the same kind and variant is a new version (a
    type that keeps versions) or replaces the first;
  - `attribution` has a Public reader as well as Common's writer (the operator, 2026-12-27,
    #2830). `content_types.attributed_entity` calls the hook, and a written type's search hit
    serves the entity as `WrittenItem.attributed_to`: its canonical's written id, type and shown
    label, under the viewer's label rule (`intents.attributions_of`). A timed type that declares
    the hook is refused when it is built. Podcast and news declare none and never reach
    `WrittenItem`, so their responses do not change.

## Alternatives considered

- **A CHECK rebuilt from the installed types by each migration.** Rejected: the installed
  extensions differ between deployments, so the DDL would differ too, and a type installed later
  would need a migration.
- **A default derived from the documents an item has.** Rejected: a stored document is not
  permission to index or serve it (ADR-179).
- **A second registry for documents beside the content types.** Rejected: the type already is the
  registration point (ADR-177), and two registries can disagree.
