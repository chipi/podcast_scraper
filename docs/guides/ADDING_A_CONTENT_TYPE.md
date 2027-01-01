# Add a content type

This guide shows you how to add your own kind of item to the corpus, such as memos, filings or
reports, beside podcasts and news. You declare the type in a package of your own. Four parts of this
repository then act on that declaration, with no change to its code:

- the writers that store items in the corpus database;
- the corpus check, a read-only query per rule over that database;
- the search index;
- the prompt store.

At the end you have a registered type, tested through each of them.

A worked example ships with the tests: the sample memo type in `tests/_sample_content_type.py`,
tested end to end in `tests/integration/test_sample_content_type.py`. Copy both. The sample's
`source_kind="test"` is the test-only kind: give your type a kind of its own (step 2).

## Before you start

- **A package of your own** that exposes an `Extension` object (`podcast_scraper.extensions`)
  under the entry-point group `podcast_scraper.extensions`. The `Extension` is what registers your
  type ([ADR-168](../adr/ADR-168-installed-extensions.md)).
- **A development install** of this repository (the [Development guide](DEVELOPMENT_GUIDE.md)).
- **A test database** for step 4: `make test-db-up` prints the `PODCAST_TEST_DATABASE_URL` to
  export.
- **Read access to a corpus database** for the final check: `PODCAST_DATABASE_CORPUS_RO_URL` names
  it.

## Steps

1. **Declare the type.** A `ContentType` (`podcast_scraper.content_types`) names the type and says
   what its items hold. A transport is the object that lists a source's new items; the type names
   one in `default_transport`. This is the sample memo, with its transport and its attribution
   hook:

   ```python
   from typing import Any, Optional

   from podcast_scraper import content_types as ct

   MEMO_API = ct.Transport(name="memo_api", list_items=lambda source, cursor: ([], cursor))


   def issuer_of_memo(conn: Any, item_id: int) -> Optional[str]:
       return "org:memo-issuer"


   MEMO = ct.ContentType(
       name="memo",
       id_scheme="item",
       stage_profile=ct.StageProfile(name="memo", stages=frozenset({"summary", "kg"})),
       default_transport=MEMO_API.name,
       prompt_profile="memo",
       source_kind="memo",
       text_shape=ct.WRITTEN,
       document_kinds=("memo", "appendix"),
       keeps_versions=False,
       attribution=issuer_of_memo,
       index_spec=ct.IndexSpec(
           document_kinds=("memo",), searchable=True, part=ct.written_index_part
       ),
   )
   ```

   The module imports with no error. A declaration that contradicts itself raises `RegistryError`
   when the module is imported (see [If something goes wrong](#if-something-goes-wrong)).

2. **Register the type and its transport.** Your `Extension` returns both:

   ```python
   from pathlib import Path

   from podcast_scraper.extensions import Extension

   EXTENSION = Extension(
       name="memos",
       content_types=lambda: [MEMO],
       transports=lambda: [MEMO_API],
       prompt_dirs=lambda: [Path(__file__).parent / "prompts"],
       ontology=(Path(__file__).parent / "ontology.yaml",),
   )
   ```

   The type names the kind of its sources (`source_kind="memo"`). The list of kinds is open: your
   module declares its own in the file that `ontology` names, beside the module:

   ```yaml
   module: memos
   version: '1'
   title: Memos
   source_kinds:
   - name: memo
     label: Memo desk
     definition: A desk that writes memos for its own readers.
   ```

   The platform declares `podcast` and `news`; use one of them if your sources are of that kind, and
   then you need no file. A type whose kind nobody declares is refused when the types are registered:
   `RegistryError: content type 'memo': nobody declares the kind of source 'memo'`.

   With the package installed, `content_types.content_type("memo")` returns `MEMO`.

3. **Add the type's own prompts.** If your type needs a prompt of its own, write it as
   `prompts/memo/<name>.j2` beside the module, where `<name>` is the packaged prompt it replaces.
   For `prompt_profile="memo"`, the prompt store reads that file where it exists, and the packaged
   `<name>.j2` otherwise. A type with no `prompt_profile` gets the packaged prompts.

   `prompts.store.get_prompt_metadata(<name>, profile="memo")["name"]` returns `memo/<name>` for an
   override.

4. **Test it end to end.** Copy the sample's support module and integration test, then rename the
   type. With `PODCAST_TEST_DATABASE_URL` exported, run the test:

   ```bash
   .venv/bin/python -m pytest tests/integration/test_sample_content_type.py -q
   ```

   ```text
   10 passed
   ```

## Check the result

After your items are in the corpus, run the corpus check for document kinds:

```bash
python -m podcast_scraper.cli db check-corpus --only document_kinds_declared
```

```text
PASS document_kinds_declared
CHECK-CORPUS: PASS
```

If a stored document has a kind no installed type declares, the check prints
`FAIL document_kinds_declared: <count> e.g. ...` with up to five examples, each as
`<item id> <content type> <kind>`.

## What each field drives

The field table is the part of this page to look things up in; the fields are in the order
`ContentType` declares them.

| Field | What reads it |
| --- | --- |
| `prompt_profile` | The prompt store: `<profile>/<name>` before the packaged `<name>`. |
| `text_shape` | How a body is cut: `written` into paragraphs, `timed` into timed segments with speakers. |
| `document_kinds` | The writers: the kinds they accept for the type's items. A written item's body is stored as the first. |
| `keeps_versions` | A changed body: `True` writes a new version, `False` replaces it in place. The writers refuse `None`. |
| `serves_gi` | Whether the type's grounded insights (claims with quotes that support them) are served. |
| `attribution` | `(connection, item id) -> entity id`: who a written item's text is by. A search hit serves it as `written_item.attributed_to`. |
| `index_spec` | The search index. See the list below. |
| `gi_reads` | The declared kinds GI extracts from, in order. Unset: the item's primary text. |
| `gi_max_insights` | The most insights GI keeps for one item, in place of the run's ceiling. Unset: the run's ceiling. |

`index_spec` has three fields:

- `part` builds the type's share of the index. Search serves a type's hits only when `part` is
  `ct.written_index_part`.
- `searchable` makes the type's items search hits.
- `document_kinds` names the kinds cut into searchable passages.

The type's knowledge-graph (KG) rows, its topics and entities, are indexed whatever the spec says.

The one-shot import (`db import`) and the pipeline's writer both route an item by its type's
declaration: a written type's body is stored as its first declared kind, cut into paragraphs, with
none of a podcast's audio rows.

## If something goes wrong

| Symptom | Cause | Fix |
| --- | --- | --- |
| `RegistryError: ... text_shape ... is not one of` | `text_shape` is neither `timed` nor `written`. | Use `ct.TIMED` or `ct.WRITTEN`. |
| `RegistryError: ... document_kinds and text_shape are declared together` | One is set without the other. | Declare both, or neither for a type that holds no text. |
| `RegistryError: ... a document kind is named twice` | `document_kinds` repeats a kind. | Name each kind once. |
| `RegistryError: ... serves_gi with no document kind` | `serves_gi=True` on a type with no documents. | Declare its document kinds. |
| `RegistryError: ... attribution is for written text` | The type declares `attribution` but is not `written`. | Remove the hook: a timed type's segments name their speakers. |
| `RegistryError: ... index_spec names document kinds it does not declare` | `index_spec.document_kinds` holds a kind the type lacks. | Declare it in `document_kinds`, or drop it from the spec. |
| `RegistryError: ... names transport ..., which nothing registers` | `default_transport` names no registered transport. | Register the transport in the same `Extension`. |
| `RegistryError: ... gi_reads names no kind, a kind twice, or a kind it does not declare` | `gi_reads` is empty, repeats a kind, or names a kind not in `document_kinds`. | Name each declared kind once. |
| `RegistryError: ... gi_max_insights is below 1` | The ceiling is 0, negative, or a boolean. | Set a whole number of at least 1, or leave it unset. |
| `DocumentRefused: content type ... declares no '...' documents` | A writer was given a kind the type does not declare. | Add the kind to `document_kinds`. |
| No search hits for the type | `part` is not `ct.written_index_part`, or `searchable` is `False`. | Set both, then rebuild the index. |
| The packaged prompt is used, not the override | The file is not at `<prompt dir>/<profile>/<name>.j2`. | Check the path against `prompt_dirs` and the prompt's name. |

## Limits

- One kind has one served document per item and variant. A type that needs two attachments
  declares two kinds.
- Search serves hits only for types indexed by `ct.written_index_part`. A type with its own `part`
  writes index rows that no search route returns.
- The grounded-insight stage for written text runs in an extension's pipeline stages, not in this
  repository. The sample's test does not run a pipeline.
- This guide and the sample's test do not cover the app or player surfaces.
- Podcast and news are built in. Their declarations follow the same rules, and the index golden
  (`tests/integration/search/test_index_golden.py`, a stored copy of the expected index) pins
  what they build.

## Related

- [ADR-168](../adr/ADR-168-installed-extensions.md): how installed extensions are discovered.
- [ADR-177](../adr/ADR-177-content-types-and-transports-are-seams.md): why content types and
  transports are registered, not built in.
- [ADR-181](../adr/ADR-181-a-content-types-own-fields.md): a content type's own fields on its
  items.
- [ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md): the document fields, the
  writers' rules and the corpus check.
