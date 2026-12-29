"""No code under ``src/podcast_scraper`` writes a file except through a function listed here, and
no code writes an episode's transcript file except through ``workflow/transcript_writes.py``, which
records the write so the corpus rows hear of it.

The guard is exhaustive, not a heuristic over path names. It parses every module and finds each
direct file-write call: ``open`` / ``Path.open`` with a write, append, exclusive or update mode
(or a mode it cannot read), ``write_text``, ``write_bytes``, ``os.replace`` / ``rename``,
``shutil.move`` / ``copy`` / ``copy2`` / ``copyfile``, ``json.dump``, ``filesystem.write_file`` and
the two atomic writers ``atomic_write_text`` / ``write_json_atomic`` (so a caller that hands one a
path is found at the call). It reads them under an import alias (``import os as _os``,
``from shutil import move as mv``), at module level (key ``<module>``), and through a name bound to
one of them (``w = Path.write_text``, ``functools.partial(open, mode="w")``) that is then called,
and one handed to ``asyncio.to_thread`` with its arguments, read as that call.

A write call fails the guard unless it is inside ``workflow/transcript_writes.py`` or its
(module, function) is in ``ALLOWED`` with a reason: where the function's path comes from and why it
cannot be a transcript variant (``<base>.txt``, ``.cleaned.txt``, ``.adfree.txt``,
``.segments.json``, ``.adfree.segments.json``, ``.adfree.admap.json``, ``.admap.json``,
``<base>.<lang>.txt``, ``<base>.<lang>.segments.json``). One entry covers every write call in that
function. An entry that no longer matches a write fails too.

What it does not see: a call of any other function that writes its own path parameter (the
function is listed, its callers are not checked), a write-bound name that is passed on and not
called in the function that bound it, ``os.open`` / ``os.fdopen`` file descriptors, and the APIs in
``EXCLUDED_APIS``. A new writer is for this list and for review to catch.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

SRC = Path(__file__).resolve().parents[4] / "src" / "podcast_scraper"
HELPER = SRC / "workflow" / "transcript_writes.py"

#: APIs the guard does not read, each with the reason it cannot produce a transcript path.
EXCLUDED_APIS: Dict[str, str] = {
    "tempfile": "writes only into a path the OS names (mkstemp, NamedTemporaryFile)",
    "pickle.dump": "serialises into a file object some other call opened; the open is what is read",
    "numpy saves": "np.save, np.savez, np.savetxt write array files (.npy, .npz), not a transcript",
    "csv": "csv.writer / DictWriter write into a file object some other call opened",
    "logging": "FileHandler writes the log file its configuration names, never an episode's",
}

#: Call forms keyed by canonical name: (module the callable is read from, attribute).
_QUALIFIED = {
    ("os", "replace"),
    ("os", "rename"),
    ("shutil", "move"),
    ("shutil", "copyfile"),
    ("shutil", "copy"),
    ("shutil", "copy2"),
    ("json", "dump"),
    ("filesystem", "write_file"),
}
_MODULE_NAMES = {module for module, _attr in _QUALIFIED}
#: Helpers that write their path argument, read wherever they are imported from, so a caller that
#: hands one a transcript path is found at the call and not only inside the helper.
_NAMED_WRITERS = {"atomic_write_text", "write_json_atomic"}
#: Modules whose ``open`` takes ``(file, mode)`` like the builtin.
_BUILTIN_LIKE_OPEN = {"io", "codecs", "gzip", "bz2", "lzma"}
_MODE_TEXT = re.compile(r"^[rwxabtU+]+$")

#: What a name resolves to: (kind, the ``functools.partial`` call that bound arguments, or None).
_Bound = Tuple[str, Optional[ast.Call]]
_Violation = Tuple[str, int, str, str]


class _Imports:
    """The names a module binds to modules and to module attributes, wherever it imports them."""

    def __init__(self, tree: ast.AST) -> None:
        self.modules: Dict[str, str] = {}
        self.names: Dict[str, Tuple[str, str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    if item.asname:
                        self.modules[item.asname] = item.name.split(".")[-1]
                    else:
                        root = item.name.split(".")[0]
                        self.modules[root] = root
            elif isinstance(node, ast.ImportFrom):
                parent = (node.module or "").split(".")[-1]
                for item in node.names:
                    local = item.asname or item.name
                    self.modules[local] = item.name
                    self.names[local] = (parent, item.name)


def _literal(node: Optional[ast.AST]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _mode_of(call: ast.Call, position: int) -> Tuple[Optional[ast.AST], bool]:
    """The mode argument (or None) and whether the call holds an argument we cannot place."""
    opaque = any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    )
    mode: Optional[ast.AST] = call.args[position] if len(call.args) > position else None
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    return mode, opaque


def _is_write(kind: str, call: ast.Call) -> bool:
    if kind == "open":
        mode, opaque = _mode_of(call, 1)
        text = _literal(mode)
        if text is not None:
            return any(flag in text for flag in "wax+")
        return mode is not None or opaque
    if kind == "path_open":
        mode, opaque = _mode_of(call, 0)
        text = _literal(mode)
        if text is not None:
            return bool(_MODE_TEXT.match(text)) and any(flag in text for flag in "wax+")
        keyword_mode = any(k.arg == "mode" for k in call.keywords)
        return keyword_mode or opaque
    return True


def _receiver(node: ast.AST) -> Optional[str]:
    """The module name an attribute call is made on (``os`` in ``os.replace``, ``filesystem`` in
    ``utils.filesystem.write_file``)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_partial(call: ast.Call, imports: _Imports) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return imports.names.get(func.id) == ("functools", "partial")
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "partial"
        and isinstance(func.value, ast.Name)
        and imports.modules.get(func.value.id) == "functools"
    )


def _resolve(expr: ast.AST, imports: _Imports, chain: List[Dict[str, _Bound]]) -> Optional[_Bound]:
    """What a callable expression is, when it is one of the write forms."""
    if isinstance(expr, ast.Call) and _is_partial(expr, imports) and expr.args:
        inner = _resolve(expr.args[0], imports, chain)
        return (inner[0], expr) if inner else None
    if isinstance(expr, ast.Name):
        for scope in reversed(chain):
            if expr.id in scope:
                return scope[expr.id]
        if expr.id == "open":
            return ("open", None)
        pair = imports.names.get(expr.id)
        if pair in _QUALIFIED:
            return (f"{pair[0]}.{pair[1]}", None)
        if pair is not None and pair[1] in _NAMED_WRITERS:
            return (pair[1], None)
        return None
    if isinstance(expr, ast.Attribute):
        if expr.attr in ("write_text", "write_bytes") or expr.attr in _NAMED_WRITERS:
            return (expr.attr, None)
        name = _receiver(expr.value)
        module = imports.modules.get(name or "", name)
        if expr.attr == "open":
            if module in _BUILTIN_LIKE_OPEN:
                return ("open", None)
            return ("path_open", None)
        if (module, expr.attr) in _QUALIFIED and (name in imports.modules or name in _MODULE_NAMES):
            return (f"{module}.{expr.attr}", None)
    return None


def _is_to_thread(call: ast.Call, imports: _Imports) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        return imports.names.get(func.id) == ("asyncio", "to_thread")
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "to_thread"
        and isinstance(func.value, ast.Name)
        and imports.modules.get(func.value.id) == "asyncio"
    )


def _unthreaded(call: ast.Call, imports: _Imports) -> ast.Call:
    """``asyncio.to_thread(f, *args, **kw)`` read as ``f(*args, **kw)``; any other call as is."""
    if _is_to_thread(call, imports) and call.args:
        return ast.Call(func=call.args[0], args=list(call.args[1:]), keywords=list(call.keywords))
    return call


def _effective(call: ast.Call, bound: _Bound) -> ast.Call:
    """The call with the arguments a ``functools.partial`` bound put in front."""
    partial = bound[1]
    if partial is None:
        return call
    return ast.Call(
        func=call.func,
        args=list(partial.args[1:]) + list(call.args),
        keywords=list(partial.keywords) + list(call.keywords),
    )


def _own_nodes(owner: ast.AST) -> Tuple[List[ast.AST], List[ast.AST]]:
    """The nodes in ``owner``'s own scope, and the functions and classes defined directly in it."""
    nodes: List[ast.AST] = []
    children: List[ast.AST] = []
    stack: List[ast.AST] = list(ast.iter_child_nodes(owner))
    if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
        stack = list(owner.body)
    elif isinstance(owner, ast.ClassDef):
        stack = list(owner.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            children.append(node)
            stack.extend(node.decorator_list)
            if not isinstance(node, ast.ClassDef):
                stack.extend(d for d in node.args.defaults if d is not None)
                stack.extend(d for d in node.args.kw_defaults if d is not None)
            else:
                stack.extend(node.bases)
            continue
        nodes.append(node)
        stack.extend(ast.iter_child_nodes(node))
    return nodes, children


def _aliases(
    nodes: List[ast.AST], imports: _Imports, chain: List[Dict[str, _Bound]]
) -> Dict[str, _Bound]:
    """Names bound in this scope to a write form (``w = Path.write_text``), to a fixpoint."""
    pairs: List[Tuple[str, ast.AST]] = []
    for node in nodes:
        if isinstance(node, ast.Assign):
            pairs += [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.value is not None:
                pairs.append((node.target.id, node.value))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            pairs.append((node.target.id, node.value))
    found: Dict[str, _Bound] = {}
    changed = True
    while changed:
        changed = False
        for name, value in pairs:
            if name in found:
                continue
            bound = _resolve(value, imports, chain + [found])
            if bound is not None:
                found[name] = bound
                changed = True
    return found


def _scan_scope(
    owner: ast.AST,
    stack: List[str],
    imports: _Imports,
    chain: List[Dict[str, _Bound]],
    filename: str,
    found: List[_Violation],
) -> None:
    nodes, children = _own_nodes(owner)
    here = chain + [_aliases(nodes, imports, chain)]
    qualname = ".".join(stack) or "<module>"
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        call = _unthreaded(node, imports)
        bound = _resolve(call.func, imports, here)
        if bound is not None and _is_write(bound[0], _effective(call, bound)):
            found.append((filename, node.lineno, qualname, ast.unparse(node)[:90]))
    for child in children:
        assert isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        # a method does not see its class body's names
        inner = chain if isinstance(owner, ast.ClassDef) else here
        _scan_scope(child, stack + [child.name], imports, inner, filename, found)


def violations(source: str, filename: str) -> List[_Violation]:
    """``(file, line, function qualname or <module>, call)`` of each file-write call."""
    tree = ast.parse(source)
    found: List[_Violation] = []
    _scan_scope(tree, [], _Imports(tree), [], filename, found)
    return found


def _scan() -> List[_Violation]:
    found: List[_Violation] = []
    for path in sorted(SRC.rglob("*.py")):
        if path == HELPER:
            continue
        relative = path.relative_to(SRC).as_posix()
        found += violations(path.read_text(encoding="utf-8"), relative)
    return found


#: category -> {(file relative to ``src/podcast_scraper``, function qualname or ``<module>``):
#: where the path comes from and why it is not a transcript variant}.
ALLOWED_BY_CATEGORY: Dict[str, Dict[Tuple[str, str], str]] = {
    "Run outputs and metrics": {
        ("corpus_delta.py", "write_fingerprint_manifest"): (
            "writes the fingerprint manifest at MANIFEST_FILENAME under the corpus root "
            "(manifest_path) through a `<name>.tmp`; fixed names, no episode base."
        ),
        ("db/corpus_writer.py", "_write_deferred"): (
            "writes `<run_dir>/corpus_sync_deferred.jsonl` (DEFERRED_FILE, the name rglob "
            "finds again) through a `.tmp`; transcript names appear only as text inside its "
            "lines."
        ),
        ("enrichment/events.py", "append_event"): (
            "appends JSONL events to the caller's `jsonl_path`, which the executor sets to "
            "`<corpus>/enrichments/run.jsonl` or the opts' jsonl_events_path; an event log."
        ),
        ("monitor/runner.py", "_emit_file_footer"): (
            "appends the summary to the `.monitor.log` path that monitor_main passes "
            "(`<output_dir>/.monitor.log`)."
        ),
        ("monitor/runner.py", "monitor_main"): (
            "opens `<output_dir>/.monitor.log` for append; the name is a constant in the "
            "function."
        ),
        ("monitor/status.py", "write_pipeline_status_atomic"): (
            "hands its `path` parameter to write_json_atomic; its one src caller passes the "
            "pipeline status file (monitor/status.py line 77), a JSON status document."
        ),
        ("obs/events.py", "emit_event"): (
            "appends one JSONL event line to `path=` (a per-user listen or log file) or to "
            "`<corpus_dir>/<_FILE_FOR name>` (search/query_log.jsonl, events/<type>.jsonl); "
            "event logs."
        ),
        ("preprocessing/audit.py", "write_work_list"): (
            "writes a list of episode ids to `destination` (the Makefile's WORKLIST, "
            "default `<corpus>/preprocessing_repair_worklist.txt`) and `<destination>.NNN` "
            "/ `.unpriced`; no src caller, and the text is ids and a header, not a "
            "transcript."
        ),
        ("summary_repair.py", "write_work_list"): (
            "writes a list of episode ids to `destination` (the Makefile's WORKLIST, "
            "default `<corpus>/summary_repair_worklist.txt`) and `<destination>.terminal`; "
            "no src caller, and the text is ids and a header, not a transcript."
        ),
        ("workflow/chain.py", "_write_json"): (
            "writes only handoff.json, config.json, changed.json and fingerprints.json under "
            "`<corpus>/.podcast_scraper/chain/<id>/` through a mkstemp temp and os.replace; "
            "never a transcript variant (RFC-145's handoff; the operator's go, 2026-12-29)."
        ),
        ("workflow/corpus_operations.py", "write_corpus_manifest"): (
            "writes `<corpus parent>/corpus_manifest.json` (CORPUS_MANIFEST_FILE); a "
            "constant name."
        ),
        ("workflow/corpus_operations.py", "write_corpus_run_summary"): (
            "writes `<corpus parent>/<CORPUS_RUN_SUMMARY_FILE>`; a constant name."
        ),
        ("workflow/episode_park.py", "_save"): (
            "writes the parked-episodes document to its `path` parameter through a "
            "`.parked_*.json` temp; the state file is STATE_FILE (`parked_episodes.json`)."
        ),
        ("workflow/jsonl_emitter.py", "JSONLEmitter.__enter__"): (
            "opens the `jsonl_path` the emitter was built with (orchestration and "
            "metadata_generation pass `<output_dir>/run.jsonl` unless the caller gave one)."
        ),
        ("workflow/metrics.py", "Metrics.save_to_file"): (
            "writes the metrics document to `filepath` through `<filepath>.tmp`; "
            "orchestration passes `_finalize_metrics_path`, `<output_dir>/metrics.json` or "
            "the operator's `metrics_output`."
        ),
        ("workflow/run_index.py", "RunIndex.save_to_file"): (
            "writes the run index to `filepath`; orchestration passes " "`<output_dir>/index.json`."
        ),
        ("workflow/run_manifest.py", "RunManifest.save_to_file"): (
            "writes the run manifest to `filepath`; orchestration passes "
            "`<output_dir>/run_manifest.json`."
        ),
        ("workflow/run_summary.py", "save_run_summary"): (
            "writes `<output_dir>/<filename>`, `run.json` by default."
        ),
        ("workflow/text_in.py", "_write_cursor"): (
            "writes `<source_dir>/<CURSOR_FILE>` through a `.json.tmp`; a constant name."
        ),
    },
    "Episode sidecars beside the transcript": {
        ("kg/io.py", "write_artifact"): (
            "hands its `path` parameter to write_json_atomic; its caller "
            "(metadata_generation, `kg_path`) passes the episode's `.kg.json`."
        ),
        ("languages.py", "mark_metadata_unusable"): (
            "rewrites one `*.metadata.json` through `<meta>.unusable.tmp` and replaces it; "
            "the file is the episode's metadata document, not a transcript."
        ),
        ("news/recheck_job.py", "_mark_unserved"): (
            "rewrites the item's stored metadata file (`metadata` in the re-check), setting "
            "`serveable`; the file is a metadata JSON document."
        ),
        ("translation/artifacts.py", "_atomic_write"): (
            "writes its `path` parameter; the only src caller is `_atomic_write_json` from "
            "write_translation_json, which passes `<base>.translation.json` (the ledger); "
            "`_atomic_write_text` is defined here and has no caller in src."
        ),
        ("workflow/backfill.py", "refresh_feed_metadata"): (
            "hands each path of `_METADATA_GLOBS` found under the corpus (feed and episode "
            "metadata documents) to atomic_write_text."
        ),
        ("workflow/episode_processor.py", "_record_language_refusal"): (
            "writes `<corpus root>/.language_refusals/<sha1 of the episode id>.json` "
            "(_language_refusal_path); a hash name in a fixed directory."
        ),
        ("workflow/episode_processor.py", "_save_asr_provenance_file"): (
            "writes `<transcript base>.asr.json`; the extension is a literal that is not a "
            "variant."
        ),
        ("workflow/episode_processor.py", "_save_speaker_diagnostics_file"): (
            "writes `<transcript base>.speakers.diagnostics.json`; a literal name that is "
            "not a variant."
        ),
        ("workflow/episode_processor.py", "_write_json_atomically"): (
            "writes its `path` parameter through `<name>.repunct.tmp`; its one caller "
            "passes `<transcript base>.asr.json` (episode_processor.py line 4169)."
        ),
        ("workflow/metadata_generation.py", "_serialize_metadata"): (
            "writes the episode's metadata document (`.json` or `.yaml`) to its "
            "`metadata_path` parameter; generate_episode_metadata passes the metadata path, "
            "not a transcript."
        ),
        ("workflow/metadata_generation.py", "generate_episode_metadata"): (
            "writes the context digest to "
            "`context_json_path_adjacent_to_metadata(metadata_path)`, a `.context.json` "
            "beside the metadata file."
        ),
        ("workflow/processing_manifest.py", "_written"): (
            "writes `<transcript base>.manifest.json` (manifest_path); the extension is a "
            "literal that is not a variant."
        ),
        ("workflow/show_metadata.py", "write_show_metadata"): (
            "hands `<feed_dir>/show.json` (SHOW_METADATA_FILENAME) to write_json_atomic."
        ),
        ("workflow/text_in.py", "_jobs_for_items"): (
            "writes the item's raw fetch to `<body base>.raw<raw_suffix>`; the suffix is "
            "the content type's `.html` or `.json`, or that of an existing `<stem>.raw.*` "
            "file. Caveat: a `.txt` raw_suffix would make `<base>.raw.txt`, which matches "
            "the `<lang>.txt` tail of the register, and nothing in the code forbids it."
        ),
        ("workflow/text_in.py", "_note_also_listed"): (
            "rewrites the item's `*.metadata.json` files (both callers pass "
            "`written_items`, which globs `*.metadata.json` under `metadata/`) through "
            "`<name>.also-listed.tmp`."
        ),
        ("workflow/translation_stage.py", "run_show_translation"): (
            "hands `show_translation_path(feed_dir)`, `<feed_dir>/show.translation.json`, "
            "to write_json_atomic."
        ),
    },
    "Caches": {
        ("cache/transcript_cache.py", "save_transcript_to_cache"): (
            "writes `<cache_dir>/<transcript_cache_stem>.json` (_cache_path_for_stem); a "
            "hashed stem with a `.json` suffix, in the transcript cache directory."
        ),
        ("preprocessing/audio/cache.py", "save_to_cache"): (
            "copies preprocessed audio to `<cache_dir>/<cache_key>.mp3` through a "
            "`.mp3.tmp`; audio under a content key."
        ),
        ("providers/common/hf_system_prompt.py", "load_hf_system_prompt"): (
            "writes the fetched Hugging Face system prompt to "
            "`<cache_root>/<_safe_cache_key(model_id, filename)>` and a `.sentinel` marker; "
            "the cache root is the prompt cache, keyed by model id."
        ),
        ("rss/feed_cache.py", "write_cached_rss"): (
            "writes the RSS XML to `<cache dir from env>/rss_<sha256 prefix>.xml` "
            "(cache_path_for_url)."
        ),
        ("rss/http_policy.py", "ConditionalGetCache.update_from_success"): (
            "writes `<cache dir>/<key>.body` and `<key>.json` (_paths), the conditional-GET "
            "cache keyed by a URL hash."
        ),
    },
    "Audio and media files": {
        ("archive/backfill.py", "_append_provenance"): (
            "appends to `<corpus_dir>/.podcast_scraper/audio-archive-provenance.jsonl` "
            "(_provenance_path); a constant name."
        ),
        ("archive/replace.py", "_append_receipt"): (
            "appends to `<corpus_dir>/.podcast_scraper/audio-archive-replacements.jsonl` "
            "(_receipts_path); a constant name."
        ),
        ("archive/backfill.py", "_download"): (
            "writes the audio fetched from a URL to dest_path, which the caller builds as "
            "`<mkdtemp>/audio<ext>`."
        ),
        ("rss/downloader.py", "http_download_to_file"): (
            "streams the HTTP body to out_path; its one src caller (episode_processor line "
            "345) passes the episode's temp media file."
        ),
        ("utils/audio_cache.py", "copy_into"): (
            "copies a cache hit to dest_path, the run's temp media path (episode_processor "
            "passes `temp_media`)."
        ),
        ("utils/audio_cache.py", "store"): (
            "copies the media file to `cache_path_for_guid(root, guid, ext)` through a "
            "`.tmp`; the extension is that of the media file or `.bin`."
        ),
        ("utils/audio_fingerprint.py", "_write"): (
            "writes the audio fingerprint index at `_index_path(root)` through a "
            "`.fingerprints-*` temp; a fixed index file."
        ),
        ("utils/corpus_artwork.py", "_write_derived"): (
            "writes a JPEG thumbnail or medium copy at `_derived_path(...)` through a " "`.tmp`."
        ),
        ("utils/corpus_artwork.py", "download_podcast_artwork"): (
            "writes a downloaded image to `art_file(corpus_root, <art "
            "prefix>/sha256/xx/yy/<digest><ext>)`; a hash name with an image extension."
        ),
        ("utils/corpus_media.py", "persist_episode_media"): (
            "copies the media file to `audio_relpath_for_transcript(transcript_relpath, "
            "media_ext=<media file's extension>)` under `media/`; only the name stem comes "
            "from the transcript path."
        ),
        ("utils/storage_backend.py", "LocalStorageBackend.download"): (
            "copies an archived audio object to dest_path, the run's temp media path."
        ),
        ("utils/storage_backend.py", "LocalStorageBackend.replace"): (
            "copies a media file over the archive key `_path(rel_key)` through a `.upload` "
            "sibling, after a size and sha256 check; audio archive objects."
        ),
        ("utils/storage_backend.py", "LocalStorageBackend.upload"): (
            "copies a media file to the archive key `_path(rel_key)` through a `.tmp`; "
            "audio archive objects."
        ),
    },
    "Search indexes and query logs": {
        ("search/backends/lancedb_backend.py", "LanceDBBackend.write_index_meta"): (
            "writes INDEX_META_FILE under the index root, checked to lie under it."
        ),
        ("search/cil_lift_overrides.py", "write_cil_lift_overrides_merged_topic_id_aliases"): (
            "writes `_cil_overrides_json_path(corpus_root)`, `cil_lift_overrides.json`."
        ),
        ("search/interest_index.py", "write_interest_index"): (
            "writes `<search_dir>/<INTEREST_INDEX_FILE>` through a `.<name>.<pid>.tmp`."
        ),
        ("search/query_log.py", "_rotate_if_oversized"): (
            "renames the query log to `<name>.1` (_backup_path); the log is "
            "`query_log_path(corpus_dir)`."
        ),
        ("search/reindex.py", "run_index_in_subprocess"): (
            "json.dump into a `tempfile.NamedTemporaryFile` (`*.reindex-cfg.json`, "
            "`*.reindex-delta.json`); the paths are the OS's temp names."
        ),
        ("search/two_tier_indexer.py", "_finalize_index_build"): (
            "writes `<lance_path parent>/metadata.json`, the index's sidecar."
        ),
        ("search/two_tier_indexer.py", "_write_episode_fingerprints"): (
            "writes `_fingerprints_path(lance_path)` (`<lance "
            "parent>/<_EPISODE_FINGERPRINTS_FILENAME>`) through a `.tmp`."
        ),
    },
    "Enrichment outputs and sidecars": {
        ("db/enrichment_rows.py", "_mark"): (
            "hands `pending_path(corpus_root)`, the pending-enrichers file beside "
            "enrichment_health.json, to write_json_atomic."
        ),
        ("enrichment/eval/admission.py", "write_gate_metrics"): (
            "writes `<eval_root>/enrichment/<enricher id>/gate_metrics.json`; a constant "
            "file name."
        ),
        ("enrichment/executor.py", "EnrichmentExecutor._write_envelope"): (
            "hands `episode_enrichment_path(bundle, manifest.writes)`, an enrichment output "
            "envelope, to write_json_atomic."
        ),
        ("enrichment/executor.py", "EnrichmentExecutor._write_incremental_cursor"): (
            "writes `<corpus>/enrichments/<enricher_id>.delta_cursor.json` and its `.tmp`."
        ),
        ("enrichment/health.py", "_atomic_write_json"): (
            "writes the path HealthTracker passes, `enrichment_health_path(corpus_root)`, "
            "through a temp in the same directory."
        ),
        ("enrichment/run_summary.py", "_atomic_write_json"): (
            "writes the path write_run_summary passes, "
            "`enrichment_run_summary_path(corpus_root)`, through a temp in the same "
            "directory."
        ),
        ("enrichment/status.py", "_atomic_write_json"): (
            "writes the path write_status passes, `enrichment_status_path(corpus_root)`, "
            "through a temp in the same directory."
        ),
    },
    "Config, overrides and operator files": {
        ("overrides.py", "save_overrides"): (
            "writes `overrides_path(corpus_root)` through a `.overrides.*.json` temp; a "
            "fixed file name."
        ),
        ("ranking_config.py", "save_ranking_config"): (
            "writes `ranking_config_path(corpus_root)` through a `.ranking_config.*.json` "
            "temp; a fixed file name."
        ),
        ("rss/audience_stamp.py", "stamp_file"): (
            "rewrites the feed spec file (`.json` or YAML) the operator names, after "
            "copying it to `<spec><UNDO_SUFFIX>`; it parses the spec's `feeds`, so the file "
            "is a feed list."
        ),
        ("server/routes/enrichment_config.py", "put_enrichment_config"): (
            "hands `<corpus_root>/viewer_operator.yaml` to atomic_write_text."
        ),
        ("server/routes/feed_audience.py", "set_audience"): (
            "hands `<root>/FEEDS_SPEC_DEFAULT_BASENAME`, the feeds spec, to " "atomic_write_text."
        ),
        ("server/routes/feeds.py", "put_feeds"): (
            "hands `fp_ver`, `_feeds_path(root)` (the feeds spec under the corpus root, "
            "checked to lie under it), to atomic_write_text."
        ),
        ("server/routes/operator_config.py", "_ensure_default_viewer_operator_yaml"): (
            "hands the operator config path (`_verified_operator_config_path`: the server's "
            "fixed operator path or the corpus's operator YAML) to atomic_write_text."
        ),
        ("server/routes/operator_config.py", "put_operator_config"): (
            "hands the operator config path (`_verified_operator_config_path`) to "
            "atomic_write_text."
        ),
    },
    "Server job files, state and logs": {
        ("server/app_audit.py", "append_audit"): (
            "appends to `audit_path`, `<app_data_dir>/audit.jsonl` (set in server/app.py)."
        ),
        ("server/jobs.py", "_pump_subprocess_to_log"): (
            "opens `log_abs` for the job log, `.viewer/jobs/<job_id>.log` under the corpus."
        ),
        ("server/jobs.py", "_write_job_worklist"): (
            "writes `<corpus>/.viewer/jobs/<uuid>.worklist.txt`; the directory is constant "
            "and the stem a parsed UUID, so it is never an episode base."
        ),
        ("server/leader.py", "Leadership._try"): (
            "opens the leader lock file (`lock_file` of Leadership: the env LOCK_FILE or "
            "`leader.default_lock_file(0)`, server/app.py) for append to take a flock; no "
            "content is written."
        ),
        ("server/pipeline_docker_factory.py", "_docker_jobs_factory"): (
            "opens `log_abs` for the job log, as server/jobs.py builds it "
            "(`.viewer/jobs/<job_id>.log`)."
        ),
        ("server/routes/app_profile.py", "upload_avatar"): (
            "writes `<data_dir>/users/<user_id>/avatar.<ext>` through `.avatar.<ext>.tmp`; "
            "the extension is one of the image types in _ALLOWED."
        ),
        ("server/routes/corpus_rollback.py", "_move_to_trash"): (
            "moves a rolled-back run dir, or every `NNNN - *` file of a rolled-back episode "
            "(transcript variants among them), into `<corpus>/.trash/<stamp>/<relpath>`. No "
            "transcript path is written; the server process holds no pipeline run's register, "
            "so there is no mark to discard (database's ruling, 2026-12-19)."
        ),
        ("server/scheduler.py", "SchedulerService._save_state"): (
            "writes `<corpus_root>/<SCHEDULER_STATE_RELPATH>` through a "
            "`.scheduler_state.*` temp."
        ),
        ("jobs_worker.py", "JobsWorker._write_heartbeat"): (
            "writes the jobs worker's heartbeat JSON (`<corpus_root>/.viewer/"
            "jobs_worker_heartbeat.json`, or `--heartbeat`) through write_json_atomic; never "
            "a transcript path."
        ),
    },
    "Corpus rows and database tools": {
        ("db/diagram.py", "main"): (
            "writes the schema diagram text to the `--out` path of the diagram tool."
        ),
        ("db/importers/corpus_assets.py", "_place"): (
            "writes bytes to `<assets_root>/<asset path>` through a `.partial`; its callers "
            "pass an audio-reference JSON (audioref store, a sha256 name) or a store "
            "binary."
        ),
        ("db/importers/corpus_assets.py", "copy_binaries"): (
            "copies the non-`.json` files under the STORES subtrees (corpus art, "
            "person_images, org_logos) to the assets root through a `.partial`; no "
            "transcript is under those subtrees."
        ),
        ("db/preference_rekey.py", "apply"): (
            "writes the receipts file the caller names (each user's preference payload "
            "before and after); the rekey tool's own undo record."
        ),
    },
    "Tool outputs and probes": {
        ("cli.py", "_doctor_check_cache_dir"): (
            "writes `<whisper cache dir>/.podcast_scraper_test_write` and deletes it; a " "probe."
        ),
        ("cli.py", "_doctor_check_write_permissions"): (
            "writes `~/.podcast_scraper_test/test_write.txt` and deletes it; a probe in the "
            "home directory."
        ),
        ("cli.py", "_run_corpus_cost_cli"): (
            "rewrites `<corpus_root>/corpus_manifest.json` (CORPUS_MANIFEST_FILE) with the "
            "fresh cost rollup."
        ),
        ("kg/cli_handlers.py", "run_kg_export"): (
            "writes the NDJSON or merged-JSON knowledge-graph export to the operator's "
            "`--out` file; the content is the export of the `.kg.json` artifacts."
        ),
        ("providers/ml/summarizer.py", "_silence_hf_load_noise"): (
            "opens os.devnull for writing, to swallow stderr."
        ),
        ("utils/corpus_incidents.py", "append_corpus_incident"): (
            "appends to `log_path`, the corpus incidents JSONL (`corpus_incidents.jsonl`); "
            "no-op without a path."
        ),
        ("utils/corpus_lock.py", "_write_holder"): (
            "writes the lock holder file `.podcast_scraper.lock.holder` (_HOLDER_BASENAME) "
            "with pid, host and start time."
        ),
    },
    "Shared atomic-write helpers": {
        ("server/atomic_write.py", "atomic_write_text"): (
            "writes its `path` parameter through a `.<name>.<pid>.<uuid>.tmp`; src callers "
            "pass the feeds spec, operator YAML (server routes), metadata documents (news "
            "re-check, workflow/backfill); none a transcript variant."
        ),
        ("utils/atomic_io.py", "write_json_atomic"): (
            "writes its `path` parameter through a `.<name>.*.tmp`; src callers pass the kg "
            "artifact, status and enrichment files, show.json, show.translation.json, "
            "pending file; none a transcript variant."
        ),
        ("utils/filesystem.py", "write_file"): (
            "writes its `path` parameter; the only src caller is "
            "workflow/transcript_writes.write_transcript_bytes, which records the path."
        ),
    },
    "Upgrade and file migrations, their backups and receipts": {
        ("upgrade/file_rewrite.py", "_copy_whole"): (
            "copies a file to its backup under `backup_dir(root, tag)/<relpath>` "
            "(`upgrade-backups/<tag>/...`, or `<backup>.<sha_before>`) through a `.part`; "
            "the files backed up are those write_with_backup rewrites (metadata and kg "
            "JSON, see there)."
        ),
        ("upgrade/file_rewrite.py", "append_receipts"): (
            "appends to `<root>/<receipts_file>`, a receipts JSONL named by the migration."
        ),
        ("upgrade/file_rewrite.py", "undo_from_receipts"): (
            "copies a backup back onto `<root>/<relpath>` from the receipts through a "
            "`<name>.tmp`; it refuses any transcript name (is_transcript_name) before the copy, "
            "so a transcript is never restored here."
        ),
        ("upgrade/file_rewrite.py", "write_with_backup"): (
            "rewrites `path` with a JSON payload through `<name>.tmp`; src callers are "
            "m0021 (episode metadata), m0027 (metadata) and m0051 (`.kg.json`)."
        ),
        ("upgrade/migrations/m0006_kg_v2_typed_entities.py", "KgV2TypedEntitiesMigration.apply"): (
            "rewrites each `.kg.json` found by `_iter_kg_files` through a `.tmp`."
        ),
        ("upgrade/migrations/m0008_object_entity_kind.py", "_write_atomic"): (
            "rewrites a `.kg.json` (its one caller loops over `_iter_kg_files`) through a "
            "`.tmp`."
        ),
        ("upgrade/migrations/m0011_shared_artwork_store.py", "_copy_atomic"): (
            "copies a per-run artwork file to `<corpus>/<CORPUS_ART_REL_PREFIX>/<rel>` "
            "through a `.tmp`; the files of the per-run artwork stores."
        ),
        ("upgrade/migrations/m0013_artwork_thumbnails.py", "ArtworkThumbnailsMigration.apply"): (
            "appends to `<root>/<FAILED_FILE>`, a record of undecodable covers."
        ),
        ("upgrade/migrations/m0026_artwork_medium.py", "ArtworkMediumMigration.apply"): (
            "appends to `<root>/<FAILED_FILE>`, a record of undecodable covers."
        ),
        (
            "upgrade/migrations/m0027_missing_covers_stored.py",
            "MissingCoversStoredMigration.apply",
        ): ("appends to `<root>/<FAILED_FILE>`, a record of covers that could not be " "fetched."),
        ("upgrade/migrations/m0028_transcript_chunk_times.py", "_write_atomic"): (
            "writes the index's `metadata.json` sidecar (`<lance parent>/metadata.json`) "
            "and the undo record `<lance parent>/transcript_chunk_times_undo.json`; despite "
            "the name it touches no transcript file."
        ),
        ("upgrade/migrations/m0063_podcasting_tags.py", "snapshot_feeds"): (
            "writes each fetched feed body to `<out_dir>/<_file_name(natural_id)>` and the "
            "manifest `<out_dir>/<MANIFEST>`; RSS snapshots in the `out_dir` the caller "
            "passes."
        ),
        ("upgrade/migrations/m0068_summaries_from_stored_replies.py", "make_reply_snapshot"): (
            "writes each stored LLM reply to `<out_dir>/<_file_name(natural_id)>` (mode "
            "0600) and `<out_dir>/<MANIFEST>`; snapshot files in the `out_dir` the caller "
            "passes."
        ),
        ("upgrade/migrations/m0077_summaries_from_unparsed_replies.py", "make_reply_snapshot"): (
            "writes each stored LLM reply to `<out_dir>/<_file_name(natural_id)>` (mode "
            "0600) and `<out_dir>/<MANIFEST>`; snapshot files in the `out_dir` the caller "
            "passes."
        ),
        ("upgrade/migrations/m0086_audio_provenance_cold_mismatch.py", "_write"): (
            "rewrites `<root>/.podcast_scraper/audio-archive-provenance.jsonl` "
            "(PROVENANCE_REL) through `<name>.tmp`; a constant name."
        ),
        ("upgrade/outcome_hook.py", "_accepted"): (
            "writes `<root>/<OUT_DIR>/<name>.plan-diff.json` (OUT_DIR is "
            "`.podcast_scraper/upgrade-outcomes`)."
        ),
        ("upgrade/outcome_hook.py", "measure"): (
            "writes the receipt `<root>/<OUT_DIR>/<name>.json` (OUT_DIR is "
            "`.podcast_scraper/upgrade-outcomes`)."
        ),
        ("upgrade/role_ledger.py", "_undo_locked"): (
            "rewrites a `.kg.json` that the speaker-roles ledger recorded (`root / "
            "relpath`, role changes of KG nodes) through a `.undo-*.json` temp."
        ),
        ("upgrade/role_ledger.py", "append_ledger"): (
            "appends to `<root>/speaker_roles_ledger.jsonl` (LEDGER_FILE)."
        ),
        ("upgrade/role_ledger.py", "record_undone"): (
            "appends to `<root>/speaker_roles_undone.jsonl` (UNDO_FILE)."
        ),
        ("upgrade/role_ledger.py", "resync_after_rewrite"): (
            "rewrites `<root>/speaker_roles_ledger.jsonl` (LEDGER_FILE) through a "
            "`.roles-resync-*.tmp`."
        ),
        ("upgrade/state.py", "FilesystemStateStore._write_ledger"): (
            "writes the upgrade ledger `<corpus_root>/upgrade_ledger.json` through a " "`.tmp`."
        ),
        ("upgrade/state.py", "FilesystemStateStore.record_applied"): (
            "opens `<ledger path>.lock` for writing to take a flock; the ledger's lock " "file."
        ),
        ("upgrade/state.py", "FilesystemStateStore.record_reverted"): (
            "opens `<ledger path>.lock` for writing to take a flock; the ledger's lock " "file."
        ),
    },
}

ALLOWED: Dict[Tuple[str, str], str] = {
    key: reason for entries in ALLOWED_BY_CATEGORY.values() for key, reason in entries.items()
}


def test_no_file_is_written_outside_the_register_helper_or_the_allowlist() -> None:
    found = [v for v in _scan() if (v[0], v[2]) not in ALLOWED]
    pairs = sorted({(f, fn) for f, _line, fn, _call in found})
    assert not found, (
        f"{len(found)} file-write calls in {len(pairs)} (module, function) pairs are not in "
        "ALLOWED_BY_CATEGORY. A transcript file is written through "
        "podcast_scraper.workflow.transcript_writes (the corpus rows would not hear of it "
        "otherwise); any other write is listed with the path's source and why it cannot be a "
        "transcript variant:\n"
        + "\n".join(f"  {f}:{line} in {fn}: {call}" for f, line, fn, call in found)
    )


def test_every_allowed_write_is_still_there() -> None:
    seen = {(f, fn) for f, _line, fn, _call in _scan()}
    assert (
        set(ALLOWED) <= seen
    ), f"allowlist entries that no longer match a write: {set(ALLOWED) - seen}"


def test_each_allowed_entry_has_a_reason_and_sits_in_one_category() -> None:
    listed = [key for entries in ALLOWED_BY_CATEGORY.values() for key in entries]
    assert len(listed) == len(set(listed)), "an entry is listed in two categories"
    assert all(len(reason.strip()) > 20 for reason in ALLOWED.values()), "an entry has no reason"


@pytest.mark.parametrize(
    "source",
    [
        'def f(d):\n    open(d + ".cleaned.txt", "w")\n',
        'def f(p):\n    open(p, "a")\n',
        'def f(p):\n    open(p, mode="x")\n',
        'def f(p):\n    open(p, "r+")\n',
        "def f(p, m):\n    open(p, m)\n",
        'def f(p):\n    p.open("w")\n',
        'def f(p):\n    p.open(mode="wb")\n',
        'def f(base):\n    (base + ".segments.json").write_text("x")\n',
        'def f(p):\n    p.write_bytes(b"x")\n',
        "import os\ndef f(a, b):\n    os.replace(a, b)\n",
        "import os\ndef f(a, b):\n    os.rename(a, b)\n",
        "import shutil\ndef f(a, b):\n    shutil.move(a, b)\n",
        "import shutil\ndef f(a, b):\n    shutil.copy(a, b)\n",
        "import shutil\ndef f(a, b):\n    shutil.copy2(a, b)\n",
        "import shutil\ndef f(a, b):\n    shutil.copyfile(a, b)\n",
        "import json\ndef f(o, fh):\n    json.dump(o, fh)\n",
        "from podcast_scraper.utils import filesystem\n"
        "def f(p):\n    filesystem.write_file(p, b'')\n",
        # the atomic writers, wherever they are imported from
        "from podcast_scraper.utils.atomic_io import write_json_atomic\n"
        "def f(p):\n    write_json_atomic(p, {})\n",
        "from podcast_scraper.server import atomic_write\n"
        "def f(p):\n    atomic_write.atomic_write_text(p, 'x')\n",
        "from podcast_scraper.server.atomic_write import atomic_write_text as w\n"
        "def f(p):\n    w(p, 'x')\n",
        # an import alias
        "import os as _os\ndef f(a, b):\n    _os.replace(a, b)\n",
        "from os import replace\ndef f(a, b):\n    replace(a, b)\n",
        "from shutil import move as mv\ndef f(a, b):\n    mv(a, b)\n",
        "from podcast_scraper.utils import filesystem as fs\n"
        "def f(p):\n    fs.write_file(p, b'')\n",
        # a module-level write
        "import os\nos.replace('a', 'b')\n",
        'from pathlib import Path\nPath("x").write_text("y")\n',
        # a name bound to a write, then called
        'from pathlib import Path\nw = Path.write_text\ndef f(p):\n    w(p, "x")\n',
        "import os\ndef f(a, b):\n    writer = os.replace\n    writer(a, b)\n",
        'import functools\nw = functools.partial(open, mode="w")\ndef f(p):\n    w(p)\n',
        'from functools import partial\ndef f(p):\n    w = partial(open, mode="w")\n    w(p)\n',
        "import os\nclass C:\n    def m(self, a, b):\n        os.replace(a, b)\n",
        # a write handed to a worker thread
        "import asyncio\nfrom podcast_scraper.utils.atomic_io import write_json_atomic\n"
        "async def f(p):\n    await asyncio.to_thread(write_json_atomic, p, {})\n",
        "from asyncio import to_thread\nimport os\n"
        "async def f(a, b):\n    await to_thread(os.replace, a, b)\n",
        "import asyncio\nasync def f(p):\n    await asyncio.to_thread(open, p, 'w')\n",
    ],
)
def test_the_guard_flags_a_write(source: str) -> None:
    assert violations(source, "x.py")


def test_the_guard_keys_a_write_by_its_function_or_the_module() -> None:
    source = (
        "import os\n"
        "os.replace('a', 'b')\n"
        "class C:\n"
        "    def m(self, a, b):\n"
        "        os.replace(a, b)\n"
        "def outer():\n"
        "    def inner(a, b):\n"
        "        os.replace(a, b)\n"
    )
    assert {fn for _f, _line, fn, _c in violations(source, "x.py")} == {
        "<module>",
        "C.m",
        "outer.inner",
    }


@pytest.mark.parametrize(
    "source",
    [
        "import tempfile\ndef f():\n    tempfile.mkstemp()\n",
        'import tempfile\ndef f():\n    tempfile.NamedTemporaryFile(mode="w")\n',
        "import pickle\ndef f(o, fh):\n    pickle.dump(o, fh)\n",
        'import numpy as np\ndef f(a):\n    np.save("x.npy", a)\n',
        'import numpy as np\ndef f(a):\n    np.savez("x.npz", a=a)\n',
        'import numpy as np\ndef f(a):\n    np.savetxt("x.txt", a)\n',
        "import csv\ndef f(fh):\n    csv.writer(fh).writerow([])\n",
        'import logging\ndef f():\n    logging.FileHandler("x.log")\n',
    ],
)
def test_the_guard_leaves_an_excluded_api_alone(source: str) -> None:
    assert not violations(source, "x.py")


@pytest.mark.parametrize(
    "source",
    [
        'def f(base):\n    open(base + ".txt", "r")\n',
        "def f(path):\n    open(path)\n",
        'def f(path):\n    open(path, "rb")\n',
        'def f(path):\n    open(path, mode="r")\n',
        "def f(p):\n    p.open()\n",
        'def f(p):\n    p.open("r")\n',
        'import webbrowser\ndef f():\n    webbrowser.open("http://www.example.org")\n',
        "def f(txt_path):\n    return txt_path.read_text()\n",
        "def f(base):\n    base.unlink()\n",
        "import os\ndef f(a):\n    os.remove(a)\n",
        "def f(a, b):\n    a.replace('x', 'y')\n",
        "class C:\n    def replace(self, a, b):\n        return a\n",
        'def f(p):\n    w = print\n    w(p, "x")\n',
    ],
)
def test_the_guard_leaves_a_read_alone(source: str) -> None:
    assert not violations(source, "x.py")


def test_the_exclusions_are_documented() -> None:
    assert set(EXCLUDED_APIS) == {"tempfile", "pickle.dump", "numpy saves", "csv", "logging"}
    assert all(EXCLUDED_APIS.values())
