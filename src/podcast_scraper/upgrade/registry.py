"""Ordered registry of corpus-upgrade migrations (#862).

Future migrations (index rebuilds, the entity canonical-map rebuild #852, schema
deltas, or a files → DB move) append here with the next ``mNNNN_`` id. The runner
applies any registered migration whose id is not yet in the corpus ledger.

Installed extensions add theirs through ``Extension.corpus_migrations``. They join the same
sequence: one numbering across every package, checked when the registry loads.
"""

from __future__ import annotations

import re
from typing import List

from .migration import Migration
from .migrations.m0001_faiss_to_lance import FaissToLanceMigration
from .migrations.m0002_two_tier_native_reindex import TwoTierNativeReindexMigration
from .migrations.m0004_insight_type_reindex import InsightTypeReindexMigration
from .migrations.m0006_kg_v2_typed_entities import KgV2TypedEntitiesMigration
from .migrations.m0008_object_entity_kind import ObjectEntityKindMigration
from .migrations.m0011_shared_artwork_store import SharedArtworkStoreMigration
from .migrations.m0013_artwork_thumbnails import ArtworkThumbnailsMigration
from .migrations.m0021_backfill_feed_language import BackfillFeedLanguageMigration
from .migrations.m0026_artwork_medium import ArtworkMediumMigration
from .migrations.m0027_missing_covers_stored import MissingCoversStoredMigration
from .migrations.m0028_transcript_chunk_times import TranscriptChunkTimesMigration
from .migrations.m0051_kg_3_0 import KgThreeMigration
from .migrations.m0055_seed_embeddings_from_lance import SeedEmbeddingsFromLanceMigration
from .migrations.m0063_podcasting_tags import PodcastingTagsMigration
from .migrations.m0068_summaries_from_stored_replies import SummariesFromStoredRepliesMigration
from .migrations.m0070_entity_type_counts import EntityTypeCountsMigration
from .migrations.m0071_source_publishers import SourcePublishersMigration
from .migrations.m0072_published_names_completed import PublishedNamesCompletedMigration
from .migrations.m0073_voice_records_agree import VoiceRecordsAgreeMigration
from .migrations.m0075_insight_voice_flags import InsightVoiceFlagsMigration
from .migrations.m0077_summaries_from_unparsed_replies import (
    SummariesFromUnparsedRepliesMigration,
)
from .migrations.m0078_news_items_source_title import NewsItemsSourceTitleMigration
from .migrations.m0079_operations_rows_from_files import OperationsRowsFromFilesMigration
from .migrations.m0080_host_names_guarded import HostNamesGuardedMigration
from .migrations.m0081_bridge_ids_on_their_rows import BridgeIdsOnTheirRowsMigration
from .migrations.m0082_adfree_cut_on_rows import AdfreeCutOnRowsMigration
from .migrations.m0083_segment_speakers_by_stored_label import (
    SegmentSpeakersByStoredLabelMigration,
)
from .migrations.m0084_cleaned_documents_deleted import CleanedDocumentsDeletedMigration
from .migrations.m0085_asr_loops_cut import AsrLoopsCutMigration
from .migrations.m0087_unquoted_insights_not_surfaceable import (
    UnquotedInsightsNotSurfaceableMigration,
)
from .migrations.m0088_unnamed_voice_reasons_current import UnnamedVoiceReasonsCurrentMigration
from .migrations.m0089_insight_support_nli_score import InsightSupportNliScoreMigration
from .migrations.m0091_short_form_voices_listed import ShortFormVoicesListedMigration
from .migrations.m0092_quote_speakers_attributed_again import (
    QuoteSpeakersAttributedAgainMigration,
)
from .migrations.m0093_misattributed_quotes_listed import MisattributedQuotesListedMigration
from .migrations.m0094_shared_name_voices_unnamed import SharedNameVoicesUnnamedMigration
from .migrations.m0095_grounding_confidence_from_support import (
    GroundingConfidenceFromSupportMigration,
)
from .migrations.m0096_about_edges_ranked import AboutEdgesRankedMigration
from .migrations.m0097_job_ended_runs_closed import JobEndedRunsClosedMigration

# Source of truth, declared in intended apply order. 0001 migrates from FAISS when
# present; 0002 builds natively only when 0001 left no index — together they
# guarantee a two-tier index via the cheapest path. The entity canonical map (#852)
# is intentionally NOT a migration: it is computed live at graph-build, not persisted.
# 0003 lands the RFC-097 v3 GI schema migration in the framework (the canonical home for every
# migration — see migrations/README.md); it wraps migrate_gi_document_v3.
# 0004 reindexes the two-tier LanceDB index when its schema predates the insight_type
# column (LANCE_SCHEMA_VERSION 3) so the Search v3 §S8 compare insight_types filter
# works — a fresh id because 0002 is already in every upgraded corpus's ledger.
# 0005 stamps GI 3.0 -> 3.1 (#1191); 0006 lands the RFC-097 v2 KG typed-entities
# migration. All three replace the former standalone scripts/migrate_*.py one-offs.
_MIGRATIONS: List[Migration] = [
    FaissToLanceMigration(),
    TwoTierNativeReindexMigration(),
    InsightTypeReindexMigration(),
    KgV2TypedEntitiesMigration(),
    # 0007 (bare person ids scoped) and 0010 (canonical person names) are corpus repairs an
    # installed extension carries with their ids (E04 IP plan item 4).
    ObjectEntityKindMigration(),
    SharedArtworkStoreMigration(),
    ArtworkThumbnailsMigration(),
    # 0021 backfills each show's declared RSS <language> onto its episodes (#2173).
    # It FETCHES -- the first migration here that does. Every pre-#2172 artifact
    # carries the run config in feed.language, and skip_existing is GUID-keyed, so a
    # normal pipeline run never rewrites them: this is the only path.
    #
    # RENUMBERED THREE TIMES, and the reason is worth keeping because it will happen again. It
    # was 0011 until `main` landed its own m0011 (shared artwork store), 0015 until `main` landed
    # m0015-m0018 (the post-deploy speaker-name cleanups) on 2026-10-03, and 0019 until `main`
    # landed m0019-m0020 (descriptor names, titled person ids) on 2026-10-04. Two migrations
    # cannot share an id — the ledger records the id as applied, so a duplicate makes a corpus's
    # migration history ambiguous about which one ran — and `get_migrations()` sorts by id, so a
    # collision also silently reorders the sequence. A long-lived branch that adds a migration
    # must re-check the number at every merge; this one has never run in production, which is the
    # only reason renumbering is free.
    BackfillFeedLanguageMigration(),
    # 0022 makes context.json and the speaker diagnostics follow what 0012-0019 rewrote.
    # 0023 re-renders the text transcripts from the repaired segments, offsets carried across.
    # 0024 renames what 0023 refused: a removed name on 2+ voices becomes SPEAKER (#2294).
    # 0025 repairs one person published twice (a title or a respelling) as c05cc0273 now avoids.
    # 0026 writes the ≤1024px player copy of every stored cover (originals run to 3000px).
    ArtworkMediumMigration(),
    # 0027 stores covers that were only a feed-host URL (FETCHES), so every slot gets a downscale.
    MissingCoversStoredMigration(),
    # 0028 times the transcript passages already in the search index (all at 0 ms), in place.
    TranscriptChunkTimesMigration(),
    # 0030 gives served episodes today's ad cut (#2360), offsets into the ad-free text carried.
    # 0031 gives 0029's voices the fixed rewrite (#2380): named where a reprocess unnamed them
    # again, shown where 0029 left them hidden under their name. The part of 0029 that went missing.
    # 0033 names the voice a reprocess published under a name 0015 removed by hand ("Generation"),
    # as a fresh review read it. 0032 was never registered (retired), so 0033 follows 0031.
    # 0034 takes a name off a served voice under 5% of its episode's talk, unless the review reads
    # the name as that voice's own (frozen list + verdicts, snapshot-prod-20261025).
    # 0035 applies the voice identity rung's text-confirmed renames and unnamings on fingerprinted
    # served episodes; it lists no voice under the floor, so it shares no voice with 0034.
    # 0036 gives every published GI / KG person the bridge identity the builder makes, where the
    # bridge carries none (found by 0034's census; text only).
    # 0037 gives served voices holding another person's name their own (#2094 D5 and night 1's
    # blind reads; frozen list + verdicts, a swap applied whole).
    # 0038 brings served episodes' files to what the pipeline now writes for a voice that kept a
    # raw diarization label: no Person node, quotes and insights typed (text only).
    # 0039 realigns ad-free segment offsets a 2026-10-06 hand repair left pointing a few
    # characters early, so every later rewrite's offset carry holds (found by 0041's guard).
    # 0040 realigns GI quotes whose offsets no longer slice to their text, by their own time
    # window against the transcript's segments; a quote time cannot place is left, listed.
    # 0041 writes the ledger's group spelling of each joined person into the episode files, so
    # the transcript agrees with every read-time surface; item 8's duplicates fold.
    # 0042 resyncs the insight clusters' copied quote fields from the GI (0038's removed ids,
    # 0041's moved offsets; D2 item 5).
    # 0043 takes the name off voices that only read an ad, a promo or a shout-out, typed
    # commercial as today's roster types them (frozen, reviewed list; #2123, #2364).
    # 0044 gives stored voices their own episode title's spelling of their person, as B5 does for
    # new episodes (frozen, reviewed list; #2363).
    # 0045 corrects one episode's guest-named voices: the show's host's voice takes the host's
    # name (frozen, reviewed list; found by 0044's review).
    # 0032_naming_voices_rederived (0031 until 2026-10-18) never ran and was retired on 2026-10-27;
    # the id stays unused.
    # 0051 rewrites every served podcast KG file from KG 2.x to KG 3.0 (R3b, the KG half), after
    # an installed extension's 0050 has done the same for GI.
    KgThreeMigration(),
    # 0055 seeds corpus.embeddings from the vectors the LanceDB index already holds (a migration
    # on rows: ``upgrade run --database --search-index PATH``), so the first build from rows
    # embeds only what changed. 0052 to 0054 are an installed extension's.
    SeedEmbeddingsFromLanceMigration(),
    # 0063 stores the Podcasting 2.0 tags of the stored shows and episodes, from a copy of their
    # feeds made once (a migration on rows: ``upgrade feed-snapshot --out DIR``, then ``upgrade run
    # --database --feed-snapshot DIR``; RFC-136 §7). At 2.8.13: 0056 to 0062 are Common's, and
    # 2.8.12 is left for Common's 0062; Common takes no id 0063.
    PodcastingTagsMigration(),
    # 0068 rebuilds the summaries the old reply sanitiser cut, from each item's own stored reply
    # (docs/wip/changes/0068_summaries_from_stored_replies.md). The evidence is ``upgrade
    # reply-snapshot --replies FILE --out DIR``, then ``upgrade run --database
    # --reply-snapshot DIR``.
    SummariesFromStoredRepliesMigration(),
    # Batch 3's lock registers these with 0068 (docs/wip/batch3-lock-data-runsheet.md §2; 0068's
    # record, revision 4). 0069 is no migration (the first nightly's identity build) and 0074 and
    # 0076 are an installed extension's, sorted in by id: 2.8.19, 2.8.24 and 2.8.26 stay unused
    # here.
    EntityTypeCountsMigration(),
    SourcePublishersMigration(),
    PublishedNamesCompletedMigration(),
    VoiceRecordsAgreeMigration(),
    InsightVoiceFlagsMigration(),
    SummariesFromUnparsedRepliesMigration(),
    NewsItemsSourceTitleMigration(),
    OperationsRowsFromFilesMigration(),
    HostNamesGuardedMigration(),
    BridgeIdsOnTheirRowsMigration(),
    AdfreeCutOnRowsMigration(),
    SegmentSpeakersByStoredLabelMigration(),
    CleanedDocumentsDeletedMigration(),
    # 0085 cuts the recogniser's loops from the served raw and ad-free rows of 134 listed items
    # (docs/wip/changes/0085_asr_loops_cut.md), at 2.8.35.
    AsrLoopsCutMigration(),
    UnquotedInsightsNotSurfaceableMigration(),
    UnnamedVoiceReasonsCurrentMigration(),
    # 0089 backfills insight_support.nli_score from the GI files beside the corpus
    # (docs/changes/0089_insight_support_nli_score.md), at 2.8.39.
    InsightSupportNliScoreMigration(),
    # 0091-0094 correct listed voices and quotes from stored evidence, at 2.8.41-2.8.44
    # (docs/changes/0091_short_form_voices_listed.md to 0094_shared_name_voices_unnamed.md).
    ShortFormVoicesListedMigration(),
    QuoteSpeakersAttributedAgainMigration(),
    MisattributedQuotesListedMigration(),
    SharedNameVoicesUnnamedMigration(),
    # 0095 sets grounding_confidence from the support rows' scores 0089 stored
    # (docs/changes/0095_grounding_confidence_from_support.md), at 2.8.45.
    GroundingConfidenceFromSupportMigration(),
    # 0096 keeps each insight's best 2 ABOUT edges at cosine 0.25, scored, from stored vectors
    # (docs/changes/0096_about_edges_ranked.md), at 2.8.46.
    AboutEdgesRankedMigration(),
    # 0097 closes each pipeline run left running after its job ended, stale at the job's end
    # (docs/changes/0097_job_ended_runs_closed.md), at 2.8.47.
    JobEndedRunsClosedMigration(),
]


#: Numbers that were used and must never be again: a corpus's ledger may already name them.
#: 0067 was withdrawn before any deploy (``docs/wip/changes/0067_summary_from_stored_text.md``);
#: its record keeps the number. 0090 was withdrawn before any code
#: (``docs/changes/0090_segment_speakers_follow_credit.md``).
RETIRED_NUMBERS = frozenset({"0032", "0067", "0090"})

_ID = re.compile(r"^(\d{4})_[a-z0-9_]+$")


class RegistryError(ValueError):
    """The installed migrations do not form one ordered sequence."""


def extension_migrations() -> List[Migration]:
    """The corpus migrations installed extensions add (``Extension.corpus_migrations``)."""
    from podcast_scraper.extensions import load_extensions

    out: List[Migration] = []
    for ext in load_extensions():
        for m in ext.corpus_migrations():
            if not isinstance(m, Migration):
                raise RegistryError(f"extension {ext.name!r}: {m!r} is not a Migration")
            out.append(m)
    return out


def validate(migrations: List[Migration]) -> None:
    """Refuse an id not shaped ``NNNN_name``, a retired number, or a number used twice. Two
    migrations cannot share a number: the ledger records ids as applied, and a shared number makes
    the order ambiguous across the packages that add them."""
    owner: dict[str, str] = {}
    for m in migrations:
        match = _ID.match(m.id)
        if match is None:
            raise RegistryError(f"{m.id!r} ({type(m).__module__}): an id is NNNN_name")
        number = match.group(1)
        if number in RETIRED_NUMBERS:
            raise RegistryError(f"{m.id!r} ({type(m).__module__}): {number} is retired")
        if number in owner:
            raise RegistryError(
                f"{m.id!r} ({type(m).__module__}): {number} is already {owner[number]!r}"
            )
        owner[number] = m.id


def get_migrations() -> List[Migration]:
    """All registered migrations, this package's and the installed extensions', sorted by id
    (lexicographic == apply order)."""
    migrations = [*_MIGRATIONS, *extension_migrations()]
    validate(migrations)
    return sorted(migrations, key=lambda m: m.id)
