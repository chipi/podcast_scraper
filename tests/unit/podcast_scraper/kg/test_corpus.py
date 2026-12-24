"""Unit tests for KG corpus helpers (roll-up, co-occurrence, inspect summary)."""

import unittest
from pathlib import Path

from podcast_scraper.kg.as_v3 import kg_as_v3
from podcast_scraper.kg.corpus import (
    build_embedding_document_for_kg_node,
    entity_rollup,
    inspect_summary,
    topic_cooccurrence,
)
from podcast_scraper.kg.pipeline import build_artifact
from podcast_scraper.kg.schema import validate_artifact


class TestKgCorpus(unittest.TestCase):
    """Tests for corpus aggregation."""

    def test_build_embedding_document_topic_and_entity(self) -> None:
        """#487: concatenates labels, descriptions, roles, episode titles."""
        topic = {
            "type": "Topic",
            "properties": {
                "label": "AI Act",
                "slug": "ai-act",
                "description": "EU regulatory context.",
            },
        }
        ent = {
            "type": "Entity",
            "properties": {
                "name": "Jane",
                "label": "Jane",
                "kind": "person",
                "role": "guest",
                "description": "Policy lawyer.",
            },
        }
        tdoc = build_embedding_document_for_kg_node(topic, episode_titles=["Ep 9"])
        self.assertIn("AI Act", tdoc)
        self.assertIn("EU regulatory", tdoc)
        self.assertIn("episode:Ep 9", tdoc)
        edoc = build_embedding_document_for_kg_node(ent)
        self.assertIn("Jane", edoc)
        self.assertIn("guest", edoc)
        self.assertIn("Policy lawyer", edoc)

    def test_entity_rollup_counts_episodes(self) -> None:
        """Same entity name across two episodes appears in roll-up."""
        a1 = build_artifact(
            "episode:1",
            "t",
            podcast_id="pod:p",
            episode_title="E1",
            detected_hosts=["Pat"],
        )
        a2 = build_artifact(
            "episode:2",
            "t",
            podcast_id="pod:p",
            episode_title="E2",
            detected_hosts=["Pat"],
        )
        validate_artifact(a1, strict=True)
        validate_artifact(a2, strict=True)
        # As the CLI loads them: KG 3.0 (``iter_kg_artifacts``; batch 4 item 70).
        loaded = [(Path("a.kg.json"), kg_as_v3(a1)), (Path("b.kg.json"), kg_as_v3(a2))]
        rows = entity_rollup(loaded, min_episodes=1, output_dir=None)
        pat = next((r for r in rows if r["name"] == "Pat"), None)
        self.assertIsNotNone(pat)
        assert pat is not None
        self.assertEqual(pat["episode_count"], 2)

    def test_topic_cooccurrence_single_episode(self) -> None:
        """Two topics in one episode produce one unordered pair."""
        art = {
            "schema_version": "2.0",
            "episode_id": "episode:x",
            "extraction": {
                "model_version": "stub",
                "extracted_at": "2026-01-01T00:00:00Z",
                "transcript_ref": "t.txt",
            },
            "nodes": [
                {
                    "id": "kg:ep",
                    "type": "Episode",
                    "properties": {
                        "podcast_id": "p",
                        "title": "T",
                        "publish_date": "2026-01-01T00:00:00Z",
                    },
                },
                {
                    "id": "kg:t:a",
                    "type": "Topic",
                    "properties": {"label": "Alpha", "slug": "alpha"},
                },
                {
                    "id": "kg:t:b",
                    "type": "Topic",
                    "properties": {"label": "Beta", "slug": "beta"},
                },
            ],
            "edges": [
                {"from": "kg:t:a", "to": "kg:ep", "type": "MENTIONS", "properties": {}},
                {"from": "kg:t:b", "to": "kg:ep", "type": "MENTIONS", "properties": {}},
            ],
        }
        validate_artifact(art, strict=True)
        rows = topic_cooccurrence([(Path("x.kg.json"), art)], min_support=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["episode_count"], 1)
        labels = {rows[0]["topic_a_label"], rows[0]["topic_b_label"]}
        self.assertEqual(labels, {"Alpha", "Beta"})

    def test_inspect_summary_shape(self) -> None:
        art = build_artifact("e:9", "x", podcast_id="p", episode_title="Nine")
        s = inspect_summary(kg_as_v3(art))
        self.assertEqual(s["episode_id"], "e:9")
        # KG 3.0's name for the episode node (batch 4 item 70).
        self.assertIn("ContentItem", s["nodes_by_type"])

    # RFC-097 v2.0: typed Person + Organization branches in inspect_summary,
    # build_embedding_document_for_kg_node, and entity_rollup.
    def test_build_embedding_document_person_node_v2(self) -> None:
        person = {
            "type": "Person",
            "properties": {
                "name": "Maya",
                "label": "Maya Singletrack",
                "role": "guest",
                "description": "Trail builder.",
            },
        }
        doc = build_embedding_document_for_kg_node(person)
        self.assertIn("Maya", doc)
        self.assertIn("Maya Singletrack", doc)
        self.assertIn("kind:person", doc)
        self.assertIn("role:guest", doc)
        self.assertIn("Trail builder", doc)

    def test_build_embedding_document_organization_node_v2(self) -> None:
        org = {
            "type": "Organization",
            "properties": {"name": "Singletrack Sessions"},
        }
        doc = build_embedding_document_for_kg_node(org)
        self.assertIn("Singletrack Sessions", doc)
        self.assertIn("kind:organization", doc)

    def test_inspect_summary_v2_typed_entity_rows(self) -> None:
        art = {
            "schema_version": "2.0",
            "episode_id": "e:9",
            "extraction": {
                "model_version": "stub",
                "extracted_at": "2026-01-01T00:00:00Z",
                "transcript_ref": "t.txt",
            },
            "nodes": [
                {
                    "id": "person:maya",
                    "type": "Person",
                    "properties": {"name": "Maya", "role": "guest"},
                },
                {
                    "id": "org:singletrack",
                    "type": "Organization",
                    "properties": {"name": "Singletrack Sessions"},
                },
                {
                    "id": "entity:legacy",
                    "type": "Entity",
                    "properties": {"name": "Legacy Person", "kind": "person"},
                },
            ],
            "edges": [],
        }
        s = inspect_summary(art)
        ent_kinds = sorted(e["entity_kind"] for e in s["entities"])
        self.assertEqual(ent_kinds, ["organization", "person", "person"])
        ent_names = sorted(e["name"] for e in s["entities"])
        self.assertEqual(ent_names, ["Legacy Person", "Maya", "Singletrack Sessions"])

    def test_entity_rollup_includes_v2_typed_nodes(self) -> None:
        art = {
            "schema_version": "2.0",
            "episode_id": "episode:9",
            "extraction": {
                "model_version": "stub",
                "extracted_at": "2026-01-01T00:00:00Z",
                "transcript_ref": "t.txt",
            },
            "nodes": [
                {
                    "id": "person:maya",
                    "type": "Person",
                    "properties": {"name": "Maya"},
                },
                {
                    "id": "org:ssn",
                    "type": "Organization",
                    "properties": {"name": "Singletrack Sessions"},
                },
            ],
            "edges": [],
        }
        rows = entity_rollup([(Path("e.kg.json"), kg_as_v3(art))], min_episodes=1, output_dir=None)
        kinds_by_name = {r["name"]: r["entity_kind"] for r in rows}
        self.assertEqual(kinds_by_name.get("Maya"), "person")
        self.assertEqual(kinds_by_name.get("Singletrack Sessions"), "organization")
