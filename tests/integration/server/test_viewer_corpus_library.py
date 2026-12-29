"""Integration tests for GET /api/corpus/*."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_scraper.db.viewer import Viewer

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from podcast_scraper import perf_cache
from podcast_scraper.kg.v3_file import to_v3_file
from podcast_scraper.server.app import create_app
from podcast_scraper.utils.corpus_walk import corpus_rglob
from tests._corpus_rows import publish_corpus, serve_envelopes, write_episode

pytestmark = [pytest.mark.integration, pytest.mark.critical_path]


def _episode_doc(
    *,
    feed_id: str = "myfeed",
    feed_title: str = "My Show",
    episode_id: str = "ep1",
    episode_title: str = "Hello",
    published: str = "2024-03-10T00:00:00",
) -> dict:
    return {
        "feed": {"feed_id": feed_id, "title": feed_title},
        "episode": {
            "episode_id": episode_id,
            "title": episode_title,
            "published_date": published,
        },
        "summary": {
            "title": "Sum",
            "bullets": ["a", "b"],
            "short_summary": "Full paragraph summary.",
        },
    }


def _kg_node(node_id: str, node_type: str, label: str) -> dict:
    return {"id": node_id, "type": node_type, "properties": {"label": label}}


def _kg_person(node_id: str, name: str, kind: str = "person") -> dict:
    """A person (or, with ``kind="org"``, an organisation) as the v3 KG types it."""
    return {
        "id": node_id,
        "type": "Organization" if kind == "org" else "Person",
        "properties": {"label": name, "name": name},
    }


_ENVELOPES: dict[str, dict] = {}


@pytest.fixture(autouse=True)
def _served_envelopes(monkeypatch: pytest.MonkeyPatch) -> None:
    _ENVELOPES.clear()
    serve_envelopes(monkeypatch, _ENVELOPES)


def _write_storylines(root: Path, data: dict) -> None:
    """The storylines are the groupings' own file: imported as the cluster build, not served as an
    enrichment envelope."""
    (root / "enrichments").mkdir(exist_ok=True)
    (root / "enrichments" / "topic_theme_clusters.json").write_text(
        json.dumps({"enricher_id": "topic_theme_clusters", "status": "ok", "data": data}),
        encoding="utf-8",
    )


def _write_enrichment(root: Path, enricher_id: str, data: dict) -> None:
    _ENVELOPES[enricher_id] = {"enricher_id": enricher_id, "status": "ok", "data": data}


def _write_ep_with_kg(
    meta: Path,
    stem: str,
    *,
    feed_id: str,
    episode_id: str,
    nodes: list[dict],
    edges: list[dict] | None = None,
) -> None:
    """One episode row + its per-episode KG artifact (``{stem}.kg.json``), as the importer reads
    them (``tests._corpus_rows.write_episode``)."""
    write_episode(
        meta.parent,
        f"{meta.name}/{stem}",
        feed_id=feed_id,
        episode_id=episode_id,
        title=stem,
        nodes=nodes,
        edges=edges,
    )


def test_corpus_feed_signals_aggregates_topics_and_people(tmp_path: Path) -> None:
    """Show-level signals count Topic/Person nodes across a feed's episode KGs.

    Ranks by episode count, filters diarization placeholders, scopes to the feed.
    """
    meta = tmp_path / "metadata"
    meta.mkdir()
    _write_ep_with_kg(
        meta,
        "x1",
        feed_id="showx",
        episode_id="x1",
        nodes=[
            _kg_node("topic:ai", "Topic", "AI"),
            _kg_node("topic:ml", "Topic", "ML"),
            _kg_node("person:jane", "Person", "Jane Doe"),
        ],
    )
    _write_ep_with_kg(
        meta,
        "x2",
        feed_id="showx",
        episode_id="x2",
        nodes=[
            _kg_node("topic:ai", "Topic", "AI"),
            _kg_node("person:jane", "Person", "Jane Doe"),
            _kg_node("person:speaker-00", "Person", "SPEAKER_00"),
        ],
    )
    _write_ep_with_kg(
        meta,
        "x3",
        feed_id="showx",
        episode_id="x3",
        nodes=[
            _kg_node("topic:ai", "Topic", "AI"),
            _kg_node("topic:ethics", "Topic", "Ethics"),
        ],
    )
    # A different show — must be excluded by feed scoping.
    _write_ep_with_kg(
        meta,
        "y1",
        feed_id="showy",
        episode_id="y1",
        nodes=[_kg_node("topic:other", "Topic", "Other")],
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/feed-signals", params={"path": str(tmp_path), "feed_id": "showx"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["feed_id"] == "showx"
    assert body["episode_count"] == 3

    topics = {t["topic_id"]: t for t in body["top_topics"]}
    assert topics["topic:ai"]["episode_count"] == 3
    assert topics["topic:ai"]["label"] == "AI"
    assert topics["topic:ml"]["episode_count"] == 1
    assert topics["topic:ethics"]["episode_count"] == 1
    assert "topic:other" not in topics  # scoped to showx, showy excluded
    assert body["top_topics"][0]["topic_id"] == "topic:ai"  # ranked by episode count desc

    people = {p["person_id"]: p for p in body["key_people"]}
    assert people["person:jane"]["episode_count"] == 2
    assert people["person:jane"]["name"] == "Jane Doe"
    assert "person:speaker-00" not in people  # diarization placeholder filtered


def test_corpus_feed_signals_top_k_caps_results(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    nodes = [_kg_node(f"topic:t{i}", "Topic", f"T{i}") for i in range(5)]
    _write_ep_with_kg(meta, "e1", feed_id="showz", episode_id="e1", nodes=nodes)

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/feed-signals",
        params={"path": str(tmp_path), "feed_id": "showz", "top_k": 2},
    )
    assert r.status_code == 200
    assert len(r.json()["top_topics"]) == 2


def test_corpus_feed_signals_topic_lift_separates_signature_from_wallpaper(
    tmp_path: Path,
) -> None:
    """Lift ranks a show's *distinguishing* topic above one every show covers.

    Both topics are in 2/2 of showx's episodes, so raw coverage cannot tell them apart — which
    is exactly the failure this metric fixes. ``topic:common`` is in all 4 corpus episodes
    (base rate 1.0 → lift 1.0: it says nothing about this show); ``topic:niche`` is in only
    showx's 2 (base rate 0.5 → lift 2.0).
    """
    meta = tmp_path / "metadata"
    meta.mkdir()
    for stem in ("x1", "x2"):
        _write_ep_with_kg(
            meta,
            stem,
            feed_id="showx",
            episode_id=stem,
            nodes=[
                _kg_node("topic:common", "Topic", "Common"),
                _kg_node("topic:niche", "Topic", "Niche"),
            ],
        )
    for stem in ("y1", "y2"):
        _write_ep_with_kg(
            meta,
            stem,
            feed_id="showy",
            episode_id=stem,
            nodes=[_kg_node("topic:common", "Topic", "Common")],
        )
    # The base rate comes off the co-occurrence envelope's per-topic document frequency.
    _write_enrichment(
        tmp_path,
        "topic_cooccurrence_corpus",
        {
            "episode_count": 4,
            "pairs": [
                {
                    "topic_a_id": "topic:common",
                    "topic_b_id": "topic:niche",
                    "topic_a_episode_count": 4,
                    "topic_b_episode_count": 2,
                    "episode_count": 2,
                }
            ],
        },
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/feed-signals", params={"path": str(tmp_path), "feed_id": "showx"})
    assert r.status_code == 200, r.text
    topics = {t["topic_id"]: t for t in r.json()["top_topics"]}

    assert topics["topic:common"]["episode_count"] == topics["topic:niche"]["episode_count"] == 2
    assert topics["topic:common"]["corpus_episode_count"] == 4
    assert topics["topic:common"]["corpus_episode_total"] == 4
    assert topics["topic:common"]["lift"] == 1.0  # corpus-wide wallpaper
    assert topics["topic:niche"]["corpus_episode_count"] == 2
    assert topics["topic:niche"]["lift"] == 2.0  # twice the corpus base rate


def test_corpus_feed_signals_lift_is_none_without_a_base_rate(tmp_path: Path) -> None:
    """No co-occurrence envelope (or a topic missing from it) ⇒ unknown lift, never a guess."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    _write_ep_with_kg(
        meta,
        "x1",
        feed_id="showx",
        episode_id="x1",
        nodes=[_kg_node("topic:ai", "Topic", "AI"), _kg_node("topic:solo", "Topic", "Solo")],
    )
    # Envelope present but covers only topic:ai — a topic that never co-occurs has no pair row.
    _write_enrichment(
        tmp_path,
        "topic_cooccurrence_corpus",
        {
            "episode_count": 1,
            "pairs": [
                {
                    "topic_a_id": "topic:ai",
                    "topic_b_id": "topic:ai",
                    "topic_a_episode_count": 1,
                    "topic_b_episode_count": 1,
                    "episode_count": 1,
                }
            ],
        },
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/feed-signals", params={"path": str(tmp_path), "feed_id": "showx"})
    assert r.status_code == 200, r.text
    topics = {t["topic_id"]: t for t in r.json()["top_topics"]}
    assert topics["topic:ai"]["lift"] == 1.0
    assert topics["topic:solo"]["lift"] is None
    assert topics["topic:solo"]["corpus_episode_count"] is None


def test_corpus_feed_signals_unknown_feed_is_empty(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    _write_ep_with_kg(
        meta, "e1", feed_id="showx", episode_id="e1", nodes=[_kg_node("topic:ai", "Topic", "AI")]
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/feed-signals", params={"path": str(tmp_path), "feed_id": "ghost"})
    assert r.status_code == 200
    body = r.json()
    assert body["episode_count"] == 0
    assert body["top_topics"] == []
    assert body["key_people"] == []


def test_corpus_episodes_sort_oldest_first(tmp_path: Path) -> None:
    """``sort=oldest`` flips the default newest-first order (item 6)."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    for i, month in enumerate(("01", "02", "03")):
        (meta / f"e{i}.metadata.json").write_text(
            json.dumps(
                _episode_doc(
                    episode_id=f"id{i}",
                    episode_title=f"T{i}",
                    published=f"2024-{month}-15T00:00:00",
                )
            ),
            encoding="utf-8",
        )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    newest = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert [i["episode_title"] for i in newest.json()["items"]] == ["T2", "T1", "T0"]

    oldest = client.get(
        "/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10, "sort": "oldest"}
    )
    assert [i["episode_title"] for i in oldest.json()["items"]] == ["T0", "T1", "T2"]

    bad = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "sort": "sideways"})
    assert bad.status_code == 422


def test_corpus_episodes_with_cil_topics_opt_in(tmp_path: Path) -> None:
    """``with_cil_topics`` populates cil_digest_topics per row; default stays empty (items 3/4)."""
    _write_ep_with_kg(
        tmp_path / "metadata",
        "e",
        feed_id="myfeed",
        episode_id="e1",
        nodes=[_kg_node("topic:alpha", "Topic", "Alpha")],
        edges=[{"type": "MENTIONS", "from": "topic:alpha", "to": "episode:e1"}],
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    default = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert default.json()["items"][0]["cil_digest_topics"] == []

    withp = client.get(
        "/api/corpus/episodes",
        params={"path": str(tmp_path), "limit": 10, "with_cil_topics": True},
    )
    pills = withp.json()["items"][0]["cil_digest_topics"]
    assert pills, "expected cil_digest_topics when with_cil_topics=true"
    assert any(p["label"] == "Alpha" for p in pills)


def test_corpus_feed_signals_real_person_format_and_enrichment_aggregates(tmp_path: Path) -> None:
    """People come from Entity+kind=person nodes (real KG format), and the endpoint folds
    in recurring guests, dominant themes, trending topics, and pooled grounding.

    Regression guard: keying people on ``type == "Person"`` matched synthetic fixtures but
    NOTHING in a real corpus (people are ``Entity`` with ``kind: person``) — key_people was
    silently empty on prod data until this was fixed (operator feedback #9 discovery).
    """
    meta = tmp_path / "metadata"
    meta.mkdir()
    _write_ep_with_kg(
        meta,
        "x1",
        feed_id="showx",
        episode_id="x1",
        nodes=[
            _kg_node("topic:ai", "Topic", "AI"),
            _kg_node("topic:ml", "Topic", "ML"),
            _kg_person("person:jane", "Jane Doe"),
            _kg_person("org:acme", "Acme Corp", kind="org"),  # org — excluded
        ],
    )
    _write_ep_with_kg(
        meta,
        "x2",
        feed_id="showx",
        episode_id="x2",
        nodes=[
            _kg_node("topic:ai", "Topic", "AI"),
            _kg_person("person:jane", "Jane Doe"),
            _kg_person("person:bob", "Bob Lee"),
            _kg_person("person:speaker-01", "SPEAKER_01"),  # placeholder — excluded
        ],
    )
    _write_ep_with_kg(
        meta,
        "x3",
        feed_id="showx",
        episode_id="x3",
        nodes=[_kg_node("topic:ai", "Topic", "AI"), _kg_node("topic:ethics", "Topic", "Ethics")],
    )
    _write_storylines(
        tmp_path,
        {
            "clusters": [
                {
                    "cluster_type": "theme",
                    "canonical_label": "AI stuff",
                    "graph_compound_parent_id": "thc:ai-stuff",
                    "members": [{"topic_id": "topic:ai"}, {"topic_id": "topic:ml"}],
                }
            ]
        },
    )
    _write_enrichment(
        tmp_path,
        "temporal_velocity",
        {
            # POST-SHRINKAGE shapes (#1930/#1931). ``topic:ai`` sits at 0.9 — below the 1.5 gate
            # this surface used to apply — because after shrinkage every sustained topic sits near
            # 1.0 and only 2 of 602 corpus topics cleared 1.5. A fixture at 2.0 clears any
            # threshold and so could never have caught that.
            "topics": [
                {
                    "topic_id": "topic:ai",
                    "velocity_last_over_6mo": 0.9,
                    "total": 5,
                    "trend_score": 12.5,
                },
                {
                    "topic_id": "topic:ml",
                    "velocity_last_over_6mo": 1.8,
                    "total": 4,
                    "trend_score": 3.0,
                },
                {
                    "topic_id": "topic:ethics",
                    "velocity_last_over_6mo": 9.0,
                    "total": 2,
                    "trend_score": 99.0,
                },  # total<3
            ]
        },
    )
    _write_enrichment(
        tmp_path,
        "grounding_rate",
        {
            # Per EPISODE since #1927 — pooling over people returned 1.0 for everyone, because an
            # ungrounded insight has no supporting quote and therefore no speaker to attribute it
            # to. ``other`` belongs to a different show and must not pool into showx.
            "episodes": [
                {"episode_id": "x1", "grounded_insights": 8, "total_insights": 10},
                {"episode_id": "x2", "grounded_insights": 5, "total_insights": 5},
                {"episode_id": "other", "grounded_insights": 1, "total_insights": 4},
            ]
        },
    )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    s = client.get(
        "/api/corpus/feed-signals", params={"path": str(tmp_path), "feed_id": "showx"}
    ).json()

    people = {p["person_id"]: p for p in s["key_people"]}
    assert people["person:jane"]["episode_count"] == 2
    assert people["person:bob"]["name"] == "Bob Lee"
    assert "org:acme" not in people  # org excluded
    assert "person:speaker-01" not in people  # placeholder excluded

    recurring = {p["person_id"] for p in s["recurring_guests"]}
    assert recurring == {"person:jane"}  # only jane is in ≥2 episodes

    themes = {t["storyline_id"]: t for t in s["dominant_storylines"]}
    assert themes["thc:ai-stuff"]["topic_count"] == 2  # both topic:ai + topic:ml are members

    trending = {t["topic_id"] for t in s["trending_topics"]}
    # #1931 — ranked on trend_score with the velocity gate OFF. topic:ai is the most-discussed
    # topic here (trend_score 12.5) while sitting at 0.9x; the 1.5 gate this surface used to
    # apply would have hidden it, emptying the strip on both the operator Show rail and the
    # consumer /api/app/podcasts/{id}/signals that passes these rows straight through.
    assert "topic:ai" in trending, (
        "the most-discussed topic is hidden by its acceleration ratio — the #1668 failure, "
        "reintroduced on the show surface. Check _trending_topics' min_velocity."
    )
    assert "topic:ml" in trending
    # min_total still does the excluding, on evidence rather than on a ratio: topic:ethics has the
    # highest trend_score in the fixture and is still dropped for having only 2 mentions.
    assert "topic:ethics" not in trending
    order = [t["topic_id"] for t in s["trending_topics"]]
    assert order == [
        "topic:ai",
        "topic:ml",
    ], f"ranked by velocity instead of trend_score (1.8 > 0.9 would invert this): {order}"
    assert s["trending_topics"][0]["trend_score"] == 12.5
    assert s["trending_topics"][0]["velocity"] == 0.9, "velocity is still the displayed ratio"

    # Pooled grounding over the show's people only (jane + bob), not person:nobody.
    assert s["grounding"] == {
        "grounded_insights": 13,
        "total_insights": 15,
        "rate": round(13 / 15, 4),
        "episode_count": 2,
    }


def test_corpus_feeds_and_episodes_flat_layout(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "one.metadata.json").write_text(
        json.dumps(_episode_doc()),
        encoding="utf-8",
    )
    (meta / "one.gi.json").write_text("{}", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    fr = client.get("/api/corpus/feeds", params={"path": str(tmp_path)})
    assert fr.status_code == 200
    body = fr.json()
    assert body["path"] == str(tmp_path.resolve())
    assert len(body["feeds"]) == 1
    assert body["feeds"][0]["feed_id"] == "myfeed"
    assert body["feeds"][0]["episode_count"] == 1

    doc = json.loads((meta / "one.metadata.json").read_text(encoding="utf-8"))
    doc["feed"]["image_url"] = "https://cdn.example/feed-art.png"
    doc["episode"]["image_url"] = "https://cdn.example/ep-art.png"
    doc["episode"]["duration_seconds"] = 90
    doc["episode"]["episode_number"] = 3
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")

    # /api/corpus/feeds caches the catalog scan keyed on the corpus run-summary
    # mtime (perf_cache "catalog_feeds"). In production, changed episode metadata
    # only ever arrives via a pipeline run, which rewrites corpus_run_summary.json
    # — so signal that here (a raw file edit with no run isn't a real flow).
    (tmp_path / "corpus_run_summary.json").write_text("{}", encoding="utf-8")
    # The catalog cache serves the previous catalog while it rebuilds; wait for the rebuild.
    client.get("/api/corpus/feeds", params={"path": str(tmp_path)})
    assert perf_cache.wait_for_rebuilds()

    fr2 = client.get("/api/corpus/feeds", params={"path": str(tmp_path)})
    assert fr2.status_code == 200
    assert fr2.json()["feeds"][0]["image_url"] == "https://cdn.example/feed-art.png"

    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert er.status_code == 200
    ep = er.json()
    assert len(ep["items"]) == 1
    assert ep["items"][0]["episode_title"] == "Hello"
    assert ep["items"][0]["feed_display_title"] == "My Show"
    assert ep["items"][0]["topics"] == ["a", "b"]
    assert ep["items"][0]["metadata_relative_path"].endswith("one.metadata.json")
    item0 = ep["items"][0]
    assert item0["feed_image_url"] == "https://cdn.example/feed-art.png"
    assert item0["episode_image_url"] == "https://cdn.example/ep-art.png"
    assert item0["duration_seconds"] == 90
    assert item0["episode_number"] == 3
    # ONE shape for the card line: `summary_title`, never title-plus-bullets and never a
    # bullet standing in for it. Two builders produced `summary_preview` with two contracts;
    # this endpoint carried the fallback chain that `_card_lede` had already dropped.
    assert item0["summary_preview"] == "Sum"
    assert item0["summary_title"] == "Sum"
    assert item0["summary_bullets_preview"] == ["a", "b"]

    rel = ep["items"][0]["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    detail = dr.json()
    assert detail["summary_bullets"] == ["a", "b"]
    assert detail["summary_text"] == "Full paragraph summary."
    assert detail["has_gi"] is True
    assert detail["has_kg"] is False
    assert detail["has_bridge"] is False
    assert detail["bridge_relative_path"].endswith("one.bridge.json")
    assert detail["feed_image_url"] == "https://cdn.example/feed-art.png"
    assert detail["episode_image_url"] == "https://cdn.example/ep-art.png"
    assert detail["duration_seconds"] == 90
    assert detail["episode_number"] == 3
    # 2026-07-22: episode-detail exposes transcript path when the metadata
    # JSON carries ``content.transcript_file_path``. The fixture doc built
    # by ``_episode_doc`` omits the field, so the detail response reports
    # None — consistent with a summary-only ingest.
    assert detail.get("transcript_relative_path") is None


def test_corpus_episode_detail_surfaces_transcript_relative_path_when_metadata_has_it(
    tmp_path: Path,
) -> None:
    """When the episode metadata JSON carries ``content.transcript_file_path``
    the detail endpoint echoes it as a corpus-root-relative path (flat
    corpus layout leaves the raw value unchanged). The rail's
    "View transcript" button on EpisodeDetailPanel renders under
    ``v-if="detail.transcript_relative_path"``."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["content"] = {"transcript_file_path": "transcripts/one.txt"}
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (meta / "one.gi.json").write_text('{"grounded_insights": {}}', encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path)})
    rel = er.json()["items"][0]["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    # Flat metadata layout has no ``/metadata/`` marker in the relpath, so
    # the server passes the value through unchanged.
    assert dr.json()["transcript_relative_path"] == "transcripts/one.txt"


def test_corpus_episode_detail_prefixes_feed_run_root_on_nested_metadata_layout(
    tmp_path: Path,
) -> None:
    """The canonical corpus layout puts metadata under
    ``feeds/<feed>/<run>/metadata/`` and the transcript alongside at
    ``feeds/<feed>/<run>/transcripts/…``. The detail names the transcript by the path derived
    from the metadata path, which the client passes straight into ``GET /api/corpus/text-file``
    (rows keep no file path)."""
    feed_run = tmp_path / "feeds" / "myfeed" / "run_20260601"
    write_episode(
        tmp_path, "feeds/myfeed/run_20260601/metadata/one", feed_id="myfeed", episode_id="ep1"
    )
    (feed_run / "transcripts").mkdir()
    (feed_run / "transcripts" / "one.txt").write_text("a transcript", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path)})
    rel = er.json()["items"][0]["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    assert dr.json()["transcript_relative_path"] == "feeds/myfeed/run_20260601/transcripts/one.txt"


def test_corpus_episode_detail_names_the_episode_s_audio(tmp_path: Path) -> None:
    """Studio's transcript dialog plays the run's persisted file while it is on disk, else the
    feed's enclosure (batch 3): the detail carries both, the local one only while it exists
    (an offloaded episode's ``audio_relpath`` names a file eviction removed)."""
    feed_run = tmp_path / "feeds" / "myfeed" / "run_20260601"
    write_episode(
        tmp_path,
        "feeds/myfeed/run_20260601/metadata/one",
        feed_id="myfeed",
        episode_id="ep1",
        content={
            "transcript_file_path": "transcripts/one.txt",
            "media_url": "http://cdn.example/one.mp3",
            "audio_relpath": "media/one.m4a",
        },
    )
    (feed_run / "media").mkdir()
    local = feed_run / "media" / "one.m4a"
    local.write_bytes(b"ftypM4A")

    client = TestClient(create_app(tmp_path, static_dir=False))
    rel = client.get("/api/corpus/episodes", params={"path": str(tmp_path)}).json()["items"][0][
        "metadata_relative_path"
    ]

    def detail() -> dict:
        r = client.get(
            "/api/corpus/episodes/detail", params={"path": str(tmp_path), "metadata_relpath": rel}
        )
        assert r.status_code == 200
        body: dict = r.json()
        return body

    first = detail()
    assert first["audio_url"] == "http://cdn.example/one.mp3"
    assert first["audio_relative_path"] == "feeds/myfeed/run_20260601/media/one.m4a"
    played = client.get(
        "/api/corpus/media",
        params={"path": str(tmp_path), "relpath": first["audio_relative_path"]},
    )
    assert played.status_code == 200 and played.content == b"ftypM4A"

    local.unlink()
    evicted = detail()
    assert evicted["audio_url"] == "http://cdn.example/one.mp3"
    assert evicted["audio_relative_path"] is None


def test_corpus_episode_detail_passes_through_absolute_feeds_prefixed_paths(
    tmp_path: Path,
) -> None:
    """Some ingesters store transcripts as already-corpus-root-relative
    ``feeds/…``. Those are trusted as-is."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["content"] = {"transcript_file_path": "feeds/other/run/transcripts/one.txt"}
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (meta / "one.gi.json").write_text('{"grounded_insights": {}}', encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path)})
    rel = er.json()["items"][0]["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    assert dr.json()["transcript_relative_path"] == "feeds/other/run/transcripts/one.txt"


def test_corpus_episode_detail_falls_back_to_legacy_transcript_file_field(
    tmp_path: Path,
) -> None:
    """Legacy metadata used ``content.transcript_file`` (no ``_path``
    suffix). Server accepts both to avoid regressions on older corpora."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["content"] = {"transcript_file": "transcripts/legacy.txt"}
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    (meta / "one.gi.json").write_text('{"grounded_insights": {}}', encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path)})
    rel = er.json()["items"][0]["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    assert dr.json()["transcript_relative_path"] == "transcripts/legacy.txt"


def test_corpus_feeds_and_episodes_include_rss_and_description(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["feed"]["url"] = "https://pod.example/feed.xml"
    doc["feed"]["description"] = "Weekly tech chat"
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    fr = client.get("/api/corpus/feeds", params={"path": str(tmp_path)})
    assert fr.status_code == 200
    f0 = fr.json()["feeds"][0]
    assert f0["rss_url"] == "https://pod.example/feed.xml"
    assert f0["description"] == "Weekly tech chat"

    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert er.status_code == 200
    item = er.json()["items"][0]
    assert item["feed_rss_url"] == "https://pod.example/feed.xml"
    assert item["feed_description"] == "Weekly tech chat"

    dr = client.get(
        "/api/corpus/episodes/detail",
        params={
            "path": str(tmp_path),
            "metadata_relpath": "metadata/one.metadata.json",
        },
    )
    assert dr.status_code == 200
    det = dr.json()
    assert det["feed_rss_url"] == "https://pod.example/feed.xml"
    assert det["feed_description"] == "Weekly tech chat"


def test_corpus_episodes_feed_display_title_from_sibling(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "a.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="e1", episode_title="First")),
        encoding="utf-8",
    )
    bare = _episode_doc(episode_id="e2", episode_title="Second")
    bare["feed"] = {"feed_id": "myfeed"}
    (meta / "b.metadata.json").write_text(json.dumps(bare), encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert r.status_code == 200
    second = next(x for x in r.json()["items"] if x["episode_title"] == "Second")
    assert second["feed_display_title"] == "My Show"


def test_corpus_episodes_topic_q_filters(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "match.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="m1", episode_title="Match ep")),
        encoding="utf-8",
    )
    other = _episode_doc(episode_id="o1", episode_title="Other ep")
    other["summary"] = {"title": "Other headline", "bullets": ["unique-bbb-only", "ccc"]}
    (meta / "other.metadata.json").write_text(json.dumps(other), encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    r_all = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert r_all.status_code == 200
    assert len(r_all.json()["items"]) == 2

    r_topic = client.get(
        "/api/corpus/episodes",
        params={"path": str(tmp_path), "limit": 10, "topic_q": "unique-bbb"},
    )
    assert r_topic.status_code == 200
    body = r_topic.json()
    assert len(body["items"]) == 1
    assert body["items"][0]["episode_id"] == "o1"


def test_corpus_episodes_has_kg_filter(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "kg.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="k1", episode_title="With KG")),
        encoding="utf-8",
    )
    (meta / "kg.kg.json").write_text(json.dumps(to_v3_file({})), encoding="utf-8")
    (meta / "bare.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="b1", episode_title="No KG")),
        encoding="utf-8",
    )
    client = TestClient(create_app(tmp_path, static_dir=False))

    def ids(**extra: object) -> set[str]:
        r = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10, **extra})
        assert r.status_code == 200
        body = r.json()
        assert body["total"] == len(body["items"])
        return {x["episode_id"] for x in body["items"]}

    assert ids() == {"k1", "b1"}
    assert ids(has_kg="false") == {"b1"}
    assert ids(has_kg="true") == {"k1"}


def test_corpus_episodes_pagination_cursor(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    for i in range(3):
        month = i + 1
        (meta / f"e{i}.metadata.json").write_text(
            json.dumps(
                _episode_doc(
                    episode_id=f"id{i}",
                    episode_title=f"T{i}",
                    published=f"2024-{month:02d}-15T00:00:00",
                ),
            ),
            encoding="utf-8",
        )

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    r1 = client.get(
        "/api/corpus/episodes",
        params={"path": str(tmp_path), "limit": 2},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert len(b1["items"]) == 2
    assert b1["next_cursor"]

    r2 = client.get(
        "/api/corpus/episodes",
        params={"path": str(tmp_path), "limit": 2, "cursor": b1["next_cursor"]},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert len(b2["items"]) == 1
    assert b2["next_cursor"] is None


def test_corpus_detail_rejects_traversal(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": "../outside.metadata.json"},
    )
    assert r.status_code == 400


def test_corpus_similar_no_index_returns_soft_error(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["summary"] = {
        "title": "Summary headline",
        "bullets": ["First longer bullet point", "Second point here"],
    }
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    rel = er.json()["items"][0]["metadata_relative_path"]
    sr = client.get(
        "/api/corpus/episodes/similar",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert sr.status_code == 200
    body = sr.json()
    assert body["error"] == "no_index"
    assert body["items"] == []
    assert body["source_metadata_relative_path"] == rel
    assert "Summary headline" in body["query_used"]


def test_corpus_similar_insufficient_text(tmp_path: Path) -> None:
    meta = tmp_path / "metadata"
    meta.mkdir()
    short = {
        "feed": {"feed_id": "myfeed", "title": "My Show"},
        "episode": {
            "episode_id": "ep1",
            "title": "Hi",
            "published_date": "2024-03-10T00:00:00",
        },
    }
    (meta / "one.metadata.json").write_text(json.dumps(short), encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    sr = client.get(
        "/api/corpus/episodes/similar",
        params={"path": str(tmp_path), "metadata_relpath": "metadata/one.metadata.json"},
    )
    assert sr.status_code == 200
    assert sr.json()["error"] == "insufficient_text"


def test_corpus_binary_serves_artwork_under_allowlisted_prefix(tmp_path: Path) -> None:
    art_rel = ".podcast_scraper/corpus-art/sha256/de/ad/deadbeef.jpg"
    art_file = tmp_path / art_rel.replace("/", "/")
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_bytes(b"\xff\xd8\xff" + b"\x00" * 32)

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/binary",
        params={"path": str(tmp_path), "relpath": art_rel},
    )
    assert r.status_code == 200
    assert r.content.startswith(b"\xff\xd8\xff")


def test_corpus_binary_rejects_non_artwork_path(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    r = client.get(
        "/api/corpus/binary",
        params={"path": str(tmp_path), "relpath": "metadata/secret.jpg"},
    )
    assert r.status_code == 400


def test_corpus_binary_rejects_path_traversal(tmp_path: Path) -> None:
    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    bad = ".podcast_scraper/corpus-art/sha256/../metadata/x.jpg"
    r = client.get(
        "/api/corpus/binary",
        params={"path": str(tmp_path), "relpath": bad},
    )
    assert r.status_code == 400


def test_corpus_episodes_includes_verified_local_artwork_paths(tmp_path: Path) -> None:
    art_rel = ".podcast_scraper/corpus-art/sha256/ab/cd/abc123.jpg"
    art_file = tmp_path / art_rel.replace("/", "/")
    art_file.parent.mkdir(parents=True, exist_ok=True)
    art_file.write_bytes(b"x")

    meta = tmp_path / "metadata"
    meta.mkdir()
    doc = _episode_doc()
    doc["feed"]["image_url"] = "https://cdn.example/feed.png"
    doc["feed"]["image_local_relpath"] = art_rel
    doc["episode"]["image_local_relpath"] = art_rel
    (meta / "one.metadata.json").write_text(json.dumps(doc), encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)
    er = client.get("/api/corpus/episodes", params={"path": str(tmp_path), "limit": 10})
    assert er.status_code == 200
    item = er.json()["items"][0]
    assert item["feed_image_local_relpath"] == art_rel
    assert item["episode_image_local_relpath"] == art_rel

    rel = item["metadata_relative_path"]
    dr = client.get(
        "/api/corpus/episodes/detail",
        params={"path": str(tmp_path), "metadata_relpath": rel},
    )
    assert dr.status_code == 200
    detail = dr.json()
    assert detail["feed_image_local_relpath"] == art_rel
    assert detail["episode_image_local_relpath"] == art_rel


# #678 PR-C6: POST routes coverage gaps surfaced by the test review audit.
# Both routes had only indirect coverage via the larger viewer flow tests;
# these add explicit request/response contract tests.


def test_corpus_resolve_episode_artifacts_returns_resolved_and_missing(tmp_path: Path) -> None:
    """POST /api/corpus/resolve-episode-artifacts maps episode_ids to
    GI/KG/bridge relative paths via catalog scan; unknown ids land in
    missing_episode_ids."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="ep1")),
        encoding="utf-8",
    )
    (meta / "ep1.gi.json").write_text("{}", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    r = client.post(
        "/api/corpus/resolve-episode-artifacts",
        json={"path": str(tmp_path), "episode_ids": ["ep1", "never-seen"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == str(tmp_path.resolve())
    assert len(body["resolved"]) == 1
    assert body["resolved"][0]["episode_id"] == "ep1"
    assert body["resolved"][0]["gi_relative_path"].endswith("ep1.gi.json")
    assert body["missing_episode_ids"] == ["never-seen"]


def test_corpus_resolve_episode_artifacts_dedupes_and_rejects_empty(tmp_path: Path) -> None:
    """Duplicate episode_ids in the request are deduped; empty list rejects with 422."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="ep1")),
        encoding="utf-8",
    )
    (meta / "ep1.gi.json").write_text("{}", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    # Duplicate ids
    r = client.post(
        "/api/corpus/resolve-episode-artifacts",
        json={"path": str(tmp_path), "episode_ids": ["ep1", "ep1", "ep1"]},
    )
    assert r.status_code == 200
    assert len(r.json()["resolved"]) == 1

    # Empty list — schema constraint min_length=1 → 422
    r2 = client.post(
        "/api/corpus/resolve-episode-artifacts",
        json={"path": str(tmp_path), "episode_ids": []},
    )
    assert r2.status_code == 422


def test_corpus_node_episodes_returns_empty_for_unknown_node(tmp_path: Path) -> None:
    """POST /api/corpus/node-episodes with an unknown node_id returns an
    empty episodes list (not a 404). The endpoint is content-addressed."""
    meta = tmp_path / "metadata"
    meta.mkdir()
    (meta / "ep1.metadata.json").write_text(
        json.dumps(_episode_doc(episode_id="ep1")),
        encoding="utf-8",
    )
    (meta / "ep1.gi.json").write_text("{}", encoding="utf-8")

    app = create_app(tmp_path, static_dir=False)
    client = TestClient(app)

    r = client.post(
        "/api/corpus/node-episodes",
        json={"path": str(tmp_path), "node_id": "nonexistent::node"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["path"] == str(tmp_path.resolve())
    # node_id is normalised through canonical_cil_entity_id; just verify it's a string.
    assert isinstance(body["node_id"], str)
    assert body["episodes"] == []


_V3 = Path(__file__).resolve().parents[2] / "fixtures" / "app-validation-corpus" / "v3"


def _kg_files_naming(root: Path, node_id: str) -> set[str]:
    """Every KG artifact under *root* whose nodes include *node_id*, as corpus-relative paths."""
    out = set()
    for p in corpus_rglob(root, "*.kg.json"):
        nodes = json.loads(p.read_text(encoding="utf-8")).get("nodes") or []
        if any(isinstance(n, dict) and n.get("id") == node_id for n in nodes):
            out.add(p.relative_to(root).as_posix())
    return out


def _shared_topic(root: Path) -> str:
    """A topic two or more episodes' KG name, so the answer is more than one episode."""
    counts: dict[str, int] = {}
    for p in sorted(corpus_rglob(root, "*.kg.json")):
        ids = {
            str(n["id"])
            for n in json.loads(p.read_text(encoding="utf-8")).get("nodes") or []
            if isinstance(n, dict) and str(n.get("id", "")).startswith("topic:")
        }
        for i in ids:
            counts[i] = counts.get(i, 0) + 1
    return max(sorted(counts), key=lambda k: counts[k])


def test_node_episodes_answers_from_the_kg_without_a_bridge_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build without GI has no bridge reader, so the KG index answers (E04 move).

    Without it every answer was empty, and the graph could never bring in a topic outside its
    first slice on a public-only install.
    """
    import shutil

    from podcast_scraper import read_hooks

    root = tmp_path / "corpus"
    shutil.copytree(_V3, root)
    publish_corpus(root)
    monkeypatch.setattr(read_hooks, "bridge_node_episodes_installed", lambda: False)
    topic = _shared_topic(root)
    want = _kg_files_naming(root, topic)
    assert len(want) >= 2

    client = TestClient(create_app(root, static_dir=False))
    body = client.post(
        "/api/corpus/node-episodes", json={"path": str(root), "node_id": f"k:{topic}"}
    ).json()
    assert body["node_id"] == topic
    assert {e["kg_relative_path"] for e in body["episodes"]} == want
    assert all(
        e["gi_relative_path"] == "" and e["bridge_relative_path"] == "" for e in body["episodes"]
    )
    assert body["truncated"] is False and body["total_matched"] == len(want)

    capped = client.post(
        "/api/corpus/node-episodes",
        json={"path": str(root), "node_id": topic, "max_episodes": 1},
    ).json()
    assert len(capped["episodes"]) == 1 and capped["truncated"] is True
    assert capped["total_matched"] == len(want)


def test_node_episodes_carry_what_a_rail_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each episode comes with its title, show, date and metadata path from the catalog, so the
    topic and person rails list episodes without joining files in the browser (the database-era
    sweep: the server owns the join)."""
    import shutil

    from podcast_scraper import read_hooks
    from podcast_scraper.server.catalog_cache import cached_catalog

    root = tmp_path / "corpus"
    shutil.copytree(_V3, root)
    publish_corpus(root)
    monkeypatch.setattr(read_hooks, "bridge_node_episodes_installed", lambda: False)
    topic = _shared_topic(root)
    by_kg = {
        r.kg_relative_path: r
        for r in cached_catalog(root, viewer=Viewer.ADMIN)
        if r.kg_relative_path
    }

    client = TestClient(create_app(root, static_dir=False))
    body = client.post(
        "/api/corpus/node-episodes", json={"path": str(root), "node_id": topic}
    ).json()
    assert body["episodes"]
    for e in body["episodes"]:
        row = by_kg[e["kg_relative_path"]]
        assert e["episode_title"] == row.episode_title
        assert e["feed_id"] == row.feed_id
        assert e["feed_title"] == row.feed_title
        assert e["publish_date"] == row.publish_date
        assert e["metadata_relative_path"] == row.metadata_relative_path


def test_node_episodes_keeps_the_bridge_answer_when_a_stage_reads_bridges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from podcast_scraper import read_hooks

    row = {
        "gi_relative_path": "m/e.gi.json",
        "kg_relative_path": "m/e.kg.json",
        "bridge_relative_path": "m/e.bridge.json",
        "episode_id": "e",
    }
    monkeypatch.setattr(read_hooks, "bridge_node_episodes_installed", lambda: True)
    monkeypatch.setattr(
        read_hooks,
        "bridge_node_episodes",
        lambda root, anchor, node_id, max_episodes=None: ("topic:x", [row], False, None),
    )
    client = TestClient(create_app(tmp_path, static_dir=False))
    body = client.post(
        "/api/corpus/node-episodes", json={"path": str(tmp_path), "node_id": "topic:x"}
    ).json()
    # The bridge answer is kept as given (the display fields come from the catalog, None here).
    assert [{k: e[k] for k in row} for e in body["episodes"]] == [row]


def test_a_digest_band_links_its_topic_only_when_episodes_name_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A band's topic id is made from its label ("Technology" -> topic:technology). When no episode
    names that topic, the heading opened a Topic rail with nothing in it (public-only walk,
    2026-11-17). The band now links a topic only where the rail's own source (node-episodes) has an
    episode for it."""
    import shutil

    from podcast_scraper import read_hooks
    from podcast_scraper.server.routes.corpus_digest import _linkable_topic_id

    root = tmp_path / "corpus"
    shutil.copytree(_V3, root)
    publish_corpus(root)
    monkeypatch.setattr(read_hooks, "bridge_node_episodes_installed", lambda: False)
    topic = _shared_topic(root)

    assert _linkable_topic_id(root, root, topic, viewer=Viewer.ADMIN) == topic
    assert _linkable_topic_id(root, root, "topic:no-episode-names-this", viewer=Viewer.ADMIN) == ""
    assert _linkable_topic_id(root, root, "", viewer=Viewer.ADMIN) == ""

    # A build with the bridge stage answers from it, and a topic it knows stays linked.
    monkeypatch.setattr(read_hooks, "bridge_node_episodes_installed", lambda: True)
    monkeypatch.setattr(
        read_hooks,
        "bridge_node_episodes",
        lambda r, a, node_id, max_episodes=None: (node_id, [{"kg_relative_path": "x"}], False, 1),
    )
    assert _linkable_topic_id(root, root, "topic:only-the-bridge-knows", viewer=Viewer.ADMIN) == (
        "topic:only-the-bridge-knows"
    )


def test_episode_and_feed_rows_carry_the_kg_source_id(tmp_path: Path) -> None:
    """GI 4.0 R3b: KG's show id is ``podcast:`` + the slug of the feed id (``podcast_id=feed_id``
    at write time). Rows carry it as ``source_id`` so a client focuses the show node by id, never by
    a slug of the title (which is GI's id until R3b)."""
    import shutil

    from podcast_scraper.kg.pipeline import _podcast_node_id

    root = tmp_path / "corpus"
    shutil.copytree(_V3, root)
    client = TestClient(create_app(root, static_dir=False))
    rows = client.get("/api/corpus/episodes", params={"path": str(root), "limit": 50}).json()[
        "items"
    ]
    assert rows
    for r in rows:
        assert r["source_id"] == _podcast_node_id(r["feed_id"])
    feeds = client.get("/api/corpus/feeds", params={"path": str(root)}).json()["feeds"]
    assert feeds
    for f in feeds:
        assert f["source_id"] == _podcast_node_id(f["feed_id"])
