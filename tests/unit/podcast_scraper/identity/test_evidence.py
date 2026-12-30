"""``Extension.identity_evidence``: collected, validated and put in one order (RFC-146)."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from importlib import metadata
from typing import Any, Mapping

import pytest

from podcast_scraper import extensions
from podcast_scraper.extensions import (
    collect_identity_evidence,
    Extension,
    has_identity_evidence,
    IdentityEvidenceFailed,
    use_extensions,
)
from podcast_scraper.identity import evidence as evidence_schema
from podcast_scraper.identity.evidence import (
    IdentityEvidence,
    MAX_GROUP_IDS,
    MAX_TEXT,
    MAX_WHY,
    validate,
)

pytestmark = pytest.mark.unit

ACME, CORP, LABS = "org:acme", "org:acme-corporation", "org:acme-labs"
WRITTEN = {
    ACME: "Acme",
    CORP: "Acme Corporation",
    LABS: "Acme Labs",
    "person:jane-doe": "Jane Doe",
}


def _group(*ids: str, source: str = "alias", **more: Any) -> dict[str, Any]:
    return {"ids": list(ids), "source": source, "why": "declared", **more}


def _reviewed(*ids: str, **more: Any) -> dict[str, Any]:
    return _group(
        *ids, source="reviewed", **{"reviewer": "Sam", "reviewed_at": "2026-12-01", **more}
    )


def _stated(*ids: str, value: str, scheme: str = "lei") -> dict[str, Any]:
    return _group(*ids, source="identifier", identifier={"scheme": scheme, "value": value})


def _apart(a: str, b: str, **more: Any) -> dict[str, Any]:
    return {
        "ids": [a, b],
        "source": "reviewed",
        "why": "a unit of it",
        "reviewer": "Sam",
        "reviewed_at": "2026-12-01",
        **more,
    }


def _declared(a: str, b: str, **more: Any) -> dict[str, Any]:
    return {"ids": [a, b], "source": "declared", "why": "a unit of it", **more}


def _doc(**parts: Any) -> dict[str, Any]:
    return {"version": 1, **parts}


def _extension(name: str, document: Any) -> Extension:
    return Extension(name=name, identity_evidence=lambda written: document)


def _reasons(found: IdentityEvidence) -> list[tuple[str, str]]:
    return [(d["entry"], d["reason"]) for d in found.dropped]


@pytest.mark.parametrize(
    "installed",
    [
        [],
        [Extension(name="no-hook")],
        [_extension("empty-mapping", {})],
        [_extension("empty-document", _doc())],
        [_extension("empty-lists", _doc(groups=[], apart=[]))],
    ],
    ids=["no-extension", "no-hook", "empty-mapping", "empty-document", "empty-lists"],
)
def test_nothing_supplied_is_nothing_collected(
    installed: list[Extension], caplog: pytest.LogCaptureFixture
) -> None:
    with use_extensions(installed), caplog.at_level(logging.WARNING):
        assert collect_identity_evidence(WRITTEN) == []
    assert not caplog.records


def test_has_identity_evidence_is_about_the_hook() -> None:
    with use_extensions([Extension(name="a")]):
        assert not has_identity_evidence()
    with use_extensions([Extension(name="a"), _extension("b", {})]):
        assert has_identity_evidence()


def test_a_valid_document_is_taken_whole() -> None:
    document = _doc(
        groups=[
            _reviewed(CORP, ACME, canonical=CORP, display="Acme Corporation"),
            _stated(ACME, CORP, value="X1"),
        ],
        apart=[_apart(LABS, CORP)],
        alias_rule={"sample": "200 pairs", "precision": 1, "recall": 0.5},
    )
    with use_extensions([_extension("acme", document)]):
        (found,) = collect_identity_evidence(WRITTEN)
    assert (found.extension, found.dropped, found.supplies) == ("acme", (), True)
    assert [g["ids"] for g in found.document["groups"]] == [[ACME, CORP], [ACME, CORP]]
    assert found.document["apart"][0]["ids"] == [CORP, LABS]
    assert found.document["alias_rule"] == {
        "sample": "200 pairs",
        "precision": 1.0,
        "recall": 0.5,
    }
    raw = json.dumps(found.document, sort_keys=True, ensure_ascii=False)
    assert found.sha256 == hashlib.sha256(raw.encode()).hexdigest()


def test_the_order_of_lists_and_extensions_changes_neither_document_nor_hash() -> None:
    groups = [_group(ACME, CORP), _reviewed(CORP, LABS), _group(ACME, "person:jane-doe")]
    apart = [_apart(LABS, ACME), _apart(CORP, ACME)]

    def backwards(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**e, "ids": e["ids"][::-1]} for e in reversed(entries)]

    one = _extension("b", _doc(groups=groups, apart=apart))
    other = _extension("b", _doc(groups=backwards(groups), apart=backwards(apart)))
    second = _extension("a", _doc(groups=[_group(CORP, LABS)]))
    with use_extensions([one, second]):
        first_order = collect_identity_evidence(WRITTEN)
    with use_extensions([second, other]):
        other_order = collect_identity_evidence(WRITTEN)
    assert first_order == other_order
    assert [e.extension for e in first_order] == ["a", "b"]


def test_a_repeated_entry_is_kept_once() -> None:
    found = validate("acme", _doc(groups=[_group(ACME, CORP), _group(CORP, ACME, ACME)]), WRITTEN)
    assert [g["ids"] for g in found.document["groups"]] == [[ACME, CORP]]


@pytest.mark.parametrize(
    ("group", "reason"),
    [
        (_group("person:jane-doe", "person:j-doe"), "not_an_organisation"),
        (_group(ACME, "person:jane-doe"), "mixed_kinds"),
        (_group(ACME, "org:unwritten"), "id_not_held"),
        (_group(ACME, ACME), "fewer_than_two_ids"),
        ({"ids": "org:acme", "source": "alias", "why": "x"}, "bad_ids"),
        (_group(ACME, CORP, source="hunch"), "unknown_source"),
        (_group(ACME, CORP, source="declared"), "unknown_source"),
        ({"ids": [ACME, CORP], "source": ["alias"], "why": "x"}, "unknown_source"),
        (_group(ACME, CORP, basis="human"), "unknown_key"),
        (_group(ACME, CORP, reviewer="Sam"), "unknown_key"),
        ({"ids": [ACME, CORP], "source": "alias"}, "no_why"),
        (_group(ACME, CORP, canonical=LABS), "canonical_not_in_ids"),
        (_group(ACME, CORP, display=" "), "bad_display"),
        (_group(ACME, CORP, source="reviewed"), "no_reviewer"),
        (_reviewed(ACME, CORP, reviewed_at="1 December"), "bad_reviewed_at"),
        (_reviewed(ACME, CORP, reviewed_at="20261201"), "bad_reviewed_at"),
        (_group(ACME, CORP, source="identifier"), "bad_identifier"),
        (_stated(ACME, CORP, value=""), "bad_identifier"),
        ("org:acme", "not_a_mapping"),
    ],
)
def test_an_invalid_group_is_dropped_and_reported_and_the_rest_stays(
    group: Any, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    good = _group(CORP, LABS)
    with use_extensions([_extension("acme", _doc(groups=[group, good]))]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)
    assert _reasons(found) == [("group", reason)]
    assert [g["ids"] for g in found.document["groups"]] == [[CORP, LABS]]
    assert "acme" in caplog.text and reason in caplog.text


@pytest.mark.parametrize(
    ("pair", "reason"),
    [
        (_apart(ACME, CORP, ids=[ACME, CORP, LABS]), "not_a_pair"),
        (_apart(ACME, "person:jane-doe"), "mixed_kinds"),
        ({"ids": [ACME, CORP], "source": "reviewed", "why": "x"}, "no_reviewer"),
        (_apart(ACME, CORP, reviewer=" "), "no_reviewer"),
        ({**_declared(ACME, CORP), "source": "reviewed", "reviewer": "Sam"}, "bad_reviewed_at"),
        (_apart(ACME, CORP, reviewed_at="yesterday"), "bad_reviewed_at"),
        (_declared(ACME, CORP, reviewer="Sam"), "unknown_key"),
        (_declared(ACME, CORP, source="alias"), "unknown_source"),
        (_declared(ACME, CORP, source="identifier"), "unknown_source"),
    ],
)
def test_an_invalid_pair_is_dropped_and_reported(pair: Any, reason: str) -> None:
    found = validate("acme", _doc(apart=[pair]), WRITTEN)
    assert _reasons(found) == [("apart", reason)]
    assert found.document["apart"] == [] and not found.supplies


@pytest.mark.parametrize(
    "group",
    [_group(ACME, CORP, LABS), _reviewed(ACME, CORP, LABS), _stated(ACME, CORP, LABS, value="X1")],
    ids=["alias", "reviewed", "identifier"],
)
def test_a_reviewed_keep_apart_drops_any_group_holding_both_ids_whole(
    group: dict[str, Any],
) -> None:
    """The group goes whole: ``LABS`` loses its join to ``ACME`` too."""
    found = validate("acme", _doc(groups=[group], apart=[_apart(ACME, CORP)]), WRITTEN)
    assert _reasons(found) == [("group", "contradicts_apart")]
    assert found.document["groups"] == [] and len(found.document["apart"]) == 1


@pytest.mark.parametrize(
    "group",
    [_group(ACME, CORP, LABS), _stated(ACME, CORP, LABS, value="X1")],
    ids=["alias", "identifier"],
)
def test_a_declared_keep_apart_drops_an_unreviewed_group(group: dict[str, Any]) -> None:
    found = validate("acme", _doc(groups=[group], apart=[_declared(ACME, CORP)]), WRITTEN)
    assert _reasons(found) == [("group", "contradicts_apart")]
    assert found.document["groups"] == [] and len(found.document["apart"]) == 1


def test_a_reviewed_accept_drops_a_declared_keep_apart_which_then_drops_nothing() -> None:
    found = validate(
        "acme",
        _doc(
            groups=[_reviewed(ACME, CORP), _group(ACME, CORP, LABS)],
            apart=[_declared(CORP, ACME)],
        ),
        WRITTEN,
    )
    assert _reasons(found) == [("apart", "contradicts_reviewed")]
    assert found.dropped[0]["ids"] == [ACME, CORP]
    assert [g["source"] for g in found.document["groups"]] == ["reviewed", "alias"]
    assert found.document["apart"] == []


def test_an_accept_a_reviewed_reject_dropped_does_not_drop_a_declared_keep_apart() -> None:
    found = validate(
        "acme",
        _doc(
            groups=[_reviewed(ACME, CORP, LABS)],
            apart=[_apart(ACME, LABS), _declared(ACME, CORP)],
        ),
        WRITTEN,
    )
    assert _reasons(found) == [("group", "contradicts_apart")]
    assert [p["source"] for p in found.document["apart"]] == ["declared", "reviewed"]


def test_two_groups_stating_different_values_of_one_scheme_are_both_dropped() -> None:
    found = validate(
        "acme",
        _doc(groups=[_stated(ACME, CORP, value="X1"), _stated(CORP, LABS, value="X2")]),
        WRITTEN,
    )
    assert _reasons(found) == [("group", "identifier_values_clash")] * 2
    assert found.document["groups"] == []
    other_scheme = [_stated(ACME, CORP, value="X1"), _stated(CORP, LABS, value="X2", scheme="t")]
    assert validate("acme", _doc(groups=other_scheme), WRITTEN).dropped == ()


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        ({"version": 2, "groups": [_group(ACME, CORP)]}, "unknown_version"),
        ({"version": "1", "groups": [_group(ACME, CORP)]}, "unknown_version"),
        ({"version": True}, "unknown_version"),
        ({"groups": [_group(ACME, CORP)]}, "unknown_version"),
        (_doc(groups={}), "wrong_shape"),
        ([], "not_a_mapping"),
        (None, "not_a_mapping"),
    ],
)
def test_a_document_that_cannot_be_read_is_refused_whole(document: Any, reason: str) -> None:
    with use_extensions([_extension("acme", document)]):
        (found,) = collect_identity_evidence(WRITTEN)
    assert _reasons(found) == [("document", reason)]
    assert not found.supplies


def test_an_unknown_top_level_key_is_dropped_and_named_and_the_rest_is_taken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = _doc(groups=[_group(ACME, CORP)], generator="x/2", aparts=[_apart(ACME, LABS)])
    with use_extensions([_extension("acme", document)]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)
    assert list(found.dropped) == [
        {"entry": "document", "reason": "unknown_key", "ids": [], "key": key}
        for key in ("aparts", "generator")
    ]
    assert found.supplies and set(found.document) == {"version", "groups", "apart"}
    assert [g["ids"] for g in found.document["groups"]] == [[ACME, CORP]]
    assert found.sha256 == validate("acme", _doc(groups=[_group(ACME, CORP)]), WRITTEN).sha256
    assert "acme" in caplog.text and "aparts, generator" in caplog.text


@pytest.mark.parametrize(
    "rule",
    [{"precision": 1.0}, {"sample": "s", "precision": 2, "recall": 0.1}, "measured"],
)
def test_a_bad_alias_rule_is_dropped_alone(rule: Any) -> None:
    found = validate("acme", _doc(groups=[_group(ACME, CORP)], alias_rule=rule), WRITTEN)
    assert _reasons(found) == [("alias_rule", "wrong_shape")]
    assert "alias_rule" not in found.document and len(found.document["groups"]) == 1


def test_one_extensions_refused_document_leaves_anothers() -> None:
    with use_extensions(
        [_extension("bad", {"version": 9}), _extension("good", _doc(groups=[_group(ACME, CORP)]))]
    ):
        found = collect_identity_evidence(WRITTEN)
    assert [(e.extension, e.supplies) for e in found] == [("bad", False), ("good", True)]


def test_a_hook_cannot_change_what_the_next_one_reads() -> None:
    seen: list[Mapping[str, str]] = []

    def takes(written: Any) -> dict[str, Any]:
        written.clear()
        return {}

    def reads(written: Mapping[str, str]) -> dict[str, Any]:
        seen.append(dict(written))
        return {}

    with use_extensions(
        [Extension(name="a", identity_evidence=takes), Extension("b", identity_evidence=reads)]
    ):
        collect_identity_evidence(dict(WRITTEN))
    assert seen == [WRITTEN]


def test_a_hook_that_raises_stops_with_the_extension_named() -> None:
    def broken(written: Mapping[str, str]) -> dict[str, Any]:
        raise KeyError("no registry")

    with use_extensions([Extension(name="acme", identity_evidence=broken)]):
        with pytest.raises(IdentityEvidenceFailed, match="extension acme: .*KeyError") as failed:
            collect_identity_evidence(WRITTEN)
    assert isinstance(failed.value.__cause__, KeyError)


def test_an_entry_point_that_does_not_load_is_named(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    broken = metadata.EntryPoint(
        name="acme", value="acme_not_installed:EXTENSION", group=extensions.ENTRY_POINT_GROUP
    )
    named = "extension entry point acme (acme_not_installed:EXTENSION) failed to load"
    # Undone before teardown, which loads the extensions again.
    with monkeypatch.context() as patched:
        patched.setattr(extensions.metadata, "entry_points", lambda group: [broken])
        patched.setattr(extensions, "_override", None)
        patched.setattr(extensions, "_discovered", None)
        with caplog.at_level(logging.ERROR), pytest.raises(ModuleNotFoundError) as failed:
            collect_identity_evidence(WRITTEN)
    assert failed.value.__notes__ == [named]
    assert named in caplog.text


# ---------------------------------------------------------------- text the database cannot store

_BAD = ["a\x00b", "a\ud800b"]


@pytest.mark.parametrize("bad", _BAD, ids=["nul", "surrogate"])
@pytest.mark.parametrize(
    "entry",
    [
        lambda bad: _group(ACME, CORP, why=bad),
        lambda bad: _group(ACME, CORP, display=bad),
        lambda bad: _reviewed(ACME, CORP, reviewer=bad),
        lambda bad: _stated(ACME, CORP, value=bad),
        lambda bad: _stated(ACME, CORP, value="1", scheme=bad),
        lambda bad: _group(ACME, CORP, **{bad: "x"}),
        lambda bad: _group(ACME, bad),
    ],
    ids=["why", "display", "reviewer", "value", "scheme", "key", "id"],
)
def test_a_group_holding_text_no_column_takes_is_dropped_and_the_rest_stays(
    entry: Any, bad: str, caplog: pytest.LogCaptureFixture
) -> None:
    good = _group(CORP, LABS)
    with use_extensions([_extension("acme", _doc(groups=[entry(bad), good]))]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)
    assert _reasons(found) == [("group", "unstorable_text")]
    assert [g["ids"] for g in found.document["groups"]] == [[CORP, LABS]]
    json.dumps([found.document, found.dropped], ensure_ascii=False).encode()
    assert "\x00" not in json.dumps([found.document, found.dropped], ensure_ascii=False)


@pytest.mark.parametrize("bad", _BAD, ids=["nul", "surrogate"])
def test_a_pair_an_alias_rule_or_a_key_holding_such_text_is_dropped_and_reported(
    bad: str, caplog: pytest.LogCaptureFixture
) -> None:
    document = _doc(
        groups=[_group(CORP, LABS)],
        apart=[_apart(ACME, LABS, why=bad)],
        alias_rule={"sample": bad, "precision": 1.0, "recall": 1.0},
        **{bad: 1},
    )
    with use_extensions([_extension("acme", document)]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)

    assert sorted(_reasons(found)) == [
        ("alias_rule", "unstorable_text"),
        ("apart", "unstorable_text"),
        ("document", "unknown_key"),
    ]
    assert found.document == {
        "version": 1,
        "groups": [_group(CORP, LABS)],
        "apart": [],
    }
    escaped = {"a\x00b": "a\\x00b", "a\ud800b": "a\\ud800b"}[bad]
    assert [d["key"] for d in found.dropped if "key" in d] == [escaped]
    assert escaped in caplog.text
    caplog.text.encode()


# ---------------------------------------------------------------- bounds, deadline, log lines


def test_a_hook_past_its_deadline_fails_the_build_with_the_extension_named(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(extensions, "IDENTITY_EVIDENCE_WARN_SECONDS", 0.05)
    monkeypatch.setattr(extensions, "IDENTITY_EVIDENCE_DEADLINE_SECONDS", 0.15)
    release = threading.Event()

    def stuck(written: Mapping[str, str]) -> dict[str, Any]:
        release.wait(30)
        return {}

    try:
        with use_extensions([Extension(name="acme", identity_evidence=stuck)]):
            with (
                caplog.at_level(logging.WARNING),
                pytest.raises(IdentityEvidenceFailed, match="extension acme: .*did not answer"),
            ):
                collect_identity_evidence(WRITTEN)
    finally:
        release.set()
    assert "extension acme: identity_evidence has not answered" in caplog.text


def test_a_slow_hook_that_answers_in_time_is_warned_about_and_taken(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(extensions, "IDENTITY_EVIDENCE_WARN_SECONDS", 0.01)

    def slow(written: Mapping[str, str]) -> dict[str, Any]:
        time.sleep(0.1)
        return _doc(groups=[_group(ACME, CORP)])

    with use_extensions([Extension(name="acme", identity_evidence=slow)]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)

    assert found.supplies and "has not answered" in caplog.text


@pytest.mark.parametrize(
    "entry",
    [
        _group(ACME, CORP, why="w" * (MAX_WHY + 1)),
        _group(ACME, CORP, display="d" * (MAX_TEXT + 1)),
        _reviewed(ACME, CORP, reviewer="r" * (MAX_TEXT + 1)),
        _stated(ACME, CORP, value="v" * (MAX_TEXT + 1)),
    ],
    ids=["why", "display", "reviewer", "identifier"],
)
def test_a_text_too_long_drops_the_entry(entry: dict[str, Any]) -> None:
    found = validate("acme", _doc(groups=[entry, _group(ACME, LABS)]), WRITTEN)

    assert _reasons(found) == [("group", "text_too_long")]
    assert [g["ids"] for g in found.document["groups"]] == [[ACME, LABS]]


def test_a_group_of_too_many_ids_is_dropped() -> None:
    written = {f"org:{n}": "x" for n in range(MAX_GROUP_IDS + 1)}

    found = validate("acme", _doc(groups=[_group(*written)]), written)

    assert _reasons(found) == [("group", "too_many_ids")]


@pytest.mark.parametrize(
    "limit,value", [("MAX_ENTRIES", 1), ("MAX_DOCUMENT_BYTES", 120)], ids=["entries", "bytes"]
)
def test_a_document_past_its_bound_keeps_what_fits_and_reports_the_rest(
    monkeypatch: pytest.MonkeyPatch, limit: str, value: int
) -> None:
    monkeypatch.setattr(evidence_schema, limit, value)

    found = validate("acme", _doc(groups=[_group(ACME, CORP), _group(ACME, LABS)]), WRITTEN)

    assert len(found.document["groups"]) == 1
    assert [(d["entry"], d["reason"], d["count"]) for d in found.dropped] == [
        ("document", "document_full", 1)
    ]


def test_an_unknown_key_cannot_break_a_log_line(caplog: pytest.LogCaptureFixture) -> None:
    key = "x\nERROR forged\r\x1b[2J" + "y" * 500
    with use_extensions([_extension("acme", _doc(**{key: 1}))]):
        with caplog.at_level(logging.WARNING):
            (found,) = collect_identity_evidence(WRITTEN)

    (record,) = [r for r in caplog.records if "dropped" in r.getMessage()]
    assert record.getMessage().isprintable()
    assert len(found.dropped[0]["key"]) <= 200


def test_a_hooks_error_cannot_break_a_log_line() -> None:
    def broken(written: Mapping[str, str]) -> dict[str, Any]:
        raise ValueError("a\nERROR forged")

    with use_extensions([Extension(name="acme", identity_evidence=broken)]):
        with pytest.raises(IdentityEvidenceFailed) as failed:
            collect_identity_evidence(WRITTEN)

    assert str(failed.value).isprintable()


# ---------------------------------------------------------------- the stated limits


def test_the_hooks_limits_are_the_stated_ones() -> None:
    assert extensions.IDENTITY_EVIDENCE_WARN_SECONDS == 60
    assert extensions.IDENTITY_EVIDENCE_DEADLINE_SECONDS == 300


def test_the_documents_limits_are_the_stated_ones() -> None:
    assert evidence_schema.MAX_ENTRIES == 50_000
    assert evidence_schema.MAX_DOCUMENT_BYTES == 16 * 1024 * 1024
    assert evidence_schema.MAX_GROUP_IDS == 100
    assert evidence_schema.MAX_WHY == 2000
    assert evidence_schema.MAX_TEXT == 512


def test_a_full_document_keeps_the_pairs_before_the_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evidence_schema, "MAX_ENTRIES", 1)

    found = validate("acme", _doc(groups=[_group(ACME, CORP)], apart=[_apart(ACME, LABS)]), WRITTEN)

    assert (len(found.document["apart"]), found.document["groups"]) == (1, [])


def test_a_full_document_names_the_first_entries_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evidence_schema, "MAX_ENTRIES", 1)
    bad = "org:x\nforged" + "y" * 400
    written = {**WRITTEN, bad: "x", **{f"org:n{n:02d}": "x" for n in range(20)}}
    groups = [_group(ACME, CORP), _group(ACME, bad)]
    groups += [_group(f"org:n{n:02d}", f"org:n{n + 1:02d}") for n in range(0, 18, 2)]

    found = validate("acme", _doc(groups=groups), written)

    (full,) = [d for d in found.dropped if d["reason"] == "document_full"]
    assert full["count"] == len(groups) - 1
    assert len(full["first"]) == 5
    assert full["first"][0]["entry"] == "group"
    shown = [i for entry in full["first"] for i in entry["ids"]]
    assert all(i.isprintable() for i in shown)
    # Eighty characters of each id, however long their escapes are.
    assert all(len(i.encode().decode("unicode_escape")) <= 80 for i in shown)
    assert any("forged" in i for i in shown)


def test_a_named_id_is_cut_before_it_is_escaped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The id's 80th character is one that is written as an escape: the escape stays whole."""
    monkeypatch.setattr(evidence_schema, "MAX_ENTRIES", 1)
    long = "org:" + "y" * 75 + "\n" + "z" * 9
    written = {**WRITTEN, long: "x"}

    found = validate("acme", _doc(groups=[_group(ACME, CORP), _group(ACME, long)]), written)

    (full,) = [d for d in found.dropped if d["reason"] == "document_full"]
    (named,) = [i for i in full["first"][0]["ids"] if i != ACME]
    assert named == "org:" + "y" * 75 + "\\n"
