"""A large component clusters in about one condensed float64 array, with the same result.

The themes build of the ing39 rehearsal's Night B (2026-12-29) was killed at 2,612,280 kB anon in
the nightly chain's 2,560 MiB derive link on a component of 10,607 topics. Inside a component the
old path held the float32 similarity matrix, ``1 - sim`` and its clip (two more n x n), the
condensed copy, scipy's float64 conversion and ``linkage``'s own copy of it: 2,486 MiB of growth
at 12,000 (measured). A large component now fills one float64 condensed array from row blocks and
runs average linkage in place on it. Both steps compute exactly what the old path computed: the
tests compare the distances, the linkage tree and the labels with the old path bit for bit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from podcast_scraper.search import cluster_math as cm

pytestmark = [pytest.mark.unit]


def _clustered(n: int, *, seed: int, centres: int = 6, spread: float = 0.55) -> Any:
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(64)
    c = base + 0.45 * rng.standard_normal((centres, 64))
    v = c[rng.integers(0, centres, size=n)] + spread * rng.standard_normal((n, 64))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v.astype(np.float32)


def _with_ties(n: int, *, seed: int) -> Any:
    # Coarse values and repeated rows: many distances are exactly equal, which is where a
    # linkage's tie rules decide the tree.
    v = np.round(_clustered(n // 2, seed=seed) * 4) / 4
    v = np.concatenate([v, v[: n - v.shape[0]]])
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return v.astype(np.float32)


def _old_condensed(v: Any) -> Any:
    return np.asarray(
        squareform(np.clip(1.0 - cm.cosine_similarity_matrix(v), 0.0, 2.0), checks=False),
        dtype=np.float64,
    )


FIXTURES = [
    ("clustered-300", lambda: _clustered(300, seed=1)),
    ("clustered-1500", lambda: _clustered(1500, seed=2)),
    ("tight-800", lambda: _clustered(800, seed=3, spread=0.2)),
    ("ties-600", lambda: _with_ties(600, seed=4)),
    ("ties-1201", lambda: _with_ties(1201, seed=5)),
]


@pytest.mark.parametrize("name,make", FIXTURES, ids=[f[0] for f in FIXTURES])
def test_the_condensed_distances_are_the_old_paths_bit_for_bit(name: str, make: Any) -> None:
    v = make()
    new, finite = cm._condensed_distances(v)
    assert finite and new.dtype == np.float64
    assert np.array_equal(new, _old_condensed(v))


@pytest.mark.parametrize("name,make", FIXTURES, ids=[f[0] for f in FIXTURES])
def test_the_in_place_linkage_is_scipys_tree_bit_for_bit(name: str, make: Any) -> None:
    v = make()
    cond = _old_condensed(v)
    want = linkage(cond, method="average")
    got = cm._average_linkage_in_place(cond.copy(), v.shape[0])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("name,make", FIXTURES, ids=[f[0] for f in FIXTURES])
@pytest.mark.parametrize("threshold", [0.55, 0.70, 0.85])
def test_the_labels_are_the_old_paths(
    name: str, make: Any, threshold: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    v = make()
    monkeypatch.setattr(cm, "IN_PLACE_FROM", 10**9)
    old = cm.cluster_labels_by_threshold(v, threshold)
    monkeypatch.setattr(cm, "IN_PLACE_FROM", 2)
    new = cm.cluster_labels_by_threshold(v, threshold)
    assert np.array_equal(new, old)
    assert np.array_equal(
        cm.cluster_labels_by_threshold(v, threshold),
        cm.cluster_labels_by_threshold(v, threshold, block_rows=7),
    )


def test_a_large_component_never_calls_scipys_linkage(monkeypatch: pytest.MonkeyPatch) -> None:
    # scipy's average linkage copies its condensed input: the copy is what the in-place path
    # saves, so a large component must not reach it.
    import scipy.cluster.hierarchy as hierarchy

    def refuse(*a: Any, **k: Any) -> Any:
        raise AssertionError("scipy linkage copies the condensed matrix")

    monkeypatch.setattr(hierarchy, "linkage", refuse)
    monkeypatch.setattr(cm, "IN_PLACE_FROM", 2)
    labels = cm.cluster_labels_by_threshold(_clustered(400, seed=6), 0.7)
    assert labels.shape == (400,)


def test_a_non_finite_vector_still_makes_its_component_singletons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v = _clustered(200, seed=7)
    v[5] = np.nan
    monkeypatch.setattr(cm, "IN_PLACE_FROM", 10**9)
    old = cm.cluster_labels_by_threshold(v, 0.7)
    monkeypatch.setattr(cm, "IN_PLACE_FROM", 2)
    assert np.array_equal(cm.cluster_labels_by_threshold(v, 0.7), old)
