"""A large component clusters in about one condensed float64 array, with the same result.

The themes build of the ing39 rehearsal's Night B (2026-12-29) was killed at 2,612,280 kB anon in
the nightly chain's 2,560 MiB derive link on a component of 10,607 topics. Inside a component the
old path held the float32 similarity matrix, ``1 - sim`` and its clip (two more n x n), the
condensed copy, scipy's float64 conversion and ``linkage``'s own copy of it: 2,486 MiB of growth
at 12,000 (measured). A large component now fills one float64 condensed array from row blocks and
runs average linkage in place on it.

What holds on every BLAS kernel is checked exactly: the in-place linkage is scipy's tree bit for
bit on the same distances, and the labels of the fixtures without ties are the old path's. The
distances are not: a row block's product and the whole ``v @ v.T`` round in the last float32 bits
differently on some kernels (OPENBLAS_CORETYPE=Haswell or Zen: up to 5.36e-07 apart, 2027-01-01;
CI's runner gets one of them), so they are bounded by float32 rounding. Where distances tie
exactly, that rounding picks the merge, so the tie fixtures' labels are bounded, not equal: on
those kernels up to 42 of 1,200 members moved, 66 with 7-row blocks. The old path itself moves up
to 70 of them between kernels. Measured on 15 forced kernel names (6 distinct kernels), OpenBLAS
0.3.34.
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


#: Eight float32 epsilons: 9.5e-07 against the 5.36e-07 measured on the kernels that differ. A
#: wrong row or column moves a distance by far more (the fixtures' distances are spread over 0-2).
_ROUNDING = 8 * float(np.finfo(np.float32).eps)
#: At most one member in 10 of a tie fixture moves: 42 of 1,200 did on Haswell and Zen, 66 with
#: 7-row blocks, and the old path alone moves 70 of them between kernels.
_TIE_MOVES = 10


def _has_ties(name: str) -> bool:
    return name.startswith("ties-")


def _moved(a: Any, b: Any) -> int:
    """Members of ``a``'s clusters outside the ``b`` cluster most of them share: 0 for one
    partition, whatever the numbering."""
    moved = 0
    for label in np.unique(a):
        _, counts = np.unique(b[a == label], return_counts=True)
        moved += int((a == label).sum() - counts.max())
    return moved


@pytest.mark.parametrize("name,make", FIXTURES, ids=[f[0] for f in FIXTURES])
@pytest.mark.parametrize("block_rows", [cm.CLUSTER_BLOCK_ROWS, 7])
def test_the_condensed_distances_are_the_old_paths_within_float32_rounding(
    name: str, make: Any, block_rows: int
) -> None:
    v = make()
    new, finite = cm._condensed_distances(v, block_rows=block_rows)
    old = _old_condensed(v)
    assert finite and new.dtype == np.float64 and new.shape == old.shape
    assert float(np.max(np.abs(new - old))) <= _ROUNDING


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
    small_blocks = cm.cluster_labels_by_threshold(v, threshold, block_rows=7)
    if _has_ties(name):
        assert _moved(old, new) <= len(v) // _TIE_MOVES
        assert _moved(old, small_blocks) <= len(v) // _TIE_MOVES
    else:
        assert np.array_equal(new, old)
        assert np.array_equal(small_blocks, old)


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
