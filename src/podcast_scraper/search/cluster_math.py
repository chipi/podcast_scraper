"""Average-linkage clustering over L2-normalised embeddings, shared by every corpus clusterer.

Topic themes (private, ADR-168) and insight clusters (public) both group vectors this way; the math
lives here so neither has to import the other.
"""

from __future__ import annotations

import logging
from typing import cast, Dict, List, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity for L2-normalized rows (``n``, ``d``)."""
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2-D")
    return cast(np.ndarray, vectors @ vectors.T)


def cluster_indices_by_threshold(sim: np.ndarray, threshold: float) -> np.ndarray:
    """UPGMA (average-linkage) clustering using cosine similarity.

    Equivalent to the old greedy merge loop but uses scipy's O(n²) UPGMA
    implementation so it scales to corpus-size topic vectors without hanging.
    Math: mean-cosine-distance = 1 − mean-cosine-similarity; average linkage is
    monotonic, so cutting the dendrogram at (1 − threshold) yields exactly the
    partition where two clusters stop merging when their mean similarity falls
    below threshold.

    Args:
        sim: Symmetric similarity matrix ``(n, n)`` with ones on diagonal.
        threshold: Minimum mean cosine similarity between two clusters to merge.

    Returns:
        Integer cluster label per row (0 .. k-1).
    """
    n = int(sim.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)

    # Lazy import: scipy lives in the ``[search]`` extra, but this module is imported
    # transitively by search.capability / the MCP tools under the core ``[dev]`` env (CI
    # test-unit). A module-level scipy import would break every unit test that touches those
    # paths; importing here keeps the module light and only requires scipy when we actually
    # cluster (which only happens with the search stack installed).
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    # Convert similarity → distance; clip to [0, 2] to guard floating-point overshoot.
    dist_mat = np.clip(1.0 - sim, 0.0, 2.0)
    condensed = squareform(dist_mat, checks=False)
    # Finite-guard. ``checks=False`` skips scipy's own finiteness check, and a non-finite
    # distance makes ``linkage`` raise "must contain only finite values". The zero-vector path
    # is already guarded upstream (collect_topic_rows_from_lance skips the 1/‖v‖ divide when the
    # norm is ~0), so this only trips if an input embedding is itself NaN/inf — rare model poison.
    # Fall back to all-singletons rather than crash the (non-fatal) corpus finalize; log so the
    # bad input is visible instead of silently swallowed.
    if not np.all(np.isfinite(condensed)):  # pragma: no cover - defensive NaN/inf-poison guard
        logger.warning(
            "topic clustering: %d/%d non-finite distances (NaN/inf input embedding?) — "
            "falling back to all-singleton clusters",
            int(np.count_nonzero(~np.isfinite(condensed))),
            condensed.size,
        )
        return np.arange(n, dtype=np.int64)
    Z = linkage(condensed, method="average")
    raw = fcluster(Z, t=1.0 - threshold, criterion="distance")
    # scipy labels are 1-based; shift to 0-based.
    return np.asarray(raw, dtype=np.int64) - 1


#: Rows of the similarity matrix computed at once by :func:`cluster_labels_by_threshold`. The
#: working set is ``block x n`` float32 (~320 MB at 157,860 insight vectors), never ``n x n``.
CLUSTER_BLOCK_ROWS = 512

#: Slack on the pair test that seeds components, so a pair a hair inside the threshold in the
#: full matrix cannot fall a hair outside it in a row block (BLAS may sum in another order). A
#: looser seed only makes components bigger, which never changes the result — see below.
_SEED_SLACK = 1e-6


def cluster_labels_by_threshold(
    vectors: np.ndarray, threshold: float, *, block_rows: int = CLUSTER_BLOCK_ROWS
) -> np.ndarray:
    """The same partition as ``cluster_indices_by_threshold(cosine_similarity_matrix(v), t)``,
    without ever holding the ``n x n`` matrix.

    The full matrix plus its distance copies and scipy's average linkage peaked at 6.8 GiB for
    the 21,977 topics on prod (2026-10-08) and grows with n²: run after every index update, it
    was the process the kernel OOM-killed on the 15 GB box (05:08 in the api, 08:38 in a
    pipeline run).

    Why it is exact: average linkage merges two clusters only when their MEAN distance is within
    the cut, so at least one pair across them is within it. Every final cluster therefore lies
    inside one connected component of the "pair within the cut" graph, and average linkage over
    a component depends only on that component's members. So: find the pairs a row block at a
    time, union them into components, and cluster each component on its own (most are single
    topics). On the prod topics: identical partition (18,464 clusters), 1.3 GiB peak, 2.0 s
    instead of 7.5 s.

    MEMORY IS BOUNDED BY THE LARGEST COMPONENT, not by n: inside one component the clustering is
    still quadratic. On prod the largest was 3,139 of 21,977 topics; it is logged on every run so
    a component growing toward n shows up before it costs memory again.

    One deliberate difference: a NaN/inf vector no longer turns EVERY cluster into a singleton
    (the full-matrix fallback); it stays a singleton itself and the rest cluster normally.
    """
    if vectors.ndim != 2:
        raise ValueError("vectors must be 2-D")
    n = int(vectors.shape[0])
    if n <= 1:
        return np.zeros((n,), dtype=np.int64)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    step = max(1, int(block_rows))
    for start in range(0, n, step):
        # The seed test on the similarity itself: clip(1 - s, 0, 2) <= (1 - threshold) + slack
        # is s >= threshold - slack for a threshold in (-1, 1), without two block-sized
        # temporaries (on prod's 172,456 insight embeddings the distance mask took 616 s against
        # the product's 92 s). One block alive at a time: three held together were 3 x 1.3 GB
        # at 157,860 insights in 2,048-row blocks (rehearsal 7e, 2026-12-03: peak 9,119 MB).
        sim = vectors[start : start + step] @ vectors.T
        rows, cols = np.nonzero(sim >= threshold - _SEED_SLACK)
        del sim
        for i, j in zip((rows + start).tolist(), cols.tolist()):
            if j > i:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    components: Dict[int, List[int]] = {}
    for i in range(n):
        components.setdefault(find(i), []).append(i)
    labels = np.empty((n,), dtype=np.int64)
    next_label = 0
    logger.info(
        "clustering: %d vectors, %d components, largest %d",
        n,
        len(components),
        max(len(m) for m in components.values()),
    )
    for members in components.values():
        if len(members) == 1:
            labels[members[0]] = next_label
            next_label += 1
            continue
        idx = np.asarray(members, dtype=np.int64)
        if len(members) >= IN_PLACE_FROM:
            local = _large_component_labels(vectors[idx], threshold, step)
        else:
            local = cluster_indices_by_threshold(cosine_similarity_matrix(vectors[idx]), threshold)
        labels[idx] = local + next_label
        next_label += int(local.max()) + 1
    return labels


#: A component this large clusters in place (:func:`_large_component_labels`); a smaller one
#: through scipy, which is faster per component. Both give the same labels. 2,048 float32 topics
#: cost the scipy path about 80 MiB.
IN_PLACE_FROM = 2048


def _large_component_labels(vectors: np.ndarray, threshold: float, block_rows: int) -> np.ndarray:
    """:func:`cluster_indices_by_threshold` of one component in about one condensed float64 array.

    The scipy path holds the float32 similarity matrix, ``1 - sim`` and its clip (three ``n x n``),
    the condensed copy, its float64 conversion and ``linkage``'s copy of that: at 12,000 topics it
    grew 2,486 MiB, and the ing39 rehearsal's derive link was killed at 2,612,280 kB anon on a
    component of 10,607 (2026-12-29). Here the distances go from row blocks straight into one
    condensed float64 array (549 MiB at 12,000), and average linkage runs in place on it."""
    n = int(vectors.shape[0])
    condensed, finite = _condensed_distances(vectors, block_rows)
    if not finite:  # pragma: no cover - the same NaN/inf-poison fallback as the scipy path
        logger.warning(
            "topic clustering: non-finite distances in a component of %d (NaN/inf input "
            "embedding?) — falling back to all-singleton clusters",
            n,
        )
        return np.arange(n, dtype=np.int64)
    from scipy.cluster.hierarchy import fcluster

    tree = _average_linkage_in_place(condensed, n)
    del condensed
    raw = fcluster(tree, t=1.0 - threshold, criterion="distance")
    return np.asarray(raw, dtype=np.int64) - 1


def _condensed_distances(
    vectors: np.ndarray, block_rows: int = CLUSTER_BLOCK_ROWS
) -> "tuple[np.ndarray, bool]":
    """``squareform(clip(1 - v @ v.T, 0, 2))`` as float64, from row blocks, and whether it is all
    finite. Bit for bit the full path's: a block's product equals the full product's rows (both
    OpenBLAS gemm-shaped; a single row, a gemv, does not), and the subtraction and clip run on the
    same float32 values."""
    n = int(vectors.shape[0])
    out = np.empty(n * (n - 1) // 2, dtype=np.float64)
    finite = True
    at = 0
    step = max(1, int(block_rows))
    for start in range(0, n, step):
        part = vectors[start : start + step] @ vectors.T
        for r in range(part.shape[0]):
            i = start + r
            row = np.clip(1.0 - part[r, i + 1 :], 0.0, 2.0)
            out[at : at + row.shape[0]] = row
            finite = finite and bool(np.all(np.isfinite(row)))
            at += row.shape[0]
        del part
    return out, finite


def _average_linkage_in_place(dists: np.ndarray, n: int) -> np.ndarray:
    """``scipy.cluster.hierarchy.linkage(dists, method="average")``, overwriting ``dists``.

    scipy's average linkage copies its condensed input before it updates it. This is the same
    algorithm, scipy's nearest-neighbour chain with its tie rules (a predecessor in the chain wins
    a tie, then the lowest index), the same Lance-Williams update in the same order, the same
    stable sort by height and the same relabelling, so the tree is scipy's bit for bit."""
    ar = np.arange(n, dtype=np.int64)
    # Condensed index of (i, j), i < j, is base[i] + j.
    base = n * ar - ar * (ar + 1) // 2 - ar - 1
    size = np.ones(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    tree = np.empty((n - 1, 4), dtype=np.float64)
    chain: List[int] = []

    def row_index(x: int) -> np.ndarray:
        return np.where(ar < x, base + x, base[x] + ar)

    for k in range(n - 1):
        if not chain:
            chain.append(int(np.flatnonzero(alive)[0]))
        while True:
            x = chain[-1]
            if len(chain) > 1:
                y = chain[-2]
                current = float(dists[base[min(x, y)] + max(x, y)])
            else:
                y = -1
                current = np.inf
            row = dists[row_index(x)]
            row[~alive] = np.inf
            row[x] = np.inf
            nearest = int(np.argmin(row))
            if row[nearest] < current:
                current = float(row[nearest])
                y = nearest
            if len(chain) > 1 and y == chain[-2]:
                break
            chain.append(y)
        chain.pop()
        chain.pop()
        if x > y:
            x, y = y, x
        nx, ny = int(size[x]), int(size[y])
        tree[k] = (x, y, current, nx + ny)
        size[x] = 0
        alive[x] = False
        size[y] = nx + ny
        others = alive.copy()
        others[y] = False
        to_x = row_index(x)[others]
        to_y = row_index(y)[others]
        dists[to_y] = (nx * dists[to_x] + ny * dists[to_y]) / (nx + ny)

    order = np.argsort(tree[:, 2], kind="mergesort")
    tree = tree[order]
    _relabel(tree, n)
    return tree


def _relabel(tree: np.ndarray, n: int) -> None:
    """scipy's ``label``: rewrite each merge's two ids as their current cluster ids (``n + k`` for
    the k-th merge) and its size column, in height order."""
    parent = np.arange(2 * n - 1, dtype=np.int64)
    sizes = np.ones(2 * n - 1, dtype=np.int64)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = int(parent[root])
        while parent[x] != root:
            parent[x], x = root, int(parent[x])
        return root

    for k in range(n - 1):
        a, b = find(int(tree[k, 0])), find(int(tree[k, 1]))
        tree[k, 0], tree[k, 1] = (a, b) if a < b else (b, a)
        new = n + k
        parent[a] = parent[b] = new
        sizes[new] = sizes[a] + sizes[b]
        tree[k, 3] = sizes[new]


def pick_centroid_closest_label(
    member_indices: Sequence[int],
    vectors: np.ndarray,
) -> int:
    """Index of member whose embedding has highest mean cosine similarity to others."""
    idx = list(member_indices)
    if not idx:
        return 0
    if len(idx) == 1:
        return idx[0]
    sub = vectors[np.array(idx, dtype=np.int64)]
    centroid = np.mean(sub, axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-12:
        centroid = centroid / norm
    best_i = idx[0]
    best_score = -1.0
    for i in idx:
        score = float(np.dot(vectors[i], centroid))
        if score > best_score:
            best_score = score
            best_i = i
    return best_i
