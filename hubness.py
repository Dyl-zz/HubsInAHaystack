"""Hubness toolkit for "Hubs in the Haystack".

Everything is measured on the directed kNN graph: N_k(x) is the in-degree of x.
Definitions follow the Pre-Draft (Sections 1.1 and 3):

  hub       N_k(x) >= c * mu_k      (k = 10, c = 2)
  anti-hub  N_k(x) == 0
  hubness   sample skewness of N_k (Fisher-Pearson g1, scipy.stats.skew)

Embeddings are compared by cosine similarity on unit vectors unless stated
otherwise; synthetic data uses Euclidean distance.
"""

import math
import time

import numpy as np
from scipy.special import ndtr
from scipy.stats import skew

K_DEFAULT = 10
C_DEFAULT = 2.0


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def normalize(X):
    """Scale each row to unit length (float32)."""
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-12)


def _topk_rows(S, k, offset=0, exclude_self=False):
    """Indices of the k largest entries per row of S, ties broken by column index.

    If exclude_self, row i of S corresponds to column offset + i, which is skipped.
    """
    S = np.array(S, dtype=np.float64, copy=True)
    if exclude_self:
        rows = np.arange(S.shape[0])
        S[rows, offset + rows] = -np.inf
    kk = min(k + 1, S.shape[1])
    cand = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
    cand.sort(axis=1)  # index order, so the stable sort below breaks ties by index
    vals = np.take_along_axis(S, cand, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")[:, :k]
    idx = np.take_along_axis(cand, order, axis=1)
    return idx, np.take_along_axis(vals, order, axis=1)


def topk(score_fn, n_rows, k, exclude_self=False, chunk=2048):
    """Generic exact top-k: score_fn(start, stop) returns the score block for those rows."""
    idx_out, val_out = [], []
    for start in range(0, n_rows, chunk):
        stop = min(start + chunk, n_rows)
        idx, vals = _topk_rows(score_fn(start, stop), k, offset=start, exclude_self=exclude_self)
        idx_out.append(idx)
        val_out.append(vals)
    return np.vstack(idx_out), np.vstack(val_out)


def knn(X, k=K_DEFAULT, Q=None, metric="cosine", chunk=2048):
    """Exact k nearest neighbors.

    Q is None: neighbors of each point of X among the other points of X.
    Otherwise: neighbors of each query in Q among X.
    Returns (idx, sim) where sim is cosine similarity (metric="cosine") or
    Euclidean distance (metric="euclidean").
    """
    self_graph = Q is None
    if metric == "cosine":
        X = normalize(X)
        Q = X if self_graph else normalize(Q)
        idx, vals = topk(lambda a, b: Q[a:b] @ X.T, len(Q), k, exclude_self=self_graph, chunk=chunk)
        return idx, vals
    if metric == "euclidean":
        X = np.asarray(X, dtype=np.float64)
        Q = X if self_graph else np.asarray(Q, dtype=np.float64)
        xx = (X ** 2).sum(1)
        qq = (Q ** 2).sum(1)

        def neg_sq_dist(a, b):
            return -(qq[a:b, None] + xx[None, :] - 2.0 * Q[a:b] @ X.T)

        idx, vals = topk(neg_sq_dist, len(Q), k, exclude_self=self_graph, chunk=chunk)
        return idx, np.sqrt(np.maximum(-vals, 0.0))
    raise ValueError(f"unknown metric {metric!r}")


# ---------------------------------------------------------------------------
# Hubness measures (Section 3.1)
# ---------------------------------------------------------------------------

def k_occurrence(idx, n_targets):
    """N_k(x) for each target x: how many neighbor lists contain x."""
    return np.bincount(np.asarray(idx).ravel(), minlength=n_targets)


def hubness_report(idx, n_targets, c=C_DEFAULT):
    """Hubness summary of a neighbor-list matrix (rows = lookers, columns = k slots).

    Works for the document-document graph (mu_k = k) and for the query-document
    graph (mu_k = k |Q| / |X|) alike, because mu_k is computed from the lists.
    """
    idx = np.asarray(idx)
    Nk = k_occurrence(idx, n_targets)
    mu = idx.size / n_targets
    top = max(1, math.ceil(0.01 * n_targets))
    top_share = np.sort(Nk)[::-1][:top].sum() / idx.size
    return {
        "k": int(idx.shape[1]),
        "n_targets": int(n_targets),
        "mu_k": float(mu),
        "skewness": float(skew(Nk)),
        "hub_rate": float(np.mean(Nk >= c * mu)),
        "antihub_rate": float(np.mean(Nk == 0)),
        "max_Nk": int(Nk.max()),
        "hub_occupation_top1pct": float(top_share),
    }


# ---------------------------------------------------------------------------
# Intrinsic dimension and anisotropy (Section 3.2)
# ---------------------------------------------------------------------------

def lid_mle(dists):
    """Levina-Bickel local intrinsic dimension from sorted kNN distances (n x k).

    m_k(x) = [ 1/(k-1) * sum_{j<k} log(T_k / T_j) ]^-1
    """
    T = np.asarray(dists, dtype=np.float64)
    T = np.maximum(T, 1e-12)
    logs = np.log(T[:, -1:] / T[:, :-1]).mean(axis=1)
    return 1.0 / np.maximum(logs, 1e-12)


def pooled_mle(local):
    """MacKay-Ghahramani pooling: inverse of the mean of inverse local estimates."""
    local = np.asarray(local, dtype=np.float64)
    return float(1.0 / np.mean(1.0 / local))


def intrinsic_dimension(X, k=K_DEFAULT, metric="euclidean"):
    """Global MLE intrinsic dimension of X. For cosine data, chordal distance on unit vectors is used."""
    if metric == "cosine":
        _, sims = knn(X, k=k, metric="cosine")
        dists = np.sqrt(np.maximum(2.0 - 2.0 * sims, 0.0))
    else:
        _, dists = knn(X, k=k, metric="euclidean")
    return pooled_mle(lid_mle(dists))


def anisotropy(X, n_pairs=100_000, seed=0):
    """Mean cosine similarity between random pairs of distinct rows."""
    X = normalize(X)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(X), n_pairs)
    j = rng.integers(0, len(X), n_pairs)
    keep = i != j
    return float(np.mean(np.sum(X[i[keep]] * X[j[keep]], axis=1)))


# ---------------------------------------------------------------------------
# Hubness corrections (Section 3.3)
# ---------------------------------------------------------------------------

def center(X, mean=None):
    """Subtract the corpus mean and renormalize. Returns (centered, mean)."""
    X = normalize(X)
    if mean is None:
        mean = X.mean(axis=0)
    return normalize(X - mean), mean


def csls_radius(X, K=10):
    """r_X(x): mean cosine of each document to its K nearest other documents."""
    _, sims = knn(X, k=K, metric="cosine")
    return sims.mean(axis=1)


def csls_doc_scores(Q, X, r_X):
    """CSLS-doc(q, x) = 2 cos(q, x) - r_X(x), as a dense score block."""
    return 2.0 * (normalize(Q) @ normalize(X).T) - r_X[None, :]


def csls_augment(Q, X, r_X):
    """Inner-product form of CSLS-doc: x -> [x, -r_X(x)], q -> [2q, 1]."""
    Xa = np.hstack([normalize(X), -r_X[:, None].astype(np.float32)]).astype(np.float32)
    Qa = np.hstack([2.0 * normalize(Q), np.ones((len(Q), 1), np.float32)]).astype(np.float32)
    return Qa, Xa


def mp_fit(X, sample):
    """Mean and std of cosine distances from each row of X to a document sample.

    A document that is itself in the sample contributes one zero distance; with
    1,000 sampled documents that barely moves its moments.
    """
    D = 1.0 - normalize(X) @ normalize(sample).T
    return D.mean(axis=1), D.std(axis=1) + 1e-12


def mp_scores(Q, X, mu_q, sd_q, mu_x, sd_x):
    """Gaussian mutual proximity of each (q, x) pair, higher = closer.

    MP(q, x) = [1 - Phi((d - mu_q)/sd_q)] * [1 - Phi((d - mu_x)/sd_x)]
    """
    d = 1.0 - normalize(Q) @ normalize(X).T
    return ndtr(-(d - mu_q[:, None]) / sd_q[:, None]) * ndtr(-(d - mu_x[None, :]) / sd_x[None, :])


def mp_model(X, n_sample=1000, seed=0):
    """Fit the per-document moments used by mutual proximity on a random document sample."""
    rng = np.random.default_rng(seed)
    sample = normalize(X)[rng.choice(len(X), size=min(n_sample, len(X)), replace=False)]
    mu_x, sd_x = mp_fit(X, sample)
    return {"sample": sample, "mu_x": mu_x, "sd_x": sd_x}


def mp_topk(Q, X, model, k, chunk=512):
    """Exact top-k documents under mutual proximity."""
    mu_q, sd_q = mp_fit(Q, model["sample"])
    return topk(lambda a, b: mp_scores(Q[a:b], X, mu_q[a:b], sd_q[a:b], model["mu_x"], model["sd_x"]),
                len(Q), k, chunk=chunk)


def mp_rerank(Q, X, cand, model, k):
    """Rerank candidate lists (n_q x K) by mutual proximity; returns top-k indices."""
    mu_q, sd_q = mp_fit(Q, model["sample"])
    Qn, Xn = normalize(Q), normalize(X)
    out = np.empty((len(Q), k), dtype=np.int64)
    for i, c in enumerate(cand):
        c = c[c >= 0]
        d = 1.0 - Xn[c] @ Qn[i]
        s = ndtr(-(d - mu_q[i]) / sd_q[i]) * ndtr(-(d - model["mu_x"][c]) / model["sd_x"][c])
        order = np.argsort(-s, kind="stable")[:k]
        out[i, :len(order)] = c[order]
        out[i, len(order):] = -1
    return out


# ---------------------------------------------------------------------------
# Retrieval metrics and uncertainty (Section 3.5)
# ---------------------------------------------------------------------------

def ndcg_at_k(ranked, qrels, k=10):
    """Per-query nDCG@k with linear gain (as in pytrec_eval / BEIR).

    ranked: (n_q x >=k) document indices; qrels: list of {doc_index: relevance}.
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    out = np.zeros(len(ranked))
    for i, (row, rel) in enumerate(zip(ranked, qrels)):
        gains = np.array([rel.get(int(d), 0) for d in row[:k]], dtype=np.float64)
        ideal = np.sort(np.array([g for g in rel.values() if g > 0], dtype=np.float64))[::-1][:k]
        if ideal.size:
            out[i] = (gains * discounts[:len(gains)]).sum() / (ideal * discounts[:len(ideal)]).sum()
    return out


def recall_at_k(ranked, qrels, k=100):
    """Per-query fraction of relevant documents found in the top k."""
    out = np.zeros(len(ranked))
    for i, (row, rel) in enumerate(zip(ranked, qrels)):
        relevant = {d for d, g in rel.items() if g > 0}
        if relevant:
            out[i] = len(relevant & {int(d) for d in row[:k]}) / len(relevant)
    return out


def paired_bootstrap(a, b, n_boot=1000, seed=0, alpha=0.05):
    """Mean of (b - a) over queries with a percentile bootstrap interval."""
    diff = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def overlap_recall(approx, exact, k=10):
    """recall@k of an approximate index against exact search under the same scoring."""
    hits = [len(set(a[:k]) & set(e[:k])) for a, e in zip(approx, exact)]
    return float(np.mean(hits) / k)


# ---------------------------------------------------------------------------
# HNSW (Section 7)
# ---------------------------------------------------------------------------

def build_hnsw(X, M=16, ef_construction=200, seed=0, metric="ip"):
    """FAISS IndexHNSWFlat, single thread; metric "ip" (inner product) or "l2".

    FAISS fixes the RNG for level assignment, so builds are varied by shuffling
    insertion order with `seed`. Returns (index, perm): index id i is row perm[i].
    """
    import faiss

    faiss.omp_set_num_threads(1)
    X = np.ascontiguousarray(X, dtype=np.float32)
    perm = np.random.default_rng(seed).permutation(len(X))
    fmetric = {"ip": faiss.METRIC_INNER_PRODUCT, "l2": faiss.METRIC_L2}[metric]
    index = faiss.IndexHNSWFlat(X.shape[1], M, fmetric)
    index.hnsw.efConstruction = ef_construction
    index.add(X[perm])
    return index, perm


def search_hnsw(index, perm, Q, k, ef_search):
    """Search with a given efSearch; returns (idx in original row ids, stats)."""
    import faiss

    Q = np.ascontiguousarray(Q, dtype=np.float32)
    index.hnsw.efSearch = ef_search
    stats = faiss.cvar.hnsw_stats
    stats.reset()
    t0 = time.perf_counter()
    _, I = index.search(Q, k)
    elapsed = time.perf_counter() - t0
    I = np.where(I >= 0, perm[np.maximum(I, 0)], -1)
    return I, {
        "ef_search": int(ef_search),
        "qps": len(Q) / elapsed,
        "dist_comps_per_query": stats.ndis / len(Q),
    }


def hnsw_sweep(index, perm, Q, exact, k=10, efs=(10, 20, 40, 80, 160, 320)):
    """recall@k, distance computations and QPS across efSearch values."""
    rows = []
    for ef in efs:
        I, st = search_hnsw(index, perm, Q, k, ef)
        st["recall_at_k"] = overlap_recall(I, exact, k)
        rows.append(st)
    return rows


def hnsw_base_graph_hubness(index, perm, c=C_DEFAULT):
    """Hubness of the base-layer HNSW graph: in-degree of each node, in original row ids."""
    import faiss

    h = index.hnsw
    neighbors = faiss.vector_to_array(h.neighbors)
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    width = int(faiss.vector_to_array(h.cum_nneighbor_per_level)[1])
    n = index.ntotal
    base = neighbors[offsets[:n, None] + np.arange(width)[None, :]]
    edges = base[base >= 0]
    indeg = np.bincount(perm[edges], minlength=n)
    mu = edges.size / n
    return {
        "mean_out_degree": float(mu),
        "skewness": float(skew(indeg)),
        "hub_rate": float(np.mean(indeg >= c * mu)),
        "antihub_rate": float(np.mean(indeg == 0)),
        "max_in_degree": int(indeg.max()),
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, D = 3000, 128

    # Uniform points on the sphere: little hubness, because no point is central.
    S = normalize(rng.standard_normal((n, D)))
    idx, _ = knn(S, k=10)
    print("sphere          ", {k: round(v, 3) for k, v in hubness_report(idx, n).items()})

    # Anisotropic "cone" embeddings: a shared direction recreates a center.
    A = normalize(S + 0.6 * normalize(rng.standard_normal((1, D))))
    idx, _ = knn(A, k=10)
    print("cone            ", {k: round(v, 3) for k, v in hubness_report(idx, n).items()})
    print("cone anisotropy ", round(anisotropy(A), 3))

    Ac, _ = center(A)
    idx, _ = knn(Ac, k=10)
    print("cone centered   ", {k: round(v, 3) for k, v in hubness_report(idx, n).items()})

    # Query-document setting with a toy relevance label: nearest true neighbor.
    Qy = normalize(A[:300] + 0.12 * rng.standard_normal((300, D)))
    qrels = [{i: 1} for i in range(300)]
    base_idx, _ = knn(A, k=100, Q=Qy)
    r = csls_radius(A, K=10)
    Qa, Xa = csls_augment(Qy, A, r)
    csls_idx, _ = topk(lambda a, b: Qa[a:b] @ Xa.T, len(Qa), 100)
    assert np.allclose(Qa @ Xa.T, csls_doc_scores(Qy, A, r), atol=1e-4)
    model = mp_model(A, seed=0)
    mp_idx, _ = mp_topk(Qy, A, model, 100)
    for name, I in [("cosine", base_idx), ("csls-doc", csls_idx), ("mutual prox", mp_idx)]:
        print(f"{name:12s} nDCG@10={ndcg_at_k(I, qrels).mean():.3f} R@100={recall_at_k(I, qrels).mean():.3f} "
              f"skew={hubness_report(I[:, :10], n)['skewness']:.2f}")
    print("bootstrap csls vs cos", paired_bootstrap(ndcg_at_k(base_idx, qrels), ndcg_at_k(csls_idx, qrels)))
    print("lid (d=8 gaussian)", round(intrinsic_dimension(rng.standard_normal((2000, 8))), 2))

    index, perm = build_hnsw(A, seed=0)
    exact, _ = knn(A, k=10, Q=Qy)
    for row in hnsw_sweep(index, perm, Qy, exact, efs=(10, 40, 160)):
        print("hnsw", {k: round(v, 3) for k, v in row.items()})
    print("hnsw base graph", hnsw_base_graph_hubness(index, perm))
    print("smoke test ok")
