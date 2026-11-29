"""Experiment 4, synthetic arm: does HNSW need hubs?

Munyampirwa et al. (2025) observed that searches pass through hubs early, but
did not remove hubs to see what happens. This script does, in two ways.

Arm A, ablation (causal test of the hub-highway hypothesis).
  Data: Experiment 1 generator, n = 20,000 documents + 1,000 queries, Gaussian on
  a random d-dimensional subspace of R^256, sigma = 0, d in {8, 16, 32, 64}.
  Index: FAISS HNSW, L2, M = 16, efConstruction = 200, single thread.
  We "dead-end" a set of base-layer nodes: their outgoing base-layer edges are
  deleted, so a search can still reach and return them but cannot route through
  them. Sets: top p% of nodes by base-graph in-degree ("graph hubs"), top p% by
  N_10 in the exact kNN graph ("data hubs"), and p% random nodes (control),
  p in {1, 5}. The entry point is never dead-ended.
  Two modes:
    full     any base node may be dead-ended. A search whose greedy descent
             through the upper layers lands on a dead-ended node cannot expand,
             so this mode mixes two roles: hubs as landing points and as transit.
    transit  nodes on upper layers are spared (in every set, including random),
             so the descent always lands on a live node and only the base-layer
             routing role of hubs is tested.
  If hubs are highways, dead-ending hubs should cost far more distance
  computations at a fixed recall@10 than dead-ending the same number of random nodes.

Arm B, corrections (the cost side of Experiment 3 on synthetic data).
  Anisotropic "cone" data: unit vectors of the d = 32 data above plus a shared
  direction (strength alpha), renormalized. Scorings: cosine, centering, CSLS-doc
  (inner-product augmentation). Each gets its own HNSW (inner product) and its
  own exact ground truth, so recall measures the index, not the scoring.

Output: exp4_results.json.
"""

import json
import sys
import time

import faiss
import numpy as np
from scipy.stats import spearmanr

from exp1_synthetic import generate
from hubness import (build_hnsw, center, csls_augment, csls_radius, hubness_report,
                     hnsw_base_graph_hubness, k_occurrence, knn, normalize, overlap_recall,
                     search_hnsw, topk)

N_DOCS = 20_000
N_QUERIES = 1_000
D_AMBIENT = 256
K = 10
M = 16
EF_CONSTRUCTION = 200
EFS = (10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
TARGET_RECALL = 0.95
RECALL_LEVELS = (0.80, 0.90, 0.95)
MODES = ["full", "transit"]
DS = [8, 16, 32, 64]
FRACTIONS = [0.01, 0.05]
SEEDS = [0, 1, 2]
ALPHAS = [0.0, 0.5, 1.0]


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------

def sweep(index, perm, Q, exact):
    """efSearch sweep, stopping once recall reaches 0.995 (more ef buys nothing)."""
    rows = []
    for ef in EFS:
        I, st = search_hnsw(index, perm, Q, K, ef)
        st["recall_at_k"] = overlap_recall(I, exact, K)
        rows.append(st)
        if st["recall_at_k"] >= 0.995:
            break
    return rows


def cost_at_recall(rows, target=TARGET_RECALL):
    """Distance computations per query at the target recall, interpolated linearly
    between the two sweep points that bracket it. None if never reached."""
    for lo, hi in zip(rows, rows[1:]):
        if lo["recall_at_k"] < target <= hi["recall_at_k"]:
            t = (target - lo["recall_at_k"]) / (hi["recall_at_k"] - lo["recall_at_k"])
            return lo["dist_comps_per_query"] + t * (hi["dist_comps_per_query"] - lo["dist_comps_per_query"])
    if rows and rows[0]["recall_at_k"] >= target:
        return rows[0]["dist_comps_per_query"]
    return None


# ---------------------------------------------------------------------------
# Base-graph surgery
# ---------------------------------------------------------------------------

def base_layer(index):
    """(neighbors array, offsets, base width) of the FAISS HNSW graph."""
    h = index.hnsw
    neighbors = faiss.vector_to_array(h.neighbors)
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    width = int(faiss.vector_to_array(h.cum_nneighbor_per_level)[1])
    return neighbors, offsets, width


def base_in_degree(index):
    """Base-layer in-degree per internal node id."""
    neighbors, offsets, width = base_layer(index)
    n = index.ntotal
    base = neighbors[offsets[:n, None] + np.arange(width)[None, :]]
    return np.bincount(base[base >= 0], minlength=n)


def dead_end(index, nodes):
    """Delete the base-layer out-edges of `nodes` (internal ids). Returns
    (original neighbors array to restore later, number of edges deleted)."""
    neighbors, offsets, width = base_layer(index)
    original = neighbors.copy()
    slots = (offsets[nodes, None] + np.arange(width)[None, :]).ravel()
    removed = int(np.sum(neighbors[slots] >= 0))
    neighbors[slots] = -1
    faiss.copy_array_to_vector(neighbors, index.hnsw.neighbors)
    return original, removed


def restore(index, original):
    faiss.copy_array_to_vector(original, index.hnsw.neighbors)


def top_fraction(scores, frac, exclude):
    """Ids of the top `frac` share of nodes by score, ties by id, skipping ids in `exclude`."""
    n_pick = int(round(frac * len(scores)))
    order = np.argsort(-scores, kind="stable")
    order = order[~np.isin(order, exclude)]
    return order[:n_pick]


def costs(rows):
    return {f"{r:.2f}": cost_at_recall(rows, r) for r in RECALL_LEVELS}


# ---------------------------------------------------------------------------
# Arm A
# ---------------------------------------------------------------------------

def run_ablation(d, seed):
    t0 = time.time()
    Z = generate(d, D_AMBIENT, 0.0, seed, n=N_DOCS + N_QUERIES).astype(np.float32)
    X, Q = Z[:N_DOCS], Z[N_DOCS:]
    exact, _ = knn(X, k=K, Q=Q, metric="euclidean")

    # Data hubs: N_10 in the exact document kNN graph (Definition 1).
    doc_idx, _ = knn(X, k=K, metric="euclidean")
    data_Nk = k_occurrence(doc_idx, N_DOCS)

    index, perm = build_hnsw(X, M=M, ef_construction=EF_CONSTRUCTION, seed=seed, metric="l2")
    entry = int(index.hnsw.entry_point)
    graph_indeg = base_in_degree(index)                 # internal ids
    data_Nk_internal = data_Nk[perm]                    # internal id i is row perm[i]

    rng = np.random.default_rng(10_000 + 100 * seed + d)
    upper = np.nonzero(faiss.vector_to_array(index.hnsw.levels) > 1)[0]  # levels = top level + 1
    top1_graph = set(top_fraction(graph_indeg, 0.01, [entry]))
    top1_data = set(top_fraction(data_Nk_internal, 0.01, [entry]))
    inv = np.argsort(perm)  # row id -> internal id
    exact_internal = inv[exact]

    out = {
        "d": d, "seed": seed,
        "data_hubness": hubness_report(doc_idx, N_DOCS),
        "query_hubness": hubness_report(exact, N_DOCS),
        "graph_hubness": hnsw_base_graph_hubness(index, perm),
        "spearman_data_vs_graph_indegree": float(spearmanr(data_Nk_internal, graph_indeg).statistic),
        "top1pct_overlap_data_graph": len(top1_graph & top1_data) / len(top1_graph),
        "n_upper_layer_nodes": int(len(upper)),
        "top1pct_graph_hubs_on_upper_layers": int(np.isin(list(top1_graph), upper).sum()),
        "conditions": [],
    }

    intact = sweep(index, perm, Q, exact)
    out["conditions"].append({"mode": "none", "condition": "intact", "fraction": 0.0, "edges_removed": 0,
                              "answer_slot_share": 0.0, "costs": costs(intact), "sweep": intact})

    for mode in MODES:
        exclude = [entry] if mode == "full" else np.union1d([entry], upper)
        candidates = np.setdiff1d(np.arange(N_DOCS), exclude)
        for frac in FRACTIONS:
            n_pick = int(round(frac * N_DOCS))
            sets = {
                "graph_hubs": top_fraction(graph_indeg, frac, exclude),
                "data_hubs": top_fraction(data_Nk_internal, frac, exclude),
                "random": rng.choice(candidates, size=n_pick, replace=False),
            }
            for name, nodes in sets.items():
                original, removed = dead_end(index, nodes)
                rows = sweep(index, perm, Q, exact)
                restore(index, original)
                out["conditions"].append({
                    "mode": mode, "condition": name, "fraction": frac, "edges_removed": removed,
                    # share of the queries' true top-10 slots held by the dead-ended nodes
                    "answer_slot_share": float(np.isin(exact_internal, nodes).mean()),
                    "costs": costs(rows), "sweep": rows})

    base = out["conditions"][0]["costs"]["0.95"]
    print(f"d={d:3d} seed={seed} skew={out['data_hubness']['skewness']:.2f} "
          f"graph_skew={out['graph_hubness']['skewness']:.2f} intact={fmt(base)} | "
          + " ".join(f"{c['mode'][0]}:{c['condition'][:5]}{int(100 * c['fraction'])}={ratio(c['costs']['0.95'], base)}"
                     for c in out["conditions"][1:])
          + f"  ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Arm B
# ---------------------------------------------------------------------------

def cone(d, alpha, seed):
    """Unit vectors of subspace data plus a shared direction of strength alpha."""
    Z = normalize(generate(d, D_AMBIENT, 0.0, seed, n=N_DOCS + N_QUERIES))
    u = normalize(np.random.default_rng(20_000 + seed).standard_normal((1, D_AMBIENT)))
    return normalize(Z + alpha * u)


def run_corrections(alpha, seed, d=32):
    t0 = time.time()
    Z = cone(d, alpha, seed)
    X, Q = Z[:N_DOCS], Z[N_DOCS:]
    Xc, mean = center(X)
    Qc, _ = center(Q, mean)
    r = csls_radius(X, K=10)
    Qa, Xa = csls_augment(Q, X, r)

    scorings = {"cosine": (Q, X), "centered": (Qc, Xc), "csls_doc": (Qa, Xa)}
    out = {"alpha": alpha, "seed": seed, "d": d, "scorings": []}
    for name, (Qs, Xs) in scorings.items():
        exact, _ = topk(lambda a, b: Qs[a:b] @ Xs.T, len(Qs), K)
        doc_idx, _ = topk(lambda a, b: Xs[a:b] @ Xs.T, len(Xs), K, exclude_self=True)
        index, perm = build_hnsw(Xs, M=M, ef_construction=EF_CONSTRUCTION, seed=seed, metric="ip")
        rows = sweep(index, perm, Qs, exact)
        out["scorings"].append({
            "scoring": name,
            "data_hubness": hubness_report(doc_idx, N_DOCS),
            "query_hubness": hubness_report(exact, N_DOCS),
            "graph_hubness": hnsw_base_graph_hubness(index, perm),
            "costs": costs(rows),
            "sweep": rows,
        })
    print(f"alpha={alpha:.1f} seed={seed} | " + " ".join(
        f"{s['scoring']}: skew={s['data_hubness']['skewness']:.2f} cost={fmt(s['costs']['0.95'])}"
        for s in out["scorings"]) + f"  ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------------------

def fmt(x):
    return "n/a" if x is None else f"{x:.0f}"


def ratio(x, base):
    return "n/a" if x is None or base is None else f"{x / base:.2f}x"


def summarize_ablation(runs):
    """Mean over seeds of cost relative to intact, per d / mode / condition / fraction / recall."""
    table = []
    for d in DS:
        rs = [r for r in runs if r["d"] == d]
        for mode in MODES:
            for frac in FRACTIONS:
                for name in ["graph_hubs", "data_hubs", "random"]:
                    row = {"d": d, "mode": mode, "fraction": frac, "condition": name}
                    cs = [next(c for c in r["conditions"] if (c["mode"], c["condition"], c["fraction"]) == (mode, name, frac))
                          for r in rs]
                    row["answer_slot_share"] = float(np.mean([c["answer_slot_share"] for c in cs]))
                    for lvl in RECALL_LEVELS:
                        key = f"{lvl:.2f}"
                        rel = [np.nan if c["costs"][key] is None else c["costs"][key] / r["conditions"][0]["costs"][key]
                               for c, r in zip(cs, rs)]
                        row[f"rel_cost_{key}"] = None if np.all(np.isnan(rel)) else float(np.nanmean(rel))
                        row[f"n_reached_{key}"] = int(np.sum(~np.isnan(rel)))
                    row["recall_at_ef10"] = float(np.mean([c["sweep"][0]["recall_at_k"] for c in cs]))
                    table.append(row)
    graph = [{"d": d,
              "data_skewness": float(np.mean([r["data_hubness"]["skewness"] for r in runs if r["d"] == d])),
              "query_skewness": float(np.mean([r["query_hubness"]["skewness"] for r in runs if r["d"] == d])),
              "graph_skewness": float(np.mean([r["graph_hubness"]["skewness"] for r in runs if r["d"] == d])),
              "spearman_data_vs_graph": float(np.mean([r["spearman_data_vs_graph_indegree"] for r in runs if r["d"] == d])),
              "top1pct_overlap": float(np.mean([r["top1pct_overlap_data_graph"] for r in runs if r["d"] == d])),
              "intact_cost_095": float(np.mean([r["conditions"][0]["costs"]["0.95"] for r in runs if r["d"] == d])),
              "intact_recall_at_ef10": float(np.mean([r["conditions"][0]["sweep"][0]["recall_at_k"] for r in runs if r["d"] == d]))}
             for d in DS]
    return {"by_condition": table, "by_d": graph}


def main(out="exp4_results.json"):
    print("Arm A: dead-ending hubs vs random nodes")
    ablation = [run_ablation(d, s) for d in DS for s in SEEDS]
    print("\nArm B: corrections on cone data")
    corrections = [run_corrections(a, s) for a in ALPHAS for s in SEEDS]
    summary = summarize_ablation(ablation)
    with open(out, "w") as f:
        json.dump({"config": {"n_docs": N_DOCS, "n_queries": N_QUERIES, "D": D_AMBIENT, "k": K, "M": M,
                              "ef_construction": EF_CONSTRUCTION, "efs": EFS, "target_recall": TARGET_RECALL,
                              "seeds": SEEDS, "faiss": faiss.__version__},
                   "ablation": ablation, "ablation_summary": summary, "corrections": corrections}, f, indent=2)

    print("\nHubness and graph structure (mean over seeds)")
    print(f"{'d':>3} {'skew':>6} {'qskew':>6} {'gskew':>6} {'rho':>5} {'ovl1%':>6} {'cost95':>7} {'R@ef10':>7}")
    for g in summary["by_d"]:
        print(f"{g['d']:3d} {g['data_skewness']:6.2f} {g['query_skewness']:6.2f} {g['graph_skewness']:6.2f} "
              f"{g['spearman_data_vs_graph']:5.2f} {g['top1pct_overlap']:6.2f} {g['intact_cost_095']:7.0f} "
              f"{g['intact_recall_at_ef10']:7.3f}")
    print("\nCost at fixed recall relative to the intact graph (n/a = recall never reached)")
    print(f"{'d':>3} {'mode':>8} {'frac':>5} {'set':>11} {'slots':>6} {'R@ef10':>7} {'x@0.80':>7} {'x@0.90':>7} {'x@0.95':>7}")
    for r in summary["by_condition"]:
        cells = ["    n/a" if r[f"rel_cost_{l:.2f}"] is None else f"{r[f'rel_cost_{l:.2f}']:7.2f}" for l in RECALL_LEVELS]
        print(f"{r['d']:3d} {r['mode']:>8} {r['fraction']:5.2f} {r['condition']:>11} {r['answer_slot_share']:6.3f} "
              f"{r['recall_at_ef10']:7.3f} " + " ".join(cells))

if __name__ == "__main__":
    main(*sys.argv[1:])
