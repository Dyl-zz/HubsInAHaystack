"""Experiment 1, noise-free arm (Pre-Draft Section 4.1-4.2).

n = 2,000 Gaussian points on a uniformly random d-dimensional subspace of R^D:
  z_i ~ N(0, I_d),  G ~ N(0,1)^{D x d},  G = QR,  x_i = Q z_i (+ sigma e_i)
Exact Euclidean 10-NN, then N_10 skewness, Definition 1 hub/anti-hub rates,
largest N_10 and the pooled MLE intrinsic dimension.

RNG: numpy.random.default_rng(1000 s + d + D), drawing z, then G, then noise.
"""

import json
import sys

import numpy as np

from hubness import hubness_report, knn, lid_mle, pooled_mle

N = 2000
K = 10
DS = [2, 4, 8, 16, 32, 64]
AMBIENT = [64, 256, 1024]
SEEDS = [0, 1, 2]


def generate(d, D, sigma, seed, n=N):
    rng = np.random.default_rng(1000 * seed + d + D)
    z = rng.standard_normal((n, d))
    G = rng.standard_normal((D, d))
    Q, _ = np.linalg.qr(G)  # reduced QR: Q is D x d with orthonormal columns
    X = z @ Q.T
    if sigma > 0:
        X = X + sigma * rng.standard_normal((n, D))
    return X


def run_one(d, D, sigma, seed):
    X = generate(d, D, sigma, seed)
    idx, dists = knn(X, k=K, metric="euclidean")
    rep = hubness_report(idx, len(X))
    rep.update({
        "d": d, "D": D, "sigma": sigma, "seed": seed,
        "mle_dim": pooled_mle(lid_mle(dists)),
    })
    return rep


def summarize(runs, by):
    """Mean over seeds (and anything not in `by`) of the reported measures."""
    keys = ["skewness", "hub_rate", "antihub_rate", "max_Nk", "mle_dim"]
    groups = {}
    for r in runs:
        groups.setdefault(tuple(r[b] for b in by), []).append(r)
    return [dict(zip(by, g), **{k: float(np.mean([r[k] for r in rs])) for k in keys})
            for g, rs in sorted(groups.items())]


def main(out="exp1_results.json"):
    runs = []
    for d in DS:
        for D in AMBIENT:
            for s in SEEDS:
                runs.append(run_one(d, D, 0.0, s))
                print(f"d={d:3d} D={D:5d} seed={s} skew={runs[-1]['skewness']:.2f}", flush=True)

    by_d = summarize(runs, ["d"])
    by_dD = summarize(runs, ["d", "D"])
    with open(out, "w") as f:
        json.dump({"config": {"n": N, "k": K, "sigma": 0.0, "seeds": SEEDS},
                   "runs": runs, "by_d": by_d, "by_d_D": by_dD}, f, indent=2)

    print("\nAveraged over D and seeds:")
    print(f"{'d':>4} {'skew':>6} {'hub':>7} {'anti':>7} {'maxN':>6} {'mle':>6}")
    for r in by_d:
        print(f"{r['d']:4d} {r['skewness']:6.2f} {100 * r['hub_rate']:6.2f}% "
              f"{100 * r['antihub_rate']:6.2f}% {r['max_Nk']:6.0f} {r['mle_dim']:6.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
