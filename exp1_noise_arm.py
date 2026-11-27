"""Experiment 1, noisy arm (Pre-Draft Section 4.3).

Same generative model as exp1_synthetic.py with x_i = Q z_i + sigma e_i,
e_i ~ N(0, I_D). Adding noise makes D part of the geometry (E||sigma e||^2 = sigma^2 D),
so this arm tests whether ambient dimension can matter at all.
"""

import json
import sys

from exp1_synthetic import AMBIENT, K, N, SEEDS, run_one, summarize

DS = [2, 8, 32]
SIGMAS = [0.05, 0.1]


def main(out="exp1_noise_results.json"):
    runs = []
    for sigma in SIGMAS:
        for d in DS:
            for D in AMBIENT:
                for s in SEEDS:
                    runs.append(run_one(d, D, sigma, s))
                    print(f"sigma={sigma} d={d:3d} D={D:5d} seed={s} skew={runs[-1]['skewness']:.2f}", flush=True)

    table = summarize(runs, ["sigma", "d", "D"])
    with open(out, "w") as f:
        json.dump({"config": {"n": N, "k": K, "sigmas": SIGMAS, "seeds": SEEDS},
                   "runs": runs, "by_sigma_d_D": table}, f, indent=2)

    for sigma in SIGMAS:
        print(f"\nSkewness of N_10 at sigma = {sigma} (pooled MLE dimension):")
        print(f"{'d':>4} " + " ".join(f"{'D=' + str(D):>14}" for D in AMBIENT))
        for d in DS:
            cells = [r for r in table if r["sigma"] == sigma and r["d"] == d]
            print(f"{d:4d} " + " ".join(f"{r['skewness']:6.2f} ({r['mle_dim']:5.1f})" for r in cells))


if __name__ == "__main__":
    main(*sys.argv[1:])
